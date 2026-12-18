// Population storage: how a kernel loads and stores one population.
//
// Every population access in every kernel goes through load_pop / store_pop,
// so the storage format is a compile-time choice that no kernel has to know
// about. The preamble selects it with one #define (or none):
//
//   (none)              store_t = real_t        plain float32 / float64
//   STORAGE_FLOAT16S    store_t = 16-bit code   IEEE binary16 of (f - w) * 2^15
//   STORAGE_FLOAT16C    store_t = 16-bit code   custom 1-4-11 float of (f - w)
//
// Why bother: a fused LBM step moves 2 Q populations through DRAM per node
// (Q loads + Q stores) and does only ~10 flops per population, so it runs at
// the memory bandwidth limit. 16-bit codes halve those bytes (D3Q19: 152 ->
// 76 bytes per node update) while collide_node still computes in float32;
// the extra conversion instructions are free next to the memory latency.
//
// The formats, their ranges and the reasoning behind the scale are documented
// in lbm/storage.py. This file must perform exactly the same float32 and
// integer operations as lbm.storage.encode / decode, so that device and host
// codes agree bit for bit; tests/test_storage.py checks that over every
// 16-bit code and a dense sample of float32 values.

#if defined(STORAGE_FLOAT16S) || defined(STORAGE_FLOAT16C)

static_assert(sizeof(real_t) == 4, "16-bit storage computes in float32 (dtype='float32')");
typedef unsigned short store_t;

#if defined(STORAGE_FLOAT16S)

// binary16 conversions through inline PTX: one cvt instruction each, and no
// cuda_fp16.h header for NVRTC to find. cvt.rn rounds to nearest, ties to
// even, like NumPy's float32 -> float16 cast; overflow gives +-inf.
// Multiplying by 2^15 or 2^-15 is exact, so only the cvt rounds.
__device__ __forceinline__ real_t load_pop(const store_t* p, size_t k)
{
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(p[k]));
    return v * 0x1p-15f;
}

__device__ __forceinline__ void store_pop(store_t* p, size_t k, real_t v)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v * 0x1p15f));
    p[k] = h;
}

#else  // STORAGE_FLOAT16C

// 1 sign, 4 exponent (bias 15), 11 mantissa bits; code 0x7FFF is reserved for
// overflow / infinity / NaN (there is no infinity), so the largest finite
// magnitude is 2 - 2^-10. Integer work on the float32 bits, see
// lbm.storage._encode_c / _decode_c for the derivation.
constexpr unsigned int FP16C_NAN = 0x7FFFu;
constexpr unsigned int FP16C_REBIAS = (127u - 15u) << 11;  // exponent bias change, code units
constexpr unsigned int FP16C_MIN_NORMAL = (127u - 14u) << 23;  // float32 bits of 2^-14

__device__ __forceinline__ real_t load_pop(const store_t* p, size_t k)
{
    const unsigned int c = p[k];
    const unsigned int mag = c & 0x7FFFu;
    const unsigned int sign = (c & 0x8000u) << 16;
    const unsigned int normal = (mag << 12) + (FP16C_REBIAS << 12);
    const unsigned int subnormal = __float_as_uint((float)mag * 0x1p-25f);  // exact: mag < 2^11
    const float v = __uint_as_float((mag < 0x800u ? subnormal : normal) | sign);
    return mag == FP16C_NAN ? __uint_as_float(0x7FC00000u) : v;
}

__device__ __forceinline__ void store_pop(store_t* p, size_t k, real_t v)
{
    const unsigned int bits = __float_as_uint(v);
    const unsigned int sign = (bits >> 16) & 0x8000u;
    const unsigned int mag = bits & 0x7FFFFFFFu;
    // Round to nearest even while dropping 12 mantissa bits, then re-bias the exponent.
    const unsigned int normal = ((mag + 0x7FFu + ((mag >> 12) & 1u)) >> 12) - FP16C_REBIAS;
    const bool small = mag < FP16C_MIN_NORMAL;
    // Below 2^-14: the value in units of 2^-25, rounded half to even by rintf.
    const unsigned int subnormal = (unsigned int)rintf(__uint_as_float(small ? mag : 0u) * 0x1p25f);
    const unsigned int code = small ? subnormal : min(normal, FP16C_NAN);
    p[k] = (store_t)(sign | code);
}

#endif

#else  // populations stored in real_t: load and store are plain memory accesses

typedef real_t store_t;

__device__ __forceinline__ real_t load_pop(const store_t* p, size_t k) { return p[k]; }

__device__ __forceinline__ void store_pop(store_t* p, size_t k, real_t v) { p[k] = v; }

#endif
