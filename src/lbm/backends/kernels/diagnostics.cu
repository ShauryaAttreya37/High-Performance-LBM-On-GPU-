// Diagnostics read straight from the stored population buffer, without copies.
//
// The obvious way to check health or compute rho and u from Python is to
// build the decoded populations as a (Q, n) float array first: with AA that
// also means a reordered copy, and decoding 16-bit codes with array
// operations creates several full-size temporaries. At 38 bytes per node of
// stored state (D3Q19, 16-bit, AA) those temporaries cost 5-15x the lattice
// itself and decide the largest grid that fits. These kernels read each code
// once, decode it in a register (load_pop) and write only the result.
//
// Concatenated after the lattice preamble, storage.cuh and common.cuh.
// `reversed` is 1 for the AA buffer between run() calls (slot opp(i) holds
// f*_i) and 0 for the two-lattice variants (slot i holds f*_i).

// Divergence watchdog: the lowest fluid node index whose density deviation is
// non-finite or <= -1 (rho <= 0), and whether any fluid node is non-finite.
// The sum over all slots of a node does not depend on their order, so the
// AA layout needs no special case. One thread per node (grid-stride loop).
extern "C" __global__ void health_check(
    const store_t* __restrict__ F,
    const unsigned char* __restrict__ kind,
    const long long n_nodes,
    unsigned long long* __restrict__ first_bad,
    int* __restrict__ any_non_finite)
{
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long node = blockIdx.x * (long long)blockDim.x + threadIdx.x; node < n_nodes;
         node += stride) {
        if (kind[node] == SOLID) continue;
        real_t drho = 0;
#pragma unroll
        for (int i = 0; i < Q; ++i) drho += load_pop(F, (size_t)i * n_nodes + node);
        const bool non_finite = !isfinite(drho);
        if (non_finite || drho <= (real_t)-1) {
            atomicMin(first_bad, (unsigned long long)node);
            if (non_finite) atomicOr(any_non_finite, 1);
        }
    }
}

// rho and u for nodes [start, start + count), same arithmetic and summation
// order as lbm.diagnostics.macroscopic_from_post_collision:
//     rho = 1 + sum_i f*_i,   u = (sum_i c_i f*_i - F/2) / rho
// with F the uniform force plus the local force field (if has_field), and
// rho = 1, u = 0 on solid nodes. out holds DIM + 1 rows of `count` values.
extern "C" __global__ void macroscopic_block(
    const store_t* __restrict__ F,
    const unsigned char* __restrict__ kind,
    const real_t* __restrict__ field,
    const int has_field,
    const int reversed,
    const long long n_nodes,
    const long long start,
    const long long count,
    const real_t force_x, const real_t force_y, const real_t force_z,
    real_t* __restrict__ out)
{
    const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (t >= count) return;
    const long long node = start + t;
    real_t rho = 1, ux = 0, uy = 0, uz = 0;
    if (kind[node] != SOLID) {
        real_t drho = 0, jx = 0, jy = 0, jz = 0;
#pragma unroll
        for (int i = 0; i < Q; ++i) {
            const real_t f = load_pop(F, (size_t)(reversed ? opp(i) : i) * n_nodes + node);
            drho += f;
            if (cx(i) != 0) jx += cx(i) * f;
            if (cy(i) != 0) jy += cy(i) * f;
            if (THREE_D && cz(i) != 0) jz += cz(i) * f;
        }
        const real_t fx = force_x + (has_field ? field[node] : (real_t)0);
        const real_t fy = force_y + (has_field ? field[n_nodes + node] : (real_t)0);
        const real_t fz = THREE_D ? force_z + (has_field ? field[2 * n_nodes + node] : (real_t)0)
                                  : (real_t)0;
        rho = (real_t)1 + drho;
        ux = (jx - (real_t)0.5 * fx) / rho;
        uy = (jy - (real_t)0.5 * fy) / rho;
        uz = (jz - (real_t)0.5 * fz) / rho;
    }
    out[t] = rho;
    out[count + t] = ux;
    out[2 * count + t] = uy;
    if (THREE_D) out[3 * count + t] = uz;
}
