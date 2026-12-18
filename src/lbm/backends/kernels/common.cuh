// Node-local physics shared by every kernel variant, for D2Q9 and D3Q19.
//
// The variants (naive, tiled, AA) differ only in *where* they read and write
// populations. Once the Q values of a node sit in registers, they all call
// collide_node(), so a physics bug cannot hide in one variant only.
//
// This file is concatenated after the generated preamble (real_t, DIM, Q,
// cx(), cy(), cz(), opp(), weight()) when CudaSolver compiles a kernel. The
// mathematics is identical, term for term, to lbm.collision.collide in Python:
//
//   rho  = 1 + sum_i f_i                      (shifted storage: f_i = f_i - w_i)
//   u    = (sum_i c_i f_i + F/2) / rho        (Guo half-force shift)
//   n_i  = f_i - feq_i(rho, u)                (non-equilibrium part)
//   f*_i = f_i - w+ (n_i + n_opp)/2 - w- (n_i - n_opp)/2 + S_i
//   S_i  = (1 - w+/2) w_i [9 (c.u)(c.F) - 3 u.F] + (1 - w-/2) 3 w_i (c.F)
//
// One source serves both dimensions. A 2D lattice is a 3D one with nz = 1 and
// cz(i) = 0 for every i: every z term below is either multiplied by a cz(i)
// the compiler knows is 0, or guarded by the compile-time constant THREE_D, so
// the D2Q9 kernels compile to the same code as a hand-written 2D version.
//
// Every loop over directions is fully unrolled, so `i` and `opp(i)` are
// compile-time constants and f[] lives in registers.
//
// Regularized collision (Latt & Chopard 2006), selected at compile time by
// `#define COLLISION_REGULARIZED 1` (see lbm.collision for the derivation):
//
//   Pi   = sum_i c_i c_i f_i - cs^2 drho I - rho u u + (u F + F u)/2
//   n_i  = w_i / (2 cs^4) (c_i c_i - cs^2 I) : Pi       (= 4.5 w_i (c.Pi.c - tr Pi / 3))
//   f*_i = feq_i + (1 - w+) n_i + S_i(w+ = w- = 1)
//
// It reads f[] once more to accumulate the momentum flux (3 sums in 2D, 6 in
// 3D) and then overwrites f[] from the moments alone, so it needs no extra
// per-direction array either.

#ifndef COLLISION_REGULARIZED
#define COLLISION_REGULARIZED 0
#endif

// Per-column relaxation profile (SimulationParams.tau_profile_x), selected at
// compile time by `#define TAU_PROFILE 1`. Every kernel then takes one more,
// trailing argument: omega_profile, nx interleaved (omega_plus, omega_minus)
// pairs. Each thread knows its column x, loads its pair once through the
// read-only cache (2 nx values in total, a few hundred bytes shared by the
// whole grid, so no extra DRAM traffic per node) and overwrites the bulk rates
// in its Relaxation before colliding. Without the define both macros expand
// to nothing and the kernels compile to exactly the code they had before.
#ifndef TAU_PROFILE
#define TAU_PROFILE 0
#endif

constexpr bool THREE_D = DIM == 3;
constexpr bool REGULARIZED = COLLISION_REGULARIZED != 0;

// Node kinds stored in the solid mask byte.
constexpr unsigned char FLUID = 0;
constexpr unsigned char SOLID = 1;
constexpr unsigned char FORCED = 2;  // fluid node that also receives a local force (IBM)

struct Relaxation {
    real_t omega_plus;   // 1 / tau, sets the viscosity
    real_t omega_minus;  // antisymmetric rate; equal to omega_plus for BGK
    real_t force_x;      // uniform body-force density
    real_t force_y;
    real_t force_z;      // 0 in 2D
};

#if TAU_PROFILE
#define RELAXATION_PROFILE_PARAM , const real_t* __restrict__ omega_profile
#define LOAD_COLUMN_RATES(r, x) load_column_rates(r, omega_profile, x)

__device__ __forceinline__ void load_column_rates(Relaxation& r,
                                                  const real_t* __restrict__ profile, int x)
{
    r.omega_plus = __ldg(profile + 2 * x);
    r.omega_minus = __ldg(profile + 2 * x + 1);
}
#else
#define RELAXATION_PROFILE_PARAM
#define LOAD_COLUMN_RATES(r, x) ((void)0)
#endif

// Shifted equilibrium of direction i: feq_i - w_i.
__device__ __forceinline__ real_t shifted_feq(int i, real_t drho, real_t rho,
                                              real_t ux, real_t uy, real_t uz, real_t usq)
{
    const real_t cu = (real_t)3 * (cx(i) * ux + cy(i) * uy + cz(i) * uz);
    return weight(i) * (drho + rho * (cu + (real_t)0.5 * cu * cu - usq));
}

// Guo source term S_i, with its even and odd parts scaled by a_plus and
// a_minus: (1 - w+/2, 1 - w-/2) for TRT, (1/2, 1/2) for the regularized model.
__device__ __forceinline__ real_t guo_source(int i, const Relaxation& r, real_t a_plus,
                                             real_t a_minus, real_t ux, real_t uy, real_t uz,
                                             real_t u_dot_f)
{
    const real_t c_dot_f = cx(i) * r.force_x + cy(i) * r.force_y + cz(i) * r.force_z;
    const real_t c_dot_u = cx(i) * ux + cy(i) * uy + cz(i) * uz;
    return weight(i) * (a_plus * ((real_t)9 * c_dot_u * c_dot_f - (real_t)3 * u_dot_f)
                        + a_minus * ((real_t)3 * c_dot_f));
}

// Macroscopic state of one node, all in registers.
struct NodeMoments {
    real_t drho, rho;      // rho = 1 + drho (shifted storage)
    real_t ux, uy, uz;     // Guo half-force velocity; uz = 0 in 2D
    real_t usq;            // 1.5 u.u, as used by shifted_feq
    real_t u_dot_f;
};

__device__ __forceinline__ NodeMoments node_moments(const real_t f[Q], const Relaxation& r)
{
    real_t drho = 0, jx = 0, jy = 0, jz = 0;
#pragma unroll
    for (int i = 0; i < Q; ++i) {
        drho += f[i];
        jx += cx(i) * f[i];
        jy += cy(i) * f[i];
        jz += cz(i) * f[i];
    }
    NodeMoments m;
    m.drho = drho;
    m.rho = (real_t)1 + drho;
    m.ux = (jx + (real_t)0.5 * r.force_x) / m.rho;
    m.uy = (jy + (real_t)0.5 * r.force_y) / m.rho;
    m.uz = THREE_D ? (jz + (real_t)0.5 * r.force_z) / m.rho : (real_t)0;
    m.usq = (real_t)1.5 * (m.ux * m.ux + m.uy * m.uy + m.uz * m.uz);
    m.u_dot_f = m.ux * r.force_x + m.uy * r.force_y + (THREE_D ? m.uz * r.force_z : (real_t)0);
    return m;
}

__device__ __forceinline__ void relax_trt(real_t f[Q], const Relaxation& r, const NodeMoments& m)
{
    const real_t half_wp = (real_t)0.5 * r.omega_plus;
    const real_t half_wm = (real_t)0.5 * r.omega_minus;
    const real_t a_plus = (real_t)1 - half_wp;
    const real_t a_minus = (real_t)1 - half_wm;

    // Visit each opposite pair (i, opp(i)) once and update both members, so no
    // separate Q-value non-equilibrium array has to stay live: fewer registers,
    // which matters for D3Q19 in double precision. The rest direction is its
    // own opposite and relaxes with w+ only.
#pragma unroll
    for (int i = 0; i < Q; ++i) {
        const int j = opp(i);
        if (j < i) continue;
        const real_t n_i = f[i] - shifted_feq(i, m.drho, m.rho, m.ux, m.uy, m.uz, m.usq);
        const real_t s_i = guo_source(i, r, a_plus, a_minus, m.ux, m.uy, m.uz, m.u_dot_f);
        if (j == i) {
            f[i] = f[i] - r.omega_plus * n_i + s_i;
            continue;
        }
        const real_t n_j = f[j] - shifted_feq(j, m.drho, m.rho, m.ux, m.uy, m.uz, m.usq);
        const real_t sym = half_wp * (n_i + n_j);
        const real_t asym = half_wm * (n_i - n_j);
        f[i] = f[i] - sym - asym + s_i;
        f[j] = f[j] - sym + asym + guo_source(j, r, a_plus, a_minus, m.ux, m.uy, m.uz, m.u_dot_f);
    }
}

// a += k v for a lattice constant k, skipped when k == 0. IEEE rules forbid the
// compiler from dropping 0 * v (v could be NaN), so the zero products of the
// sums below are removed here, at compile time, instead.
__device__ __forceinline__ void add_scaled(real_t& a, int k, real_t v)
{
    if (k != 0) a += (real_t)k * v;
}

// Force-corrected non-equilibrium momentum flux Pi (symmetric, 6 registers).
struct Stress {
    real_t xx, yy, zz, xy, xz, yz;
};

__device__ __forceinline__ Stress non_equilibrium_stress(const real_t f[Q], const Relaxation& r,
                                                         const NodeMoments& m)
{
    // sum_i c_ia c_ib f_i; every z product is 0 in 2D, so those sums stay 0.
    Stress p = {0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < Q; ++i) {
        add_scaled(p.xx, cx(i) * cx(i), f[i]);
        add_scaled(p.yy, cy(i) * cy(i), f[i]);
        add_scaled(p.zz, cz(i) * cz(i), f[i]);
        add_scaled(p.xy, cx(i) * cy(i), f[i]);
        add_scaled(p.xz, cx(i) * cz(i), f[i]);
        add_scaled(p.yz, cy(i) * cz(i), f[i]);
    }
    // Subtract the equilibrium flux cs^2 drho I + rho u u, add (u F + F u)/2.
    const real_t iso = m.drho / (real_t)3;
    const real_t half = (real_t)0.5;
    p.xx = p.xx - iso - m.rho * m.ux * m.ux + m.ux * r.force_x;
    p.yy = p.yy - iso - m.rho * m.uy * m.uy + m.uy * r.force_y;
    p.xy = p.xy - m.rho * m.ux * m.uy + half * (m.ux * r.force_y + r.force_x * m.uy);
    if (THREE_D) {
        p.zz = p.zz - iso - m.rho * m.uz * m.uz + m.uz * r.force_z;
        p.xz = p.xz - m.rho * m.ux * m.uz + half * (m.ux * r.force_z + r.force_x * m.uz);
        p.yz = p.yz - m.rho * m.uy * m.uz + half * (m.uy * r.force_z + r.force_y * m.uz);
    }
    return p;
}

// Hermite-2 projection n_i = 4.5 w_i (c_i.Pi.c_i - tr Pi / 3); zero products skipped.
__device__ __forceinline__ real_t hermite2(int i, const Stress& p, real_t third_trace)
{
    real_t contraction = -third_trace;
    add_scaled(contraction, cx(i) * cx(i), p.xx);
    add_scaled(contraction, cy(i) * cy(i), p.yy);
    add_scaled(contraction, cz(i) * cz(i), p.zz);
    add_scaled(contraction, 2 * cx(i) * cy(i), p.xy);
    add_scaled(contraction, 2 * cx(i) * cz(i), p.xz);
    add_scaled(contraction, 2 * cy(i) * cz(i), p.yz);
    return (real_t)4.5 * weight(i) * contraction;
}

__device__ __forceinline__ void relax_regularized(real_t f[Q], const Relaxation& r,
                                                  const NodeMoments& m)
{
    const Stress p = non_equilibrium_stress(f, r, m);
    const real_t third_trace = (THREE_D ? p.xx + p.yy + p.zz : p.xx + p.yy) / (real_t)3;
    const real_t keep = (real_t)1 - r.omega_plus;
    const real_t half = (real_t)0.5;
    // f[] is no longer read: every output comes from the moments and Pi.
#pragma unroll
    for (int i = 0; i < Q; ++i) {
        f[i] = shifted_feq(i, m.drho, m.rho, m.ux, m.uy, m.uz, m.usq)
               + keep * hermite2(i, p, third_trace)
               + guo_source(i, r, half, half, m.ux, m.uy, m.uz, m.u_dot_f);
    }
}

__device__ __forceinline__ void collide_node(real_t f[Q], const Relaxation r)
{
    const NodeMoments m = node_moments(f, r);
    if (REGULARIZED) {
        relax_regularized(f, r, m);
    } else {
        relax_trt(f, r, m);
    }
}

// Add the local force density of a FORCED node (field holds DIM components of n_nodes values).
__device__ __forceinline__ void add_local_force(Relaxation& r, const real_t* __restrict__ field,
                                                size_t node, size_t n_nodes)
{
    r.force_x += field[node];
    r.force_y += field[n_nodes + node];
    if (THREE_D) r.force_z += field[2 * n_nodes + node];
}

// Moving-wall bounce-back momentum term 6 w_i rho_w (c_i . u_w), rho_w = 1,
// with the wall velocity read at solid node `s`. wall_u holds DIM components
// of n_nodes values each; components where c_i is 0 are never loaded.
__device__ __forceinline__ real_t wall_term(int i, const real_t* __restrict__ wall_u,
                                            size_t s, size_t n_nodes)
{
    real_t c_dot_u = (real_t)0;
    if (cx(i) != 0) c_dot_u += cx(i) * wall_u[s];
    if (cy(i) != 0) c_dot_u += cy(i) * wall_u[n_nodes + s];
    if (THREE_D && cz(i) != 0) c_dot_u += cz(i) * wall_u[2 * n_nodes + s];
    return (real_t)6 * weight(i) * c_dot_u;
}

// Periodic neighbour coordinate, cheap version: valid for v in [-n, 2n).
__device__ __forceinline__ int wrap(int v, int n)
{
    return v < 0 ? v + n : (v >= n ? v - n : v);
}

// Periodic coordinate for any v (used where offsets can exceed the domain size).
__device__ __forceinline__ int positive_mod(int v, int n)
{
    const int m = v % n;
    return m < 0 ? m + n : m;
}

// Grid position of one thread. Launch grid: (ceil(nx/bx), ceil(ny/by), nz).
struct Node {
    int x, y, z;
    size_t index;  // (z * ny + y) * nx + x
};

__device__ __forceinline__ bool locate(Node& n, int nx, int ny, int nz)
{
    n.x = blockIdx.x * blockDim.x + threadIdx.x;
    n.y = blockIdx.y * blockDim.y + threadIdx.y;
    n.z = THREE_D ? (int)blockIdx.z : 0;
    if (n.x >= nx || n.y >= ny || n.z >= nz) return false;
    n.index = ((size_t)n.z * ny + n.y) * nx + n.x;
    return true;
}

// Index of the periodic neighbour at node + S * c_i (S = -1 upstream, +1 downstream).
// Axes on which c_i has no component skip the wrap (folded at compile time).
template <int S>
__device__ __forceinline__ size_t neighbour(int i, const Node& n, int nx, int ny, int nz)
{
    const int x = cx(i) == 0 ? n.x : wrap(n.x + S * cx(i), nx);
    const int y = cy(i) == 0 ? n.y : wrap(n.y + S * cy(i), ny);
    const int z = (!THREE_D || cz(i) == 0) ? n.z : wrap(n.z + S * cz(i), nz);
    return ((size_t)z * ny + y) * nx + x;
}
