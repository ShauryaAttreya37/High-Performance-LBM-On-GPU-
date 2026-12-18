// Immersed boundary method, fused: predicted moments, interpolate, spread.
//
// One time step of multi-direct forcing (see lbm/ibm.py for the physics) is
//
//     ibm_moments                      1 launch, one thread per band node
//     ibm_interpolate, ibm_spread      2 launches per pass, one thread per marker
//
// i.e. 2 * iterations + 1 launches, all before the stream-collide kernel and
// on the same stream, so no host synchronisation is needed. The CuPy version
// this replaces needed ~30 launches per step plus their temporaries.
//
// Data (n_band band nodes, n_markers markers, N grid nodes):
//   band[s]          flat grid index of band slot s (sorted)
//   slot_map[x]      band slot of grid node x, -1 outside the band (N ints)
//   rho_band[s], u_band[a * n_band + s]   predicted rho and u* (no IBM force)
//   field[a * N + x] IBM force density read by the stream-collide kernel at
//                    FORCED nodes; zeroed on the band, then accumulated
//   markers[l * DIM + a]  marker positions at t = 0 (double); the current
//                    position adds the rigid displacement (dx, dy, dz)
//   marker_force[a * n_markers + l]  F_l dA_l of the current pass
//   marker_total[a * n_markers + l]  sum over passes (body force, reduced lazily)
//
// Memory traffic is tiny next to the main kernel: the moments read Q
// populations per band node (a few thousand nodes), each marker touches 3^DIM
// nodes per pass. What the fusion saves is launch overhead and temporaries.
//
// Needs the lattice preamble (DIM, Q, cx, cy, cz, opp) and storage.cuh
// (load_pop): populations are read only through load_pop, so every storage
// format works unchanged.

constexpr int LAYOUT_PULL = 0;     // f_k(x) = F[k](x - c_k)       naive / tiled, reference
constexpr int LAYOUT_AA_ODD = 1;   // f_k(x) = F[opp k](x - c_k)   AA, before the odd step
constexpr int LAYOUT_AA_EVEN = 2;  // f_k(x) = F[k](x)             AA, before the even step

__device__ __forceinline__ int ibm_wrap(int v, int n) { return v < 0 ? v + n : (v >= n ? v - n : v); }

// Streamed populations of band node `node` -> rho and u* = (sum c f + F_uniform / 2) / rho.
// Band nodes have no solid neighbour (checked on the host), so no bounce-back
// branch: every population is a plain gather from the layout's slot.
extern "C" __global__ void ibm_moments(
    const store_t* __restrict__ F,
    const long long* __restrict__ band,
    const int n_band, const int layout,
    const int nx, const int ny, const int nz,
    const real_t force_x, const real_t force_y, const real_t force_z,
    real_t* __restrict__ rho_band,
    real_t* __restrict__ u_band,
    real_t* __restrict__ field)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_band) return;
    const size_t n_nodes = (size_t)nx * ny * nz;
    const size_t node = (size_t)band[s];
    const int x = (int)(node % nx);
    const int y = (int)((node / nx) % ny);
    const int z = (int)(node / ((size_t)nx * ny));
    real_t drho = 0, jx = 0, jy = 0, jz = 0;
#pragma unroll
    for (int i = 0; i < Q; ++i) {
        size_t slot;
        if (layout == LAYOUT_AA_EVEN) {
            slot = (size_t)i * n_nodes + node;
        } else {
            const int ux = cx(i) == 0 ? x : ibm_wrap(x - cx(i), nx);
            const int uy = cy(i) == 0 ? y : ibm_wrap(y - cy(i), ny);
            const int uz = cz(i) == 0 ? z : ibm_wrap(z - cz(i), nz);
            const int k = layout == LAYOUT_PULL ? i : opp(i);
            slot = (size_t)k * n_nodes + ((size_t)uz * ny + uy) * nx + ux;
        }
        const real_t f = load_pop(F, slot);
        drho += f;
        jx += cx(i) * f;
        jy += cy(i) * f;
        jz += cz(i) * f;
    }
    const real_t rho = (real_t)1 + drho;
    rho_band[s] = rho;
    u_band[s] = (jx + (real_t)0.5 * force_x) / rho;
    u_band[n_band + s] = (jy + (real_t)0.5 * force_y) / rho;
    field[node] = 0;
    field[n_nodes + node] = 0;
    if (DIM == 3) {
        u_band[2 * n_band + s] = (jz + (real_t)0.5 * force_z) / rho;
        field[2 * n_nodes + node] = 0;
    }
}

// 1D Roma-Peskin-Berger weight, support |r| <= 3/2 (same formula as lbm.ibm.roma).
__device__ __forceinline__ double roma(double r)
{
    const double a = fabs(r);
    if (a <= 0.5) return (1.0 + sqrt(fmax(1.0 - 3.0 * a * a, 0.0))) / 3.0;
    if (a <= 1.5) return (5.0 - 3.0 * a - sqrt(fmax(1.0 - 3.0 * (1.0 - a) * (1.0 - a), 0.0))) / 6.0;
    return 0.0;
}

// The 3^DIM stencil of one marker: lowest node and the 1D weights per axis.
struct Stencil {
    int base[3];
    double w[3][3];
};

__device__ __forceinline__ Stencil marker_stencil(const double* __restrict__ markers, int l,
                                                  double dx, double dy, double dz)
{
    Stencil st;
    const double shift[3] = {dx, dy, dz};
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        st.base[a] = 0;
        st.w[a][0] = 1.0;
        st.w[a][1] = st.w[a][2] = 0.0;
        if (a >= DIM) continue;  // 2D: a single z "node" with weight 1
        const double X = markers[l * DIM + a] + shift[a];
        st.base[a] = (int)floor(X - 0.5);
#pragma unroll
        for (int o = 0; o < 3; ++o) st.w[a][o] = roma((double)(st.base[a] + o) - X);
    }
    return st;
}

// One thread per marker: interpolate rho and u = u* + f / (2 rho) with the
// force spread so far, then F_l dA_l = 2 rho_l (U_b - u_l) dA_l.
extern "C" __global__ void ibm_interpolate(
    const double* __restrict__ markers, const real_t* __restrict__ areas, const int n_markers,
    const double dx, const double dy, const double dz,
    const real_t ub_x, const real_t ub_y, const real_t ub_z,
    const int* __restrict__ slot_map, const real_t* __restrict__ rho_band,
    const real_t* __restrict__ u_band, const int n_band,
    const real_t* __restrict__ field, const int nx, const int ny, const int nz,
    real_t* __restrict__ marker_force, real_t* __restrict__ marker_total, const int first)
{
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n_markers) return;
    const size_t n_nodes = (size_t)nx * ny * nz;
    const Stencil st = marker_stencil(markers, l, dx, dy, dz);
    real_t rho_l = 0, u[3] = {0, 0, 0};
    const int oz = DIM == 3 ? 3 : 1;
    for (int k = 0; k < oz; ++k)
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) {
                const real_t w = (real_t)(st.w[0][i] * st.w[1][j] * st.w[2][k]);
                const size_t node =
                    ((size_t)(st.base[2] + k) * ny + (st.base[1] + j)) * nx + (st.base[0] + i);
                const int s = slot_map[node];
                const real_t rho = rho_band[s];
                rho_l += w * rho;
#pragma unroll
                for (int a = 0; a < DIM; ++a)
                    u[a] += w * (u_band[a * n_band + s] + field[a * n_nodes + node] / ((real_t)2 * rho));
            }
    const real_t ub[3] = {ub_x, ub_y, ub_z};
#pragma unroll
    for (int a = 0; a < DIM; ++a) {
        const real_t f = (real_t)2 * rho_l * (ub[a] - u[a]) * areas[l];
        marker_force[a * n_markers + l] = f;
        marker_total[a * n_markers + l] = first ? f : marker_total[a * n_markers + l] + f;
    }
}

// One thread per marker: add w * F_l dA_l to the 3^DIM stencil nodes. Stencils
// of neighbouring markers overlap, hence atomicAdd (native for double on
// sm_60+). The summation order therefore varies from run to run, which
// changes results only at the level of rounding.
extern "C" __global__ void ibm_spread(
    const double* __restrict__ markers, const int n_markers,
    const double dx, const double dy, const double dz,
    const real_t* __restrict__ marker_force,
    real_t* __restrict__ field, const int nx, const int ny, const int nz)
{
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n_markers) return;
    const size_t n_nodes = (size_t)nx * ny * nz;
    const Stencil st = marker_stencil(markers, l, dx, dy, dz);
    real_t f[3];
#pragma unroll
    for (int a = 0; a < DIM; ++a) f[a] = marker_force[a * n_markers + l];
    const int oz = DIM == 3 ? 3 : 1;
    for (int k = 0; k < oz; ++k)
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) {
                const real_t w = (real_t)(st.w[0][i] * st.w[1][j] * st.w[2][k]);
                const size_t node =
                    ((size_t)(st.base[2] + k) * ny + (st.base[1] + j)) * nx + (st.base[0] + i);
#pragma unroll
                for (int a = 0; a < DIM; ++a) atomicAdd(&field[a * n_nodes + node], w * f[a]);
            }
}
