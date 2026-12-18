# High-Performance Lattice Boltzmann on the GPU

[![CI](https://github.com/ShauryaAttreya37/High-Performance-LBM-On-GPU-/actions/workflows/ci.yml/badge.svg)](https://github.com/ShauryaAttreya37/High-Performance-LBM-On-GPU-/actions/workflows/ci.yml)

A lattice Boltzmann fluid solver for 2D (D2Q9) and 3D (D3Q19), made up of
a readable NumPy reference implementation plus custom CUDA C++
kernels compiled at runtime and driven from Python through CuPy. One kernel
source serves both dimensions. No CFD frameworks, no wrappers around existing
solvers.

Built by Shaurya Attreya directing Claude Code. Shaurya set the goals, scope and
main technical choices; Claude (Anthropic's AI) wrote the code, ran the validation
and wrote the documentation.

The long-term goal is drag prediction around arbitrary bodies with an
immersed boundary method, validated against wind-tunnel data for
10² ≤ Re ≤ 10⁵. This repository is being built in stages; **stage 1 (the
validated and benchmarked 2D core), stage 1b (one dimension-generic engine
for 2D and 3D) and stage 2 (curved bodies, open boundaries, forces) are
complete.** The latest round prepares the solver for moving bodies.

## What's new (moving-body readiness)

* **Evidence you can check.** CI runs lint and the CPU test suite on every
  push (80 % coverage gate). Every published number now has a run record
  (JSON: parameters, measurements, GPU, library versions, git commit) under
  [`results/`](results/), and the GPU validation tests gate the cylinder and
  sphere claims at the resolution quoted here.
* **16-bit population storage** (`float16s`, `float16c`): arithmetic stays in
  float32, memory traffic halves. **4 070 MLUPS in 2D and 1 830 MLUPS in 3D**
  on a laptop RTX 3050, about 1.9× float32. The accuracy cost in near-steady
  flow is real and measured: [details](#16-bit-population-storage).
* **Regularized collision.** The 3D Taylor–Green vortex at Re = 1600 runs to
  the end with it, where BGK and TRT blow up after 5–9 convective times.
* **Fused immersed-boundary kernels and moving bodies.** The IBM went from a
  CuPy pre-pass to 7 fused launches per step: 88 % of empty-domain throughput,
  2.5× the previous release. Bodies can now follow a prescribed rigid motion;
  an oscillating cylinder matches Dütsch et al. (1998) in drag.
* **Open boundaries for 3D wakes.** A non-reflecting outlet cuts the sphere's
  drag ripple from 3.5 % to 0.03 %. A 3D inlet instability that capped the
  Reynolds number was root-caused and removed with a smooth viscosity ramp.
* **The 3D sphere wake at Re = 300** sheds periodically and converges with the
  grid: a power-law fit over D = 24–64 gives a mean drag coefficient of 0.670
  (band 0.667–0.682), 2.1 % above Johnson & Patel (1999) and inside the
  0.655–0.683 spread of published simulations; St (0.133) is 3 % low.
  [Details](#sphere-wake-at-re--300).
* **A second GPU.** On an NVIDIA L4 the kernels run 1.5× faster than on the
  laptop GPU, the same ratio as the two GPUs' memory bandwidth.

## Highlights (stage 1)

* **~99 % of measured memory bandwidth.** The fused kernels run at
  ~2 050 million lattice updates per second (MLUPS) on an RTX 3050 6 GB
  Laptop GPU: 148.4 GB/s effective vs a 150.0 GB/s device-copy peak at 2048²
  ([`summary.csv`](results/benchmarks/summary.csv)).
  That is 38× the same algorithm written as unfused CuPy array code
  (1 678 vs 44 MLUPS, same session:
  [`mlups_float32_cupy_cuda-naive_cuda-tiled_cuda-aa.csv`](results/benchmarks/rtx3050-6gb-laptop/mlups_float32_cupy_cuda-naive_cuda-tiled_cuda-aa.csv)).
* **Three kernel strategies, measured against each other:** a fused
  two-lattice kernel, a shared-memory tiled kernel, and the in-place AA
  pattern (half the memory). The tiled kernel, a classic 2008-era
  optimisation, is *slower* on modern caches (82 % vs 98 % of peak at 4096²).
* **GPU results identical to the CPU reference to a few ulps** (max population
  difference ~1e-17 in float64, ~1e-8 in float32) on a geometry with walls, a
  moving lid, an obstacle and a body force.
* **Exact where theory says exact.** Poiseuille flow with TRT (Λ = 3/16)
  matches the analytical profile to 3e-13 for every relaxation time. BGK's
  wall slip follows the closed form u_slip = (2/3)(Λ − 3/16)·F/(ρν) to
  machine precision.
* **Second-order convergence** (Taylor–Green vortex: observed order 2.00) and
  agreement with Ghia et al. (1982) lid-driven cavity data to 0.5 % (Re = 100)
  and 0.9 % (Re = 1000).

## Highlights (stage 1b: 3D)

* **~960–990 MLUPS in 3D, 97–99 % of measured memory bandwidth** (D3Q19,
  float32, 64³–256³, two-lattice and AA kernels). 2D did not slow down:
  98.9 % of peak at 2048² ([`summary.csv`](results/benchmarks/summary.csv)).
* **One CUDA source for both dimensions.** A 2D lattice is compiled as a 3D
  one with nz = 1 and c_z ≡ 0. The z terms are compile-time zeros, so the 2D
  kernels compile to the same code as before. D3Q19 in double precision still
  keeps all 19 populations in registers (0 B local memory).
* **3D GPU results match the NumPy reference to ~5e-18** (float64) on a
  non-cubic box with walls, a moving plate, an obstacle and a 3D body force.
* **Exact 3D validation.** The decaying ABC (Beltrami) flow, an exact 3D
  Navier–Stokes solution, converges at order 2.0 from 16³ to 128³. Square-duct
  flow against its Fourier-series solution converges at order 2.0 with walls
  in two directions. The 3D plate channel with TRT is exact to 3e-13, as in 2D.

## Highlights (stage 2: curved bodies)

* **Schäfer–Turek cylinder benchmark.** 2D-1 (Re = 20, N = 40): C_D = 5.589
  and C_L = 0.01058 inside the published intervals; the pressure drop at
  N = 40 is 0.2 % below its interval and enters it at N = 60 (a documented
  deviation, [below](#validation)). 2D-2 (Re = 100, N = 80, u_max = 0.025):
  C_D,max = 3.238, C_L,max = 0.992, St = 0.302, all inside.
* **Two body representations, compared on the same cases.** Interpolated
  bounce-back (Bouzidi) converges at second order to the Stokes drag of a
  cylinder array (−0.72 % at R = 4, +0.001 % at R = 24). The immersed
  boundary method (direct forcing, multi-direct iterations) converges at
  first order (+12.6 % at R = 4, +3.4 % at R = 12). The plain staircase wall
  wanders between +0.3 % and +2.7 %, depending on how the circle cuts the grid.
* **One mechanism, no kernel changes.** Bouzidi, the Zou–He velocity inlet
  and pressure outlet, the non-reflecting outlet and the IBM reference's
  velocity prediction are all *affine link rules* over post-collision
  populations. They are compiled per memory layout (including both halves of
  the in-place AA scheme), and a sparse pre-pass applies them before each
  fused kernel launch. GPU = NumPy reference to 1e-17.
* **Momentum-exchange forces** as a precompiled linear functional of the
  state: one sparse gather per evaluation. In steady periodic flow it
  matches the driving force to 1e-9.
* **Two silent errors found and explained.** First, a 2 % drag excess that
  did not shrink with resolution was weak compressibility (an O(Ma²) density
  rise upstream). Second, an exponential mass blow-up after 140k steps came
  from treating Zou–He corner nodes inconsistently.

The stage 1–2 accuracy figures above are asserted by the tests named in the
[validation table](#validation); numbers added in the latest round cite the
`results/` file they come from.

## Method

| Component | Choice |
|-----------|--------|
| Lattice | D2Q9 and D3Q19, populations stored shifted (f − w) for float32 accuracy |
| Collision | BGK, TRT (two-relaxation-time, magic parameter Λ) and regularized (Latt–Chopard projection onto the second-order Hermite space) |
| Forcing | Guo et al. (2002), split into symmetric/antisymmetric parts for TRT; for the regularized model the source is evaluated at ω = 1 |
| Storage | float64, float32, or 16-bit (`float16s`: IEEE half of (f − w)·2¹⁵; `float16c`: custom 1-4-11 format); arithmetic always float32 or float64 |
| Relaxation profile | optional τ per x column (`tau_profile_x`), read from a small table; used for the inlet viscosity ramp |
| Streaming | pull scheme, periodic by default |
| Walls | halfway bounce-back on solid nodes, Ladd moving-wall correction |
| Curved bodies | Bouzidi linear interpolated bounce-back, or direct-forcing IBM (Roma kernel) in fused kernels, at rest or in prescribed rigid motion |
| Open boundaries | Zou–He velocity inlet; Zou–He pressure outlet or non-reflecting (characteristic) outlet; Hecht–Harting form for D3Q19 |
| Forces | momentum exchange (Bouzidi/staircase), marker forces plus internal-fluid inertia (IBM) |
| Viscosity | ν = c_s² (τ − ½), c_s² = 1/3 (lattice units) |
| Safety | τ ≤ ½ rejected, τ < 0.51 and Ma > 0.17 warned, inlet cell-Reynolds warning, on-device divergence watchdog |

One time step, identical in every backend:

1. pull-stream `f_i(x) = f*_i(x − c_i)`
2. bounce-back where `x − c_i` is solid
3. moments `ρ = 1 + Σ f̃_i`, `ρu = Σ c_i f_i + F/2`
4. TRT/BGK/regularized collision with the Guo source, stored at fluid nodes

## Backends

MLUPS on the RTX 3050 6 GB Laptop GPU, 2D at 2048², in brackets the share of
the measured device-copy bandwidth
([`results/benchmarks/summary.csv`](results/benchmarks/summary.csv)):

| Backend | What it is | float32 | float16s | float16c |
|---------|------------|---------|----------|----------|
| `numpy` | CPU reference; the correctness oracle and what CI runs | 3–6 (1024²) | – | – |
| `cupy` | the same reference code on GPU arrays (unfused, ~100 kernels/step) | 44 | – | – |
| `cuda-naive` | one fused stream-bounce-collide kernel, two lattices | 2 061 (99 %) | 4 070 (98 %) | 3 533 (85 %) |
| `cuda-tiled` | as above, neighbours staged through shared memory (2D only) | 1 844 (88 %) | 4 055 (97 %) | 3 665 (88 %) |
| `cuda-aa` | AA access pattern: one lattice updated in place | 2 034 (98 %) | 3 889 (94 %) | 3 623 (85 %) |

The two `numpy` figures are two runs under different CPU load
([`mlups_float32.csv`](results/benchmarks/rtx3050-6gb-laptop/mlups_float32.csv),
[`mlups_float32_numpy.csv`](results/benchmarks/rtx3050-6gb-laptop/mlups_float32_numpy.csv));
the `cupy` row is from
[`mlups_float32_cupy_cuda-naive_cuda-tiled_cuda-aa.csv`](results/benchmarks/rtx3050-6gb-laptop/mlups_float32_cupy_cuda-naive_cuda-tiled_cuda-aa.csv).

In 3D (D3Q19, 128³) `cuda-naive` runs at 990 / 1 821 / 1 453 MLUPS and
`cuda-aa` at 959 / 1 830 / 1 650 MLUPS (float32 / float16s / float16c), 97–99 %
of the copy peak in float32. Each update moves 152 bytes in float32 and 76 in
16-bit. The tiled variant stays 2D only: a 3D halo tile would load about
4× the useful data, and the variant already loses in 2D.

![Throughput on the RTX 3050](results/benchmarks/figures/throughput_rtx3050-6gb-laptop.png)

The roofline view is in
[`roofline_rtx3050-6gb-laptop.png`](results/benchmarks/figures/roofline_rtx3050-6gb-laptop.png).
Raw tables and run records per GPU live in
[`results/benchmarks/rtx3050-6gb-laptop/`](results/benchmarks/rtx3050-6gb-laptop/).

### Second GPU: NVIDIA L4

The same benchmark ran on an NVIDIA L4 (24 GB) on Google Cloud. MLUPS at
4096² (2D) and 256³ (3D), in brackets the share of each GPU's own measured
copy bandwidth (L4:
[`mlups_2d_…csv`](results/benchmarks/l4/mlups_2d_float32_float32_float16s_float16c_cupy_cuda-naive_cuda-tiled_cuda-aa.csv),
[`mlups_3d_…csv`](results/benchmarks/l4/mlups_3d_float32_float32_float16s_float16c_cupy_cuda-naive_cuda-aa.csv);
RTX 3050: [`summary.csv`](results/benchmarks/summary.csv)):

| Kernel | GPU | float32 | float16s | float16c |
|--------|-----|---------|----------|----------|
| 2D `cuda-naive` | RTX 3050 | 2 049 (98 %) | 4 080 (98 %) | 3 557 (85 %) |
| | L4 | 3 108 (97 %) | 6 238 (97 %) | 5 435 (85 %) |
| 2D `cuda-tiled` | RTX 3050 | 1 702 (82 %) | 3 991 (96 %) | 3 622 (87 %) |
| | L4 | 2 975 (92 %) | 5 504 (86 %) | 4 778 (74 %) |
| 2D `cuda-aa` | RTX 3050 | 2 031 (97 %) | 3 922 (93 %) | 3 617 (85 %) |
| | L4 | 3 053 (95 %) | 6 135 (95 %) | 5 566 (87 %) |
| 3D `cuda-naive` | RTX 3050 | 981 (98 %) | 1 793 (89 %) | 1 419 (72 %) |
| | L4 | 1 481 (97 %) | 3 009 (99 %) | 2 549 (84 %) |
| 3D `cuda-aa` | RTX 3050 | 955 (97 %) | 1 817 (92 %) | 1 617 (82 %) |
| | L4 | 1 454 (95 %) | 2 889 (95 %) | 2 737 (90 %) |

The measured copy bandwidth is 231 GB/s on the L4 and 150 GB/s on the
RTX 3050, a ratio of 1.54. The float32 naive and AA kernels are 1.50–1.52×
faster on the L4, i.e. they track memory bandwidth on both GPUs: they run at
95–98 % of each GPU's own copy peak. That is the signature of a memory-bound
code, and it carries over unchanged to a different chip with a much larger L2
cache. The two outliers are worth naming: the tiled kernel
loses 16-bit efficiency on the L4 (86 % / 74 %), and `float16c`, whose
encode is integer work in software, stays at 72–90 % on both GPUs.

![Throughput on the L4](results/benchmarks/figures/throughput_l4.png)

The L4 roofline is in
[`roofline_l4.png`](results/benchmarks/figures/roofline_l4.png).

The kernels live in [`src/lbm/backends/kernels/`](src/lbm/backends/kernels/).
Lattice constants are generated into each kernel from the Python definitions
as `constexpr` functions, so every per-thread array stays in registers
(verified: 0 bytes of local memory in all kernels).

In float64 the same kernels reach 282–307 MLUPS in 2D and 128–133 MLUPS in 3D
([`summary.csv`](results/benchmarks/summary.csv)): on this consumer GPU FP64
runs at 1/64 of the FP32 rate, so double precision turns LBM from
memory-bound to compute-bound. Validation results are identical in float32
and float64 to four digits (for example the Schäfer–Turek 2D-1 forces,
[`SUMMARY.md`](results/validation/SUMMARY.md)), so float32 is the production
precision.

## 16-bit population storage

An LBM step does little arithmetic per byte, so it runs at the speed of
memory. Storing the populations in 16 bits halves the bytes per update while
every kernel still computes in float32: it decodes a population when it loads
it and encodes it when it stores it. This works because the solver stores
f − w, the small deviation from the rest weight, which fits comfortably in a
narrow format (after Lehmann et al. 2022).

| Format | Layout | Significant bits | Range of \|f − w\| | Overflow |
|--------|--------|------------------|--------------------|----------|
| `float16s` | IEEE binary16 of (f − w)·2¹⁵, one hardware instruction | 11 | ~1.9e-9 to 1.999 | ±inf |
| `float16c` | custom: 1 sign, 4 exponent, 11 mantissa bits, round to nearest even | 12 | ~6.1e-5 to 1.999 | reserved NaN code |

`float16c` has one more bit of precision but needs integer work to encode,
so it is slower. Its top code is reserved as NaN so that a blow-up is never
silently clamped and the divergence watchdog still sees it. Device and host
codecs agree bit for bit on every non-NaN input
([`tests/test_storage.py`](tests/test_storage.py)).

**Speed.** On the naive and AA kernels `float16s` runs at about 1.9× float32
in both 2D and 3D, and `float16c` at 1.5–1.8× (table above).

**Accuracy cost.** In flow that is close to steady, each step changes a
population by less than half a 16-bit rounding step. Rounding then hands back
the old value and the run freezes short of the true steady state. The frozen
error grows like H²/ν (H: the distance over which the flow must diffuse) and
does not depend on velocity. Unsteady flow keeps every population moving and
shows no measurable cost. Measured on `cuda-aa`
([`results/precision/accuracy.csv`](results/precision/accuracy.csv)):

| Case | Metric | float32 | float16s | float16c |
|------|--------|---------|----------|----------|
| Poiseuille H = 8, H²/ν = 384 | relative L2 error | 2.2e-6 | 5.4e-3 | 3.9e-3 |
| Poiseuille H = 16, H²/ν = 2560 | relative L2 error | 1.7e-5 | 3.5e-2 | 2.0e-2 |
| Taylor–Green N = 64 (unsteady) | \|ν_fit/ν − 1\| | 9.7e-4 | 4.6e-4 | 1.1e-3 |
| Lid-driven cavity Re = 100, N = 64 | max centreline error / U | 5.4e-3 | 5.6e-3 | 5.1e-3 |

The Taylor–Green spread is the noise of the two-point decay estimator, not a
gain. Rule of thumb ([`src/lbm/storage.py`](src/lbm/storage.py)): for steady
or slowly varying flow, 16-bit storage keeps the error under about 1 % only
while H²/ν ≲ 700. Prefer `float16c` there (about half the error) and check
the result against a float32 run. Use `float16s` for strongly unsteady flow,
where it is the fastest option at no measurable cost.

![16-bit accuracy](results/precision/figures/precision_accuracy.png)

## Collision models

TRT is the default. The regularized model keeps only the hydrodynamic part of
the non-equilibrium populations (density, momentum, stress) and resets every
other "ghost" moment each step; those ghost moments are what grows in
under-resolved shear at τ → ½. With a force, the stress gets the Guo
correction (uF + Fu)/2 and the Guo source is evaluated at ω = 1. With that
pairing the model equals BGK + Guo exactly whenever the non-equilibrium part
has no ghost component, which the unit tests check to 1e-14
([`tests/test_collision.py`](tests/test_collision.py)).

Measured on `cuda-aa`, float32
([`results/collision/comparison.csv`](results/collision/comparison.csv)):

| Case | BGK | TRT | regularized |
|------|-----|-----|-------------|
| 3D Taylor–Green Re = 1600, N = 32 (τ = 0.501): steps run (of 1 018) | 406, diverged | 284, diverged | 1 018, E/E₀ = 0.28 at 20 t_c |
| 3D Taylor–Green Re = 1600, N = 64 (τ = 0.502): steps run (of 2 038) | 864, diverged | 520, diverged | 2 038, E/E₀ = 0.15 at 20 t_c |
| 2D Taylor–Green Re = 100, N = 32 (τ = 0.508): velocity error | 5.6e-3 | 2.1e-2 | 5.9e-3 |
| 2D Taylor–Green Re = 1, N = 32 (τ = 0.806): velocity error | 5.1e-3 | 3.9e-3 | 4.4e-3 |
| Lid-driven cavity Re = 100, N = 64: max error vs Ghia / U | 6.1e-3 | 5.4e-3 | 6.0e-3 |

So regularized buys stability for under-resolved 3D turbulence and costs
little accuracy on stable cases. TRT's large error at τ = 0.508 is a property
of the scheme (identical in float64), not round-off. Limits, stated plainly:
in the 2D lid-driven cavity below τ ≈ 0.54 the regularized model misbehaves at
the corners and the flow is wrong or never settles where TRT converges
([`src/lbm/collision.py`](src/lbm/collision.py)), and with open boundaries at
τ ≈ 0.508 it needs a viscosity ramp at the outlet as well as at the inlet
(see [open boundaries](#open-boundaries-and-the-inlet-instability)).

![Collision models](results/collision/figures/collision_comparison.png)

## Moving bodies with the IBM

**Fused kernels.** The immersed-boundary forcing used to be plain CuPy array
code: a few dozen small launches per step, keeping only 35 % of empty-domain
throughput. It now runs in three kernels: one computes the fluid moments on a
band of nodes around the body, then each of the three multi-direct passes
interpolates the velocity to the markers and spreads the force back. That is
2 × 3 + 1 = 7 launches per step
([`tests/test_ibm_motion.py`](tests/test_ibm_motion.py)), with Roma weights
computed on the fly and the force spread with atomics. GPU = NumPy reference
to 1e-12 in float64, also across band rebuilds.

| 2D cylinder, 1024², D = 100, float32 | previous release (CuPy pre-pass) | fused | empty domain |
|------|-----|-----|-----|
| `cuda-aa` | 703 MLUPS (0.35) | 1 793 MLUPS (0.88) | 2 036 |
| `cuda-naive` | 710 MLUPS (0.35) | 1 806 MLUPS (0.88) | 2 054 |

That is **2.5× the previous release (commit `1fc9edc`)** on the same GPU, each
code version run in its own process and alternated
([`results/ibm/throughput.csv`](results/ibm/throughput.csv), record
[`ibm_throughput-20261217T065827Z.json`](results/ibm/ibm_throughput-20261217T065827Z.json)).

![IBM throughput](results/ibm/figures/ibm_throughput.png)

**Prescribed rigid motion.** A body can follow any rigid motion X(t), U(t)
(`RigidMotion.constant`, `RigidMotion.oscillating`). The forced band is a few
nodes wider than the kernel stencils and is rebuilt only when a marker's
stencil leaves it; a run with two rebuilds and one with none give bit-identical
results. The force on the body includes the inertia of the fluid enclosed by
the markers, ρ_f V dU/dt (Uhlmann 2005), which a moving body needs. Galilean
check: a cylinder moving through still fluid and a fixed cylinder in a stream
give the same drag to within the test's gates (3 % r.m.s. over the whole run,
dominated by the impulsive-start pressure pulse; 1.5 % after the first 200
steps; mean drag within 0.5 %) ([`tests/test_ibm_motion.py`](tests/test_ibm_motion.py)).

**Oscillating cylinder** (Dütsch et al. 1998, Re = 100, KC = 5; TRT, float32,
6 cycles, last 3 phase-averaged, Morison coefficients fitted to the in-line
force):

| D (nodes) | c_d | c_i | Record |
|-----------|-----|-----|--------|
| 20 | 2.076 | 1.668 | [`oscillating_cylinder-D20-20261217T053408Z.json`](results/ibm/oscillating_cylinder-D20-20261217T053408Z.json) |
| 40 | 2.064 | 1.551 | [`oscillating_cylinder-D40-20261217T053543Z.json`](results/ibm/oscillating_cylinder-D40-20261217T053543Z.json) |
| Dütsch et al. | 2.09 | 1.45 | |

The drag coefficient is within 1.3 % at both resolutions. The added-mass
coefficient is **7 % high at D = 40** (15 % at D = 20): it converges at first
order, because the diffuse IBM interface makes the cylinder act slightly
larger. The Richardson estimate 2·c_i(40) − c_i(20) = 1.435 is 1.0 % below the
reference. A moving-body production run should use D ≥ 40 or extrapolate.

![Oscillating cylinder, D = 40](results/ibm/figures/oscillating_cylinder-D40-20261217T053543Z_force.png)

![Vorticity around the oscillating cylinder](results/ibm/figures/oscillating_cylinder-D40-20261217T053543Z_vorticity.gif)

## Open boundaries and the inlet instability

**Non-reflecting outlet.** A fixed-density outlet reflects sound waves back
inverted, and in a box without walls they ring for hundreds of convective
times. The new outlet imposes the downstream-running characteristic,
ρ − ρ₀ = (ρ₀/c_s)(u_x − U), which lets an outgoing wave leave without creating
a returning one. Linearised, it is still an affine link rule, so no kernel
changed. A density pulse comes back with 0.914 of its amplitude from the
pressure outlet and 0.0011 from this one
([`tests/test_open_boundaries.py`](tests/test_open_boundaries.py)). On the
3D sphere at Re = 100 (D = 16, 100 D/U):

| Outlet | mean C_D | C_D ripple (r.m.s., last quarter) | mass drift |
|--------|----------|-------------------------|------------|
| Zou–He pressure | 1.1370 | 3.5 % | 3.2e-6 |
| non-reflecting | 1.1369 | 0.03 % | 1.9e-8 |

(records [`sphere_wake-20261217T050350Z.json`](results/sphere_wake/dev-d16/sphere_wake-20261217T050350Z.json)
and [`sphere_wake-20261217T045353Z.json`](results/sphere_wake/dev-d16/sphere_wake-20261217T045353Z.json);
ripple from the `.npz` histories next to them.) The mean drag does not move;
the ripple drops by two orders of magnitude, which is what makes the small
lift and drag oscillations of a shedding sphere measurable. J&P report 1.10
at Re = 100; this run is 3.4 % above it on a coarse D = 16 grid.

![Sphere wake, Re = 100](results/sphere_wake/dev-d16/figures/sphere_wake_re100_evidence.png)

**The inlet instability.** The first attempts at Re = 200 and Re = 300 on the
D = 16 sphere diverged at steps 1 020 and 750, before a wake had even formed
([`sphere_wake-20261217T050446Z.json`](results/sphere_wake/dev-d16/sphere_wake-20261217T050446Z.json),
[`sphere_wake-20261217T050416Z.json`](results/sphere_wake/dev-d16/sphere_wake-20261217T050416Z.json)).
The blow-up started at the inlet, not at the body. Computing the exact
linearised one-step operator of a small box and its eigenvalues found the
cause:

* a growing mode (|λ| = 1.030 per step at τ = 0.508) lives almost entirely on
  the first fluid column behind the inflow;
* it is 3D-only, needs variation in both transverse directions, and needs
  mean flow through the boundary;
* it is the same for five different inlet closures and for BGK and every TRT
  Λ tried, so no boundary rule can fix it;
* it sets a limit on the cell Reynolds number U·dx/ν ≈ 6.25, which for a body
  of D nodes means Re/D ≤ 6.25 (`INLET_CELL_REYNOLDS_LIMIT` in
  [`src/lbm/open_boundaries.py`](src/lbm/open_boundaries.py)).

What removes it is a lower relaxation rate on the inlet columns. The solver
gained a per-column relaxation profile (the kernels read ω for their x column
from a small table; the default kernels compile to identical PTX), and
`inlet_ramp` raises τ smoothly from 0.6 to the bulk value over the first four
columns. The ramp must be smooth: an abrupt jump in τ creates a new mode at
the jump. With the ramp the largest eigenvalue is 0.9987, a decaying mode
([`tests/test_open_boundaries.py`](tests/test_open_boundaries.py)). The ramp
turns on automatically above the limit and costs nothing measurable: the
Re = 100 sphere drag changes by +0.02 % (1.1371 with the ramp,
[`sphere_wake-20261217T064847Z.json`](results/sphere_wake/dev-d16/sphere_wake-20261217T064847Z.json)).
Re = 300 at D = 16 then ran stably for 30 convective times (9 600 steps, mean
C_D 0.740 while the wake was still developing,
[`sphere_wake-20261217T064532Z.json`](results/sphere_wake/dev-d16/sphere_wake-20261217T064532Z.json)),
where it had blown up at step 750 before.

## Sphere wake at Re = 300

The target is the periodic, planar-symmetric wake of Johnson & Patel (1999):
C_D = 0.656, C_L = 0.069, St = 0.137. The case
([`src/lbm/cases/sphere_wake.py`](src/lbm/cases/sphere_wake.py)) uses a
16 D × 8 D × 8 D box with periodic sides, TRT, the non-reflecting outlet and
the inlet ramp, and writes run records with the full force history, partial
records if interrupted, and wake slices.

The study ran on the RTX 3050 up to D = 32 and on the L4 at D = 48 and 64,
all at u = 0.05 unless noted, 200 D/U (120 D/U on the L4). Statistics use the
second half of each force history
([`re300-study/summary.json`](results/sphere_wake/re300-study/summary.json),
L4: [`summary.json`](results/sphere_wake/summary.json) and records
[`sphere_wake-20261217T090836Z.json`](results/sphere_wake/sphere_wake-20261217T090836Z.json) (D = 48),
[`re300-d64/sphere_wake-20261217T222821Z.json`](results/sphere_wake/re300-d64/sphere_wake-20261217T222821Z.json)
(D = 64: 512 × 512 × 1026 nodes, 4.8 h at 2 414 MLUPS)):

| D | storage | GPU | regime | C_D | St | C_L |
|---|---------|-----|--------|-----|----|-----|
| 16 | float32 | RTX 3050 | steady oblique | 0.752 (+14.6 %) | – | 0.0633 (−8.2 %) |
| 24 | float32 | RTX 3050 | periodic | 0.7255 (+10.6 %) | 0.1320 (−3.6 %) | 0.0678 (−1.7 %) |
| 24 | float16s | RTX 3050 | periodic | 0.7248 (+10.5 %) | 0.1313 (−4.1 %) | 0.0675 (−2.1 %) |
| 24 (u = 0.035) | float32 | RTX 3050 | periodic | 0.7252 (+10.6 %) | 0.1321 (−3.6 %) | 0.0678 (−1.7 %) |
| 32 | float16s | RTX 3050 | periodic | 0.7065 (+7.7 %) | 0.1288 (−6.0 %) | 0.0679 (−1.6 %) |
| 48 | float16s | L4 | periodic | 0.6851 (+4.4 %) | 0.1335 (−2.6 %) | 0.0679 (−1.6 %) |
| 64 | float16s | L4 | periodic | 0.6828 (+4.1 %) | 0.1328 (−3.1 %) | 0.0669 (−3.0 %) |
| grid-converged (fit, below) | | | | 0.670 (+2.1 %), band 0.667–0.682 | 0.133 (−2.8 %) | |
| published simulations, Re = 300 | | | | 0.655–0.683 | 0.134–0.137 | 0.061–0.071 |
| Johnson & Patel 1999 | | | periodic | 0.656 | 0.137 | 0.069 |

Percentages are relative to Johnson & Patel. From D = 24 on, the wake is
periodic, as it should be at Re = 300. The lift agrees within 3 % and the
Strouhal number is 2.6–6 % low. The drag was the weak point: +10.6 % at
D = 24, +7.7 % at D = 32, +4.4 % at D = 48 and +4.1 % at D = 64. The excess
was taken apart one cause at a time:

* **Not Mach number.** Lowering u from 0.05 to 0.035 at D = 24 changes C_D by
  −0.04 %.
* **Not 16-bit storage.** float16s vs float32 at D = 24: C_D −0.1 %.
* **Not the outlet.** A 24 D long box instead of 16 D: C_D unchanged
  (steady regime at D = 16,
  [`box-effects/summary.json`](results/sphere_wake/re300-study/box-effects/summary.json)).
* **Not the box width: at most 0.4 %.** In the periodic regime at D = 24, a
  12 D wide box gives C_D 0.7227 (−0.38 % vs 0.7255 at 8 D, float32) and a
  16 D wide box 0.7238 (−0.14 % vs the 8 D float16s run), with St
  0.1320 / 0.1316 / 0.1312 and C_L 0.068 throughout
  ([`width/summary.json`](results/sphere_wake/re300-study/width/summary.json)).
* **Inlet distance: −0.7 %.** Placing the sphere 6 D instead of 4 D behind the
  inlet lowers C_D by 0.69 % (D = 16, steady regime,
  [`box-effects/summary.json`](results/sphere_wake/re300-study/box-effects/summary.json)).
* **So the excess is grid resolution at the wall:** +10.6 % at D = 24,
  +7.7 % at D = 32, +4.4 % at D = 48, +4.1 % at D = 64. The boundary layer is
  about D/√Re thick, i.e. 1.4 nodes at D = 24, 2.8 at D = 48 and 3.7 at
  D = 64. Drag depends on wall shear and on where the flow separates, so it
  needs that layer resolved. Lift and St depend mostly on the separated shear
  layers, which is why they agree from D = 24 on.

**Grid convergence.** [`benchmarks/convergence_study.py`](benchmarks/convergence_study.py)
fits C(D) = C∞ + a (1/D)^p by least squares to the float16s shedding grids
D = 24, 32, 48, 64 (one storage format, one box, u = 0.05), and repeats the
fit on the three finest grids and on every leave-one-out subset
([`convergence.json`](results/sphere_wake/convergence.json),
[`convergence.csv`](results/sphere_wake/convergence.csv), run-free record
[`sphere_wake_convergence-20261217T224539Z.json`](results/sphere_wake/sphere_wake_convergence-20261217T224539Z.json)):

* **Drag: C_D∞ = 0.670, band 0.667–0.682**, i.e. +2.1 % above Johnson &
  Patel (band +1.7 % to +4.0 %), with order p = 1.6. The band is the spread of
  C∞ over the fits that contain the finest grid (all four grids 0.670, three
  finest 0.682, without D = 32 0.682, without D = 48 0.667). The fit without
  D = 64 (C∞ 0.598, p = 0.54) predicted 0.672 at D = 64 and the run measured
  0.683, so it is not used. The whole band lies inside the range of published
  simulations, 0.655–0.683, in its upper half; Johnson & Patel's 0.656 sits at
  its lower edge.
* **Honest caveat on the fit:** the four points are not cleanly in the
  asymptotic range. The last step (D = 48 → 64, −0.3 %) is much smaller than
  the one before (−3.0 %), so the three finest grids need p = 5.2, and the
  four-grid fit leaves an r.m.s. misfit of 0.0019, larger than the averaging
  uncertainty (the last two quarters of each record differ by at most 0.0012).
  Hence a band, not a single number.
* **Strouhal number: no power-law order.** St goes 0.1313, 0.1288, 0.1335,
  0.1328 (D = 24 to 64), not monotonically, and the fit's order runs into the
  edge of its search range. The estimate is the mean of the two finest grids,
  0.133 (band 0.1328–0.1335), 2.8 % below Johnson & Patel and 0.6 % below the
  lower end of the published range 0.134–0.137.
* **Lift:** C_L = 0.0669 at D = 64 (−3.0 %), inside the published range
  0.061–0.071.
* **What the fit leaves out:** the box effects measured above. The 4 D inlet
  distance raises C_D by about 0.7 % (measured at D = 16, steady regime) and
  the 8 D width by at most 0.4 %; both would move C∞ further towards Johnson
  & Patel, so they are not what keeps it above.

The published values were read from the comparison tables of Liska & Colonius
(2017, Table 5: Johnson & Patel 1999, Tomboulides & Orszag 2000, Kim, Kim &
Choi 2001, Ploumhans et al. 2002, Constantinescu & Squires 2003, Wang & Zhang
2011) and Hou, Deng & Noack (2022, Table III: Giacobello et al. 2009,
Rajamuni et al. 2018), not from the original papers; the table in
`convergence.json` lists each value, where it was read, and one conflict
(Kim, Kim & Choi's St is 0.134 in one table and 0.137 in the other). A later
compilation also lists two sharp-interface immersed-boundary results (C_D
0.621 and 0.634) and an interpolated experiment (0.629); they are kept in the
table but outside the reference range.

Two honest notes on 16-bit storage here. At τ ≈ 0.51 the stored-value
rounding excites the box's transverse acoustic mode, which is barely damped:
the force signal carries broadband high-frequency noise, and the mass drift
is 70× larger than in float32 at D = 24 (8.8e-6 vs 1.2e-7). The means are
unaffected, but the raw spectrum is not: the D = 48 record's own St is the
acoustic line (2.83). The summary therefore searches St only in the band
0.05–0.5 and takes fluctuation amplitudes after a 1 D/U moving average (the
method is written in each `summary.json`). The L4 job ran on a spot VM that was
preempted part-way, so the planned float32 run at D = 48 was lost and D = 48
exists only in float16s.

![Re = 300 resolution study](results/sphere_wake/re300-study/figures/sphere_wake_re300_evidence.png)

![Re = 300 at D = 48 on the L4](results/sphere_wake/re300-3d-d48/figures/sphere_wake_re300_D48_float16s_evidence.png)

![Re = 300 at D = 64 on the L4](results/sphere_wake/re300-d64/figures/sphere_wake_re300_D64_float16s_evidence.png)

The 3D structure of the wake at D = 24 (float16s, RTX 3050): vortex cores
(Q-criterion iso-surface) coloured by streamwise vorticity, showing the
hairpin vortices that a planar-symmetric Re = 300 wake sheds
([record](results/sphere_wake/re300-3d/sphere_wake-20261217T101040Z.json)).

![3D wake, Re = 300](results/sphere_wake/re300-3d/figures/wake3d_oblique.png)

![3D wake shedding](results/sphere_wake/re300-3d/figures/wake3d_shedding.gif)

Video: [`wake3d_shedding.mp4`](results/sphere_wake/re300-3d/figures/wake3d_shedding.mp4).

The same wake at D = 48 (float16s, L4), filmed: a rerun of the D = 48 case
that saved a 3D snapshot every 0.05 D/U over the last 15 D/U (301 snapshots,
about two shedding periods; mean C_D within 2e-5 of the first D = 48 run,
[record](results/sphere_wake/re300-3d-d48/sphere_wake-20261217T143442Z.json)).
The film is 1920 × 1080 at 60 fps, two frames per snapshot, with the camera
orbiting 40° between one-second holds at each end:
[`wake3d_shedding.mp4`](results/sphere_wake/re300-3d-d48/figures/wake3d_shedding.mp4)
(the GIF below is 720 × 405 at 30 fps).

![3D wake at D = 48, Re = 300](results/sphere_wake/re300-3d-d48/figures/wake3d_oblique.png)

![3D wake shedding at D = 48](results/sphere_wake/re300-3d-d48/figures/wake3d_shedding.gif)

## Validation

| Case | Checks | Result | Evidence |
|------|--------|--------|----------|
| Poiseuille flow | walls, forcing, wall placement vs τ | TRT exact to 3e-13; BGK slip law exact; order 2.000 | [test](tests/validation/test_poiseuille.py) |
| Taylor–Green vortex | viscosity, bulk accuracy | decay-rate error 0.4 % (N = 32); order 2.00 | [test](tests/validation/test_taylor_green.py), [comparison.csv](results/collision/comparison.csv) |
| Lid-driven cavity, Re = 100 | moving walls, mass conservation | max centreline error 0.0054 U (n = 64) | [accuracy.csv](results/precision/accuracy.csv) |
| Lid-driven cavity, Re = 1000 | stability near τ → ½ | max centreline error 0.0086 U (n = 256) | [test](tests/validation/test_cavity.py) |
| Backend equivalence | all GPU kernels vs NumPy | ~1e-17 (float64), ~1e-8 (float32) | [test](tests/test_cuda_backend.py) |
| 16-bit storage | GPU vs NumPy, stepped in lockstep | ≥ 99.9 % of populations within 2 ulps per step | [test](tests/test_storage.py) |
| 3D ABC (Beltrami) flow | D3Q19 bulk scheme, viscosity | order 2.0 (16³–128³); decay-rate error 0.15 % (32³) | [test](tests/validation/test_beltrami.py) |
| 3D plate channel | D3Q19 walls and forcing | TRT exact to 3e-13; BGK slip equal to 2D | [test](tests/validation/test_poiseuille.py) |
| 3D square duct | walls in two directions | order 2.0 vs the Fourier series (H = 8–64) | [test](tests/validation/test_duct_flow.py) |
| 3D backend equivalence | naive and AA kernels vs NumPy | ~5e-18 (float64), ~3e-9 (float32) | [test](tests/test_cuda_backend.py) |
| Stokes cylinder array | curved-wall accuracy | Bouzidi −0.10 % (R = 8), IBM +5.4 %, staircase +1.2 % | [test](tests/validation/test_curved_boundaries.py) |
| Stokes sphere array (3D) | curved walls in 3D | Bouzidi −0.44 % at R = 8.6 vs Hasimoto | [test](tests/validation/test_curved_boundaries.py) |
| Pipe flow (3D) | curved wall, exact solution | Bouzidi 7–45× smaller error than staircase, order ≈ 2.3 | [test](tests/validation/test_curved_boundaries.py) |
| Schäfer–Turek 2D-1 (N = 40) | inlet/outlet, steady forces | C_D 5.5888, C_L 0.010581 inside; Δp 0.11699 vs [0.1172, 0.1176]: **documented deviation** | [SUMMARY.md](results/validation/SUMMARY.md) |
| Schäfer–Turek 2D-2 (N = 80) | shedding, unsteady forces | C_D,max 3.2378, C_L,max 0.9916, St 0.3019, all inside | [SUMMARY.md](results/validation/SUMMARY.md) |
| Sphere, Re = 20 / 100 (3D) | 3D bodies in open flow | Bouzidi 2.769 / 1.127 vs Clift–Grace–Weber 2.735 / 1.087 (+1.2 % / +3.6 %) | [SUMMARY.md](results/validation/SUMMARY.md) |
| Sphere wake, Re = 300 (3D) | periodic shedding, open boundaries, grid convergence | grid-converged C_D 0.670 (band 0.667–0.682, +2.1 %; published range 0.655–0.683); D = 64: St −3.1 %, C_L −3.0 % vs Johnson & Patel | [convergence.json](results/sphere_wake/convergence.json), [test](tests/validation/test_sphere_wake.py) (D = 24) |
| Oscillating cylinder (moving IBM) | prescribed motion, in-line force | c_d 2.064 (−1.2 %), c_i 1.551 (+7 %) at D = 40 | [records](results/ibm/) |

The cylinder and sphere rows are gated by GPU tests at exactly these
resolutions ([`test_cylinder_benchmark.py`](tests/validation/test_cylinder_benchmark.py),
[`test_sphere_drag.py`](tests/validation/test_sphere_drag.py)); their run
records are in [`results/validation/`](results/validation/). Rows marked
"test" are asserted by that test at the stated tolerance and have no
published run record yet. Two honest notes from
[`SUMMARY.md`](results/validation/SUMMARY.md):

* **2D-1 Δp at N = 40 is outside its interval** (0.2 % below the lower
  bound). It is grid error, not a bug: the probe, Mach number and precision
  were each ruled out, Δp rises monotonically with N, and N = 60 and N = 80
  (0.11745) are inside. The test gates the measured value, not the interval.
* **2D-2 C_L,max passes partly through residual compressibility.** Lowering
  the lattice speed from 0.05 to 0.025 moved C_D,max into its interval, but
  also moved C_L,max to 0.0016 above the lower bound; the estimated
  incompressible value (0.9886) sits just below it. Read the lift as "at the
  lower edge of the interval".

![Validation summary](results/validation/figures/validation_summary.png)

At Re = 1000 on coarse grids plain BGK either diverges (τ ≈ 0.51) or never
settles to the steady state, while TRT converges. That is the τ → ½ failure
mode the later high-Reynolds stage has to address.

## Getting started

Requirements: Python ≥ 3.12, [uv](https://docs.astral.sh/uv/). For the GPU
backends: an NVIDIA GPU and driver supporting CUDA 13. No system CUDA toolkit
is needed; NVRTC is installed from PyPI.

```bash
uv sync --extra gpu --group dev    # or `uv sync --group dev` for CPU only
uv run pytest -m "not slow"
```

Run the validation cases (`--plot` writes the figure data to `outputs/`):

```bash
uv run python -m lbm.cases.poiseuille --plot
uv run python -m lbm.cases.taylor_green --plot
uv run python -m lbm.cases.lid_driven_cavity --re 1000 --n 256 --backend cuda-aa --dtype float32 --plot
uv run python -m lbm.cases.beltrami --backend cuda-aa --sizes 16 32 64 128
uv run python -m lbm.cases.duct_flow --backend cuda-aa --heights 8 16 32 64
uv run python -m lbm.cases.stokes_array --backend cuda-aa --sizes 32 64 96
uv run python -m lbm.cases.cylinder_benchmark --test 2D-1 --backend cuda-aa --sizes 20 40
uv run python -m lbm.cases.cylinder_benchmark --test 2D-2 --backend cuda-aa --dtype float32 --sizes 80
uv run python -m lbm.cases.sphere_drag --backend cuda-aa
uv run python -m lbm.cases.oscillating_cylinder --diameter 20 40 --backend cuda-aa --out results/ibm
uv run python -m lbm.cases.sphere_wake --reynolds 100 --diameter 16 --u 0.05 --out results/sphere_wake
```

Use the solver directly:

```python
from lbm import SimulationParams, make_solver
from lbm.boundaries import cavity_walls

solid, wall = cavity_walls(n=256, lid_velocity=0.1)
params = SimulationParams(
    nx=258, ny=258, tau=0.5768, collision="trt",
    solid=solid, wall_velocity=wall, dtype="float32",
)
solver = make_solver(params, backend="cuda-aa")
solver.run(200_000, every=10_000, callback=lambda s: print(s.time_step))
fields = solver.macroscopic()     # rho, ux, uy as NumPy arrays
```

3D is the same API with `nz` set: arrays are indexed `[z, y, x]`, the force
has three components, and `wall_velocity` has shape `(3, nz, ny, nx)`.
16-bit storage is one keyword (and `collision="regularized"` selects the
regularized model):

```python
solid, wall = cavity_walls(n=128, lid_velocity=0.1, dimensions=3)
params = SimulationParams(nx=130, ny=130, nz=130, tau=0.56, collision="trt",
                          solid=solid, wall_velocity=wall, dtype="float32",
                          storage="float16c")
solver = make_solver(params, backend="cuda-aa")   # D3Q19 chosen automatically
```

## Reproducing the evidence

What CI runs (no GPU on GitHub runners):

```bash
uv sync --group dev
uv run ruff check src tests benchmarks
uv run pytest -m "not gpu and not slow" --cov=lbm --cov-fail-under=80
```

The GPU tests skip automatically without a CUDA device. The gated validation
runs (cylinder and sphere at the quoted resolutions, the IBM, the inlet ramp)
are marked `gpu` and `slow`; `LBM_PUBLISH_RECORDS=1` makes the cylinder and
sphere gates write their records to `results/validation/` instead of a
temporary directory:

```bash
uv sync --extra gpu --group dev
uv run pytest -m gpu                       # every GPU test, including slow ones
LBM_PUBLISH_RECORDS=1 uv run pytest tests/validation/test_cylinder_benchmark.py tests/validation/test_sphere_drag.py
```

Benchmarks (`--publish` copies the CSV and a run record to
`results/benchmarks/<gpu>/`; `collect_benchmarks.py` rebuilds `summary.csv`):

```bash
uv run python benchmarks/bench_mlups.py --dim 2 --storage float32 float16s float16c --publish
uv run python benchmarks/bench_mlups.py --dim 3 --backends cuda-naive cuda-aa --storage float32 float16s float16c --publish
uv run python benchmarks/collect_benchmarks.py
```

Evidence scripts (each writes a CSV plus run records to `results/`):

```bash
uv run python benchmarks/precision_study.py      # results/precision/accuracy.csv
uv run python benchmarks/collision_study.py      # results/collision/comparison.csv
uv run python benchmarks/ibm_throughput.py --rounds 3   # results/ibm/throughput.csv (needs git: "before" = src of commit 1fc9edc, --before-ref)
```

Figures are drawn with Makie (Julia) through juliacall and only read
`results/`; they never re-run a simulation:

```bash
uv sync --group figures
uv run --group figures python figures/make_figures.py results              # every family
uv run --group figures python figures/make_figures.py benchmarks wake      # some families
```

The cloud benchmark and the large sphere-wake runs use a one-off Google
Cloud VM with an NVIDIA L4 ([`scripts/gcp/run_l4.sh`](scripts/gcp/run_l4.sh)).
The script guards the cost: it prints the plan and a cost estimate and asks
you to type `yes`; it uses spot pricing unless `--on-demand`; the VM has a
hard run-time cap (`--max-hours`, default 6) after which Google deletes it;
and a trap deletes the VM whenever the script exits. Results are copied back
after every phase.

```bash
bash scripts/gcp/run_l4.sh --dry-run       # print the plan and every command, run nothing
bash scripts/gcp/run_l4.sh                 # asks "Type yes to launch:"
```

## Project layout

```
src/lbm/
  lattice.py         VelocitySet (D2Q9, D3Q19); generates the CUDA preamble
  params.py          SimulationParams: validated, immutable run description
  units.py           physical <-> lattice unit conversion
  equilibrium.py     shifted second-order equilibrium
  collision.py       TRT/BGK and regularized collision
  forcing.py         Guo forcing
  storage.py         16-bit population formats (float16s, float16c)
  streaming.py       pull streaming
  boundaries.py      bounce-back links, channel and cavity geometries
  diagnostics.py     macroscopic fields, vorticity, energy
  geometry.py        shapes (circle, sphere, pipe), voxelisation, wall-link fractions q
  link_rules.py      affine boundary rules, compiled per memory layout; Bouzidi
  open_boundaries.py Zou-He inlet, pressure and non-reflecting outlets, inlet ramp
  forces.py          momentum-exchange force probe
  ibm.py             immersed boundary method: rigid motion, band, direct forcing
  spectra.py         Strouhal-number estimation from force histories
  records.py         JSON run records (parameters, results, environment)
  solver.py          Solver base class (run loop, watchdog), ReferenceSolver
  backends/          backend selection, CudaSolver, CUDA kernels
                     (stream-collide, link rules, fused IBM, diagnostics, storage codecs)
  cases/             Poiseuille (2D/3D), Taylor-Green, ABC flow, duct flow,
                     lid-driven cavity, Ghia data, Stokes arrays, pipe flow,
                     Schaefer-Turek cylinder, sphere drag, sphere wake,
                     oscillating cylinder
benchmarks/          MLUPS benchmark, benchmark collector, evidence scripts
figures/             Makie figures driven from Python (read results/ only)
results/             published evidence: CSVs, run records, figures
scripts/gcp/         one-off L4 cloud job with cost guards
tests/               unit tests, validation tests, GPU equivalence tests
```

## Roadmap

1. ~~Core D2Q9 solver, NumPy reference + CUDA kernels, validated and benchmarked~~
1b. ~~Dimension-generic engine: D2Q9 and D3Q19 through one API and one kernel source~~
2. ~~Curved boundaries: interpolated bounce-back, immersed boundary method,
   momentum-exchange drag; cylinder C_d and Strouhal number for Re ≤ 200~~
2b. ~~Moving-body readiness: CI and run records, 16-bit storage, regularized
   collision, fused IBM with prescribed rigid motion, non-reflecting outlet
   and inlet ramp; 3D sphere wake at Re = 300 up to D = 64, grid-converged
   drag inside the published range~~
3. High Reynolds numbers: cumulant collision and LES on top of the
   regularized model; Re = 10³–10⁵ drag sweep, with the 2D-vs-3D gap
   reported honestly
4. Real-time visualisation with stream tracers
5. **Next: moving bodies with two-way coupling** — falling, oscillating and
   flapping bodies whose motion is solved together with the flow
6. 3D applications on the D3Q19 engine (3D cavity vs literature, 3D bodies)

## References

* T. Krüger et al., *The Lattice Boltzmann Method: Principles and Practice*, Springer (2017).
* I. Ginzburg, F. Verhaeghe, D. d'Humières, Two-relaxation-time lattice Boltzmann
  scheme, Commun. Comput. Phys. 3 (2008) 427.
* Z. Guo, C. Zheng, B. Shi, Discrete lattice effects on the forcing term in the
  lattice Boltzmann method, Phys. Rev. E 65 (2002) 046308.
* A. J. C. Ladd, Numerical simulations of particulate suspensions via a
  discretized Boltzmann equation, J. Fluid Mech. 271 (1994) 285.
* U. Ghia, K. N. Ghia, C. T. Shin, High-Re solutions for incompressible flow
  using the Navier-Stokes equations and a multigrid method, J. Comput. Phys. 48
  (1982) 387.
* P. Bailey et al., Accelerating lattice Boltzmann fluid flow simulations using
  graphics processors, ICPP (2009).
* J. Tölke, Implementation of a lattice Boltzmann kernel using CUDA, Comput.
  Visual. Sci. 13 (2010) 29.
* M. Bouzidi, M. Firdaouss, P. Lallemand, Momentum transfer of a Boltzmann-lattice
  fluid with boundaries, Phys. Fluids 13 (2001) 3452.
* Q. Zou, X. He, On pressure and velocity boundary conditions for the lattice
  Boltzmann BGK model, Phys. Fluids 9 (1997) 1591.
* M. Hecht, J. Harting, Implementation of on-site velocity boundary conditions
  for D3Q19 lattice Boltzmann simulations, J. Stat. Mech. (2010) P01018.
* M. Schäfer, S. Turek, Benchmark computations of laminar flow around a
  cylinder, Notes Numer. Fluid Mech. 52 (1996) 547.
* A. M. Roma, C. S. Peskin, M. J. Berger, An adaptive version of the immersed
  boundary method, J. Comput. Phys. 153 (1999) 509.
* Z. Wang, J. Fan, K. Luo, Combined multi-direct forcing and immersed boundary
  method for simulating flows with moving particles, Int. J. Multiphase Flow 34
  (2008) 283.
* A. S. Sangani, A. Acrivos, Slow flow past periodic arrays of cylinders with
  application to heat transfer, Int. J. Multiphase Flow 8 (1982) 193.
* H. Hasimoto, On the periodic fundamental solutions of the Stokes equations and
  their application to viscous flow past a cubic array of spheres, J. Fluid
  Mech. 5 (1959) 317.
* M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting, S. Gekle, Accuracy and
  performance of the lattice Boltzmann method with 64-bit, 32-bit, and customized
  16-bit number formats, Phys. Rev. E 106 (2022) 015308.
* J. Latt, B. Chopard, Lattice Boltzmann method with regularized pre-collision
  distribution functions, Math. Comput. Simul. 72 (2006) 165.
* M. Uhlmann, An immersed boundary method with direct forcing for the simulation
  of particulate flows, J. Comput. Phys. 209 (2005) 448.
* H. Dütsch, F. Durst, S. Becker, H. Lienhart, Low-Reynolds-number flow around an
  oscillating circular cylinder at low Keulegan–Carpenter numbers, J. Fluid Mech.
  360 (1998) 249.
* T. A. Johnson, V. C. Patel, Flow past a sphere up to a Reynolds number of 300,
  J. Fluid Mech. 378 (1999) 19.
* K. W. Thompson, Time dependent boundary conditions for hyperbolic systems,
  J. Comput. Phys. 68 (1987) 1.
