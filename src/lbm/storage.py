"""16-bit storage formats for populations, after Lehmann et al. (2022).

An LBM step does a few dozen flops per population but must move every
population through DRAM twice (load + store), so on a GPU it is limited by
memory bandwidth, not arithmetic. Storing populations in 16 bits halves the
traffic, and the arithmetic stays in float32: a kernel *decodes* each
population to float32 when it loads it and *encodes* it again when it stores
it. Only the stored state is rounded.

That works because of shifted storage: the solver keeps f~ = f - w, the
deviation from the rest-state weight, not f itself (f ~ w ~ 0.03 - 0.44
would waste the 16 bits on the leading digits that every node shares). For a
flow with |u| <= 0.2 and rho ~ 1 the shifted equilibrium is::

    |feq_i - w_i| = w_i |drho + rho (3 c.u + 4.5 (c.u)^2 - 1.5 u^2)| <~ 0.09

(largest for an axis direction, w = 1/9, c.u = 0.2), so a format that holds
magnitudes up to ~2 has a 20x margin for density waves and transients.

Formats (both sign-magnitude, round to nearest with ties to even):

``float16s``
    IEEE binary16 of (f - w) * SCALE with SCALE = 2^15. binary16 has 11
    significant bits (relative rounding error <= 2^-11) and a normal range
    [2^-14, 65504]; the scale moves that range to |f - w| in
    [2^-29 ~ 1.9e-9, 65504 / 2^15 = 1.99902], with subnormals down to
    2^-39 ~ 1.8e-12. The conversion is a single hardware instruction
    (``cvt.rn.f16.f32``). Overflow becomes +-inf, as in IEEE.

``float16c``
    Custom 1-4-11 format ("FP16C"): 1 sign bit, 4 exponent bits (bias 15),
    11 mantissa bits, so 12 significant bits (relative error <= 2^-12), one
    more than binary16, paid for with a 2^15-wide exponent window instead of
    2^30. The bias puts the top of that window at 2, the same place SCALE puts
    float16s, so here SCALE = 1: normal |f - w| in [2^-14 ~ 6.1e-5, 1.99902],
    subnormals down to 2^-25 ~ 3.0e-8. There is no infinity; the top code
    0x7FFF (and 0xFFFF) is reserved as "not a number" and every overflow,
    infinity or NaN encodes to it, so a diverging run still shows up as
    non-finite populations to the watchdog in ``Solver.run``. Encoding is
    integer work on the float32 bits (no hardware support).

Accuracy limit (rounding stagnation). In a flow that is close to steady,
each step changes a population by less than half an ulp of the format, so
rounding hands back the old value and the run freezes at a fixed point of the
rounded map instead of reaching the true steady state. The frozen error is
about ulp / (viscous relaxation rate per step), so it grows like H^2 / nu
(H: the length over which the flow must diffuse, e.g. channel width) and does
not depend on the velocity. Measured on force-driven Poiseuille flow (relative
L2 error from rest, cuda-aa; ``tests/test_storage.py``)::

    H^2/nu   example          float32   float16s   float16c
      384    H = 8,  tau 1.0  1.5e-6    5.4e-3     3.9e-3
     2560    H = 16, tau 0.8  1.7e-5    3.5e-2     2.0e-2

Rule of thumb: for steady or slowly varying flow, 16-bit storage keeps the
error under ~1 % only while H^2 / nu <~ 700; beyond that it grows linearly
with H^2 / nu. Unsteady flow keeps every population moving and is unaffected
(Taylor-Green decay: viscosity within 5e-4 for both formats). float16c, with
one more significant bit, has about half the error of float16s and is the
safer choice. Validate any steady 16-bit result against a float32 run.

Every function takes an array namespace ``xp`` (NumPy or CuPy). The CUDA
codec in ``backends/kernels/storage.cuh`` performs the same integer and
float32 operations, so device and host codes agree bit for bit for every
input that is not a NaN (checked by ``tests/test_storage.py``). A NaN encodes
to some NaN code on both sides, but not necessarily the same one: GPUs
canonicalise NaN payloads and signs in arithmetic, CPUs keep them.
"""

from __future__ import annotations

import numpy as np

FORMATS = ("float16s", "float16c")
"""Names of the 16-bit storage formats."""

SCALE = {"float16s": 2.0**15, "float16c": 1.0}
"""Stored value = (f - w) * SCALE, a power of two so scaling is exact."""

MAX_SHIFTED = {"float16s": 65504.0 / 2.0**15, "float16c": 2.0 - 2.0**-10}
"""Largest finite |f - w| each format represents (both 1.9990234375)."""

# float16c bit layout, in terms of float32 fields (8-bit exponent, bias 127).
_C_DROPPED_BITS = 23 - 11  # float32 mantissa bits beyond the 11 kept
_C_REBIAS = (127 - 15) << 11  # float32 exponent bias minus float16c bias, in code units
_C_MIN_NORMAL_BITS = (127 - 14) << 23  # float32 bits of 2^-14, the smallest normal
_C_NAN = 0x7FFF  # reserved code: overflow, infinity or NaN
_C_SUBNORMAL_UNIT = 2.0**-25  # value of one subnormal step, 2^(1 - 15 - 11)


def _check(fmt: str) -> None:
    if fmt not in FORMATS:
        raise ValueError(f"unknown storage format {fmt!r}; choose from {FORMATS}")


def encode(values, fmt: str, xp=np):
    """16-bit codes (``uint16``) of shifted populations ``values``."""
    _check(fmt)
    scaled = xp.asarray(values, dtype=xp.float32) * xp.float32(SCALE[fmt])
    if fmt == "float16s":
        with np.errstate(over="ignore"):  # overflow -> inf is the intended result
            return scaled.astype(xp.float16).view(xp.uint16)
    return _encode_c(scaled, xp)


def decode(codes, fmt: str, xp=np):
    """Shifted populations (``float32``) from 16-bit codes."""
    _check(fmt)
    codes = xp.asarray(codes, dtype=xp.uint16)
    if fmt == "float16s":
        with np.errstate(invalid="ignore"):  # NaN codes stay NaN
            return codes.view(xp.float16).astype(xp.float32) * xp.float32(1.0 / SCALE[fmt])
    return _decode_c(codes, xp)


def quantize(values, fmt: str, xp=np):
    """Round ``values`` (float32) to the nearest value the format can store."""
    return decode(encode(values, fmt, xp), fmt, xp)


def _encode_c(v, xp):
    """float16c codes of float32 values (already scaled; SCALE is 1).

    Normal range: dropping 12 of float32's 23 mantissa bits with
    round-to-nearest-even is "add 0x7FF plus the lowest kept bit, then shift";
    a carry out of the mantissa bumps the exponent, which is exactly right.
    Subtracting (127 - 15) << 11 then re-biases the exponent field. Below
    2^-14 the code is the value in units of 2^-25, rounded to an integer
    (``rint`` rounds ties to even); 2048 units round up into the smallest
    normal code 0x0800, which is the same number.
    """
    shape = v.shape
    v = v.reshape(-1)  # 1-D, so NumPy never falls back to (warning) scalar arithmetic
    bits = v.view(xp.uint32)
    sign = (bits >> 16) & xp.uint32(0x8000)
    mag = bits & xp.uint32(0x7FFFFFFF)
    keep = (mag >> _C_DROPPED_BITS) & xp.uint32(1)
    normal = ((mag + xp.uint32(0x7FF) + keep) >> _C_DROPPED_BITS) - xp.uint32(_C_REBIAS)
    small = mag < xp.uint32(_C_MIN_NORMAL_BITS)
    tiny = xp.where(small, mag, xp.uint32(0)).view(xp.float32)  # |v|, or 0 off the subnormal path
    subnormal = xp.rint(tiny * xp.float32(1.0 / _C_SUBNORMAL_UNIT)).astype(xp.uint32)
    code = xp.where(small, subnormal, normal)
    return (sign | xp.minimum(code, xp.uint32(_C_NAN))).astype(xp.uint16).reshape(shape)


def _decode_c(codes, xp):
    """float32 values of float16c codes (the inverse of ``_encode_c`` on its range)."""
    c = codes.astype(xp.uint32).reshape(-1)
    sign = (c & xp.uint32(0x8000)) << 16
    mag = c & xp.uint32(0x7FFF)
    normal = (mag << _C_DROPPED_BITS) + xp.uint32(_C_REBIAS << _C_DROPPED_BITS)
    subnormal = (mag.astype(xp.float32) * xp.float32(_C_SUBNORMAL_UNIT)).view(xp.uint32)
    bits = xp.where(mag < xp.uint32(0x800), subnormal, normal) | sign
    value = bits.view(xp.float32)
    return xp.where(mag == xp.uint32(_C_NAN), xp.float32(np.nan), value).reshape(codes.shape)
