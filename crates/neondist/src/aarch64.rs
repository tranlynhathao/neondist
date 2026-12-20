//! AArch64 Advanced SIMD (NEON) kernels.
//!
//! Float kernels keep four independent `f32x4` accumulators (16 elements per
//! iteration) so that consecutive FMAs do not wait on each other's latency.
//! Integer kernels widen products into 32-bit lanes and flush the lanes into a
//! 64-bit total every `CHUNK` elements; the comment on each loop states the
//! worst-case lane growth that keeps this overflow-free.

use core::arch::aarch64::*;

use half::{bf16, f16};

use crate::dispatch::Kernels;
use crate::{cosine_from_parts, cosine_from_parts_f64};

/// Elements processed between flushes of 32-bit integer lanes.
const CHUNK: usize = 1 << 16;
/// Bytes processed between flushes of the 16-bit popcount lanes.
const CHUNK_BITS: usize = 1 << 15;

// ---------------------------------------------------------------- loaders

#[inline(always)]
unsafe fn load_f32(p: *const f32) -> float32x4_t {
    unsafe { vld1q_f32(p) }
}

/// bf16 is the upper half of an f32: widen each lane and shift it into place.
#[inline(always)]
unsafe fn load_bf16(p: *const bf16) -> float32x4_t {
    unsafe { vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p.cast::<u16>()))) }
}

/// FCVTL (half to single) is base AArch64 SIMD, but its intrinsic
/// `vcvt_f32_f16` is still unstable in Rust (`stdarch_neon_f16`), so the
/// instruction is emitted directly to stay on stable.
#[inline(always)]
unsafe fn load_f16(p: *const f16) -> float32x4_t {
    let h = unsafe { vld1_u16(p.cast::<u16>()) };
    let out: float32x4_t;
    unsafe {
        core::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) h,
            out = lateout(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// Copies the last `rem < 4` elements into zero-padded blocks so the tail can
/// go through the same vector path (zeros do not change any of the sums).
#[inline(always)]
unsafe fn tail<T: Copy + Default>(a: *const T, b: *const T, rem: usize) -> ([T; 4], [T; 4]) {
    let mut ta = [T::default(); 4];
    let mut tb = [T::default(); 4];
    unsafe {
        core::ptr::copy_nonoverlapping(a, ta.as_mut_ptr(), rem);
        core::ptr::copy_nonoverlapping(b, tb.as_mut_ptr(), rem);
    }
    (ta, tb)
}

// --------------------------------------------------- f32 / f16 / bf16

macro_rules! float_kernels {
    ($T:ty, $load:ident, $dot:ident, $l2sq:ident, $cos:ident) => {
        #[target_feature(enable = "neon")]
        unsafe fn $dot(a: *const $T, b: *const $T, n: usize) -> f32 {
            unsafe {
                let mut s0 = vdupq_n_f32(0.0);
                let mut s1 = vdupq_n_f32(0.0);
                let mut s2 = vdupq_n_f32(0.0);
                let mut s3 = vdupq_n_f32(0.0);
                let mut i = 0;
                while i + 16 <= n {
                    s0 = vfmaq_f32(s0, $load(a.add(i)), $load(b.add(i)));
                    s1 = vfmaq_f32(s1, $load(a.add(i + 4)), $load(b.add(i + 4)));
                    s2 = vfmaq_f32(s2, $load(a.add(i + 8)), $load(b.add(i + 8)));
                    s3 = vfmaq_f32(s3, $load(a.add(i + 12)), $load(b.add(i + 12)));
                    i += 16;
                }
                while i + 4 <= n {
                    s0 = vfmaq_f32(s0, $load(a.add(i)), $load(b.add(i)));
                    i += 4;
                }
                if i < n {
                    let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                    s0 = vfmaq_f32(s0, $load(ta.as_ptr()), $load(tb.as_ptr()));
                }
                vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
            }
        }

        #[target_feature(enable = "neon")]
        unsafe fn $l2sq(a: *const $T, b: *const $T, n: usize) -> f32 {
            unsafe {
                let mut s0 = vdupq_n_f32(0.0);
                let mut s1 = vdupq_n_f32(0.0);
                let mut s2 = vdupq_n_f32(0.0);
                let mut s3 = vdupq_n_f32(0.0);
                let mut i = 0;
                while i + 16 <= n {
                    let d0 = vsubq_f32($load(a.add(i)), $load(b.add(i)));
                    let d1 = vsubq_f32($load(a.add(i + 4)), $load(b.add(i + 4)));
                    let d2 = vsubq_f32($load(a.add(i + 8)), $load(b.add(i + 8)));
                    let d3 = vsubq_f32($load(a.add(i + 12)), $load(b.add(i + 12)));
                    s0 = vfmaq_f32(s0, d0, d0);
                    s1 = vfmaq_f32(s1, d1, d1);
                    s2 = vfmaq_f32(s2, d2, d2);
                    s3 = vfmaq_f32(s3, d3, d3);
                    i += 16;
                }
                while i + 4 <= n {
                    let d = vsubq_f32($load(a.add(i)), $load(b.add(i)));
                    s0 = vfmaq_f32(s0, d, d);
                    i += 4;
                }
                if i < n {
                    let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                    let d = vsubq_f32($load(ta.as_ptr()), $load(tb.as_ptr()));
                    s0 = vfmaq_f32(s0, d, d);
                }
                vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
            }
        }

        #[target_feature(enable = "neon")]
        unsafe fn $cos(a: *const $T, b: *const $T, n: usize) -> f32 {
            unsafe {
                let z = vdupq_n_f32(0.0);
                let (mut ab0, mut ab1, mut aa0, mut aa1, mut bb0, mut bb1) = (z, z, z, z, z, z);
                let mut i = 0;
                while i + 8 <= n {
                    let x0 = $load(a.add(i));
                    let y0 = $load(b.add(i));
                    let x1 = $load(a.add(i + 4));
                    let y1 = $load(b.add(i + 4));
                    ab0 = vfmaq_f32(ab0, x0, y0);
                    ab1 = vfmaq_f32(ab1, x1, y1);
                    aa0 = vfmaq_f32(aa0, x0, x0);
                    aa1 = vfmaq_f32(aa1, x1, x1);
                    bb0 = vfmaq_f32(bb0, y0, y0);
                    bb1 = vfmaq_f32(bb1, y1, y1);
                    i += 8;
                }
                while i < n {
                    let (x, y) = if i + 4 <= n {
                        ($load(a.add(i)), $load(b.add(i)))
                    } else {
                        let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                        ($load(ta.as_ptr()), $load(tb.as_ptr()))
                    };
                    ab0 = vfmaq_f32(ab0, x, y);
                    aa0 = vfmaq_f32(aa0, x, x);
                    bb0 = vfmaq_f32(bb0, y, y);
                    i += 4;
                }
                cosine_from_parts(
                    vaddvq_f32(vaddq_f32(ab0, ab1)) as f64,
                    vaddvq_f32(vaddq_f32(aa0, aa1)) as f64,
                    vaddvq_f32(vaddq_f32(bb0, bb1)) as f64,
                )
            }
        }
    };
}

float_kernels!(f32, load_f32, dot_f32, l2sq_f32, cosine_f32);
float_kernels!(f16, load_f16, dot_f16, l2sq_f16, cosine_f16);
float_kernels!(bf16, load_bf16, dot_bf16, l2sq_bf16, cosine_bf16);

// ------------------------------------------------- f32 accumulated in f64
//
// Each f32 lane is widened to f64 (FCVTL, FCVTL2), and the sums are kept in
// eight f64x2 accumulators. A product of two f32 values is exact in f64, so
// every FMA rounds once, in f64.

/// The low and high f32 pairs of `p[0..4]`, widened to f64.
#[inline(always)]
unsafe fn load_wide(p: *const f32) -> (float64x2_t, float64x2_t) {
    unsafe {
        let v = vld1q_f32(p);
        (vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v))
    }
}

#[inline(always)]
fn sum_wide(s: [float64x2_t; 8]) -> f64 {
    unsafe {
        let s01 = vaddq_f64(s[0], s[1]);
        let s23 = vaddq_f64(s[2], s[3]);
        let s45 = vaddq_f64(s[4], s[5]);
        let s67 = vaddq_f64(s[6], s[7]);
        vaddvq_f64(vaddq_f64(vaddq_f64(s01, s23), vaddq_f64(s45, s67)))
    }
}

#[target_feature(enable = "neon")]
unsafe fn dot_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    unsafe {
        let mut s = [vdupq_n_f64(0.0); 8];
        let mut i = 0;
        while i + 16 <= n {
            for j in 0..4 {
                let (xl, xh) = load_wide(a.add(i + 4 * j));
                let (yl, yh) = load_wide(b.add(i + 4 * j));
                s[2 * j] = vfmaq_f64(s[2 * j], xl, yl);
                s[2 * j + 1] = vfmaq_f64(s[2 * j + 1], xh, yh);
            }
            i += 16;
        }
        while i < n {
            let ((xl, xh), (yl, yh)) = if i + 4 <= n {
                (load_wide(a.add(i)), load_wide(b.add(i)))
            } else {
                let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                (load_wide(ta.as_ptr()), load_wide(tb.as_ptr()))
            };
            s[0] = vfmaq_f64(s[0], xl, yl);
            s[1] = vfmaq_f64(s[1], xh, yh);
            i += 4;
        }
        sum_wide(s)
    }
}

#[target_feature(enable = "neon")]
unsafe fn l2sq_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    unsafe {
        let mut s = [vdupq_n_f64(0.0); 8];
        let mut i = 0;
        while i + 16 <= n {
            for j in 0..4 {
                let (xl, xh) = load_wide(a.add(i + 4 * j));
                let (yl, yh) = load_wide(b.add(i + 4 * j));
                let (dl, dh) = (vsubq_f64(xl, yl), vsubq_f64(xh, yh));
                s[2 * j] = vfmaq_f64(s[2 * j], dl, dl);
                s[2 * j + 1] = vfmaq_f64(s[2 * j + 1], dh, dh);
            }
            i += 16;
        }
        while i < n {
            let ((xl, xh), (yl, yh)) = if i + 4 <= n {
                (load_wide(a.add(i)), load_wide(b.add(i)))
            } else {
                let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                (load_wide(ta.as_ptr()), load_wide(tb.as_ptr()))
            };
            let (dl, dh) = (vsubq_f64(xl, yl), vsubq_f64(xh, yh));
            s[0] = vfmaq_f64(s[0], dl, dl);
            s[1] = vfmaq_f64(s[1], dh, dh);
            i += 4;
        }
        sum_wide(s)
    }
}

#[target_feature(enable = "neon")]
unsafe fn cosine_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    unsafe {
        let z = vdupq_n_f64(0.0);
        let (mut ab, mut aa, mut bb) = ([z; 4], [z; 4], [z; 4]);
        let mut i = 0;
        while i + 8 <= n {
            for j in 0..2 {
                let (xl, xh) = load_wide(a.add(i + 4 * j));
                let (yl, yh) = load_wide(b.add(i + 4 * j));
                ab[2 * j] = vfmaq_f64(ab[2 * j], xl, yl);
                ab[2 * j + 1] = vfmaq_f64(ab[2 * j + 1], xh, yh);
                aa[2 * j] = vfmaq_f64(aa[2 * j], xl, xl);
                aa[2 * j + 1] = vfmaq_f64(aa[2 * j + 1], xh, xh);
                bb[2 * j] = vfmaq_f64(bb[2 * j], yl, yl);
                bb[2 * j + 1] = vfmaq_f64(bb[2 * j + 1], yh, yh);
            }
            i += 8;
        }
        while i < n {
            let ((xl, xh), (yl, yh)) = if i + 4 <= n {
                (load_wide(a.add(i)), load_wide(b.add(i)))
            } else {
                let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                (load_wide(ta.as_ptr()), load_wide(tb.as_ptr()))
            };
            ab[0] = vfmaq_f64(ab[0], xl, yl);
            ab[1] = vfmaq_f64(ab[1], xh, yh);
            aa[0] = vfmaq_f64(aa[0], xl, xl);
            aa[1] = vfmaq_f64(aa[1], xh, xh);
            bb[0] = vfmaq_f64(bb[0], yl, yl);
            bb[1] = vfmaq_f64(bb[1], yh, yh);
            i += 4;
        }
        let sum4 = |s: [float64x2_t; 4]| {
            vaddvq_f64(vaddq_f64(vaddq_f64(s[0], s[1]), vaddq_f64(s[2], s[3])))
        };
        cosine_from_parts_f64(sum4(ab), sum4(aa), sum4(bb))
    }
}

// Four rows at once, in two passes over each row. The pairwise kernels keep
// eight f64x2 accumulators per pair (three sets of four for cosine), too many
// for four rows in 32 registers. The first pass computes the first half of
// the accumulators, which also take the tail, and the second pass the other
// half. Each accumulator sees the same products in the same order as in the
// pairwise kernel, and the halves are combined in the same order, so every
// result has the pairwise kernel's bits. The second pass reads rows that the
// first one has just brought into the L1 cache, and the query is widened once
// for four rows.

/// `p[0..4]` widened, or the zero-padded last `n - i < 4` elements.
#[inline(always)]
unsafe fn load_wide_at(p: *const f32, i: usize, n: usize) -> (float64x2_t, float64x2_t) {
    unsafe {
        if i + 4 <= n {
            load_wide(p.add(i))
        } else {
            load_wide(tail1(p.add(i), n - i).as_ptr())
        }
    }
}

#[inline(always)]
fn add4(s: [float64x2_t; 4]) -> float64x2_t {
    unsafe { vaddq_f64(vaddq_f64(s[0], s[1]), vaddq_f64(s[2], s[3])) }
}

/// Generates the four-row `dot` and `l2sq` kernels; `$term` maps a query and a
/// row vector to the factor that is squared or multiplied.
macro_rules! wide_x4 {
    ($name:ident, |$x:ident, $y:ident| ($f:expr, $g:expr)) => {
        #[target_feature(enable = "neon")]
        unsafe fn $name(q: *const f32, r: *const f32, stride: usize, n: usize) -> [f64; 4] {
            unsafe {
                let rows = rows4(r, stride);
                let z = vdupq_n_f64(0.0);
                let full = n & !15;
                let fma = |s, $x, $y| vfmaq_f64(s, $f, $g);
                // Accumulators 0 to 3: elements 0..8 of every 16, then the tail.
                let mut s = [[z; 4]; 4];
                let mut i = 0;
                while i < full {
                    let (q0l, q0h) = load_wide(q.add(i));
                    let (q1l, q1h) = load_wide(q.add(i + 4));
                    for k in 0..4 {
                        let (y0l, y0h) = load_wide(rows[k].add(i));
                        let (y1l, y1h) = load_wide(rows[k].add(i + 4));
                        s[k][0] = fma(s[k][0], q0l, y0l);
                        s[k][1] = fma(s[k][1], q0h, y0h);
                        s[k][2] = fma(s[k][2], q1l, y1l);
                        s[k][3] = fma(s[k][3], q1h, y1h);
                    }
                    i += 16;
                }
                while i < n {
                    let (ql, qh) = load_wide_at(q, i, n);
                    for k in 0..4 {
                        let (yl, yh) = load_wide_at(rows[k], i, n);
                        s[k][0] = fma(s[k][0], ql, yl);
                        s[k][1] = fma(s[k][1], qh, yh);
                    }
                    i += 4;
                }
                let left = s.map(add4);
                // Accumulators 4 to 7: elements 8..16 of every 16.
                let mut s = [[z; 4]; 4];
                let mut i = 0;
                while i < full {
                    let (q0l, q0h) = load_wide(q.add(i + 8));
                    let (q1l, q1h) = load_wide(q.add(i + 12));
                    for k in 0..4 {
                        let (y0l, y0h) = load_wide(rows[k].add(i + 8));
                        let (y1l, y1h) = load_wide(rows[k].add(i + 12));
                        s[k][0] = fma(s[k][0], q0l, y0l);
                        s[k][1] = fma(s[k][1], q0h, y0h);
                        s[k][2] = fma(s[k][2], q1l, y1l);
                        s[k][3] = fma(s[k][3], q1h, y1h);
                    }
                    i += 16;
                }
                [0, 1, 2, 3].map(|k| vaddvq_f64(vaddq_f64(left[k], add4(s[k]))))
            }
        }
    };
}

wide_x4!(dot_f32_f64_x4, |x, y| (x, y));
wide_x4!(l2sq_f32_f64_x4, |x, y| (vsubq_f64(x, y), vsubq_f64(x, y)));

#[target_feature(enable = "neon")]
unsafe fn cosine_f32_f64_x4(q: *const f32, r: *const f32, stride: usize, n: usize) -> [f64; 4] {
    unsafe {
        let rows = rows4(r, stride);
        let z = vdupq_n_f64(0.0);
        let full = n & !7;
        // Accumulators 0 and 1 of each sum: elements 0..4 of every 8, then the tail.
        let (mut ab, mut bb, mut aa) = ([[z; 2]; 4], [[z; 2]; 4], [z; 2]);
        let mut i = 0;
        while i < n {
            let (ql, qh) = if i < full {
                load_wide(q.add(i))
            } else {
                load_wide_at(q, i, n)
            };
            aa[0] = vfmaq_f64(aa[0], ql, ql);
            aa[1] = vfmaq_f64(aa[1], qh, qh);
            for k in 0..4 {
                let (yl, yh) = if i < full {
                    load_wide(rows[k].add(i))
                } else {
                    load_wide_at(rows[k], i, n)
                };
                ab[k][0] = vfmaq_f64(ab[k][0], ql, yl);
                ab[k][1] = vfmaq_f64(ab[k][1], qh, yh);
                bb[k][0] = vfmaq_f64(bb[k][0], yl, yl);
                bb[k][1] = vfmaq_f64(bb[k][1], yh, yh);
            }
            i += if i < full { 8 } else { 4 };
        }
        let left_ab = ab.map(|s| vaddq_f64(s[0], s[1]));
        let left_bb = bb.map(|s| vaddq_f64(s[0], s[1]));
        let left_aa = vaddq_f64(aa[0], aa[1]);
        // Accumulators 2 and 3: elements 4..8 of every 8.
        let (mut ab, mut bb, mut aa) = ([[z; 2]; 4], [[z; 2]; 4], [z; 2]);
        let mut i = 0;
        while i < full {
            let (ql, qh) = load_wide(q.add(i + 4));
            aa[0] = vfmaq_f64(aa[0], ql, ql);
            aa[1] = vfmaq_f64(aa[1], qh, qh);
            for k in 0..4 {
                let (yl, yh) = load_wide(rows[k].add(i + 4));
                ab[k][0] = vfmaq_f64(ab[k][0], ql, yl);
                ab[k][1] = vfmaq_f64(ab[k][1], qh, yh);
                bb[k][0] = vfmaq_f64(bb[k][0], yl, yl);
                bb[k][1] = vfmaq_f64(bb[k][1], yh, yh);
            }
            i += 8;
        }
        let aa = vaddvq_f64(vaddq_f64(left_aa, vaddq_f64(aa[0], aa[1])));
        [0, 1, 2, 3].map(|k| {
            let ab = vaddvq_f64(vaddq_f64(left_ab[k], vaddq_f64(ab[k][0], ab[k][1])));
            let bb = vaddvq_f64(vaddq_f64(left_bb[k], vaddq_f64(bb[k][0], bb[k][1])));
            cosine_from_parts_f64(ab, aa, bb)
        })
    }
}

// ------------------------------------------- f16 with FMLAL (FEAT_FHM)
//
// FMLAL multiplies f16 lanes and adds the products to f32 lanes in one step,
// without rounding the product. The product of two f16 values is exact in
// f32, so `fmlal(acc, a, b)` gives the same bits as
// `vfmaq_f32(acc, fcvtl(a), fcvtl(b))`, with one instruction instead of
// three. The kernels below keep the accumulators and the order of additions
// of the f16 kernels above, so their results are bit-identical to them:
// FMLAL takes the low four lanes of a register and FMLAL2 the high four,
// which go to the same accumulators as two four-lane loads would. f16 l2sq
// is not here, because its difference must be taken in f32.
//
// The instructions are emitted with `asm!` for the reason given at `load_f16`.

/// `acc + a[0..4] * b[0..4]`, products and sums in f32.
#[inline(always)]
unsafe fn fmlal(acc: float32x4_t, a: uint16x4_t, b: uint16x4_t) -> float32x4_t {
    let mut acc = acc;
    // SAFETY: callers enable `fhm`; the instruction touches only registers.
    unsafe {
        core::arch::asm!(
            "fmlal {acc:v}.4s, {a:v}.4h, {b:v}.4h",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `acc + a[0..4] * b[0..4]` from the low halves of 8-lane registers.
#[inline(always)]
unsafe fn fmlal_lo(acc: float32x4_t, a: uint16x8_t, b: uint16x8_t) -> float32x4_t {
    let mut acc = acc;
    // SAFETY: as for `fmlal`.
    unsafe {
        core::arch::asm!(
            "fmlal {acc:v}.4s, {a:v}.4h, {b:v}.4h",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `acc + a[4..8] * b[4..8]` from the high halves of 8-lane registers.
#[inline(always)]
unsafe fn fmlal_hi(acc: float32x4_t, a: uint16x8_t, b: uint16x8_t) -> float32x4_t {
    let mut acc = acc;
    // SAFETY: as for `fmlal`.
    unsafe {
        core::arch::asm!(
            "fmlal2 {acc:v}.4s, {a:v}.4h, {b:v}.4h",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

#[inline(always)]
unsafe fn raw8(p: *const f16) -> uint16x8_t {
    unsafe { vld1q_u16(p.cast::<u16>()) }
}

#[inline(always)]
unsafe fn raw4(p: *const f16) -> uint16x4_t {
    unsafe { vld1_u16(p.cast::<u16>()) }
}

/// Same bits as `dot_f16`.
#[target_feature(enable = "neon,fhm")]
unsafe fn dot_f16_fhm(a: *const f16, b: *const f16, n: usize) -> f32 {
    unsafe {
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 16 <= n {
            let (x0, y0) = (raw8(a.add(i)), raw8(b.add(i)));
            let (x1, y1) = (raw8(a.add(i + 8)), raw8(b.add(i + 8)));
            s0 = fmlal_lo(s0, x0, y0);
            s1 = fmlal_hi(s1, x0, y0);
            s2 = fmlal_lo(s2, x1, y1);
            s3 = fmlal_hi(s3, x1, y1);
            i += 16;
        }
        while i + 4 <= n {
            s0 = fmlal(s0, raw4(a.add(i)), raw4(b.add(i)));
            i += 4;
        }
        if i < n {
            let (ta, tb) = tail(a.add(i), b.add(i), n - i);
            s0 = fmlal(s0, raw4(ta.as_ptr()), raw4(tb.as_ptr()));
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
    }
}

/// Same bits as `cosine_f16`.
#[target_feature(enable = "neon,fhm")]
unsafe fn cosine_f16_fhm(a: *const f16, b: *const f16, n: usize) -> f32 {
    unsafe {
        let z = vdupq_n_f32(0.0);
        let (mut ab0, mut ab1, mut aa0, mut aa1, mut bb0, mut bb1) = (z, z, z, z, z, z);
        let mut i = 0;
        while i + 8 <= n {
            let (x, y) = (raw8(a.add(i)), raw8(b.add(i)));
            ab0 = fmlal_lo(ab0, x, y);
            ab1 = fmlal_hi(ab1, x, y);
            aa0 = fmlal_lo(aa0, x, x);
            aa1 = fmlal_hi(aa1, x, x);
            bb0 = fmlal_lo(bb0, y, y);
            bb1 = fmlal_hi(bb1, y, y);
            i += 8;
        }
        while i < n {
            let (x, y) = if i + 4 <= n {
                (raw4(a.add(i)), raw4(b.add(i)))
            } else {
                let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                (raw4(ta.as_ptr()), raw4(tb.as_ptr()))
            };
            ab0 = fmlal(ab0, x, y);
            aa0 = fmlal(aa0, x, x);
            bb0 = fmlal(bb0, y, y);
            i += 4;
        }
        cosine_from_parts(
            vaddvq_f32(vaddq_f32(ab0, ab1)) as f64,
            vaddvq_f32(vaddq_f32(aa0, aa1)) as f64,
            vaddvq_f32(vaddq_f32(bb0, bb1)) as f64,
        )
    }
}

// ------------------------------------------------------- i8, base NEON

#[target_feature(enable = "neon")]
unsafe fn dot_i8(a: *const i8, b: *const i8, n: usize) -> i64 {
    let full = n & !15;
    let mut total = 0_i64;
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s0 = vdupq_n_s32(0);
            let mut s1 = vdupq_n_s32(0);
            // |x*y| <= 2^14 fits i16; a lane gains <= 2^15 per step, 2^12 steps per chunk.
            while i < end {
                let x = vld1q_s8(a.add(i));
                let y = vld1q_s8(b.add(i));
                s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(x), vget_low_s8(y)));
                s1 = vpadalq_s16(s1, vmull_high_s8(x, y));
                i += 16;
            }
            total += vaddlvq_s32(s0) + vaddlvq_s32(s1);
        }
        total + crate::scalar::dot_i8(a.add(i), b.add(i), n - i)
    }
}

#[target_feature(enable = "neon")]
unsafe fn l2sq_i8(a: *const i8, b: *const i8, n: usize) -> u64 {
    let full = n & !15;
    let mut total = 0_u64;
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s0 = vdupq_n_u32(0);
            let mut s1 = vdupq_n_u32(0);
            // |x-y| <= 255 fits u8, its square fits u16; a lane gains < 2^17 per step.
            while i < end {
                let d = vreinterpretq_u8_s8(vabdq_s8(vld1q_s8(a.add(i)), vld1q_s8(b.add(i))));
                s0 = vpadalq_u16(s0, vmull_u8(vget_low_u8(d), vget_low_u8(d)));
                s1 = vpadalq_u16(s1, vmull_high_u8(d, d));
                i += 16;
            }
            total += vaddlvq_u32(s0) + vaddlvq_u32(s1);
        }
        total + crate::scalar::l2sq_i8(a.add(i), b.add(i), n - i)
    }
}

#[target_feature(enable = "neon")]
unsafe fn cosine_i8(a: *const i8, b: *const i8, n: usize) -> f32 {
    let full = n & !15;
    let (mut ab, mut aa, mut bb) = (0_i64, 0_i64, 0_i64);
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let z = vdupq_n_s32(0);
            let (mut ab0, mut ab1, mut aa0, mut aa1, mut bb0, mut bb1) = (z, z, z, z, z, z);
            while i < end {
                let x = vld1q_s8(a.add(i));
                let y = vld1q_s8(b.add(i));
                let (xl, yl) = (vget_low_s8(x), vget_low_s8(y));
                ab0 = vpadalq_s16(ab0, vmull_s8(xl, yl));
                ab1 = vpadalq_s16(ab1, vmull_high_s8(x, y));
                aa0 = vpadalq_s16(aa0, vmull_s8(xl, xl));
                aa1 = vpadalq_s16(aa1, vmull_high_s8(x, x));
                bb0 = vpadalq_s16(bb0, vmull_s8(yl, yl));
                bb1 = vpadalq_s16(bb1, vmull_high_s8(y, y));
                i += 16;
            }
            ab += vaddlvq_s32(ab0) + vaddlvq_s32(ab1);
            aa += vaddlvq_s32(aa0) + vaddlvq_s32(aa1);
            bb += vaddlvq_s32(bb0) + vaddlvq_s32(bb1);
        }
        for j in i..n {
            let (x, y) = (*a.add(j) as i64, *b.add(j) as i64);
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
    }
    cosine_from_parts(ab as f64, aa as f64, bb as f64)
}

// ------------------------------------------- i8, NEON + dotprod (SDOT/UDOT)

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_dotprod(a: *const i8, b: *const i8, n: usize) -> i64 {
    let full = n & !31;
    let mut total = 0_i64;
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s0 = vdupq_n_s32(0);
            let mut s1 = vdupq_n_s32(0);
            // SDOT adds 4 products (<= 2^16) per lane per step, 2^11 steps per chunk.
            while i < end {
                s0 = vdotq_s32(s0, vld1q_s8(a.add(i)), vld1q_s8(b.add(i)));
                s1 = vdotq_s32(s1, vld1q_s8(a.add(i + 16)), vld1q_s8(b.add(i + 16)));
                i += 32;
            }
            total += vaddlvq_s32(s0) + vaddlvq_s32(s1);
        }
        total + crate::scalar::dot_i8(a.add(i), b.add(i), n - i)
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn l2sq_i8_dotprod(a: *const i8, b: *const i8, n: usize) -> u64 {
    let full = n & !31;
    let mut total = 0_u64;
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s0 = vdupq_n_u32(0);
            let mut s1 = vdupq_n_u32(0);
            // UDOT of |x-y| with itself: <= 4 * 255^2 < 2^18 per lane per step.
            while i < end {
                let d0 = vreinterpretq_u8_s8(vabdq_s8(vld1q_s8(a.add(i)), vld1q_s8(b.add(i))));
                let d1 =
                    vreinterpretq_u8_s8(vabdq_s8(vld1q_s8(a.add(i + 16)), vld1q_s8(b.add(i + 16))));
                s0 = vdotq_u32(s0, d0, d0);
                s1 = vdotq_u32(s1, d1, d1);
                i += 32;
            }
            total += vaddlvq_u32(s0) + vaddlvq_u32(s1);
        }
        total + crate::scalar::l2sq_i8(a.add(i), b.add(i), n - i)
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn cosine_i8_dotprod(a: *const i8, b: *const i8, n: usize) -> f32 {
    let full = n & !31;
    let (mut ab, mut aa, mut bb) = (0_i64, 0_i64, 0_i64);
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let z = vdupq_n_s32(0);
            let (mut ab0, mut ab1, mut aa0, mut aa1, mut bb0, mut bb1) = (z, z, z, z, z, z);
            while i < end {
                let x0 = vld1q_s8(a.add(i));
                let y0 = vld1q_s8(b.add(i));
                let x1 = vld1q_s8(a.add(i + 16));
                let y1 = vld1q_s8(b.add(i + 16));
                ab0 = vdotq_s32(ab0, x0, y0);
                ab1 = vdotq_s32(ab1, x1, y1);
                aa0 = vdotq_s32(aa0, x0, x0);
                aa1 = vdotq_s32(aa1, x1, x1);
                bb0 = vdotq_s32(bb0, y0, y0);
                bb1 = vdotq_s32(bb1, y1, y1);
                i += 32;
            }
            ab += vaddlvq_s32(ab0) + vaddlvq_s32(ab1);
            aa += vaddlvq_s32(aa0) + vaddlvq_s32(aa1);
            bb += vaddlvq_s32(bb0) + vaddlvq_s32(bb1);
        }
        for j in i..n {
            let (x, y) = (*a.add(j) as i64, *b.add(j) as i64);
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
    }
    cosine_from_parts(ab as f64, aa as f64, bb as f64)
}

// ------------------------------------------------------------- binary

#[target_feature(enable = "neon")]
unsafe fn hamming_bits(a: *const u8, b: *const u8, n: usize) -> u64 {
    let full = n & !31;
    let mut total = 0_u64;
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK_BITS);
            let mut s0 = vdupq_n_u16(0);
            let mut s1 = vdupq_n_u16(0);
            // CNT gives <= 8 per byte; a u16 lane gains <= 16 per step, 2^10 steps per chunk.
            while i < end {
                let x0 = veorq_u8(vld1q_u8(a.add(i)), vld1q_u8(b.add(i)));
                let x1 = veorq_u8(vld1q_u8(a.add(i + 16)), vld1q_u8(b.add(i + 16)));
                s0 = vpadalq_u8(s0, vcntq_u8(x0));
                s1 = vpadalq_u8(s1, vcntq_u8(x1));
                i += 32;
            }
            total += vaddlvq_u16(s0) as u64 + vaddlvq_u16(s1) as u64;
        }
        total + crate::scalar::hamming_bits(a.add(i), b.add(i), n - i)
    }
}

// ------------------------------------------------- one query, four rows
//
// `*_x4` kernels compare one query `q` with four rows that start `stride`
// elements apart. Each row keeps the accumulators and the order of additions
// of the pairwise kernel above, so the results are bit-identical to four
// pairwise calls; what is shared is the query's loads (and, for f16 and bf16,
// its widening to f32).
//
// The float kernels take `R` rows per pass. Four rows share the most query
// loads and are fastest while the rows sit in cache. Streaming rows from DRAM
// on the M1, four concurrent f32 row streams reached about 32 GB/s against
// about 44 GB/s for one or two, so four-row f32 kernels fell behind the
// pairwise loop there; `*_x4_stream` takes the four rows as two pairs for
// that case. f16 and bf16 read half the bytes per element and stay ahead with
// four rows (docs/perf-log/2026-12-20_apple-m1_matrix).

/// Zero-padded copy of the last `rem < 4` elements of one vector.
#[inline(always)]
unsafe fn tail1<T: Copy + Default>(p: *const T, rem: usize) -> [T; 4] {
    let mut t = [T::default(); 4];
    unsafe { core::ptr::copy_nonoverlapping(p, t.as_mut_ptr(), rem) };
    t
}

#[inline(always)]
unsafe fn rows4<T>(r: *const T, stride: usize) -> [*const T; 4] {
    unsafe { [r, r.add(stride), r.add(2 * stride), r.add(3 * stride)] }
}

macro_rules! float_kernels_rows {
    ($T:ty, $load:ident, $dot:ident, $l2sq:ident, $cos:ident) => {
        #[target_feature(enable = "neon")]
        unsafe fn $dot<const R: usize>(q: *const $T, rows: [*const $T; R], n: usize) -> [f32; R] {
            unsafe {
                let mut s = [[vdupq_n_f32(0.0); 4]; R];
                let mut i = 0;
                while i + 16 <= n {
                    let x = [
                        $load(q.add(i)),
                        $load(q.add(i + 4)),
                        $load(q.add(i + 8)),
                        $load(q.add(i + 12)),
                    ];
                    for k in 0..R {
                        for j in 0..4 {
                            s[k][j] = vfmaq_f32(s[k][j], x[j], $load(rows[k].add(i + 4 * j)));
                        }
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let x = $load(q.add(i));
                    for k in 0..R {
                        s[k][0] = vfmaq_f32(s[k][0], x, $load(rows[k].add(i)));
                    }
                    i += 4;
                }
                if i < n {
                    let x = $load(tail1(q.add(i), n - i).as_ptr());
                    for k in 0..R {
                        let y = $load(tail1(rows[k].add(i), n - i).as_ptr());
                        s[k][0] = vfmaq_f32(s[k][0], x, y);
                    }
                }
                s.map(|[s0, s1, s2, s3]| {
                    vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
                })
            }
        }

        #[target_feature(enable = "neon")]
        unsafe fn $l2sq<const R: usize>(q: *const $T, rows: [*const $T; R], n: usize) -> [f32; R] {
            unsafe {
                let mut s = [[vdupq_n_f32(0.0); 4]; R];
                let mut i = 0;
                while i + 16 <= n {
                    let x = [
                        $load(q.add(i)),
                        $load(q.add(i + 4)),
                        $load(q.add(i + 8)),
                        $load(q.add(i + 12)),
                    ];
                    for k in 0..R {
                        for j in 0..4 {
                            let d = vsubq_f32(x[j], $load(rows[k].add(i + 4 * j)));
                            s[k][j] = vfmaq_f32(s[k][j], d, d);
                        }
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let x = $load(q.add(i));
                    for k in 0..R {
                        let d = vsubq_f32(x, $load(rows[k].add(i)));
                        s[k][0] = vfmaq_f32(s[k][0], d, d);
                    }
                    i += 4;
                }
                if i < n {
                    let x = $load(tail1(q.add(i), n - i).as_ptr());
                    for k in 0..R {
                        let d = vsubq_f32(x, $load(tail1(rows[k].add(i), n - i).as_ptr()));
                        s[k][0] = vfmaq_f32(s[k][0], d, d);
                    }
                }
                s.map(|[s0, s1, s2, s3]| {
                    vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
                })
            }
        }

        #[target_feature(enable = "neon")]
        unsafe fn $cos<const R: usize>(q: *const $T, rows: [*const $T; R], n: usize) -> [f32; R] {
            unsafe {
                let z = vdupq_n_f32(0.0);
                let (mut aa0, mut aa1) = (z, z);
                let mut ab = [[z; 2]; R];
                let mut bb = [[z; 2]; R];
                let mut i = 0;
                while i + 8 <= n {
                    let x0 = $load(q.add(i));
                    let x1 = $load(q.add(i + 4));
                    aa0 = vfmaq_f32(aa0, x0, x0);
                    aa1 = vfmaq_f32(aa1, x1, x1);
                    for k in 0..R {
                        let y0 = $load(rows[k].add(i));
                        let y1 = $load(rows[k].add(i + 4));
                        ab[k][0] = vfmaq_f32(ab[k][0], x0, y0);
                        ab[k][1] = vfmaq_f32(ab[k][1], x1, y1);
                        bb[k][0] = vfmaq_f32(bb[k][0], y0, y0);
                        bb[k][1] = vfmaq_f32(bb[k][1], y1, y1);
                    }
                    i += 8;
                }
                while i < n {
                    let full = i + 4 <= n;
                    let x = if full {
                        $load(q.add(i))
                    } else {
                        $load(tail1(q.add(i), n - i).as_ptr())
                    };
                    aa0 = vfmaq_f32(aa0, x, x);
                    for k in 0..R {
                        let y = if full {
                            $load(rows[k].add(i))
                        } else {
                            $load(tail1(rows[k].add(i), n - i).as_ptr())
                        };
                        ab[k][0] = vfmaq_f32(ab[k][0], x, y);
                        bb[k][0] = vfmaq_f32(bb[k][0], y, y);
                    }
                    i += 4;
                }
                let aa = vaddvq_f32(vaddq_f32(aa0, aa1)) as f64;
                core::array::from_fn(|k| {
                    cosine_from_parts(
                        vaddvq_f32(vaddq_f32(ab[k][0], ab[k][1])) as f64,
                        aa,
                        vaddvq_f32(vaddq_f32(bb[k][0], bb[k][1])) as f64,
                    )
                })
            }
        }
    };
}

float_kernels_rows!(f32, load_f32, dot_f32_rows, l2sq_f32_rows, cosine_f32_rows);
float_kernels_rows!(f16, load_f16, dot_f16_rows, l2sq_f16_rows, cosine_f16_rows);
float_kernels_rows!(
    bf16,
    load_bf16,
    dot_bf16_rows,
    l2sq_bf16_rows,
    cosine_bf16_rows
);

/// Defines `*_x4` kernels from `R`-row kernels, `R` being 2 or 4.
macro_rules! x4_from_rows {
    ($( $name:ident($T:ty) = $rows:ident::<$r:tt>; )*) => {$(
        #[target_feature(enable = "neon")]
        unsafe fn $name(q: *const $T, r: *const $T, stride: usize, n: usize) -> [f32; 4] {
            x4_from_rows!(@call $r, $rows, q, r, stride, n)
        }
    )*};
    (@call 4, $rows:ident, $q:ident, $r:ident, $stride:ident, $n:ident) => {
        unsafe { $rows::<4>($q, rows4($r, $stride), $n) }
    };
    (@call 2, $rows:ident, $q:ident, $r:ident, $stride:ident, $n:ident) => {
        unsafe {
            let [a, b] = $rows::<2>($q, [$r, $r.add($stride)], $n);
            let [c, d] = $rows::<2>($q, [$r.add(2 * $stride), $r.add(3 * $stride)], $n);
            [a, b, c, d]
        }
    };
}

x4_from_rows! {
    dot_f32_x4(f32) = dot_f32_rows::<4>;
    l2sq_f32_x4(f32) = l2sq_f32_rows::<4>;
    cosine_f32_x4(f32) = cosine_f32_rows::<4>;
    dot_f32_x4_stream(f32) = dot_f32_rows::<2>;
    l2sq_f32_x4_stream(f32) = l2sq_f32_rows::<2>;
    cosine_f32_x4_stream(f32) = cosine_f32_rows::<2>;
    dot_f16_x4(f16) = dot_f16_rows::<4>;
    l2sq_f16_x4(f16) = l2sq_f16_rows::<4>;
    cosine_f16_x4(f16) = cosine_f16_rows::<4>;
    dot_bf16_x4(bf16) = dot_bf16_rows::<4>;
    l2sq_bf16_x4(bf16) = l2sq_bf16_rows::<4>;
    cosine_bf16_x4(bf16) = cosine_bf16_rows::<4>;
}

/// Same bits as `dot_f16_x4`, with FMLAL (see `dot_f16_fhm`).
#[target_feature(enable = "neon,fhm")]
unsafe fn dot_f16_fhm_x4(q: *const f16, r: *const f16, stride: usize, n: usize) -> [f32; 4] {
    unsafe {
        let rows = rows4(r, stride);
        let mut s = [[vdupq_n_f32(0.0); 4]; 4];
        let mut i = 0;
        while i + 16 <= n {
            let (x0, x1) = (raw8(q.add(i)), raw8(q.add(i + 8)));
            for k in 0..4 {
                let (y0, y1) = (raw8(rows[k].add(i)), raw8(rows[k].add(i + 8)));
                s[k][0] = fmlal_lo(s[k][0], x0, y0);
                s[k][1] = fmlal_hi(s[k][1], x0, y0);
                s[k][2] = fmlal_lo(s[k][2], x1, y1);
                s[k][3] = fmlal_hi(s[k][3], x1, y1);
            }
            i += 16;
        }
        while i + 4 <= n {
            let x = raw4(q.add(i));
            for k in 0..4 {
                s[k][0] = fmlal(s[k][0], x, raw4(rows[k].add(i)));
            }
            i += 4;
        }
        if i < n {
            let x = raw4(tail1(q.add(i), n - i).as_ptr());
            for k in 0..4 {
                s[k][0] = fmlal(s[k][0], x, raw4(tail1(rows[k].add(i), n - i).as_ptr()));
            }
        }
        s.map(|[s0, s1, s2, s3]| vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))))
    }
}

/// Same bits as `cosine_f16_x4`, with FMLAL (see `dot_f16_fhm`).
#[target_feature(enable = "neon,fhm")]
unsafe fn cosine_f16_fhm_x4(q: *const f16, r: *const f16, stride: usize, n: usize) -> [f32; 4] {
    unsafe {
        let rows = rows4(r, stride);
        let z = vdupq_n_f32(0.0);
        let (mut aa0, mut aa1) = (z, z);
        let mut ab = [[z; 2]; 4];
        let mut bb = [[z; 2]; 4];
        let mut i = 0;
        while i + 8 <= n {
            let x = raw8(q.add(i));
            aa0 = fmlal_lo(aa0, x, x);
            aa1 = fmlal_hi(aa1, x, x);
            for k in 0..4 {
                let y = raw8(rows[k].add(i));
                ab[k][0] = fmlal_lo(ab[k][0], x, y);
                ab[k][1] = fmlal_hi(ab[k][1], x, y);
                bb[k][0] = fmlal_lo(bb[k][0], y, y);
                bb[k][1] = fmlal_hi(bb[k][1], y, y);
            }
            i += 8;
        }
        while i < n {
            let full = i + 4 <= n;
            let x = if full {
                raw4(q.add(i))
            } else {
                raw4(tail1(q.add(i), n - i).as_ptr())
            };
            aa0 = fmlal(aa0, x, x);
            for k in 0..4 {
                let y = if full {
                    raw4(rows[k].add(i))
                } else {
                    raw4(tail1(rows[k].add(i), n - i).as_ptr())
                };
                ab[k][0] = fmlal(ab[k][0], x, y);
                bb[k][0] = fmlal(bb[k][0], y, y);
            }
            i += 4;
        }
        let aa = vaddvq_f32(vaddq_f32(aa0, aa1)) as f64;
        core::array::from_fn(|k| {
            cosine_from_parts(
                vaddvq_f32(vaddq_f32(ab[k][0], ab[k][1])) as f64,
                aa,
                vaddvq_f32(vaddq_f32(bb[k][0], bb[k][1])) as f64,
            )
        })
    }
}

// i8 and binary: integer sums are exact, so only overflow bounds matter. The
// per-lane bounds are those of the pairwise kernels: each row has its own
// accumulators, flushed every `CHUNK` (`CHUNK_BITS`) elements.

#[target_feature(enable = "neon")]
unsafe fn dot_i8_x4(q: *const i8, r: *const i8, stride: usize, n: usize) -> [i64; 4] {
    let full = n & !15;
    let mut total = [0_i64; 4];
    let mut i = 0;
    unsafe {
        let rows = rows4(r, stride);
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s = [[vdupq_n_s32(0); 2]; 4];
            while i < end {
                let x = vld1q_s8(q.add(i));
                let xl = vget_low_s8(x);
                for k in 0..4 {
                    let y = vld1q_s8(rows[k].add(i));
                    s[k][0] = vpadalq_s16(s[k][0], vmull_s8(xl, vget_low_s8(y)));
                    s[k][1] = vpadalq_s16(s[k][1], vmull_high_s8(x, y));
                }
                i += 16;
            }
            for k in 0..4 {
                total[k] += vaddlvq_s32(s[k][0]) + vaddlvq_s32(s[k][1]);
            }
        }
        for k in 0..4 {
            total[k] += crate::scalar::dot_i8(q.add(i), rows[k].add(i), n - i);
        }
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn l2sq_i8_x4(q: *const i8, r: *const i8, stride: usize, n: usize) -> [u64; 4] {
    let full = n & !15;
    let mut total = [0_u64; 4];
    let mut i = 0;
    unsafe {
        let rows = rows4(r, stride);
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s = [[vdupq_n_u32(0); 2]; 4];
            while i < end {
                let x = vld1q_s8(q.add(i));
                for k in 0..4 {
                    let d = vreinterpretq_u8_s8(vabdq_s8(x, vld1q_s8(rows[k].add(i))));
                    s[k][0] = vpadalq_u16(s[k][0], vmull_u8(vget_low_u8(d), vget_low_u8(d)));
                    s[k][1] = vpadalq_u16(s[k][1], vmull_high_u8(d, d));
                }
                i += 16;
            }
            for k in 0..4 {
                total[k] += vaddlvq_u32(s[k][0]) + vaddlvq_u32(s[k][1]);
            }
        }
        for k in 0..4 {
            total[k] += crate::scalar::l2sq_i8(q.add(i), rows[k].add(i), n - i);
        }
    }
    total
}

#[target_feature(enable = "neon")]
unsafe fn cosine_i8_x4(q: *const i8, r: *const i8, stride: usize, n: usize) -> [f32; 4] {
    let full = n & !15;
    let mut aa = 0_i64;
    let (mut ab, mut bb) = ([0_i64; 4], [0_i64; 4]);
    let mut i = 0;
    unsafe {
        let rows = rows4(r, stride);
        while i < full {
            let end = full.min(i + CHUNK);
            let z = vdupq_n_s32(0);
            let (mut aa0, mut aa1) = (z, z);
            let (mut sab, mut sbb) = ([[z; 2]; 4], [[z; 2]; 4]);
            while i < end {
                let x = vld1q_s8(q.add(i));
                let xl = vget_low_s8(x);
                aa0 = vpadalq_s16(aa0, vmull_s8(xl, xl));
                aa1 = vpadalq_s16(aa1, vmull_high_s8(x, x));
                for k in 0..4 {
                    let y = vld1q_s8(rows[k].add(i));
                    let yl = vget_low_s8(y);
                    sab[k][0] = vpadalq_s16(sab[k][0], vmull_s8(xl, yl));
                    sab[k][1] = vpadalq_s16(sab[k][1], vmull_high_s8(x, y));
                    sbb[k][0] = vpadalq_s16(sbb[k][0], vmull_s8(yl, yl));
                    sbb[k][1] = vpadalq_s16(sbb[k][1], vmull_high_s8(y, y));
                }
                i += 16;
            }
            aa += vaddlvq_s32(aa0) + vaddlvq_s32(aa1);
            for k in 0..4 {
                ab[k] += vaddlvq_s32(sab[k][0]) + vaddlvq_s32(sab[k][1]);
                bb[k] += vaddlvq_s32(sbb[k][0]) + vaddlvq_s32(sbb[k][1]);
            }
        }
        for j in i..n {
            let x = *q.add(j) as i64;
            aa += x * x;
            for k in 0..4 {
                let y = *rows[k].add(j) as i64;
                ab[k] += x * y;
                bb[k] += y * y;
            }
        }
    }
    [0, 1, 2, 3].map(|k| cosine_from_parts(ab[k] as f64, aa as f64, bb[k] as f64))
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_x4_dotprod(q: *const i8, r: *const i8, stride: usize, n: usize) -> [i64; 4] {
    let full = n & !31;
    let mut total = [0_i64; 4];
    let mut i = 0;
    unsafe {
        let rows = rows4(r, stride);
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s = [[vdupq_n_s32(0); 2]; 4];
            while i < end {
                let x0 = vld1q_s8(q.add(i));
                let x1 = vld1q_s8(q.add(i + 16));
                for k in 0..4 {
                    s[k][0] = vdotq_s32(s[k][0], x0, vld1q_s8(rows[k].add(i)));
                    s[k][1] = vdotq_s32(s[k][1], x1, vld1q_s8(rows[k].add(i + 16)));
                }
                i += 32;
            }
            for k in 0..4 {
                total[k] += vaddlvq_s32(s[k][0]) + vaddlvq_s32(s[k][1]);
            }
        }
        for k in 0..4 {
            total[k] += crate::scalar::dot_i8(q.add(i), rows[k].add(i), n - i);
        }
    }
    total
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn l2sq_i8_x4_dotprod(q: *const i8, r: *const i8, stride: usize, n: usize) -> [u64; 4] {
    let full = n & !31;
    let mut total = [0_u64; 4];
    let mut i = 0;
    unsafe {
        let rows = rows4(r, stride);
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s = [[vdupq_n_u32(0); 2]; 4];
            while i < end {
                let x0 = vld1q_s8(q.add(i));
                let x1 = vld1q_s8(q.add(i + 16));
                for k in 0..4 {
                    let d0 = vreinterpretq_u8_s8(vabdq_s8(x0, vld1q_s8(rows[k].add(i))));
                    let d1 = vreinterpretq_u8_s8(vabdq_s8(x1, vld1q_s8(rows[k].add(i + 16))));
                    s[k][0] = vdotq_u32(s[k][0], d0, d0);
                    s[k][1] = vdotq_u32(s[k][1], d1, d1);
                }
                i += 32;
            }
            for k in 0..4 {
                total[k] += vaddlvq_u32(s[k][0]) + vaddlvq_u32(s[k][1]);
            }
        }
        for k in 0..4 {
            total[k] += crate::scalar::l2sq_i8(q.add(i), rows[k].add(i), n - i);
        }
    }
    total
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn cosine_i8_x4_dotprod(q: *const i8, r: *const i8, stride: usize, n: usize) -> [f32; 4] {
    let full = n & !31;
    let mut aa = 0_i64;
    let (mut ab, mut bb) = ([0_i64; 4], [0_i64; 4]);
    let mut i = 0;
    unsafe {
        let rows = rows4(r, stride);
        while i < full {
            let end = full.min(i + CHUNK);
            let z = vdupq_n_s32(0);
            let (mut aa0, mut aa1) = (z, z);
            let (mut sab, mut sbb) = ([[z; 2]; 4], [[z; 2]; 4]);
            while i < end {
                let x0 = vld1q_s8(q.add(i));
                let x1 = vld1q_s8(q.add(i + 16));
                aa0 = vdotq_s32(aa0, x0, x0);
                aa1 = vdotq_s32(aa1, x1, x1);
                for k in 0..4 {
                    let y0 = vld1q_s8(rows[k].add(i));
                    let y1 = vld1q_s8(rows[k].add(i + 16));
                    sab[k][0] = vdotq_s32(sab[k][0], x0, y0);
                    sab[k][1] = vdotq_s32(sab[k][1], x1, y1);
                    sbb[k][0] = vdotq_s32(sbb[k][0], y0, y0);
                    sbb[k][1] = vdotq_s32(sbb[k][1], y1, y1);
                }
                i += 32;
            }
            aa += vaddlvq_s32(aa0) + vaddlvq_s32(aa1);
            for k in 0..4 {
                ab[k] += vaddlvq_s32(sab[k][0]) + vaddlvq_s32(sab[k][1]);
                bb[k] += vaddlvq_s32(sbb[k][0]) + vaddlvq_s32(sbb[k][1]);
            }
        }
        for j in i..n {
            let x = *q.add(j) as i64;
            aa += x * x;
            for k in 0..4 {
                let y = *rows[k].add(j) as i64;
                ab[k] += x * y;
                bb[k] += y * y;
            }
        }
    }
    [0, 1, 2, 3].map(|k| cosine_from_parts(ab[k] as f64, aa as f64, bb[k] as f64))
}

#[target_feature(enable = "neon")]
unsafe fn hamming_bits_x4(q: *const u8, r: *const u8, stride: usize, n: usize) -> [u64; 4] {
    let full = n & !31;
    let mut total = [0_u64; 4];
    let mut i = 0;
    unsafe {
        let rows = rows4(r, stride);
        while i < full {
            let end = full.min(i + CHUNK_BITS);
            let mut s = [[vdupq_n_u16(0); 2]; 4];
            while i < end {
                let x0 = vld1q_u8(q.add(i));
                let x1 = vld1q_u8(q.add(i + 16));
                for k in 0..4 {
                    let d0 = veorq_u8(x0, vld1q_u8(rows[k].add(i)));
                    let d1 = veorq_u8(x1, vld1q_u8(rows[k].add(i + 16)));
                    s[k][0] = vpadalq_u8(s[k][0], vcntq_u8(d0));
                    s[k][1] = vpadalq_u8(s[k][1], vcntq_u8(d1));
                }
                i += 32;
            }
            for k in 0..4 {
                total[k] += vaddlvq_u16(s[k][0]) as u64 + vaddlvq_u16(s[k][1]) as u64;
            }
        }
        for k in 0..4 {
            total[k] += crate::scalar::hamming_bits(q.add(i), rows[k].add(i), n - i);
        }
    }
    total
}

// -------------------------------------------------------------- tables

pub(crate) static NEON: Kernels = Kernels {
    name: "neon",
    dot_f32,
    l2sq_f32,
    cosine_f32,
    dot_f16,
    l2sq_f16,
    cosine_f16,
    dot_bf16,
    l2sq_bf16,
    cosine_bf16,
    dot_i8,
    l2sq_i8,
    cosine_i8,
    hamming_bits,
    dot_f32_f64,
    l2sq_f32_f64,
    cosine_f32_f64,
    dot_f32_x4,
    l2sq_f32_x4,
    cosine_f32_x4,
    dot_f16_x4,
    l2sq_f16_x4,
    cosine_f16_x4,
    dot_bf16_x4,
    l2sq_bf16_x4,
    cosine_bf16_x4,
    dot_i8_x4,
    l2sq_i8_x4,
    cosine_i8_x4,
    hamming_bits_x4,
    dot_f32_x4_stream,
    l2sq_f32_x4_stream,
    cosine_f32_x4_stream,
    dot_f32_f64_x4,
    l2sq_f32_f64_x4,
    cosine_f32_f64_x4,
};

pub(crate) static NEON_DOTPROD: Kernels = Kernels {
    name: "neon-dotprod",
    dot_i8: dot_i8_dotprod,
    l2sq_i8: l2sq_i8_dotprod,
    cosine_i8: cosine_i8_dotprod,
    dot_i8_x4: dot_i8_x4_dotprod,
    l2sq_i8_x4: l2sq_i8_x4_dotprod,
    cosine_i8_x4: cosine_i8_x4_dotprod,
    ..NEON
};

/// `neon-dotprod` with the f16 dot and cosine kernels on FMLAL; same bits.
pub(crate) static NEON_FHM: Kernels = Kernels {
    name: "neon-fhm",
    dot_f16: dot_f16_fhm,
    cosine_f16: cosine_f16_fhm,
    dot_f16_x4: dot_f16_fhm_x4,
    cosine_f16_x4: cosine_f16_fhm_x4,
    ..NEON_DOTPROD
};
