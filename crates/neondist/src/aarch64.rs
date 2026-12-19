//! AArch64 Advanced SIMD (NEON) kernels.
//!
//! Float kernels keep four independent `f32x4` accumulators (16 elements per
//! iteration) so that consecutive FMAs do not wait on each other's latency.
//! Integer kernels widen products into 32-bit lanes and flush the lanes into a
//! 64-bit total every `CHUNK` elements; the comment on each loop states the
//! worst-case lane growth that keeps this overflow-free.

use core::arch::aarch64::*;

use half::{bf16, f16};

use crate::cosine_from_parts;
use crate::dispatch::Kernels;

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
};

pub(crate) static NEON_DOTPROD: Kernels = Kernels {
    name: "neon-dotprod",
    dot_i8: dot_i8_dotprod,
    l2sq_i8: l2sq_i8_dotprod,
    cosine_i8: cosine_i8_dotprod,
    ..NEON
};
