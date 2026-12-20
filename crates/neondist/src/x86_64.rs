//! x86-64 AVX2 + FMA + F16C kernels.
//!
//! Same structure as the NEON backend: four independent 8-lane float
//! accumulators, and 32-bit integer lanes flushed into a 64-bit total every
//! `CHUNK` elements.

use core::arch::x86_64::*;

use half::{bf16, f16};

use crate::dispatch::Kernels;
use crate::{cosine_from_parts, cosine_from_parts_f64};

/// Elements processed between flushes of 32-bit integer lanes.
const CHUNK: usize = 1 << 16;

// ---------------------------------------------------------------- helpers

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_f32(p: *const f32) -> __m256 {
    unsafe { _mm256_loadu_ps(p) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_f16(p: *const f16) -> __m256 {
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p.cast())) }
}

/// bf16 is the upper half of an f32: zero-extend each lane and shift it up.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_bf16(p: *const bf16) -> __m256 {
    unsafe {
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(p.cast()),
        )))
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum_ps(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<0b01_01_01_01>(s, s));
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum_epi32(v: __m256i) -> i64 {
    let mut lanes = [0_i32; 8];
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v) };
    lanes.iter().map(|&x| x as i64).sum()
}

/// Zero-padded copy of the last `rem < 8` elements (zeros do not change any sum).
#[inline(always)]
unsafe fn tail<T: Copy + Default>(a: *const T, b: *const T, rem: usize) -> ([T; 8], [T; 8]) {
    let mut ta = [T::default(); 8];
    let mut tb = [T::default(); 8];
    unsafe {
        core::ptr::copy_nonoverlapping(a, ta.as_mut_ptr(), rem);
        core::ptr::copy_nonoverlapping(b, tb.as_mut_ptr(), rem);
    }
    (ta, tb)
}

// --------------------------------------------------- f32 / f16 / bf16

macro_rules! float_kernels {
    ($T:ty, $load:ident, $dot:ident, $l2sq:ident, $cos:ident) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $dot(a: *const $T, b: *const $T, n: usize) -> f32 {
            unsafe {
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                let mut s3 = _mm256_setzero_ps();
                let mut i = 0;
                while i + 32 <= n {
                    s0 = _mm256_fmadd_ps($load(a.add(i)), $load(b.add(i)), s0);
                    s1 = _mm256_fmadd_ps($load(a.add(i + 8)), $load(b.add(i + 8)), s1);
                    s2 = _mm256_fmadd_ps($load(a.add(i + 16)), $load(b.add(i + 16)), s2);
                    s3 = _mm256_fmadd_ps($load(a.add(i + 24)), $load(b.add(i + 24)), s3);
                    i += 32;
                }
                while i + 8 <= n {
                    s0 = _mm256_fmadd_ps($load(a.add(i)), $load(b.add(i)), s0);
                    i += 8;
                }
                if i < n {
                    let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                    s0 = _mm256_fmadd_ps($load(ta.as_ptr()), $load(tb.as_ptr()), s0);
                }
                hsum_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)))
            }
        }

        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $l2sq(a: *const $T, b: *const $T, n: usize) -> f32 {
            unsafe {
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                let mut s3 = _mm256_setzero_ps();
                let mut i = 0;
                while i + 32 <= n {
                    let d0 = _mm256_sub_ps($load(a.add(i)), $load(b.add(i)));
                    let d1 = _mm256_sub_ps($load(a.add(i + 8)), $load(b.add(i + 8)));
                    let d2 = _mm256_sub_ps($load(a.add(i + 16)), $load(b.add(i + 16)));
                    let d3 = _mm256_sub_ps($load(a.add(i + 24)), $load(b.add(i + 24)));
                    s0 = _mm256_fmadd_ps(d0, d0, s0);
                    s1 = _mm256_fmadd_ps(d1, d1, s1);
                    s2 = _mm256_fmadd_ps(d2, d2, s2);
                    s3 = _mm256_fmadd_ps(d3, d3, s3);
                    i += 32;
                }
                while i + 8 <= n {
                    let d = _mm256_sub_ps($load(a.add(i)), $load(b.add(i)));
                    s0 = _mm256_fmadd_ps(d, d, s0);
                    i += 8;
                }
                if i < n {
                    let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                    let d = _mm256_sub_ps($load(ta.as_ptr()), $load(tb.as_ptr()));
                    s0 = _mm256_fmadd_ps(d, d, s0);
                }
                hsum_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)))
            }
        }

        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $cos(a: *const $T, b: *const $T, n: usize) -> f32 {
            unsafe {
                let z = _mm256_setzero_ps();
                let (mut ab0, mut ab1, mut aa0, mut aa1, mut bb0, mut bb1) = (z, z, z, z, z, z);
                let mut i = 0;
                while i + 16 <= n {
                    let x0 = $load(a.add(i));
                    let y0 = $load(b.add(i));
                    let x1 = $load(a.add(i + 8));
                    let y1 = $load(b.add(i + 8));
                    ab0 = _mm256_fmadd_ps(x0, y0, ab0);
                    ab1 = _mm256_fmadd_ps(x1, y1, ab1);
                    aa0 = _mm256_fmadd_ps(x0, x0, aa0);
                    aa1 = _mm256_fmadd_ps(x1, x1, aa1);
                    bb0 = _mm256_fmadd_ps(y0, y0, bb0);
                    bb1 = _mm256_fmadd_ps(y1, y1, bb1);
                    i += 16;
                }
                while i < n {
                    let (x, y) = if i + 8 <= n {
                        ($load(a.add(i)), $load(b.add(i)))
                    } else {
                        let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                        ($load(ta.as_ptr()), $load(tb.as_ptr()))
                    };
                    ab0 = _mm256_fmadd_ps(x, y, ab0);
                    aa0 = _mm256_fmadd_ps(x, x, aa0);
                    bb0 = _mm256_fmadd_ps(y, y, bb0);
                    i += 8;
                }
                cosine_from_parts(
                    hsum_ps(_mm256_add_ps(ab0, ab1)) as f64,
                    hsum_ps(_mm256_add_ps(aa0, aa1)) as f64,
                    hsum_ps(_mm256_add_ps(bb0, bb1)) as f64,
                )
            }
        }
    };
}

float_kernels!(f32, load_f32, dot_f32, l2sq_f32, cosine_f32);
float_kernels!(f16, load_f16, dot_f16, l2sq_f16, cosine_f16);
float_kernels!(bf16, load_bf16, dot_bf16, l2sq_bf16, cosine_bf16);

// ------------------------------------------------------------------ i8

/// Sign-extends 16 bytes at `p` to sixteen i16 lanes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_i8x16(p: *const i8) -> __m256i {
    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p.cast())) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_i8(a: *const i8, b: *const i8, n: usize) -> i64 {
    let full = n & !31;
    let mut total = 0_i64;
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            // VPMADDWD adds 2 products (<= 2^15) per lane per step, 2^11 steps per chunk.
            while i < end {
                let p0 = _mm256_madd_epi16(load_i8x16(a.add(i)), load_i8x16(b.add(i)));
                let p1 = _mm256_madd_epi16(load_i8x16(a.add(i + 16)), load_i8x16(b.add(i + 16)));
                s0 = _mm256_add_epi32(s0, p0);
                s1 = _mm256_add_epi32(s1, p1);
                i += 32;
            }
            total += hsum_epi32(s0) + hsum_epi32(s1);
        }
        total + crate::scalar::dot_i8(a.add(i), b.add(i), n - i)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn l2sq_i8(a: *const i8, b: *const i8, n: usize) -> u64 {
    let full = n & !31;
    let mut total = 0_i64;
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            // |x-y| <= 255 fits i16; a lane gains <= 2 * 255^2 < 2^17 per step.
            while i < end {
                let d0 = _mm256_sub_epi16(load_i8x16(a.add(i)), load_i8x16(b.add(i)));
                let d1 = _mm256_sub_epi16(load_i8x16(a.add(i + 16)), load_i8x16(b.add(i + 16)));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(d0, d0));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(d1, d1));
                i += 32;
            }
            total += hsum_epi32(s0) + hsum_epi32(s1);
        }
        total as u64 + crate::scalar::l2sq_i8(a.add(i), b.add(i), n - i)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn cosine_i8(a: *const i8, b: *const i8, n: usize) -> f32 {
    let full = n & !15;
    let (mut ab, mut aa, mut bb) = (0_i64, 0_i64, 0_i64);
    let mut i = 0;
    unsafe {
        while i < full {
            let end = full.min(i + CHUNK);
            let z = _mm256_setzero_si256();
            let (mut sab, mut saa, mut sbb) = (z, z, z);
            while i < end {
                let x = load_i8x16(a.add(i));
                let y = load_i8x16(b.add(i));
                sab = _mm256_add_epi32(sab, _mm256_madd_epi16(x, y));
                saa = _mm256_add_epi32(saa, _mm256_madd_epi16(x, x));
                sbb = _mm256_add_epi32(sbb, _mm256_madd_epi16(y, y));
                i += 16;
            }
            ab += hsum_epi32(sab);
            aa += hsum_epi32(saa);
            bb += hsum_epi32(sbb);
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

/// Popcount by nibble lookup (VPSHUFB), summed per 8 bytes with VPSADBW.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hamming_bits(a: *const u8, b: *const u8, n: usize) -> u64 {
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, //
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let low = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let mut acc = zero;
    let mut i = 0;
    unsafe {
        while i + 32 <= n {
            let x = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i).cast()),
                _mm256_loadu_si256(b.add(i).cast()),
            );
            let lo = _mm256_and_si256(x, low);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(x), low);
            let cnt = _mm256_add_epi8(
                _mm256_shuffle_epi8(lookup, lo),
                _mm256_shuffle_epi8(lookup, hi),
            );
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, zero));
            i += 32;
        }
        let mut lanes = [0_u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
        lanes.iter().sum::<u64>() + crate::scalar::hamming_bits(a.add(i), b.add(i), n - i)
    }
}

// ------------------------------------------------- one query, four rows
//
// AVX2 has 16 vector registers, too few for four rows with four accumulators
// each, so the float kernels compare the query with two rows at a time. Each
// row keeps the accumulators and the order of additions of the pairwise
// kernel above, so the results are bit-identical to pairwise calls.

/// Zero-padded copy of the last `rem < 8` elements of one vector.
#[inline(always)]
unsafe fn tail1<T: Copy + Default>(p: *const T, rem: usize) -> [T; 8] {
    let mut t = [T::default(); 8];
    unsafe { core::ptr::copy_nonoverlapping(p, t.as_mut_ptr(), rem) };
    t
}

macro_rules! float_kernels_x4 {
    ($T:ty, $load:ident, $dot:ident, $l2sq:ident, $cos:ident) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $dot(q: *const $T, r: *const $T, stride: usize, n: usize) -> [f32; 4] {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn two(q: *const $T, rows: [*const $T; 2], n: usize) -> [f32; 2] {
                unsafe {
                    let mut s = [[_mm256_setzero_ps(); 4]; 2];
                    let mut i = 0;
                    while i + 32 <= n {
                        let x = [
                            $load(q.add(i)),
                            $load(q.add(i + 8)),
                            $load(q.add(i + 16)),
                            $load(q.add(i + 24)),
                        ];
                        for k in 0..2 {
                            for j in 0..4 {
                                let y = $load(rows[k].add(i + 8 * j));
                                s[k][j] = _mm256_fmadd_ps(x[j], y, s[k][j]);
                            }
                        }
                        i += 32;
                    }
                    while i + 8 <= n {
                        let x = $load(q.add(i));
                        for k in 0..2 {
                            s[k][0] = _mm256_fmadd_ps(x, $load(rows[k].add(i)), s[k][0]);
                        }
                        i += 8;
                    }
                    if i < n {
                        let x = $load(tail1(q.add(i), n - i).as_ptr());
                        for k in 0..2 {
                            let y = $load(tail1(rows[k].add(i), n - i).as_ptr());
                            s[k][0] = _mm256_fmadd_ps(x, y, s[k][0]);
                        }
                    }
                    s.map(|[s0, s1, s2, s3]| {
                        hsum_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)))
                    })
                }
            }
            unsafe {
                let [d0, d1] = two(q, [r, r.add(stride)], n);
                let [d2, d3] = two(q, [r.add(2 * stride), r.add(3 * stride)], n);
                [d0, d1, d2, d3]
            }
        }

        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $l2sq(q: *const $T, r: *const $T, stride: usize, n: usize) -> [f32; 4] {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn two(q: *const $T, rows: [*const $T; 2], n: usize) -> [f32; 2] {
                unsafe {
                    let mut s = [[_mm256_setzero_ps(); 4]; 2];
                    let mut i = 0;
                    while i + 32 <= n {
                        let x = [
                            $load(q.add(i)),
                            $load(q.add(i + 8)),
                            $load(q.add(i + 16)),
                            $load(q.add(i + 24)),
                        ];
                        for k in 0..2 {
                            for j in 0..4 {
                                let d = _mm256_sub_ps(x[j], $load(rows[k].add(i + 8 * j)));
                                s[k][j] = _mm256_fmadd_ps(d, d, s[k][j]);
                            }
                        }
                        i += 32;
                    }
                    while i + 8 <= n {
                        let x = $load(q.add(i));
                        for k in 0..2 {
                            let d = _mm256_sub_ps(x, $load(rows[k].add(i)));
                            s[k][0] = _mm256_fmadd_ps(d, d, s[k][0]);
                        }
                        i += 8;
                    }
                    if i < n {
                        let x = $load(tail1(q.add(i), n - i).as_ptr());
                        for k in 0..2 {
                            let d = _mm256_sub_ps(x, $load(tail1(rows[k].add(i), n - i).as_ptr()));
                            s[k][0] = _mm256_fmadd_ps(d, d, s[k][0]);
                        }
                    }
                    s.map(|[s0, s1, s2, s3]| {
                        hsum_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)))
                    })
                }
            }
            unsafe {
                let [d0, d1] = two(q, [r, r.add(stride)], n);
                let [d2, d3] = two(q, [r.add(2 * stride), r.add(3 * stride)], n);
                [d0, d1, d2, d3]
            }
        }

        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $cos(q: *const $T, r: *const $T, stride: usize, n: usize) -> [f32; 4] {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn two(q: *const $T, rows: [*const $T; 2], n: usize) -> [f32; 2] {
                unsafe {
                    let z = _mm256_setzero_ps();
                    let (mut aa0, mut aa1) = (z, z);
                    let (mut ab, mut bb) = ([[z; 2]; 2], [[z; 2]; 2]);
                    let mut i = 0;
                    while i + 16 <= n {
                        let x0 = $load(q.add(i));
                        let x1 = $load(q.add(i + 8));
                        aa0 = _mm256_fmadd_ps(x0, x0, aa0);
                        aa1 = _mm256_fmadd_ps(x1, x1, aa1);
                        for k in 0..2 {
                            let y0 = $load(rows[k].add(i));
                            let y1 = $load(rows[k].add(i + 8));
                            ab[k][0] = _mm256_fmadd_ps(x0, y0, ab[k][0]);
                            ab[k][1] = _mm256_fmadd_ps(x1, y1, ab[k][1]);
                            bb[k][0] = _mm256_fmadd_ps(y0, y0, bb[k][0]);
                            bb[k][1] = _mm256_fmadd_ps(y1, y1, bb[k][1]);
                        }
                        i += 16;
                    }
                    while i < n {
                        let full = i + 8 <= n;
                        let x = if full {
                            $load(q.add(i))
                        } else {
                            $load(tail1(q.add(i), n - i).as_ptr())
                        };
                        aa0 = _mm256_fmadd_ps(x, x, aa0);
                        for k in 0..2 {
                            let y = if full {
                                $load(rows[k].add(i))
                            } else {
                                $load(tail1(rows[k].add(i), n - i).as_ptr())
                            };
                            ab[k][0] = _mm256_fmadd_ps(x, y, ab[k][0]);
                            bb[k][0] = _mm256_fmadd_ps(y, y, bb[k][0]);
                        }
                        i += 8;
                    }
                    let aa = hsum_ps(_mm256_add_ps(aa0, aa1)) as f64;
                    [0, 1].map(|k| {
                        cosine_from_parts(
                            hsum_ps(_mm256_add_ps(ab[k][0], ab[k][1])) as f64,
                            aa,
                            hsum_ps(_mm256_add_ps(bb[k][0], bb[k][1])) as f64,
                        )
                    })
                }
            }
            unsafe {
                let [d0, d1] = two(q, [r, r.add(stride)], n);
                let [d2, d3] = two(q, [r.add(2 * stride), r.add(3 * stride)], n);
                [d0, d1, d2, d3]
            }
        }
    };
}

float_kernels_x4!(f32, load_f32, dot_f32_x4, l2sq_f32_x4, cosine_f32_x4);
float_kernels_x4!(f16, load_f16, dot_f16_x4, l2sq_f16_x4, cosine_f16_x4);
float_kernels_x4!(bf16, load_bf16, dot_bf16_x4, l2sq_bf16_x4, cosine_bf16_x4);

// i8 and binary: four calls to the pairwise kernels until dedicated AVX2
// kernels are written and measured.
x4_by_pairs! {
    dot_f32_f64_x4(f32) -> f64 = dot_f32_f64;
    l2sq_f32_f64_x4(f32) -> f64 = l2sq_f32_f64;
    cosine_f32_f64_x4(f32) -> f64 = cosine_f32_f64;
    dot_i8_x4(i8) -> i64 = dot_i8;
    l2sq_i8_x4(i8) -> u64 = l2sq_i8;
    cosine_i8_x4(i8) -> f32 = cosine_i8;
    hamming_bits_x4(u8) -> u64 = hamming_bits;
}

// ------------------------------------------------- f32 accumulated in f64
//
// Four f32 lanes at a time are widened to f64 (VCVTPS2PD) and summed in eight
// f64x4 accumulators. A product of two f32 values is exact in f64, so every
// FMA rounds once, in f64.

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn hsum_pd(v: __m256d) -> f64 {
    let s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd::<1>(v));
    _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)))
}

/// `p[0..4]` widened to f64.
#[inline(always)]
unsafe fn load_wide(p: *const f32) -> __m256d {
    unsafe { _mm256_cvtps_pd(_mm_loadu_ps(p)) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn sum_wide(s: [__m256d; 8]) -> f64 {
    let s01 = _mm256_add_pd(s[0], s[1]);
    let s23 = _mm256_add_pd(s[2], s[3]);
    let s45 = _mm256_add_pd(s[4], s[5]);
    let s67 = _mm256_add_pd(s[6], s[7]);
    hsum_pd(_mm256_add_pd(
        _mm256_add_pd(s01, s23),
        _mm256_add_pd(s45, s67),
    ))
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    unsafe {
        let mut s = [_mm256_setzero_pd(); 8];
        let mut i = 0;
        while i + 32 <= n {
            for (j, acc) in s.iter_mut().enumerate() {
                let k = i + 4 * j;
                *acc = _mm256_fmadd_pd(load_wide(a.add(k)), load_wide(b.add(k)), *acc);
            }
            i += 32;
        }
        while i < n {
            let (x, y) = if i + 4 <= n {
                (load_wide(a.add(i)), load_wide(b.add(i)))
            } else {
                let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                (load_wide(ta.as_ptr()), load_wide(tb.as_ptr()))
            };
            s[0] = _mm256_fmadd_pd(x, y, s[0]);
            i += 4;
        }
        sum_wide(s)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn l2sq_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    unsafe {
        let mut s = [_mm256_setzero_pd(); 8];
        let mut i = 0;
        while i + 32 <= n {
            for (j, acc) in s.iter_mut().enumerate() {
                let k = i + 4 * j;
                let d = _mm256_sub_pd(load_wide(a.add(k)), load_wide(b.add(k)));
                *acc = _mm256_fmadd_pd(d, d, *acc);
            }
            i += 32;
        }
        while i < n {
            let (x, y) = if i + 4 <= n {
                (load_wide(a.add(i)), load_wide(b.add(i)))
            } else {
                let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                (load_wide(ta.as_ptr()), load_wide(tb.as_ptr()))
            };
            let d = _mm256_sub_pd(x, y);
            s[0] = _mm256_fmadd_pd(d, d, s[0]);
            i += 4;
        }
        sum_wide(s)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn cosine_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    unsafe {
        let z = _mm256_setzero_pd();
        let (mut ab, mut aa, mut bb) = ([z; 2], [z; 2], [z; 2]);
        let mut i = 0;
        while i + 8 <= n {
            for j in 0..2 {
                let x = load_wide(a.add(i + 4 * j));
                let y = load_wide(b.add(i + 4 * j));
                ab[j] = _mm256_fmadd_pd(x, y, ab[j]);
                aa[j] = _mm256_fmadd_pd(x, x, aa[j]);
                bb[j] = _mm256_fmadd_pd(y, y, bb[j]);
            }
            i += 8;
        }
        while i < n {
            let (x, y) = if i + 4 <= n {
                (load_wide(a.add(i)), load_wide(b.add(i)))
            } else {
                let (ta, tb) = tail(a.add(i), b.add(i), n - i);
                (load_wide(ta.as_ptr()), load_wide(tb.as_ptr()))
            };
            ab[0] = _mm256_fmadd_pd(x, y, ab[0]);
            aa[0] = _mm256_fmadd_pd(x, x, aa[0]);
            bb[0] = _mm256_fmadd_pd(y, y, bb[0]);
            i += 4;
        }
        let sum2 = |s: [__m256d; 2]| hsum_pd(_mm256_add_pd(s[0], s[1]));
        cosine_from_parts_f64(sum2(ab), sum2(aa), sum2(bb))
    }
}

// -------------------------------------------------------------- tables

pub(crate) static AVX2: Kernels = Kernels {
    name: "avx2",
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
    dot_f32_x4_stream: dot_f32_x4,
    l2sq_f32_x4_stream: l2sq_f32_x4,
    cosine_f32_x4_stream: cosine_f32_x4,
    dot_f32_f64_x4,
    l2sq_f32_f64_x4,
    cosine_f32_f64_x4,
};
