//! Feeds arbitrary bytes to every all-pairs kernel of every backend this CPU
//! can run and checks that each cell has the bits of the pairwise kernel on
//! that pair of rows (any NaN counts as equal to any NaN, since Rust leaves
//! NaN payloads unspecified).
//!
//! `cargo fuzz` builds with AddressSanitizer, and `a` and `b` each fill their
//! own allocation exactly, so a four-row kernel that reads past the last row
//! fails here.
//!
//! Input layout: byte 0 selects the element type (and, for `f32`, the
//! accumulator); byte 1 is the row length
//! minus one; the remaining bytes are split in two halves that decode to the
//! rows of `a` and `b` (any partial row is dropped).

#![no_main]

use libfuzzer_sys::fuzz_target;
use neondist::{Kernels, bf16, f16};

/// Compares the cells of `matrix` with `pair` on every pair of rows.
fn check<T: Copy, R: Copy + Default>(
    (a, b, dim): (&[T], &[T], usize),
    matrix: impl Fn(&Kernels, &[T], &[T], usize, &mut [R]),
    pair: impl Fn(&Kernels, &[T], &[T]) -> R,
    same: impl Fn(R, R) -> bool,
) {
    let (m, n) = (a.len() / dim, b.len() / dim);
    for k in Kernels::available() {
        let mut out = vec![R::default(); m * n];
        matrix(k, a, b, dim, &mut out);
        for (i, x) in a.chunks_exact(dim).enumerate() {
            for (j, y) in b.chunks_exact(dim).enumerate() {
                assert!(
                    same(out[i * n + j], pair(k, x, y)),
                    "{}: cell ({i}, {j}) of {m}x{n}, dim {dim}, differs from the pairwise kernel",
                    k.name()
                );
            }
        }
    }
}

fn same_f32(x: f32, y: f32) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

fn same_f64(x: f64, y: f64) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

/// The rows of `bytes` decoded `N` bytes per element, in an allocation of
/// exactly their size.
fn rows<T, const N: usize>(bytes: &[u8], dim: usize, decode: fn([u8; N]) -> T) -> Box<[T]> {
    let (chunks, _) = bytes.as_chunks::<N>();
    let whole = chunks.len() / dim * dim;
    chunks[..whole].iter().map(|c| decode(*c)).collect()
}

macro_rules! floats {
    ($halves:expr, $dim:expr, $T:ty, $N:literal, $decode:expr, $($matrix:ident / $pair:ident),*) => {{
        let a = rows::<$T, $N>($halves.0, $dim, $decode);
        let b = rows::<$T, $N>($halves.1, $dim, $decode);
        $(check((&a, &b, $dim), Kernels::$matrix, Kernels::$pair, same_f32);)*
    }};
}

fuzz_target!(|data: &[u8]| {
    let Some((&[kind, dim], rest)) = data.split_first_chunk::<2>() else {
        return;
    };
    let dim = dim as usize + 1;
    let halves = rest.split_at(rest.len() / 2);
    match kind % 6 {
        0 => floats!(
            halves,
            dim,
            f32,
            4,
            f32::from_le_bytes,
            dot_f32_matrix / dot_f32,
            l2sq_f32_matrix / l2sq_f32,
            cosine_f32_matrix / cosine_f32
        ),
        5 => {
            let a = rows::<f32, 4>(halves.0, dim, f32::from_le_bytes);
            let b = rows::<f32, 4>(halves.1, dim, f32::from_le_bytes);
            check(
                (&a, &b, dim),
                Kernels::dot_f32_f64_matrix,
                Kernels::dot_f32_f64,
                same_f64,
            );
            check(
                (&a, &b, dim),
                Kernels::l2sq_f32_f64_matrix,
                Kernels::l2sq_f32_f64,
                same_f64,
            );
            check(
                (&a, &b, dim),
                Kernels::cosine_f32_f64_matrix,
                Kernels::cosine_f32_f64,
                same_f64,
            );
        }
        1 => floats!(
            halves,
            dim,
            f16,
            2,
            |c| f16::from_bits(u16::from_le_bytes(c)),
            dot_f16_matrix / dot_f16,
            l2sq_f16_matrix / l2sq_f16,
            cosine_f16_matrix / cosine_f16
        ),
        2 => floats!(
            halves,
            dim,
            bf16,
            2,
            |c| bf16::from_bits(u16::from_le_bytes(c)),
            dot_bf16_matrix / dot_bf16,
            l2sq_bf16_matrix / l2sq_bf16,
            cosine_bf16_matrix / cosine_bf16
        ),
        3 => {
            let a = rows::<i8, 1>(halves.0, dim, |[c]| c as i8);
            let b = rows::<i8, 1>(halves.1, dim, |[c]| c as i8);
            check(
                (&a, &b, dim),
                Kernels::dot_i8_matrix,
                Kernels::dot_i8,
                |x, y| x == y,
            );
            check(
                (&a, &b, dim),
                Kernels::l2sq_i8_matrix,
                Kernels::l2sq_i8,
                |x, y| x == y,
            );
            check(
                (&a, &b, dim),
                Kernels::cosine_i8_matrix,
                Kernels::cosine_i8,
                same_f32,
            );
        }
        _ => {
            let a = rows::<u8, 1>(halves.0, dim, |[c]| c);
            let b = rows::<u8, 1>(halves.1, dim, |[c]| c);
            check(
                (&a, &b, dim),
                Kernels::hamming_bits_matrix,
                Kernels::hamming_bits,
                |x, y| x == y,
            );
        }
    }
});
