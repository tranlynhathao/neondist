//! The all-pairs `*_matrix` methods against the pairwise kernels: every value
//! must be bit-identical to the pairwise result for the same two rows (any NaN
//! matching any NaN), on every
//! backend, for random shapes, values (special ones included) and for row
//! counts that cross the cache blocks and the groups of four rows.

mod oracle;

use neondist::{Kernels, bf16, f16};
use oracle::f16_from_f32;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
    fn f32(&mut self) -> f32 {
        match self.below(16) {
            0 => [f32::NAN, f32::INFINITY, -0.0, 1e30, 1e-40][self.below(5) as usize],
            _ => ((self.next() >> 40) as f32 / (1 << 24) as f32) * 2.0 - 1.0,
        }
    }
    /// Full 24-bit significands with exponents spread over 2^-40 .. 2^40, and
    /// rarely a special value. Products of values in [-1, 1] add up exactly in
    /// f64 for short rows, so a kernel that adds in another order would still
    /// give the same bits; with this spread most sums round.
    fn f32_wide(&mut self) -> f32 {
        if self.below(256) == 0 {
            return [f32::NAN, f32::INFINITY, -0.0, 1e-40][self.below(4) as usize];
        }
        let significand = (1 << 23 | self.next() >> 41) as f32 / (1 << 23) as f32;
        let exp = self.below(81) as i32 - 40;
        let sign = if self.below(2) == 0 { 1.0 } else { -1.0 };
        sign * significand * 2.0_f32.powi(exp)
    }
}

/// Asserts that `matrix` filled `out` exactly as `pair` would, cell by cell.
fn check<T, R: PartialEq + std::fmt::Debug + Copy>(
    what: &str,
    (a, b, dim): (&[T], &[T], usize),
    matrix: impl Fn(&[T], &[T], usize, &mut [R]),
    pair: impl Fn(&[T], &[T]) -> R,
    bits: impl Fn(R) -> u64,
    fill: R,
) {
    let (m, n) = (a.len() / dim, b.len() / dim);
    let mut out = vec![fill; m * n];
    matrix(a, b, dim, &mut out);
    for i in 0..m {
        for j in 0..n {
            let want = pair(&a[i * dim..][..dim], &b[j * dim..][..dim]);
            let got = out[i * n + j];
            assert!(
                bits(got) == bits(want),
                "{what} m={m} n={n} dim={dim} cell ({i}, {j}): got {got:?}, pairwise {want:?}"
            );
        }
    }
}

fn check_all(k: &Kernels, rng: &mut Rng, m: usize, n: usize, dim: usize) {
    let name = k.name();
    let a32: Vec<f32> = (0..m * dim).map(|_| rng.f32()).collect();
    let b32: Vec<f32> = (0..n * dim).map(|_| rng.f32()).collect();
    // Rust leaves the sign and payload of a NaN result unspecified (Miri
    // randomises them), so any NaN counts as the same value.
    let f32_bits = |x: f32| {
        if x.is_nan() {
            u64::MAX
        } else {
            x.to_bits() as u64
        }
    };
    let shape = (&a32[..], &b32[..], dim);
    check(
        &format!("{name} dot_f32"),
        shape,
        |a, b, d, o| k.dot_f32_matrix(a, b, d, o),
        |a, b| k.dot_f32(a, b),
        f32_bits,
        0.0,
    );
    check(
        &format!("{name} l2sq_f32"),
        shape,
        |a, b, d, o| k.l2sq_f32_matrix(a, b, d, o),
        |a, b| k.l2sq_f32(a, b),
        f32_bits,
        0.0,
    );
    check(
        &format!("{name} cosine_f32"),
        shape,
        |a, b, d, o| k.cosine_f32_matrix(a, b, d, o),
        |a, b| k.cosine_f32(a, b),
        f32_bits,
        0.0,
    );
    let f64_bits = |x: f64| if x.is_nan() { u64::MAX } else { x.to_bits() };
    let a_wide: Vec<f32> = (0..m * dim).map(|_| rng.f32_wide()).collect();
    let b_wide: Vec<f32> = (0..n * dim).map(|_| rng.f32_wide()).collect();
    let shape = (&a_wide[..], &b_wide[..], dim);
    check(
        &format!("{name} dot_f32_f64"),
        shape,
        |a, b, d, o| k.dot_f32_f64_matrix(a, b, d, o),
        |a, b| k.dot_f32_f64(a, b),
        f64_bits,
        0.0,
    );
    check(
        &format!("{name} l2sq_f32_f64"),
        shape,
        |a, b, d, o| k.l2sq_f32_f64_matrix(a, b, d, o),
        |a, b| k.l2sq_f32_f64(a, b),
        f64_bits,
        0.0,
    );
    check(
        &format!("{name} cosine_f32_f64"),
        shape,
        |a, b, d, o| k.cosine_f32_f64_matrix(a, b, d, o),
        |a, b| k.cosine_f32_f64(a, b),
        f64_bits,
        0.0,
    );

    let a16: Vec<f16> = a32.iter().map(|&x| f16_from_f32(x)).collect();
    let b16: Vec<f16> = b32.iter().map(|&x| f16_from_f32(x)).collect();
    let shape = (&a16[..], &b16[..], dim);
    check(
        &format!("{name} dot_f16"),
        shape,
        |a, b, d, o| k.dot_f16_matrix(a, b, d, o),
        |a, b| k.dot_f16(a, b),
        f32_bits,
        0.0,
    );
    check(
        &format!("{name} l2sq_f16"),
        shape,
        |a, b, d, o| k.l2sq_f16_matrix(a, b, d, o),
        |a, b| k.l2sq_f16(a, b),
        f32_bits,
        0.0,
    );
    check(
        &format!("{name} cosine_f16"),
        shape,
        |a, b, d, o| k.cosine_f16_matrix(a, b, d, o),
        |a, b| k.cosine_f16(a, b),
        f32_bits,
        0.0,
    );

    let abf: Vec<bf16> = a32.iter().map(|&x| bf16::from_f32(x)).collect();
    let bbf: Vec<bf16> = b32.iter().map(|&x| bf16::from_f32(x)).collect();
    let shape = (&abf[..], &bbf[..], dim);
    check(
        &format!("{name} dot_bf16"),
        shape,
        |a, b, d, o| k.dot_bf16_matrix(a, b, d, o),
        |a, b| k.dot_bf16(a, b),
        f32_bits,
        0.0,
    );
    check(
        &format!("{name} l2sq_bf16"),
        shape,
        |a, b, d, o| k.l2sq_bf16_matrix(a, b, d, o),
        |a, b| k.l2sq_bf16(a, b),
        f32_bits,
        0.0,
    );
    check(
        &format!("{name} cosine_bf16"),
        shape,
        |a, b, d, o| k.cosine_bf16_matrix(a, b, d, o),
        |a, b| k.cosine_bf16(a, b),
        f32_bits,
        0.0,
    );

    let a8: Vec<i8> = (0..m * dim).map(|_| rng.next() as i8).collect();
    let b8: Vec<i8> = (0..n * dim).map(|_| rng.next() as i8).collect();
    let shape = (&a8[..], &b8[..], dim);
    check(
        &format!("{name} dot_i8"),
        shape,
        |a, b, d, o| k.dot_i8_matrix(a, b, d, o),
        |a, b| k.dot_i8(a, b),
        |x| x as u64,
        0,
    );
    check(
        &format!("{name} l2sq_i8"),
        shape,
        |a, b, d, o| k.l2sq_i8_matrix(a, b, d, o),
        |a, b| k.l2sq_i8(a, b),
        |x| x,
        0,
    );
    check(
        &format!("{name} cosine_i8"),
        shape,
        |a, b, d, o| k.cosine_i8_matrix(a, b, d, o),
        |a, b| k.cosine_i8(a, b),
        f32_bits,
        0.0,
    );

    let au: Vec<u8> = (0..m * dim).map(|_| rng.next() as u8).collect();
    let bu: Vec<u8> = (0..n * dim).map(|_| rng.next() as u8).collect();
    let shape = (&au[..], &bu[..], dim);
    check(
        &format!("{name} hamming_bits"),
        shape,
        |a, b, d, o| k.hamming_bits_matrix(a, b, d, o),
        |a, b| k.hamming_bits(a, b),
        |x| x,
        0,
    );
}

#[test]
fn matrix_matches_pairwise_bit_for_bit() {
    let cases = if cfg!(miri) { 6 } else { 300 };
    for k in Kernels::available() {
        let mut rng = Rng(0x0BAD_5EED_1234_5678);
        for _ in 0..cases {
            let m = rng.below(6) as usize;
            let n = rng.below(14) as usize;
            let dim = match rng.below(8) {
                0 => [256, 257, 768, 1023][rng.below(4) as usize],
                _ => 1 + rng.below(if cfg!(miri) { 40 } else { 90 }) as usize,
            };
            check_all(k, &mut rng, m, n, dim);
        }
    }
}

/// Shapes where `b` spans several cache blocks: one row per block slot with
/// `dim = 1`, and rows so long that a block holds only four of them.
#[test]
#[cfg_attr(miri, ignore = "large shapes")]
fn matrix_crosses_cache_blocks() {
    for k in Kernels::available() {
        let mut rng = Rng(0xC0FF_EE00_DEAD_BEEF);
        check_all(k, &mut rng, 2, 49_160, 1);
        check_all(k, &mut rng, 3, 9, 60_001);
    }
}

#[test]
fn matrix_empty_shapes() {
    let k = Kernels::best();
    let mut out: [f32; 0] = [];
    k.dot_f32_matrix(&[], &[1.0, 2.0], 2, &mut out);
    k.dot_f32_matrix(&[1.0, 2.0], &[], 2, &mut out);
    let mut out = [7.0_f32; 1];
    k.cosine_f32_matrix(&[0.0; 3], &[0.0; 3], 3, &mut out);
    assert_eq!(out, [0.0]);
}

#[test]
#[should_panic(expected = "dim must be positive")]
fn matrix_rejects_zero_dim() {
    Kernels::best().dot_f32_matrix(&[], &[], 0, &mut []);
}

#[test]
#[should_panic(expected = "multiples of dim")]
fn matrix_rejects_ragged_input() {
    Kernels::best().dot_f32_matrix(&[1.0; 5], &[1.0; 4], 2, &mut [0.0; 4]);
}

#[test]
#[should_panic(expected = "one result per pair")]
fn matrix_rejects_wrong_output_length() {
    Kernels::best().l2sq_i8_matrix(&[1; 4], &[1; 6], 2, &mut [0; 5]);
}
