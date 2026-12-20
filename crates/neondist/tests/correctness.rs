//! Every kernel of every backend this CPU can run, checked against an `f64`
//! / `i64` reference.
//!
//! Two kinds of float data are used:
//! * small integers in [-8, 8]: every product and partial sum is exactly
//!   representable in f32 for the lengths tested, so results must match the
//!   reference exactly, which catches any dropped or doubled element;
//! * uniform reals in [-1, 1): results must match within a rounding bound.
//!
//! Under Miri (run it with an x86-64 target, see the README) the lengths are
//! shorter and only the longest vectors that cross a lane flush are kept.

mod oracle;

use neondist::{Kernels, bf16, f16};
use oracle::{f16_from_f32, f16_to_f64};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn real(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0
    }
    fn small_int(&mut self) -> f32 {
        ((self.next() >> 40) % 17) as f32 - 8.0
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 56) as u8
    }
}

fn lengths() -> Box<dyn Iterator<Item = usize>> {
    if cfg!(miri) {
        Box::new((0..=40).chain([127, 128, 129, 257]))
    } else {
        Box::new((0..=70).chain([127, 128, 129, 255, 256, 257, 768, 1000, 1536, 4099]))
    }
}

/// Extra long lengths, skipped under Miri where they take minutes each.
fn long(lengths: &'static [usize]) -> &'static [usize] {
    if cfg!(miri) { &[] } else { lengths }
}

fn backends() -> Vec<&'static Kernels> {
    let all = Kernels::available();
    eprintln!(
        "backends under test: {:?}",
        all.iter().map(|k| k.name()).collect::<Vec<_>>()
    );
    all
}

struct Ref {
    dot: f64,
    l2sq: f64,
    cos: f64,
    abs_dot: f64,
}

fn reference(a: &[f64], b: &[f64]) -> Ref {
    let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let l2sq = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>();
    let aa = a.iter().map(|x| x * x).sum::<f64>();
    let bb = b.iter().map(|x| x * x).sum::<f64>();
    let cos = if aa == 0.0 && bb == 0.0 {
        0.0
    } else if aa == 0.0 || bb == 0.0 {
        1.0
    } else {
        (1.0 - dot / (aa.sqrt() * bb.sqrt())).clamp(0.0, 2.0)
    };
    let abs_dot = a.iter().zip(b).map(|(x, y)| (x * y).abs()).sum::<f64>();
    Ref {
        dot,
        l2sq,
        cos,
        abs_dot,
    }
}

/// Runs `check` on f32, f16 and bf16 copies of the same data.
macro_rules! check_float_kernels {
    ($k:expr, $a:expr, $b:expr, $exact:expr) => {{
        let k = $k;
        let (a32, b32): (&[f32], &[f32]) = (&$a, &$b);
        let a16: Vec<f16> = a32.iter().map(|&x| f16_from_f32(x)).collect();
        let b16: Vec<f16> = b32.iter().map(|&x| f16_from_f32(x)).collect();
        let ab: Vec<bf16> = a32.iter().map(|&x| bf16::from_f32(x)).collect();
        let bb: Vec<bf16> = b32.iter().map(|&x| bf16::from_f32(x)).collect();

        let cases: [(&str, Vec<f64>, Vec<f64>, [f32; 3]); 3] = [
            (
                "f32",
                a32.iter().map(|&x| x as f64).collect(),
                b32.iter().map(|&x| x as f64).collect(),
                [
                    k.dot_f32(a32, b32),
                    k.l2sq_f32(a32, b32),
                    k.cosine_f32(a32, b32),
                ],
            ),
            (
                "f16",
                a16.iter().map(|&x| f16_to_f64(x)).collect(),
                b16.iter().map(|&x| f16_to_f64(x)).collect(),
                [
                    k.dot_f16(&a16, &b16),
                    k.l2sq_f16(&a16, &b16),
                    k.cosine_f16(&a16, &b16),
                ],
            ),
            (
                "bf16",
                ab.iter().map(|x| x.to_f64()).collect(),
                bb.iter().map(|x| x.to_f64()).collect(),
                [
                    k.dot_bf16(&ab, &bb),
                    k.l2sq_bf16(&ab, &bb),
                    k.cosine_bf16(&ab, &bb),
                ],
            ),
        ];

        for (ty, ra, rb, [dot, l2sq, cos]) in cases {
            let r = reference(&ra, &rb);
            let n = ra.len();
            let ctx = format!("backend={} type={ty} n={n}", k.name());
            if $exact {
                assert_eq!(dot as f64, r.dot, "dot {ctx}");
                assert_eq!(l2sq as f64, r.l2sq, "l2sq {ctx}");
                assert!(
                    (cos as f64 - r.cos).abs() <= 1e-6,
                    "cosine {ctx}: {cos} vs {}",
                    r.cos
                );
            } else {
                let eps = f32::EPSILON as f64 * (n + 4) as f64;
                let l2_abs = r.l2sq; // all terms are non-negative
                assert!(
                    (dot as f64 - r.dot).abs() <= eps * r.abs_dot + 1e-30,
                    "dot {ctx}: {dot} vs {}",
                    r.dot
                );
                assert!(
                    (l2sq as f64 - r.l2sq).abs() <= eps * l2_abs + 1e-30,
                    "l2sq {ctx}: {l2sq} vs {}",
                    r.l2sq
                );
                assert!(
                    (cos as f64 - r.cos).abs() <= 4.0 * eps + 1e-6,
                    "cosine {ctx}: {cos} vs {}",
                    r.cos
                );
            }
        }
    }};
}

#[test]
fn float_kernels_exact_on_integer_data() {
    for k in backends() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for n in lengths() {
            let a: Vec<f32> = (0..n).map(|_| rng.small_int()).collect();
            let b: Vec<f32> = (0..n).map(|_| rng.small_int()).collect();
            check_float_kernels!(k, a, b, true);
        }
    }
}

#[test]
fn float_kernels_close_on_real_data() {
    for k in backends() {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        for n in lengths() {
            let a: Vec<f32> = (0..n).map(|_| rng.real()).collect();
            let b: Vec<f32> = (0..n).map(|_| rng.real()).collect();
            check_float_kernels!(k, a, b, false);
        }
    }
}

#[test]
fn f64_accumulation_exact_on_integer_data_and_cancellation() {
    for k in backends() {
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        for n in lengths() {
            let a: Vec<f32> = (0..n).map(|_| rng.small_int()).collect();
            let b: Vec<f32> = (0..n).map(|_| rng.small_int()).collect();
            let dot: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
            // Not `powi`: Miri deliberately adds error to it.
            let l2: f64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| (x as f64 - y as f64) * (x as f64 - y as f64))
                .sum();
            assert_eq!(k.dot_f32_f64(&a, &b), dot, "{} dot n={n}", k.name());
            assert_eq!(k.l2sq_f32_f64(&a, &b), l2, "{} l2sq n={n}", k.name());
            // The three sums are exact, so the cosine is the same formula on
            // the same numbers: equal bits.
            let norm = |v: &[f32]| v.iter().map(|&x| x as f64 * x as f64).sum::<f64>();
            let (aa, bb) = (norm(&a), norm(&b));
            let cos = if aa == 0.0 && bb == 0.0 {
                0.0
            } else if aa == 0.0 || bb == 0.0 {
                1.0
            } else {
                (1.0 - dot / (aa.sqrt() * bb.sqrt())).clamp(0.0, 2.0)
            };
            let got = k.cosine_f32_f64(&a, &b);
            assert_eq!(
                got.to_bits(),
                cos.to_bits(),
                "{} cosine n={n}: {got} vs {cos}",
                k.name()
            );
        }
        // The f32 kernels lose the small terms next to 1e8 (f32 spacing there
        // is 8); every partial sum here is exact in f64. Each position of the
        // small terms is tried, to cross every lane and the tail.
        for n in [3, 9, 17, 33, 65] {
            for pos in 0..n - 2 {
                let mut a = vec![0.0_f32; n];
                a[pos] = 1e8;
                a[pos + 1] = 1.0;
                a[pos + 2] = -1e8;
                let ones = vec![1.0_f32; n];
                assert_eq!(
                    k.dot_f32_f64(&a, &ones),
                    1.0,
                    "{} n={n} pos={pos}",
                    k.name()
                );
            }
        }
        // A million positive terms: any order of f64 additions stays within
        // n * 2^-53 (about 1.2e-10) of the sum, relative.
        for &n in long(&[1 << 20]) {
            let a: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32 * 0.125).collect();
            let want: f64 = a.iter().map(|&x| x as f64 * x as f64).sum();
            let got = k.dot_f32_f64(&a, &a);
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "{} n={n}: {got} vs {want}",
                k.name()
            );
        }
    }
}

#[test]
fn every_position_is_counted() {
    // A single non-zero element at each position: catches tail and unroll bugs.
    for k in backends() {
        for n in [1, 3, 5, 15, 17, 31, 33, 63, 65] {
            for pos in 0..n {
                let mut a = vec![0.0_f32; n];
                let b = vec![1.0_f32; n];
                a[pos] = 2.0;
                assert_eq!(k.dot_f32(&a, &b), 2.0, "{} n={n} pos={pos}", k.name());
                let mut ai = vec![0_i8; n];
                ai[pos] = -3;
                assert_eq!(
                    k.dot_i8(&ai, &vec![5_i8; n]),
                    -15,
                    "{} n={n} pos={pos}",
                    k.name()
                );
                let mut bits = vec![0_u8; n];
                bits[pos] = 0b1010_0001;
                assert_eq!(
                    k.hamming_bits(&bits, &vec![0_u8; n]),
                    3,
                    "{} n={n} pos={pos}",
                    k.name()
                );
            }
        }
    }
}

#[test]
fn i8_kernels_exact() {
    for k in backends() {
        let mut rng = Rng(0xA076_1D64_78BD_642F);
        for n in lengths().chain(long(&[70_000]).iter().copied()) {
            let a: Vec<i8> = (0..n).map(|_| rng.byte() as i8).collect();
            let b: Vec<i8> = (0..n).map(|_| rng.byte() as i8).collect();
            let dot: i64 = a.iter().zip(&b).map(|(&x, &y)| x as i64 * y as i64).sum();
            let l2: u64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| ((x as i64 - y as i64).pow(2)) as u64)
                .sum();
            let ra: Vec<f64> = a.iter().map(|&x| x as f64).collect();
            let rb: Vec<f64> = b.iter().map(|&x| x as f64).collect();
            let ctx = format!("backend={} n={n}", k.name());
            assert_eq!(k.dot_i8(&a, &b), dot, "dot {ctx}");
            assert_eq!(k.l2sq_i8(&a, &b), l2, "l2sq {ctx}");
            let cos = k.cosine_i8(&a, &b) as f64;
            assert!(
                (cos - reference(&ra, &rb).cos).abs() <= 1e-6,
                "cosine {ctx}"
            );
        }
    }
}

#[test]
fn i8_kernels_do_not_overflow() {
    // Extreme values over lengths that overflow any 32-bit accumulator.
    let n = 200_003;
    let lo = vec![-128_i8; n];
    let hi = vec![127_i8; n];
    for k in backends() {
        assert_eq!(k.dot_i8(&lo, &lo), n as i64 * 16_384, "{}", k.name());
        assert_eq!(k.dot_i8(&lo, &hi), -(n as i64) * 16_256, "{}", k.name());
        assert_eq!(k.l2sq_i8(&lo, &hi), n as u64 * 65_025, "{}", k.name());
        assert!(k.cosine_i8(&lo, &lo) <= 1e-6, "{}", k.name());
        assert!((k.cosine_i8(&lo, &hi) - 2.0).abs() <= 1e-6, "{}", k.name());
    }
}

#[test]
fn hamming_exact() {
    for k in backends() {
        let mut rng = Rng(0xE703_7ED1_A0B4_28DB);
        for n in lengths().chain(long(&[40_000]).iter().copied()) {
            let a: Vec<u8> = (0..n).map(|_| rng.byte()).collect();
            let b: Vec<u8> = (0..n).map(|_| rng.byte()).collect();
            let want: u64 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x ^ y).count_ones() as u64)
                .sum();
            assert_eq!(k.hamming_bits(&a, &b), want, "backend={} n={n}", k.name());
        }
        let n = 100_003;
        assert_eq!(
            k.hamming_bits(&vec![0xFF; n], &vec![0; n]),
            8 * n as u64,
            "{}",
            k.name()
        );
    }
}

#[test]
fn edge_cases() {
    for k in backends() {
        let e: [f32; 0] = [];
        assert_eq!(k.dot_f32(&e, &e), 0.0);
        assert_eq!(k.l2sq_f32(&e, &e), 0.0);
        assert_eq!(k.cosine_f32(&e, &e), 0.0);
        assert_eq!(k.dot_i8(&[], &[]), 0);
        assert_eq!(k.hamming_bits(&[], &[]), 0);

        let z = [0.0_f32; 37];
        let one = [1.0_f32; 37];
        assert_eq!(k.cosine_f32(&z, &z), 0.0, "both zero");
        assert_eq!(k.cosine_f32(&z, &one), 1.0, "one zero");
        assert!(k.cosine_f32(&one, &one) <= 1e-6, "identical");

        let mut nan = [1.0_f32; 37];
        nan[36] = f32::NAN;
        assert!(k.dot_f32(&nan, &one).is_nan(), "{} dot NaN", k.name());
        assert!(k.cosine_f32(&nan, &one).is_nan(), "{} cosine NaN", k.name());
        // NaN wins over the zero-norm rules, also when a norm underflows to zero.
        assert!(k.cosine_f32(&nan, &z).is_nan(), "{} NaN vs zero", k.name());
        assert!(
            k.cosine_f32(&[f32::NAN], &[1e-30]).is_nan(),
            "{} NaN vs underflowing norm",
            k.name()
        );
        let nan16 = [f16::NAN; 3];
        let zero16 = [f16::ZERO; 3];
        assert!(k.cosine_f16(&nan16, &zero16).is_nan(), "{}", k.name());

        // Sums of zero products are +0 on every backend, in both accumulators.
        for n in [0, 1, 5, 17] {
            let neg = vec![-0.0_f32; n];
            let one = vec![1.0_f32; n];
            let what = format!("{} n={n}", k.name());
            assert_eq!(k.dot_f32(&neg, &one).to_bits(), 0, "{what}");
            assert_eq!(k.dot_f32_f64(&neg, &one).to_bits(), 0, "{what}");
            assert_eq!(k.l2sq_f32_f64(&neg, &neg).to_bits(), 0, "{what}");
            assert_eq!(k.cosine_f32_f64(&neg, &neg).to_bits(), 0, "{what}");
        }
        assert!(k.dot_f32_f64(&nan, &one).is_nan(), "{} dot NaN", k.name());
        assert!(
            k.cosine_f32_f64(&nan, &z).is_nan(),
            "{} NaN vs zero",
            k.name()
        );
        assert_eq!(k.cosine_f32_f64(&z, &one), 1.0, "{} one zero", k.name());
        let inf = [f32::INFINITY; 3];
        assert_eq!(
            k.dot_f32_f64(&inf, &[1.0; 3]),
            f64::INFINITY,
            "{}",
            k.name()
        );
        assert!(
            k.dot_f32_f64(&inf, &[1.0, -1.0, 1.0]).is_nan(),
            "{}",
            k.name()
        );
    }
}

#[test]
#[should_panic(expected = "slices differ in length")]
fn length_mismatch_panics() {
    neondist::dot_f32(&[1.0, 2.0], &[1.0]);
}

#[test]
fn best_is_available_and_fastest() {
    let all = Kernels::available();
    assert_eq!(all[0].name(), "scalar");
    if std::env::var_os("NEONDIST_BACKEND").is_none() {
        assert_eq!(Kernels::best().name(), all.last().unwrap().name());
    }
    assert!(Kernels::by_name("SCALAR").is_some());
    assert!(Kernels::by_name("no-such-backend").is_none());
}

/// CI sets `NEONDIST_REQUIRE_BACKEND` (e.g. `avx2`, `neon-dotprod`) so that a
/// runner without the expected SIMD backend fails instead of silently testing
/// only the scalar code.
#[test]
fn required_backend_is_present() {
    if let Ok(want) = std::env::var("NEONDIST_REQUIRE_BACKEND") {
        let names: Vec<_> = Kernels::available().iter().map(|k| k.name()).collect();
        assert!(
            Kernels::by_name(&want).is_some(),
            "expected backend {want}, have {names:?}"
        );
    }
}
