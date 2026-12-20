//! Rounding error of neondist and NumKong dot products against an exact reference.
//!
//! cargo run --release -p neondist-compare --example accuracy
//!
//! Every product of two f32 (or f16, bf16) values is exact in f64, and the
//! reference sums those products with Neumaier's compensated summation, so its
//! own error is far below anything printed here. The error is reported in units
//! of f32 epsilon (2^-23) relative to sum(|a_i * b_i|), the usual condition
//! scale for a dot product; plain relative error |got - ref| / |ref| is also
//! shown for the positive data, where the two coincide.

use neondist::{Kernels, bf16, f16};
use numkong::{Dot, Euclidean};

const EPS: f64 = f32::EPSILON as f64;
const SIZES: [usize; 4] = [128, 1536, 1 << 16, 1 << 20];
const TRIALS: u64 = 20;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1_u64 << 24) as f32
    }
}

/// Exact products summed in f64 with Neumaier compensation, plus sum(|p|).
fn reference(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut s, mut c, mut abs) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let p = x * y;
        abs += p.abs();
        let t = s + p;
        c += if s.abs() >= p.abs() {
            (s - t) + p
        } else {
            (p - t) + s
        };
        s = t;
    }
    (s + c, abs)
}

/// What a plain loop computes: products and sum in f32, in order.
fn naive_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0_f32;
    for (&x, &y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

#[derive(Default)]
struct Worst {
    scaled: f64,
    relative: f64,
}
impl Worst {
    fn add(&mut self, got: f64, exact: f64, abs: f64) {
        let err = (got - exact).abs();
        self.scaled = self.scaled.max(err / abs / EPS);
        if exact != 0.0 {
            self.relative = self.relative.max(err / exact.abs());
        }
    }
}

fn float_table(positive: bool) {
    let k = Kernels::best();
    println!(
        "\n## f32 dot, {} data, worst of {TRIALS} trials",
        if positive {
            "positive [0, 1)"
        } else {
            "mixed-sign [-1, 1)"
        }
    );
    println!(
        "error in f32 eps relative to sum|a*b|{}",
        if positive {
            "; relative error in brackets"
        } else {
            ""
        }
    );
    println!(
        "{:>9} | {:>22} | {:>22} | {:>22} | {:>22}",
        "n",
        format!("neondist-{}", k.name()),
        "neondist f64 sum",
        "numkong",
        "plain f32 loop"
    );
    for n in SIZES {
        let (mut ours, mut wide, mut theirs, mut naive) = (
            Worst::default(),
            Worst::default(),
            Worst::default(),
            Worst::default(),
        );
        for t in 0..TRIALS {
            let mut r = Rng(0x9e37_79b9 ^ (n as u64) ^ (t << 32));
            let draw = |r: &mut Rng| {
                let u = r.next();
                if positive { u } else { 2.0 * u - 1.0 }
            };
            let a: Vec<f32> = (0..n).map(|_| draw(&mut r)).collect();
            let b: Vec<f32> = (0..n).map(|_| draw(&mut r)).collect();
            let a64: Vec<f64> = a.iter().map(|&x| x as f64).collect();
            let b64: Vec<f64> = b.iter().map(|&x| x as f64).collect();
            let (exact, abs) = reference(&a64, &b64);
            ours.add(k.dot_f32(&a, &b) as f64, exact, abs);
            wide.add(k.dot_f32_f64(&a, &b), exact, abs);
            theirs.add(<f32 as Dot>::dot(&a, &b).unwrap(), exact, abs);
            naive.add(naive_f32(&a, &b) as f64, exact, abs);
        }
        let cell = |w: &Worst| {
            if positive {
                format!("{:8.3} [{:8.1e}]", w.scaled, w.relative)
            } else {
                format!("{:8.3}", w.scaled)
            }
        };
        println!(
            "{n:>9} | {:>22} | {:>22} | {:>22} | {:>22}",
            cell(&ours),
            cell(&wide),
            cell(&theirs),
            cell(&naive)
        );
    }
}

fn half_table() {
    let k = Kernels::best();
    println!("\n## f16 and bf16 dot, mixed-sign data, worst of {TRIALS} trials");
    println!(
        "error in f32 eps relative to sum|a*b| (inputs are exact half values; only accumulation error counts)"
    );
    println!(
        "{:>9} | {:>14} | {:>14} | {:>14} | {:>14}",
        "n", "neondist f16", "numkong f16", "neondist bf16", "numkong bf16"
    );
    for n in SIZES {
        let mut w = [0.0_f64; 4];
        for t in 0..TRIALS {
            let mut r = Rng(0x51ed_270b ^ (n as u64) ^ (t << 32));
            let a: Vec<f32> = (0..n).map(|_| 2.0 * r.next() - 1.0).collect();
            let b: Vec<f32> = (0..n).map(|_| 2.0 * r.next() - 1.0).collect();
            let (ah, bh): (Vec<f16>, Vec<f16>) = (
                a.iter().map(|&x| f16::from_f32(x)).collect(),
                b.iter().map(|&x| f16::from_f32(x)).collect(),
            );
            let (ab, bb): (Vec<bf16>, Vec<bf16>) = (
                a.iter().map(|&x| bf16::from_f32(x)).collect(),
                b.iter().map(|&x| bf16::from_f32(x)).collect(),
            );
            let nk_h = |v: &[f16]| {
                v.iter()
                    .map(|x| numkong::f16(x.to_bits()))
                    .collect::<Vec<_>>()
            };
            let nk_b = |v: &[bf16]| {
                v.iter()
                    .map(|x| numkong::bf16(x.to_bits()))
                    .collect::<Vec<_>>()
            };

            let (eh, sh) = reference(
                &ah.iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
                &bh.iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
            );
            let (eb, sb) = reference(
                &ab.iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
                &bb.iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
            );
            let got = [
                (k.dot_f16(&ah, &bh) as f64, eh, sh),
                (
                    <numkong::f16 as Dot>::dot(&nk_h(&ah), &nk_h(&bh)).unwrap() as f64,
                    eh,
                    sh,
                ),
                (k.dot_bf16(&ab, &bb) as f64, eb, sb),
                (
                    <numkong::bf16 as Dot>::dot(&nk_b(&ab), &nk_b(&bb)).unwrap() as f64,
                    eb,
                    sb,
                ),
            ];
            for (i, (g, e, s)) in got.iter().enumerate() {
                w[i] = w[i].max((g - e).abs() / s / EPS);
            }
        }
        println!(
            "{n:>9} | {:>14.3} | {:>14.3} | {:>14.3} | {:>14.3}",
            w[0], w[1], w[2], w[3]
        );
    }
}

fn integer_limits() {
    let k = Kernels::best();
    println!("\n## i8 on long vectors of extreme values (a = -128, b = 127)");
    println!(
        "{:>9} | {:>16} | {:>16} | {:>16} | {:>16} | {:>16}",
        "n", "exact dot", "neondist dot", "numkong dot", "neondist l2sq", "numkong l2sq"
    );
    for n in [1536_usize, 65_536, 133_000, 200_003] {
        let a = vec![-128_i8; n];
        let b = vec![127_i8; n];
        let exact_dot = -128_i64 * 127 * n as i64;
        let exact_l2 = 255_u64 * 255 * n as u64;
        let ours_dot = k.dot_i8(&a, &b);
        let ours_l2 = k.l2sq_i8(&a, &b);
        let nk_dot = <i8 as Dot>::dot(&a, &b).unwrap();
        let nk_l2 = <i8 as Euclidean>::sqeuclidean(&a, &b).unwrap();
        let mark = |ok: bool| if ok { "" } else { " (wrong)" };
        println!(
            "{n:>9} | {exact_dot:>16} | {:>16} | {:>16} | {:>16} | {:>16}",
            format!("{ours_dot}{}", mark(ours_dot == exact_dot)),
            format!("{nk_dot}{}", mark(nk_dot as i64 == exact_dot)),
            format!("{ours_l2}{}", mark(ours_l2 == exact_l2)),
            format!("{nk_l2}{}", mark(nk_l2 as u64 == exact_l2)),
        );
    }
}

fn main() {
    numkong::configure_thread();
    let caps = numkong::available();
    let names = [
        (numkong::cap::NEON, "neon"),
        (numkong::cap::NEONHALF, "neonhalf"),
        (numkong::cap::NEONSDOT, "neonsdot"),
        (numkong::cap::NEONFHM, "neonfhm"),
        (numkong::cap::NEONBFDOT, "neonbfdot"),
        (numkong::cap::HASWELL, "haswell"),
        (numkong::cap::SKYLAKE, "skylake"),
        (numkong::cap::ICELAKE, "icelake"),
    ];
    let have: Vec<&str> = names
        .iter()
        .filter(|(bit, _)| caps & bit != 0)
        .map(|(_, n)| *n)
        .collect();
    println!(
        "neondist backend: {}; numkong capabilities: {}; dynamic dispatch: {}",
        Kernels::best().name(),
        have.join(", "),
        numkong::uses_dynamic_dispatch()
    );
    float_table(false);
    float_table(true);
    half_table();
    integer_limits();
}
