//! Times every backend this CPU can run against each other, kernel by kernel,
//! for single pairs and for the all-pairs form.
//!
//! The backends are not timed one after another: each of the rounds runs
//! every backend once for about 10 ms, in an order that rotates, and the
//! table gives the median round. A change in background load then reaches
//! all backends alike. Single thread; throughput in Gelem/s (multiply-adds
//! per second; bytes per second for Hamming).
//!
//! ```text
//! cargo run --release --example backends [rounds] [--no-scalar]
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use neondist::{Kernels, bf16, f16};

const DIM: usize = 768;
const PAIR_DIMS: [usize; 2] = [768, 1536];
const SHAPES: [(usize, usize); 3] = [(1, 1000), (1, 20_000), (32, 4096)];
const SLICE: Duration = Duration::from_millis(10);

fn reals(len: usize, mut seed: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// Median seconds per call of each candidate, over `rounds` interleaved rounds.
fn race(rounds: usize, cands: &mut [Box<dyn FnMut() + '_>]) -> Vec<f64> {
    let reps: Vec<usize> = cands
        .iter_mut()
        .map(|f| {
            let start = Instant::now();
            let mut n = 0;
            while start.elapsed() < SLICE {
                f();
                n += 1;
            }
            n.max(1)
        })
        .collect();
    let mut times = vec![Vec::with_capacity(rounds); cands.len()];
    for round in 0..rounds {
        for k in 0..cands.len() {
            let c = (k + round) % cands.len();
            let start = Instant::now();
            for _ in 0..reps[c] {
                cands[c]();
            }
            times[c].push(start.elapsed().as_secs_f64() / reps[c] as f64);
        }
    }
    times
        .iter_mut()
        .map(|t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        })
        .collect()
}

fn row(case: &str, elements: usize, secs: &[f64]) {
    print!("{case:<28}");
    for s in secs {
        print!(" {:>13.2}", elements as f64 / s / 1e9);
    }
    println!();
}

/// One pairwise kernel and its all-pairs form, on every backend.
macro_rules! kernel {
    ($ks:expr, $rounds:expr, $name:literal, $make:expr, $pair:ident, $matrix:ident, $zero:expr) => {{
        let ks: &[&Kernels] = $ks;
        for dim in PAIR_DIMS {
            let (a, b) = ($make(dim, 1), $make(dim, 2));
            let mut cands: Vec<Box<dyn FnMut() + '_>> = ks
                .iter()
                .map(|k| {
                    let (a, b) = (&a, &b);
                    Box::new(move || {
                        black_box(k.$pair(black_box(a), black_box(b)));
                    }) as Box<dyn FnMut() + '_>
                })
                .collect();
            row(
                &format!("{} pair {dim}", $name),
                dim,
                &race($rounds, &mut cands),
            );
        }
        for (m, n) in SHAPES {
            let (a, b) = ($make(m * DIM, 1), $make(n * DIM, 2));
            let mut outs: Vec<Vec<_>> = ks.iter().map(|_| vec![$zero; m * n]).collect();
            let mut cands: Vec<Box<dyn FnMut() + '_>> = ks
                .iter()
                .zip(&mut outs)
                .map(|(k, out)| {
                    let (a, b) = (&a, &b);
                    Box::new(move || k.$matrix(black_box(a), black_box(b), DIM, out))
                        as Box<dyn FnMut() + '_>
                })
                .collect();
            row(
                &format!("{} {m}x{n}x{DIM}", $name),
                m * n * DIM,
                &race($rounds, &mut cands),
            );
        }
    }};
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rounds = args.iter().find_map(|a| a.parse().ok()).unwrap_or(25);
    let mut ks = Kernels::available();
    if args.iter().any(|a| a == "--no-scalar") {
        ks.retain(|k| k.name() != "scalar");
    }
    let load = || {
        std::process::Command::new("uptime")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    };
    println!("{rounds} rounds; load before: {}", load());
    print!("{:<28}", "Gelem/s, median");
    for k in &ks {
        print!(" {:>13}", k.name());
    }
    println!();

    let f32s = |n, s| reals(n, s);
    let f16s = |n, s| {
        reals(n, s)
            .into_iter()
            .map(f16::from_f32)
            .collect::<Vec<_>>()
    };
    let bf16s = |n, s| {
        reals(n, s)
            .into_iter()
            .map(bf16::from_f32)
            .collect::<Vec<_>>()
    };
    let i8s = |n, s| {
        reals(n, s)
            .into_iter()
            .map(|x| (x * 127.0) as i8)
            .collect::<Vec<_>>()
    };
    let u8s = |n, s| {
        reals(n, s)
            .into_iter()
            .map(|x| (x * 127.0) as i8 as u8)
            .collect::<Vec<_>>()
    };

    kernel!(
        &ks,
        rounds,
        "f32-dot",
        f32s,
        dot_f32,
        dot_f32_matrix,
        0.0_f32
    );
    kernel!(
        &ks,
        rounds,
        "f32-cosine",
        f32s,
        cosine_f32,
        cosine_f32_matrix,
        0.0_f32
    );
    kernel!(
        &ks,
        rounds,
        "f16-dot",
        f16s,
        dot_f16,
        dot_f16_matrix,
        0.0_f32
    );
    kernel!(
        &ks,
        rounds,
        "f16-cosine",
        f16s,
        cosine_f16,
        cosine_f16_matrix,
        0.0_f32
    );
    kernel!(
        &ks,
        rounds,
        "bf16-dot",
        bf16s,
        dot_bf16,
        dot_bf16_matrix,
        0.0_f32
    );
    kernel!(&ks, rounds, "i8-dot", i8s, dot_i8, dot_i8_matrix, 0_i64);
    kernel!(
        &ks,
        rounds,
        "bits-hamming",
        u8s,
        hamming_bits,
        hamming_bits_matrix,
        0_u64
    );
    println!("load after: {}", load());
}
