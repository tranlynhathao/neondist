//! Interleaved timing of the all-pairs kernels: neondist's `*_matrix`, a loop
//! over neondist's pairwise kernel, and NumKong's packed-matrix kernels.
//!
//! On a machine that is not idle, timing one candidate after another lets a
//! change in background load land on one of them. Here every round runs each
//! candidate once, in an order that rotates, for about 10 ms; the table gives
//! the median of the rounds and the spread between the 25th and 75th
//! percentiles, so the ratios between candidates rest on the same conditions.
//!
//! All candidates run on one thread. NumKong packs `b` once, before timing;
//! its f32 kernels accumulate in f64 and return f64, its Euclidean kernel
//! returns the square root, and its i8 results are 32-bit. Before timing,
//! each case checks that the candidates agree. The `f32-*-f64` cases compare
//! at equal accuracy: neondist's kernels that accumulate f32 in f64, all-pairs
//! and once per pair, against NumKong's pairwise and packed kernels.
//!
//! ```text
//! cargo run --release -p neondist-compare --example matrix_ab [rounds] [floats|wide|integers]
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use neondist::Kernels;
use numkong::{Angular, Angulars, Dot, Dots, Euclidean, Euclideans, Hammings};

const DIM: usize = 768;
const BITS_BYTES: usize = 128;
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

type Candidate<'a> = (&'static str, Box<dyn FnMut() + 'a>);

/// Runs every candidate once per round for about `SLICE`, rotating the order,
/// and prints the median time per call and the interquartile range.
fn race(case: &str, elements: usize, rounds: usize, mut cands: Vec<Candidate<'_>>) {
    let reps: Vec<usize> = cands
        .iter_mut()
        .map(|(_, f)| {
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
            let f = &mut cands[c].1;
            let start = Instant::now();
            for _ in 0..reps[c] {
                f();
            }
            times[c].push(start.elapsed().as_secs_f64() / reps[c] as f64);
        }
    }
    let base = median(&mut times[0].clone());
    for ((name, _), t) in cands.iter().zip(&mut times) {
        let mid = median(t);
        let (q1, q3) = (t[t.len() / 4], t[t.len() * 3 / 4]);
        println!(
            "{case:<28} {name:<20} {:>10.1} us  [{:>8.1} .. {:>8.1}]  {:>6.2} Gelem/s  {:>5.2}x",
            mid * 1e6,
            q1 * 1e6,
            q3 * 1e6,
            elements as f64 / mid / 1e9,
            base / mid
        );
    }
}

fn median(t: &mut [f64]) -> f64 {
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn pack<T: Dots>(b: &[T], n: usize, depth: usize) -> Vec<u8> {
    let mut packed = vec![0_u8; T::dots_packed_size(n, depth)];
    // SAFETY: `b` holds `n * depth` elements, rows `depth * size_of::<T>()`
    // bytes apart, and `packed` has the size NumKong asked for.
    unsafe {
        T::dots_pack(
            b.as_ptr(),
            n,
            depth,
            depth * size_of::<T>(),
            packed.as_mut_ptr(),
        )
    };
    packed
}

/// Calls a NumKong packed kernel with the arguments all of them share.
macro_rules! nk {
    ($f:expr, $a:expr, $packed:expr, $out:expr, $shape:expr) => {{
        let (m, n, depth, row_bytes): (usize, usize, usize, usize) = $shape;
        let out_row_bytes = n * size_of_val(&$out[0]);
        // SAFETY: `a` holds `m` rows of `row_bytes`, `packed` came from
        // `pack` for `n` rows of `depth`, and `out` holds `m * n` results.
        unsafe {
            $f(
                $a.as_ptr(),
                $packed.as_ptr(),
                $out.as_mut_ptr(),
                m,
                n,
                depth,
                row_bytes,
                out_row_bytes,
            )
        }
    }};
}

fn assert_close(case: &str, ours: &[f32], theirs: impl Iterator<Item = f64>, tol: f64) {
    let worst = ours
        .iter()
        .zip(theirs)
        .map(|(&x, y)| (x as f64 - y).abs())
        .fold(0.0, f64::max);
    assert!(
        worst < tol,
        "{case}: neondist and NumKong differ by {worst}"
    );
}

/// f32 dot, l2sq and cosine, then f16 and bf16 dot.
fn floats(rounds: usize) {
    let k = Kernels::best();
    for (m, n) in SHAPES {
        let a = reals(m * DIM, 1);
        let b = reals(n * DIM, 2);
        let packed = pack(&b, n, DIM);
        let shape = (m, n, DIM, DIM * 4);
        let el = m * n * DIM;
        let mut ours = vec![0.0_f32; m * n];
        let mut theirs = vec![0.0_f64; m * n];

        k.dot_f32_matrix(&a, &b, DIM, &mut ours);
        nk!(<f32 as Dots>::dots_packed, a, packed, theirs, shape);
        assert_close("f32 dot", &ours, theirs.iter().copied(), 1e-3);
        let case = format!("f32-dot/{m}x{n}x{DIM}");
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs.clone());
        race(
            &case,
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.dot_f32_matrix(black_box(&a), black_box(&b), DIM, &mut o1)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, DIM, &mut o2, |x, y| k.dot_f32(x, y))),
                ),
                (
                    "numkong packed",
                    Box::new(|| nk!(<f32 as Dots>::dots_packed, black_box(&a), packed, o3, shape)),
                ),
            ],
        );

        k.l2sq_f32_matrix(&a, &b, DIM, &mut ours);
        nk!(
            <f32 as Euclideans>::euclideans_packed,
            a,
            packed,
            theirs,
            shape
        );
        assert_close("f32 l2", &ours, theirs.iter().map(|d| d * d), 1e-3);
        let case = format!("f32-l2sq/{m}x{n}x{DIM}");
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs.clone());
        race(
            &case,
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.l2sq_f32_matrix(black_box(&a), black_box(&b), DIM, &mut o1)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, DIM, &mut o2, |x, y| k.l2sq_f32(x, y))),
                ),
                (
                    "numkong euclidean",
                    Box::new(|| {
                        nk!(
                            <f32 as Euclideans>::euclideans_packed,
                            black_box(&a),
                            packed,
                            o3,
                            shape
                        )
                    }),
                ),
            ],
        );

        k.cosine_f32_matrix(&a, &b, DIM, &mut ours);
        nk!(<f32 as Angulars>::angulars_packed, a, packed, theirs, shape);
        assert_close("f32 cosine", &ours, theirs.iter().copied(), 1e-5);
        let case = format!("f32-cosine/{m}x{n}x{DIM}");
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs.clone());
        race(
            &case,
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.cosine_f32_matrix(black_box(&a), black_box(&b), DIM, &mut o1)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, DIM, &mut o2, |x, y| k.cosine_f32(x, y))),
                ),
                (
                    "numkong angular",
                    Box::new(|| {
                        nk!(
                            <f32 as Angulars>::angulars_packed,
                            black_box(&a),
                            packed,
                            o3,
                            shape
                        )
                    }),
                ),
            ],
        );

        let a16: Vec<neondist::f16> = a.iter().map(|&x| neondist::f16::from_f32(x)).collect();
        let b16: Vec<neondist::f16> = b.iter().map(|&x| neondist::f16::from_f32(x)).collect();
        let a16nk: Vec<numkong::f16> = a16.iter().map(|x| numkong::f16(x.to_bits())).collect();
        let b16nk: Vec<numkong::f16> = b16.iter().map(|x| numkong::f16(x.to_bits())).collect();
        let packed16 = pack(&b16nk, n, DIM);
        let shape16 = (m, n, DIM, DIM * 2);
        let mut theirs32 = vec![0.0_f32; m * n];
        k.dot_f16_matrix(&a16, &b16, DIM, &mut ours);
        nk!(
            <numkong::f16 as Dots>::dots_packed,
            a16nk,
            packed16,
            theirs32,
            shape16
        );
        assert_close("f16 dot", &ours, theirs32.iter().map(|&x| x as f64), 1e-3);
        let case = format!("f16-dot/{m}x{n}x{DIM}");
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs32.clone());
        race(
            &case,
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.dot_f16_matrix(black_box(&a16), black_box(&b16), DIM, &mut o1)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a16, &b16, DIM, &mut o2, |x, y| k.dot_f16(x, y))),
                ),
                (
                    "numkong packed",
                    Box::new(|| {
                        nk!(
                            <numkong::f16 as Dots>::dots_packed,
                            black_box(&a16nk),
                            packed16,
                            o3,
                            shape16
                        )
                    }),
                ),
            ],
        );

        let abf: Vec<neondist::bf16> = a.iter().map(|&x| neondist::bf16::from_f32(x)).collect();
        let bbf: Vec<neondist::bf16> = b.iter().map(|&x| neondist::bf16::from_f32(x)).collect();
        let abfnk: Vec<numkong::bf16> = abf.iter().map(|x| numkong::bf16(x.to_bits())).collect();
        let bbfnk: Vec<numkong::bf16> = bbf.iter().map(|x| numkong::bf16(x.to_bits())).collect();
        let packedbf = pack(&bbfnk, n, DIM);
        k.dot_bf16_matrix(&abf, &bbf, DIM, &mut ours);
        nk!(
            <numkong::bf16 as Dots>::dots_packed,
            abfnk,
            packedbf,
            theirs32,
            shape16
        );
        assert_close("bf16 dot", &ours, theirs32.iter().map(|&x| x as f64), 1e-3);
        let case = format!("bf16-dot/{m}x{n}x{DIM}");
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs32.clone());
        race(
            &case,
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.dot_bf16_matrix(black_box(&abf), black_box(&bbf), DIM, &mut o1)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&abf, &bbf, DIM, &mut o2, |x, y| k.dot_bf16(x, y))),
                ),
                (
                    "numkong packed",
                    Box::new(|| {
                        nk!(
                            <numkong::bf16 as Dots>::dots_packed,
                            black_box(&abfnk),
                            packedbf,
                            o3,
                            shape16
                        )
                    }),
                ),
            ],
        );
    }
}

/// f32 accumulated in f64: neondist all-pairs and pairwise against NumKong
/// pairwise and packed.
fn wide(rounds: usize) {
    let k = Kernels::best();
    for (m, n) in SHAPES {
        let a = reals(m * DIM, 1);
        let b = reals(n * DIM, 2);
        let packed = pack(&b, n, DIM);
        let shape = (m, n, DIM, DIM * 4);
        let el = m * n * DIM;
        let mut ours = vec![0.0_f64; m * n];
        let mut theirs = vec![0.0_f64; m * n];
        let close = |case: &str, ours: &[f64], theirs: &[f64], tol: f64| {
            let worst = ours
                .iter()
                .zip(theirs)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(
                worst < tol,
                "{case}: neondist and NumKong differ by {worst}"
            );
        };

        k.dot_f32_f64_matrix(&a, &b, DIM, &mut ours);
        nk!(<f32 as Dots>::dots_packed, a, packed, theirs, shape);
        close("f32 dot f64", &ours, &theirs, 1e-9);
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs.clone());
        let mut o0 = ours.clone();
        race(
            &format!("f32-dot-f64/{m}x{n}x{DIM}"),
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.dot_f32_f64_matrix(black_box(&a), black_box(&b), DIM, &mut o0)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, DIM, &mut o1, |x, y| k.dot_f32_f64(x, y))),
                ),
                (
                    "numkong pairwise",
                    Box::new(|| {
                        pairwise(&a, &b, DIM, &mut o2, |x, y| {
                            <f32 as Dot>::dot(x, y).unwrap_or(f64::NAN)
                        })
                    }),
                ),
                (
                    "numkong packed",
                    Box::new(|| nk!(<f32 as Dots>::dots_packed, black_box(&a), packed, o3, shape)),
                ),
            ],
        );

        k.l2sq_f32_f64_matrix(&a, &b, DIM, &mut ours);
        pairwise(&a, &b, DIM, &mut theirs, |x, y| {
            <f32 as Euclidean>::sqeuclidean(x, y).unwrap_or(f64::NAN)
        });
        close("f32 l2sq f64", &ours, &theirs, 1e-9);
        let (mut o1, mut o2) = (ours.clone(), theirs.clone());
        let mut o0 = ours.clone();
        race(
            &format!("f32-l2sq-f64/{m}x{n}x{DIM}"),
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.l2sq_f32_f64_matrix(black_box(&a), black_box(&b), DIM, &mut o0)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, DIM, &mut o1, |x, y| k.l2sq_f32_f64(x, y))),
                ),
                (
                    "numkong pairwise",
                    Box::new(|| {
                        pairwise(&a, &b, DIM, &mut o2, |x, y| {
                            <f32 as Euclidean>::sqeuclidean(x, y).unwrap_or(f64::NAN)
                        })
                    }),
                ),
            ],
        );

        k.cosine_f32_f64_matrix(&a, &b, DIM, &mut ours);
        nk!(<f32 as Angulars>::angulars_packed, a, packed, theirs, shape);
        close("f32 cosine f64", &ours, &theirs, 1e-9);
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs.clone());
        let mut o0 = ours.clone();
        race(
            &format!("f32-cosine-f64/{m}x{n}x{DIM}"),
            el,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| {
                        k.cosine_f32_f64_matrix(black_box(&a), black_box(&b), DIM, &mut o0)
                    }),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, DIM, &mut o1, |x, y| k.cosine_f32_f64(x, y))),
                ),
                (
                    "numkong pairwise",
                    Box::new(|| {
                        pairwise(&a, &b, DIM, &mut o2, |x, y| {
                            <f32 as Angular>::angular(x, y).unwrap_or(f64::NAN)
                        })
                    }),
                ),
                (
                    "numkong angular",
                    Box::new(|| {
                        nk!(
                            <f32 as Angulars>::angulars_packed,
                            black_box(&a),
                            packed,
                            o3,
                            shape
                        )
                    }),
                ),
            ],
        );
    }
}

/// i8 dot and bit Hamming; both must match exactly.
fn integers(rounds: usize) {
    let k = Kernels::best();
    for (m, n) in SHAPES {
        let a: Vec<i8> = reals(m * DIM, 1)
            .into_iter()
            .map(|x| (x * 127.0) as i8)
            .collect();
        let b: Vec<i8> = reals(n * DIM, 2)
            .into_iter()
            .map(|x| (x * 127.0) as i8)
            .collect();
        let packed = pack(&b, n, DIM);
        let shape = (m, n, DIM, DIM);
        let mut ours = vec![0_i64; m * n];
        let mut theirs = vec![0_i32; m * n];
        k.dot_i8_matrix(&a, &b, DIM, &mut ours);
        nk!(<i8 as Dots>::dots_packed, a, packed, theirs, shape);
        assert!(
            ours.iter().zip(&theirs).all(|(&x, &y)| x == y as i64),
            "i8 dot differs"
        );
        let case = format!("i8-dot/{m}x{n}x{DIM}");
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs.clone());
        race(
            &case,
            m * n * DIM,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| k.dot_i8_matrix(black_box(&a), black_box(&b), DIM, &mut o1)),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, DIM, &mut o2, |x, y| k.dot_i8(x, y))),
                ),
                (
                    "numkong packed",
                    Box::new(|| nk!(<i8 as Dots>::dots_packed, black_box(&a), packed, o3, shape)),
                ),
            ],
        );

        let bits = BITS_BYTES * 8;
        let a: Vec<u8> = reals(m * BITS_BYTES, 3)
            .into_iter()
            .map(|x| (x * 127.0) as i8 as u8)
            .collect();
        let b: Vec<u8> = reals(n * BITS_BYTES, 4)
            .into_iter()
            .map(|x| (x * 127.0) as i8 as u8)
            .collect();
        let a_nk: Vec<numkong::u1x8> = a.iter().map(|&x| numkong::u1x8(x)).collect();
        let b_nk: Vec<numkong::u1x8> = b.iter().map(|&x| numkong::u1x8(x)).collect();
        // NumKong's binary depth counts bits; strides are in bytes.
        let mut packed = vec![0_u8; numkong::u1x8::dots_packed_size(n, bits)];
        // SAFETY: as in `pack`, rows BITS_BYTES bytes apart.
        unsafe {
            numkong::u1x8::dots_pack(b_nk.as_ptr(), n, bits, BITS_BYTES, packed.as_mut_ptr())
        };
        let shape = (m, n, bits, BITS_BYTES);
        let mut ours = vec![0_u64; m * n];
        let mut theirs = vec![0_u32; m * n];
        k.hamming_bits_matrix(&a, &b, BITS_BYTES, &mut ours);
        nk!(numkong::u1x8::hammings_packed, a_nk, packed, theirs, shape);
        assert!(
            ours.iter().zip(&theirs).all(|(&x, &y)| x == y as u64),
            "hamming differs"
        );
        let case = format!("bits-hamming/{m}x{n}x{BITS_BYTES}B");
        let (mut o1, mut o2, mut o3) = (ours.clone(), ours.clone(), theirs.clone());
        race(
            &case,
            m * n * BITS_BYTES,
            rounds,
            vec![
                (
                    "neondist matrix",
                    Box::new(|| {
                        k.hamming_bits_matrix(black_box(&a), black_box(&b), BITS_BYTES, &mut o1)
                    }),
                ),
                (
                    "neondist pairwise",
                    Box::new(|| pairwise(&a, &b, BITS_BYTES, &mut o2, |x, y| k.hamming_bits(x, y))),
                ),
                (
                    "numkong packed",
                    Box::new(|| {
                        nk!(
                            numkong::u1x8::hammings_packed,
                            black_box(&a_nk),
                            packed,
                            o3,
                            shape
                        )
                    }),
                ),
            ],
        );
    }
}

/// One pairwise call per cell, rows of `dim` elements.
fn pairwise<T, R>(a: &[T], b: &[T], dim: usize, out: &mut [R], f: impl Fn(&[T], &[T]) -> R) {
    let n = b.len() / dim;
    for (i, row) in out.chunks_exact_mut(n).enumerate() {
        let q = black_box(&a[i * dim..(i + 1) * dim]);
        for (j, o) in row.iter_mut().enumerate() {
            *o = f(q, black_box(&b[j * dim..(j + 1) * dim]));
        }
    }
}

fn load() -> String {
    std::process::Command::new("uptime")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn main() {
    let rounds = std::env::args()
        .nth(1)
        .and_then(|r| r.parse().ok())
        .unwrap_or(25);
    numkong::configure_thread();
    let caps = numkong::available();
    assert!(
        caps & (numkong::cap::NEON | numkong::cap::HASWELL) != 0,
        "NumKong found no SIMD support (capabilities {caps:#x}); a sandbox that hides the CPU features causes this"
    );
    println!(
        "neondist backend: {}; NumKong capabilities: {caps:#x}; {rounds} rounds",
        Kernels::best().name()
    );
    println!("load before: {}", load());
    println!(
        "{:<28} {:<20} {:>13}  {:>22}  {:>14}  {:>6}",
        "case", "candidate", "median", "25%..75%", "throughput", "vs 1st"
    );
    let only = std::env::args().nth(2);
    let run = |name: &str| only.as_deref().is_none_or(|o| o == name);
    if run("floats") {
        floats(rounds);
    }
    if run("wide") {
        wide(rounds);
    }
    if run("integers") {
        integers(rounds);
    }
    println!("load after: {}", load());
}
