//! neondist's all-pairs kernels against NumKong's packed-matrix kernels.
//!
//! NumKong first packs `b` into its own layout (`Dots::dots_pack`), then
//! computes `a × bᵀ`; packing is done once outside the timed loop, as for a
//! fixed collection, and its cost is printed separately. neondist reads `b`
//! as stored. Before timing, both results are compared cell by cell.
//!
//! NumKong accumulates f32 in f64 and returns f64; its i8 results are 32-bit.
//!
//! ```text
//! cargo bench -p neondist-compare --bench matrix_vs_numkong
//! ```

use std::hint::black_box;
use std::time::Instant;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use neondist::Kernels;
use numkong::{Dots, Hammings};

const DIM: usize = 768;
const BITS_BYTES: usize = 128;
const SHAPES: [(usize, usize); 3] = [(1, 1000), (1, 20_000), (32, 4096)];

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

/// `b` (n rows of `depth`) packed for NumKong, and how long packing took.
fn pack<T: Dots>(b: &[T], n: usize, depth: usize) -> (Vec<u8>, f64) {
    let start = Instant::now();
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
    (packed, start.elapsed().as_secs_f64())
}

/// NumKong `a × bᵀ` into `c` (m × n).
fn nk_dots<T: Dots>(
    a: &[T],
    packed: &[u8],
    c: &mut [T::Accumulator],
    (m, n, depth): (usize, usize, usize),
) {
    // SAFETY: sizes as above; `c` holds `m * n` accumulators.
    unsafe {
        T::dots_packed(
            a.as_ptr(),
            packed.as_ptr(),
            c.as_mut_ptr(),
            m,
            n,
            depth,
            depth * size_of::<T>(),
            n * size_of::<T::Accumulator>(),
        )
    };
}

macro_rules! float_case {
    ($c:expr, $group:literal, $T:ty, $nk:ty, $convert:expr, $to_nk:expr, $matrix:ident) => {{
        let k = Kernels::best();
        for (m, n) in SHAPES {
            let a: Vec<$T> = reals(m * DIM, 1).into_iter().map($convert).collect();
            let b: Vec<$T> = reals(n * DIM, 2).into_iter().map($convert).collect();
            let a_nk: Vec<$nk> = a.iter().map($to_nk).collect();
            let b_nk: Vec<$nk> = b.iter().map($to_nk).collect();
            let (packed, pack_s) = pack(&b_nk, n, DIM);
            let mut ours = vec![0.0_f32; m * n];
            let mut theirs = vec![Default::default(); m * n];
            k.$matrix(&a, &b, DIM, &mut ours);
            nk_dots(&a_nk, &packed, &mut theirs, (m, n, DIM));
            let worst = ours
                .iter()
                .zip(&theirs)
                .map(|(&x, &y)| (x as f64 - f64::from(y)).abs())
                .fold(0.0, f64::max);
            assert!(
                worst < 1e-2,
                "{} {m}x{n}: results differ by {worst}",
                $group
            );
            eprintln!(
                "{}/{m}x{n}x{DIM}: NumKong packing took {:.2} ms; largest difference {worst:.1e}",
                $group,
                pack_s * 1e3
            );
            let mut g = $c.benchmark_group(format!("{}/{m}x{n}x{DIM}", $group));
            g.throughput(Throughput::Elements((m * n * DIM) as u64));
            g.bench_function("neondist", |bench| {
                bench.iter(|| k.$matrix(black_box(&a), black_box(&b), DIM, &mut ours))
            });
            g.bench_function("numkong", |bench| {
                bench.iter(|| {
                    nk_dots(
                        black_box(&a_nk),
                        black_box(&packed),
                        &mut theirs,
                        (m, n, DIM),
                    )
                })
            });
            g.finish();
        }
    }};
}

fn i8_case(c: &mut Criterion) {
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
        let (packed, pack_s) = pack(&b, n, DIM);
        let mut ours = vec![0_i64; m * n];
        let mut theirs = vec![0_i32; m * n];
        k.dot_i8_matrix(&a, &b, DIM, &mut ours);
        nk_dots(&a, &packed, &mut theirs, (m, n, DIM));
        assert!(
            ours.iter().zip(&theirs).all(|(&x, &y)| x == y as i64),
            "i8 results differ"
        );
        eprintln!(
            "i8-dot/{m}x{n}x{DIM}: NumKong packing took {:.2} ms; results equal",
            pack_s * 1e3
        );
        let mut g = c.benchmark_group(format!("i8-dot/{m}x{n}x{DIM}"));
        g.throughput(Throughput::Elements((m * n * DIM) as u64));
        g.bench_function("neondist", |bench| {
            bench.iter(|| k.dot_i8_matrix(black_box(&a), black_box(&b), DIM, &mut ours))
        });
        g.bench_function("numkong", |bench| {
            bench.iter(|| nk_dots(black_box(&a), black_box(&packed), &mut theirs, (m, n, DIM)))
        });
        g.finish();
    }
}

fn hamming_case(c: &mut Criterion) {
    let k = Kernels::best();
    let bits = BITS_BYTES * 8;
    for (m, n) in SHAPES {
        let a: Vec<u8> = reals(m * BITS_BYTES, 1)
            .into_iter()
            .map(|x| (x * 127.0) as i8 as u8)
            .collect();
        let b: Vec<u8> = reals(n * BITS_BYTES, 2)
            .into_iter()
            .map(|x| (x * 127.0) as i8 as u8)
            .collect();
        let a_nk: Vec<numkong::u1x8> = a.iter().map(|&x| numkong::u1x8(x)).collect();
        let b_nk: Vec<numkong::u1x8> = b.iter().map(|&x| numkong::u1x8(x)).collect();
        // NumKong's binary depth counts bits.
        let start = Instant::now();
        let mut packed = vec![0_u8; numkong::u1x8::dots_packed_size(n, bits)];
        // SAFETY: as in `pack`, rows are BITS_BYTES bytes apart.
        unsafe {
            numkong::u1x8::dots_pack(b_nk.as_ptr(), n, bits, BITS_BYTES, packed.as_mut_ptr())
        };
        let pack_s = start.elapsed().as_secs_f64();
        let run_nk = |out: &mut [u32]| {
            // SAFETY: `a_nk` holds m rows, `out` m * n results, strides in bytes.
            unsafe {
                numkong::u1x8::hammings_packed(
                    a_nk.as_ptr(),
                    packed.as_ptr(),
                    out.as_mut_ptr(),
                    m,
                    n,
                    bits,
                    BITS_BYTES,
                    n * 4,
                )
            }
        };
        let mut ours = vec![0_u64; m * n];
        let mut theirs = vec![0_u32; m * n];
        k.hamming_bits_matrix(&a, &b, BITS_BYTES, &mut ours);
        run_nk(&mut theirs);
        assert!(
            ours.iter().zip(&theirs).all(|(&x, &y)| x == y as u64),
            "hamming results differ"
        );
        eprintln!(
            "bits-hamming/{m}x{n}x{bits}: NumKong packing took {:.2} ms; results equal",
            pack_s * 1e3
        );
        let mut g = c.benchmark_group(format!("bits-hamming/{m}x{n}x{BITS_BYTES}"));
        g.throughput(Throughput::Elements((m * n * BITS_BYTES) as u64));
        g.bench_function("neondist", |bench| {
            bench
                .iter(|| k.hamming_bits_matrix(black_box(&a), black_box(&b), BITS_BYTES, &mut ours))
        });
        g.bench_function("numkong", |bench| bench.iter(|| run_nk(&mut theirs)));
        g.finish();
    }
}

fn benches(c: &mut Criterion) {
    numkong::configure_thread();
    let caps = numkong::available();
    assert!(
        caps & (numkong::cap::NEON | numkong::cap::HASWELL) != 0,
        "NumKong found no SIMD support (capabilities {caps:#x}) and would time portable C; \
         a sandbox that hides the CPU features causes this"
    );
    eprintln!(
        "neondist backend: {}; NumKong capabilities: {caps:#x}",
        Kernels::best().name()
    );
    float_case!(c, "f32-dot", f32, f32, |x| x, |&x| x, dot_f32_matrix);
    float_case!(
        c,
        "f16-dot",
        neondist::f16,
        numkong::f16,
        neondist::f16::from_f32,
        |x: &neondist::f16| numkong::f16(x.to_bits()),
        dot_f16_matrix
    );
    float_case!(
        c,
        "bf16-dot",
        neondist::bf16,
        numkong::bf16,
        neondist::bf16::from_f32,
        |x: &neondist::bf16| numkong::bf16(x.to_bits()),
        dot_bf16_matrix
    );
    i8_case(c);
    hamming_case(c);
}

criterion_group! {
    name = matrix_vs_numkong;
    config = Criterion::default()
        .warm_up_time(std::time::Duration::from_millis(300))
        .measurement_time(std::time::Duration::from_secs(1))
        .sample_size(30);
    targets = benches
}
criterion_main!(matrix_vs_numkong);
