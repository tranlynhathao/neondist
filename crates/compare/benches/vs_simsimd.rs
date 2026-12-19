//! neondist (best backend) against SimSIMD's C kernels on the same inputs.
//!
//! cargo bench -p neondist-compare
//!
//! SimSIMD returns `f64` and picks its own kernels at run time; this measures
//! the libraries as a user would call them, not the bare loops.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use neondist::{Kernels, bf16, f16};
use simsimd::{BinarySimilarity, SpatialSimilarity};

const DIMS: [usize; 3] = [128, 768, 1536];

fn reals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 56) as u8
        })
        .collect()
}

/// Same bits, SimSIMD's newtypes.
fn to_simsimd_f16(v: &[f16]) -> Vec<simsimd::f16> {
    v.iter().map(|x| simsimd::f16(x.to_bits())).collect()
}
fn to_simsimd_bf16(v: &[bf16]) -> Vec<simsimd::bf16> {
    v.iter().map(|x| simsimd::bf16(x.to_bits())).collect()
}

macro_rules! pair {
    ($c:expr, $name:literal, $dims:expr, $make:expr, $convert:expr, $ours:ident, $theirs:expr) => {{
        let mut g = $c.benchmark_group($name);
        let k = Kernels::best();
        for dim in $dims {
            let (a, b) = ($make(dim, 1), $make(dim, 2));
            let (sa, sb) = ($convert(&a), $convert(&b));
            g.throughput(Throughput::Bytes(
                (2 * std::mem::size_of_val(&a[..])) as u64,
            ));
            g.bench_with_input(
                BenchmarkId::new(format!("neondist-{}", k.name()), dim),
                &dim,
                |bch, _| bch.iter(|| k.$ours(black_box(&a), black_box(&b))),
            );
            g.bench_with_input(BenchmarkId::new("simsimd", dim), &dim, |bch, _| {
                bch.iter(|| $theirs(black_box(&sa[..]), black_box(&sb[..])))
            });
        }
        g.finish();
    }};
}

fn compare(c: &mut Criterion) {
    let same_f32 = |v: &Vec<f32>| v.clone();
    let same_i8 = |v: &Vec<i8>| v.clone();
    let same_u8 = |v: &Vec<u8>| v.clone();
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
    let i8s = |n, s| bytes(n, s).into_iter().map(|x| x as i8).collect::<Vec<_>>();

    pair!(
        c,
        "f32-dot",
        DIMS,
        reals,
        same_f32,
        dot_f32,
        <f32 as SpatialSimilarity>::dot
    );
    pair!(
        c,
        "f32-l2sq",
        DIMS,
        reals,
        same_f32,
        l2sq_f32,
        <f32 as SpatialSimilarity>::l2sq
    );
    pair!(
        c,
        "f32-cosine",
        DIMS,
        reals,
        same_f32,
        cosine_f32,
        <f32 as SpatialSimilarity>::cos
    );
    pair!(
        c,
        "f16-dot",
        DIMS,
        f16s,
        to_simsimd_f16,
        dot_f16,
        <simsimd::f16 as SpatialSimilarity>::dot
    );
    pair!(
        c,
        "bf16-dot",
        DIMS,
        bf16s,
        to_simsimd_bf16,
        dot_bf16,
        <simsimd::bf16 as SpatialSimilarity>::dot
    );
    pair!(
        c,
        "i8-dot",
        DIMS,
        i8s,
        same_i8,
        dot_i8,
        <i8 as SpatialSimilarity>::dot
    );
    pair!(
        c,
        "i8-l2sq",
        DIMS,
        i8s,
        same_i8,
        l2sq_i8,
        <i8 as SpatialSimilarity>::l2sq
    );
    pair!(
        c,
        "bits-hamming",
        [128, 1024],
        bytes,
        same_u8,
        hamming_bits,
        <u8 as BinarySimilarity>::hamming
    );
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
        .sample_size(50);
    targets = compare
}
criterion_main!(benches);
