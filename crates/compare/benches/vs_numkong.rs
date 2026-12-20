//! neondist (best backend) against NumKong's C kernels on the same inputs.
//!
//! cargo bench -p neondist-compare --bench vs_numkong
//!
//! NumKong picks its own kernels at run time and widens some results
//! (f32 dot and cosine return `f64`, accumulated in `f64`); this measures the
//! libraries as a user would call them, not the bare loops. The `f32-*-f64`
//! groups compare with neondist's kernels that also accumulate in `f64`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use neondist::{Kernels, bf16, f16};
use numkong::{Angular, Dot, Euclidean, Hamming};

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

/// Same bits, NumKong's newtypes.
fn to_nk_f16(v: &[f16]) -> Vec<numkong::f16> {
    v.iter().map(|x| numkong::f16(x.to_bits())).collect()
}
fn to_nk_bf16(v: &[bf16]) -> Vec<numkong::bf16> {
    v.iter().map(|x| numkong::bf16(x.to_bits())).collect()
}
fn to_nk_bits(v: &[u8]) -> Vec<numkong::u1x8> {
    v.iter().map(|&x| numkong::u1x8(x)).collect()
}

macro_rules! pair {
    ($c:expr, $name:literal, $dims:expr, $make:expr, $convert:expr, $ours:ident, $theirs:expr) => {{
        let mut g = $c.benchmark_group($name);
        let k = Kernels::best();
        for dim in $dims {
            let (a, b) = ($make(dim, 1), $make(dim, 2));
            let (na, nb) = ($convert(&a), $convert(&b));
            g.throughput(Throughput::Bytes(
                (2 * std::mem::size_of_val(&a[..])) as u64,
            ));
            g.bench_with_input(
                BenchmarkId::new(format!("neondist-{}", k.name()), dim),
                &dim,
                |bch, _| bch.iter(|| k.$ours(black_box(&a), black_box(&b))),
            );
            g.bench_with_input(BenchmarkId::new("numkong", dim), &dim, |bch, _| {
                bch.iter(|| $theirs(black_box(&na[..]), black_box(&nb[..])))
            });
        }
        g.finish();
    }};
}

fn compare(c: &mut Criterion) {
    numkong::configure_thread();
    let same_f32 = |v: &Vec<f32>| v.clone();
    let same_i8 = |v: &Vec<i8>| v.clone();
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
    let bits = |v: &Vec<u8>| to_nk_bits(v);

    pair!(
        c,
        "f32-dot",
        DIMS,
        reals,
        same_f32,
        dot_f32,
        <f32 as Dot>::dot
    );
    pair!(
        c,
        "f32-l2sq",
        DIMS,
        reals,
        same_f32,
        l2sq_f32,
        <f32 as Euclidean>::sqeuclidean
    );
    pair!(
        c,
        "f32-cosine",
        DIMS,
        reals,
        same_f32,
        cosine_f32,
        <f32 as Angular>::angular
    );
    pair!(
        c,
        "f32-dot-f64",
        DIMS,
        reals,
        same_f32,
        dot_f32_f64,
        <f32 as Dot>::dot
    );
    pair!(
        c,
        "f32-l2sq-f64",
        DIMS,
        reals,
        same_f32,
        l2sq_f32_f64,
        <f32 as Euclidean>::sqeuclidean
    );
    pair!(
        c,
        "f32-cosine-f64",
        DIMS,
        reals,
        same_f32,
        cosine_f32_f64,
        <f32 as Angular>::angular
    );
    pair!(
        c,
        "f16-dot",
        DIMS,
        f16s,
        to_nk_f16,
        dot_f16,
        <numkong::f16 as Dot>::dot
    );
    pair!(
        c,
        "bf16-dot",
        DIMS,
        bf16s,
        to_nk_bf16,
        dot_bf16,
        <numkong::bf16 as Dot>::dot
    );
    pair!(c, "i8-dot", DIMS, i8s, same_i8, dot_i8, <i8 as Dot>::dot);
    pair!(
        c,
        "i8-l2sq",
        DIMS,
        i8s,
        same_i8,
        l2sq_i8,
        <i8 as Euclidean>::sqeuclidean
    );
    pair!(
        c,
        "bits-hamming",
        [128, 1024],
        bytes,
        bits,
        hamming_bits,
        <numkong::u1x8 as Hamming>::hamming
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
