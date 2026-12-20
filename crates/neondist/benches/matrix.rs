//! All-pairs kernels against a loop of pairwise calls on the same backend.
//!
//! Shapes: one query against 1,000 rows (rows fit in L2), one query against
//! 20,000 rows (rows stream from DRAM), and 32 queries against 4,096 rows.
//! Throughput is in multiply-adds (pairs times dimension) per second.
//!
//! ```text
//! cargo bench -p neondist --bench matrix
//! ```

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use neondist::{Kernels, bf16, f16};

/// Row length; `NEONDIST_BENCH_DIM` overrides it. The 20,000-row shape keeps
/// about 61 MB of f32 rows at 768 dimensions, far more than the M1's L2.
fn dim() -> usize {
    std::env::var("NEONDIST_BENCH_DIM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(768)
}
const SHAPES: [(usize, usize); 3] = [(1, 1000), (1, 20_000), (32, 4096)];
/// Bit-packed codes: 1,024 bits.
const BITS_BYTES: usize = 128;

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

macro_rules! compare {
    ($c:expr, $group:literal, $dim_expr:expr, $convert:expr, $matrix:ident, $pair:ident, $zero:expr) => {{
        let k = Kernels::best();
        // Evaluated once: `dim()` reads the environment.
        let dim: usize = $dim_expr;
        for (m, n) in SHAPES {
            let a: Vec<_> = reals(m * dim, 1).into_iter().map($convert).collect();
            let b: Vec<_> = reals(n * dim, 2).into_iter().map($convert).collect();
            let mut out = vec![$zero; m * n];
            let mut g = $c.benchmark_group(format!("{}/{m}x{n}x{}", $group, dim));
            g.throughput(Throughput::Elements((m * n * dim) as u64));
            g.bench_function("matrix", |bench| {
                bench.iter(|| k.$matrix(black_box(&a), black_box(&b), dim, &mut out))
            });
            g.bench_function("pairwise", |bench| {
                bench.iter(|| {
                    for (i, row) in out.chunks_exact_mut(n).enumerate() {
                        let q = black_box(&a[i * dim..(i + 1) * dim]);
                        for (j, o) in row.iter_mut().enumerate() {
                            *o = k.$pair(q, black_box(&b[j * dim..(j + 1) * dim]));
                        }
                    }
                })
            });
            g.finish();
        }
    }};
}

fn benches(c: &mut Criterion) {
    eprintln!("backend: {}", Kernels::best().name());
    compare!(c, "f32-dot", dim(), |x| x, dot_f32_matrix, dot_f32, 0.0);
    compare!(c, "f32-l2sq", dim(), |x| x, l2sq_f32_matrix, l2sq_f32, 0.0);
    compare!(
        c,
        "f32-cosine",
        dim(),
        |x| x,
        cosine_f32_matrix,
        cosine_f32,
        0.0
    );
    compare!(
        c,
        "f16-dot",
        dim(),
        f16::from_f32,
        dot_f16_matrix,
        dot_f16,
        0.0
    );
    compare!(
        c,
        "bf16-dot",
        dim(),
        bf16::from_f32,
        dot_bf16_matrix,
        dot_bf16,
        0.0
    );
    compare!(
        c,
        "i8-dot",
        dim(),
        |x| (x * 127.0) as i8,
        dot_i8_matrix,
        dot_i8,
        0
    );
    compare!(
        c,
        "i8-cosine",
        dim(),
        |x| (x * 127.0) as i8,
        cosine_i8_matrix,
        cosine_i8,
        0.0
    );
    compare!(
        c,
        "bits-hamming",
        BITS_BYTES,
        |x| (x * 127.0) as i8 as u8,
        hamming_bits_matrix,
        hamming_bits,
        0
    );
}

criterion_group! {
    name = matrix;
    config = Criterion::default()
        .warm_up_time(std::time::Duration::from_millis(300))
        .measurement_time(std::time::Duration::from_secs(1))
        .sample_size(30);
    targets = benches
}
criterion_main!(matrix);
