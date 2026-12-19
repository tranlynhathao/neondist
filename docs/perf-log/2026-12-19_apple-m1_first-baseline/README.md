# 2026-12-19 — Apple M1, first baseline

The first measurements of the v0.1 kernels, before any tuning.

## Conditions

| | |
|---|---|
| CPU | Apple M1, 16 GB, macOS 26.7.5 |
| Toolchain | rustc 1.99.0 stable, `release`/`bench` profile (thin LTO, 1 codegen unit) |
| Isolation | none: a desktop session with other work running; one run each |
| SimSIMD | crate `simsimd` 6.5.16, its dispatch reported `neon` and `neon_f16` in use, `neon_bf16` and `neon_i8` not (see below) |

Raw outputs: [`throughput.txt`](throughput.txt) (`cargo run --release --example throughput`) and [`vs_simsimd.txt`](vs_simsimd.txt) (`cargo bench -p neondist-compare --bench vs_simsimd -- --output-format bencher`, median ± standard deviation).

## neondist against SimSIMD, 1536 dimensions

| kernel | neondist `neon-dotprod` | SimSIMD 6.5.16 | SimSIMD path on M1 |
|---|---:|---:|---|
| f32 dot | 102 ns | 433 ns | NEON |
| f32 l2sq | 110 ns | 436 ns | NEON |
| f32 cosine | 234 ns | 464 ns | NEON |
| f16 dot | 116 ns | 453 ns | NEON f16 |
| bf16 dot | 117 ns | 1396 ns | serial (needs FEAT_BF16, M1 has none) |
| i8 dot | 27 ns | 516 ns | serial (needs I8MM, M1 has none) |
| i8 l2sq | 31 ns | 50 ns | serial |
| hamming, 1024 bytes | 21 ns | 40 ns | NEON |

What explains the f32 rows: SimSIMD's `simsimd_dot_f32_neon` and `simsimd_l2sq_f32_neon` keep one `float32x4_t` accumulator, so each FMA waits for the previous one; neondist keeps four independent accumulators. Both accumulate in f32, so this is not an accuracy trade.

What this does not show:
* The bf16 and i8 rows compare SIMD code against SimSIMD's portable C on a chip without the features SimSIMD's kernels need. On M2 and later (BF16, I8MM present) SimSIMD would use its NEON kernels.
* SimSIMD 6.x is the predecessor of NumKong (crate `numkong` 7.x), which has not been compared yet.
* One run on a busy machine; several SimSIMD rows have a standard deviation as large as the median.

## Throughput from L1 to DRAM

From `throughput.txt` (dot product, `neon-dotprod` backend):

| type | 2–8 KiB working set | 64–256 MiB working set |
|---|---:|---:|
| f32 | 15.2 Gelem/s (122 GB/s) | 4.8 Gelem/s (38 GB/s) |
| f16 | 13.7 Gelem/s (55 GB/s) | 10.8 Gelem/s (43 GB/s) |
| i8 | 58.4 Gelem/s (117 GB/s) | 27.0 Gelem/s (54 GB/s) |

The `neon` and `neon-dotprod` rows run the same f32 kernel, yet measured 51.8 and 38.4 GB/s at 256 MiB: on this unisolated machine DRAM-sized runs vary by at least that much. Repeat before trusting a DRAM number.

## Python `cdist` against NumPy

[`cdist_vs_numpy.py`](cdist_vs_numpy.py): squared L2 from `m` float32 queries to 100,000 rows of 768 dimensions. NumPy 2.5.5 linked to Accelerate computes `|x|^2 + |y|^2 - 2 x y^T` with the row norms of `y` precomputed. Best of 5, two runs:

| m | neondist, run 1 | NumPy, run 1 | neondist, run 2 ([`cdist_vs_numpy.txt`](cdist_vs_numpy.txt)) | NumPy, run 2 |
|---:|---:|---:|---:|---:|
| 1 | 6.5 ms | 9.5 ms | 12.8 ms | 16.4 ms |
| 16 | 95 ms | 15 ms | 111 ms | 34 ms |
| 256 | 1682 ms | 57 ms | 2457 ms | 109 ms |

Absolute times differ by up to 2x between the runs (busy machine), but the ordering does not. With one query the scan is memory-bound (307 MB read; about 47 GB/s in run 1) and neondist is ahead. With many queries NumPy wins by 3x to 30x because a matrix product reuses each loaded row of `y` across all queries, while `cdist` loops over pairs and reloads it. Accelerate's GEMM is also reported to use the Apple matrix coprocessor, which this test did not isolate. A blocked many-to-many kernel is the fix (roadmap item 3).

## Open questions for the next entry

1. f32 in L1 reaches about 4.8 elements per cycle at 3.2 GHz. Two 16-byte loads feed each 4-lane FMA; is the loop load-bound, and does `vld1q_f32_x4`, `ldp`, or eight accumulators move it?
2. f16 in L1 is slower than f32 per element although it reads half the bytes. Is the inline-asm `fcvtl` (one per 4 elements) limiting issue or scheduling?
3. i8 on plain `neon` drops from 27 to 17 Gelem/s between a 2 KiB and a 32 KiB working set, both well inside the 128 KiB L1. Why?
4. Do the AVX2 kernels behave as expected? They pass compilation and lint here but have not yet run on an x86 CPU (Rosetta 2 on this Mac exposes no AVX2).
