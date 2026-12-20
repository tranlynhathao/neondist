# 2026-12-20 — Apple M1, against NumKong

First comparison with NumKong, the successor of SimSIMD: rounding error of the dot products, integer limits, and speed. The kernels are the unchanged v0.1 kernels of the [first baseline](../2026-12-19_apple-m1_first-baseline/).

## Conditions

| | |
|---|---|
| CPU | Apple M1, 16 GB, macOS 26.7.5 |
| Toolchain | rustc 1.99.0 stable, `release`/`bench` profile (thin LTO, 1 codegen unit) |
| NumKong | crate `numkong` 7.8.7; its dispatch reported `neon`, `neonhalf`, `neonsdot` and `neonfhm` (the M1 has no BF16 or I8MM extension, so NumKong's `neonbfdot` kernels were not exercised) |
| Isolation | **none, heavily loaded**: other jobs kept the load average between 92 and 166 on 8 cores during the speed runs |

Raw outputs: [`accuracy.txt`](accuracy.txt) (`cargo run --release -p neondist-compare --example accuracy`) and [`vs_numkong.txt`](vs_numkong.txt) (`cargo bench -p neondist-compare --bench vs_numkong -- --output-format bencher`, run twice, median ± standard deviation).

## Rounding error

The reference sums the exact f64 products with Neumaier compensation. Errors are the worst of 20 random trials, in units of f32 epsilon (2^-23) relative to Σ|a·b|. The rounding results do not depend on machine load.

| f32 dot | n = 128 | 1536 | 65,536 | 1,048,576 |
|---|---:|---:|---:|---:|
| neondist, mixed-sign data | 0.18 | 0.10 | 0.10 | 0.11 |
| neondist, positive data | 0.78 | 0.86 | 2.4 | 20 |
| NumKong, both | 0.000 | 0.000 | 0.000 | 0.000 |
| plain sequential f32 loop, positive data | 2.7 | 10 | 44 | 1440 |

NumKong widens f32 to f64 and accumulates in f64 (`nk_dot_f32_through_f64_neon_` in `include/numkong/dot/neon.h`, two `vfmaq_f64` chains), so it is exact to within f64 rounding at these sizes. neondist accumulates in f32 across sixteen lanes; the error stays below one epsilon up to 1536 dimensions and reaches 20 epsilon (2.4e-6 relative) for a million positive terms.

| f16 and bf16 dot, mixed-sign data | n = 128 | 1536 | 65,536 | 1,048,576 |
|---|---:|---:|---:|---:|
| neondist f16 | 0.14 | 0.13 | 0.09 | 0.07 |
| NumKong f16 | 0.17 | 0.23 | 0.18 | 0.20 |
| neondist bf16 | 0.11 | 0.05 | 0.05 | 0.08 |
| NumKong bf16 | 0.14 | 0.06 | 0.10 | 0.16 |

Both accumulate half-precision products in f32; neondist's error is the same or lower.

## Integer limits

With `a = -128` and `b = 127` in every element, NumKong's `i8` dot product (`i32` result) and squared L2 distance (`u32` result) wrap around from n = 133,000: at n = 200,003 the dot product comes back as 1,043,718,528 instead of −3,251,248,768. neondist returns 64-bit results and is exact at every length tried. Real embeddings (a few thousand dimensions) are far below this limit, so this is a robustness difference, not one that typical inputs hit.

## Speed, ordering only

Because the machine was heavily loaded, the absolute numbers are inflated (neondist's f32 dot at 1536 dimensions measured 102 ns in the first baseline and 193–210 ns here) and are not used as results. The ordering was the same in both runs:

| kernel, 1536 dimensions | neondist / NumKong, run 1 | run 2 |
|---|---:|---:|
| f32 dot | 210 / 715 ns | 193 / 864 ns |
| f32 l2sq | 225 / 1447 ns | 220 / 1504 ns |
| f32 cosine | 383 / 1549 ns | 309 / 1311 ns |
| f16 dot | 222 / 629 ns | 121 / 386 ns |
| bf16 dot | 229 / 810 ns | 120 / 427 ns |
| i8 dot | 53 / 115 ns | 57 / 118 ns |
| i8 l2sq | 60 / 122 ns | 64 / 124 ns |
| hamming, 1024 bytes | 46 / 70 ns | 38 / 69 ns |

neondist was faster in every kernel at 768 and 1536 dimensions in both runs; at 128 dimensions f16, i8 and Hamming were within a few nanoseconds. For the f32 kernels part of the gap is a trade: NumKong spends work on f64 accumulation that buys the accuracy shown above. For f16, bf16, i8 and Hamming neondist is faster without being less accurate.

## What this does not show

* Speed on an idle machine: this session has to be repeated before any number goes into the README.
* NumKong on hardware with BF16, I8MM, SVE or AVX-512, where it has kernels that neondist does not.
* Batched (one-to-many, many-to-many) kernels, which NumKong has (`PackedMatrix`) and neondist does not.

## Next

1. Repeat the speed runs on an idle machine.
2. An f32 mode that accumulates in f64 with more independent chains, to find out whether NumKong's accuracy is reachable at neondist's speed.
