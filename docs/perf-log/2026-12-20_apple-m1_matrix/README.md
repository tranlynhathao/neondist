# 2026-12-20 — Apple M1, all-pairs kernels

First measurements of `Kernels::*_matrix`, which compare one query with four rows of a collection and tile the collection for cache, and of Python `cdist`, which now runs on them. The session covers single-thread speed against a loop over the pairwise kernels and against NumKong's packed-matrix kernels, `cdist` against NumPy, and the two measurements behind design choices: how many rows a float kernel takes per pass, and the cache block size.

## Conditions

| | |
|---|---|
| CPU | Apple M1, 4 performance and 4 efficiency cores (128 KB L1 data cache per performance core, 12 MB shared L2), 16 GB, macOS 26.7.5 |
| Toolchain | rustc 1.99.0 stable, `release`/`bench` profile (thin LTO, 1 codegen unit) |
| NumKong | crate `numkong` 7.8.7; capabilities `0x73`: `neon`, `neonhalf`, `neonsdot`, `neonfhm` |
| NumPy | 2.5.5 with Accelerate |
| Isolation | **none**: a web browser used about three cores throughout; load averages between 4 and 17 on 8 cores, recorded in each file |

## Single-thread speed

[`matrix_ab.txt`](matrix_ab.txt), from `cargo run --release -p neondist-compare --example matrix_ab -- 25`. Because the machine was busy, the candidates are not timed one after another: each of 25 rounds runs every candidate once for about 10 ms, in an order that rotates, and the table gives the median round. The file also gives the 25th to 75th percentile range. Before timing, each case checks that the candidates agree: exactly for i8 and Hamming, and within 1e-3 absolute for floats.

Rows are 768 elements (128 bytes for Hamming). `1×1000` fits in L2 and is read from cache; `1×20,000` streams 61 MB of f32 from DRAM on every call; `32×4096` is 32 queries against a 12.6 MB f32 collection. Throughput is in Gelem/s (multiply-adds per second, bytes for Hamming), median of 25 rounds; higher is better.

| kernel | shape | neondist all-pairs | neondist pairwise loop | NumKong packed | neondist / NumKong |
|---|---|---:|---:|---:|---:|
| f32 dot | 1×1000 | 14.8 | 13.1 | 9.9 | 1.50 |
| | 1×20,000 | 10.3 | 9.8 | 3.7 | 2.81 |
| | 32×4096 | 16.4 | 7.9 | 7.4 | 2.21 |
| f32 l2sq | 1×1000 | 14.8 | 12.9 | 9.7 | 1.52 |
| | 1×20,000 | 11.0 | 10.3 | 3.8 | 2.86 |
| | 32×4096 | 20.0 | 10.0 | 9.5 | 2.10 |
| f32 cosine | 1×1000 | 11.3 | 6.9 | 9.4 | 1.20 |
| | 1×20,000 | 9.0 | 5.9 | 3.7 | 2.44 |
| | 32×4096 | 16.3 | 6.2 | 9.5 | 1.72 |
| f16 dot | 1×1000 | 18.0 | 12.2 | 21.5 | 0.84 |
| | 1×20,000 | 17.0 | 12.6 | 18.1 | 0.94 |
| | 32×4096 | 19.7 | 12.6 | 22.6 | 0.87 |
| bf16 dot | 1×1000 | 20.3 | 13.7 | 21.4 | 0.95 |
| | 1×20,000 | 16.7 | 12.6 | 16.1 | 1.04 |
| | 32×4096 | 15.7 | 10.6 | 17.1 | 0.92 |
| i8 dot | 1×1000 | 61.0 | 47.7 | 58.1 | 1.05 |
| | 1×20,000 | 44.6 | 41.6 | 49.1 | 0.91 |
| | 32×4096 | 81.5 | 41.9 | 86.0 | 0.95 |
| Hamming | 1×1000 | 41.3 | 25.2 | 37.9 | 1.09 |
| | 1×20,000 | 30.1 | 17.7 | 28.2 | 1.07 |
| | 32×4096 | 41.9 | 25.2 | 40.1 | 1.05 |

What explains the numbers:

* **All-pairs against the pairwise loop.** A four-row kernel loads each query vector once for four rows. In f32 dot that is 1.25 loads per multiply-add instead of 2. Cosine gains the most, because the query's norm is also computed once per four rows instead of once per pair. On `1×20,000`, f32 dot and l2sq read 39 to 44 GB/s from DRAM either way, so the all-pairs kernel gains little there. Half-width and i8 elements carry more work per byte, so the all-pairs kernels stay ahead even when reading from DRAM.
* **f32 against NumKong.** This is not like for like. NumKong widens f32 to f64 and accumulates in f64, which halves the lanes per instruction and buys accuracy on long vectors ([previous session](../2026-12-20_apple-m1_vs-numkong/)).
* **f16 against NumKong.** NumKong reported `neonfhm`, the extension whose `FMLAL` instruction multiplies f16 and accumulates in f32 in one step. neondist widens with `FCVTL` and then multiplies with `FMLA`, two instructions. Which NumKong kernel ran was not traced, so this explanation is likely but not verified.
* **NumKong's packing is not timed.** NumKong copies `b` into its own layout once per collection: 22 to 45 ms for the 20,000-row f32 collection in the criterion bench (`cargo bench -p neondist-compare --bench matrix_vs_numkong` prints it). That is as long as 15 to 30 neondist calls on that collection. neondist reads rows where they are.

## Python `cdist` against NumPy

[`cdist_vs_numpy.txt`](cdist_vs_numpy.txt) comes from the [first baseline's script](../2026-12-19_apple-m1_first-baseline/cdist_vs_numpy.py), which gives the best of five calls, all cores, for squared Euclidean distance at 768 dimensions against 100,000 rows. NumPy computes `‖x‖² + ‖y‖² - 2·x·yᵀ` with the norms of `y` precomputed.

| queries | neondist `cdist` now | first baseline | NumPy (Accelerate) now |
|---:|---:|---:|---:|
| 1 | 6.5 ms | 12.8 ms | 9.4 ms |
| 16 | 12.5 ms | 111.4 ms | 13.8 ms |
| 256 | 241.8 ms | 2457.5 ms | 54.6 ms |

`cdist` now splits the work by blocks of `y`, so `y` is read from DRAM once instead of once per thread, and runs the all-pairs kernels. NumPy's matrix product remains 4.4 times faster at 256 queries. Accelerate's `sgemm` probably runs on the M1's AMX matrix unit, which NEON code cannot use; this was not verified. Its products also round differently: `cdist` returns the same bits as the pairwise kernels.

## Design measurements

### Rows per pass for float kernels

[`rows_4_vs_2.txt`](rows_4_vs_2.txt) and [`rows_4_vs_2_dims.txt`](rows_4_vs_2_dims.txt) compare two builds: every float four-row kernel made of one four-row pass (R=4), and of two two-row passes (R=2).

| f32 dot, Gelem/s | R=4 | R=2 | pairwise |
|---|---:|---:|---:|
| 1×1000×768 (cache) | 16.5 | 14.2 | 12.2 |
| 32×4096×768 (cache) | 15.7 | 11.5 | 10.9 |
| 1×20,000×768 (DRAM) | 8.0 | 10.9 | 10.7 |
| 1×20,000×384 (DRAM) | 12.8 | 12.9 | — |
| 1×20,000×1536 (DRAM) | 5.4 | 10.7 | — |

When the rows came from DRAM, four concurrent f32 row streams moved about 32 GB/s at 768 dimensions, while one or two streams moved about 44 GB/s. That left the four-row kernel slower than the pairwise loop. The loss grows with the distance between the rows: none at 384 dimensions and half the speed at 1536. The cause was not established; DRAM page conflicts or prefetcher limits are untested guesses. f16 and bf16 read half the bytes per element. For them R=4 was as fast as R=2 or up to 10% faster, so they keep four rows.

Hence the f32 all-pairs kernels take the first query over each block of rows, which reads the block from memory, two rows at a time (`*_x4_stream`). The other queries find the block in cache and take four rows at a time. All of them return the same bits.

### Cache block size

[`block_size.txt`](block_size.txt) holds two passes of 32 queries against 4096 rows for each block size.

| Gelem/s | 192 KB | 96 KB | 48 KB | 32 KB |
|---|---:|---:|---:|---:|
| f32 dot | 14.8, 15.5 | 16.8, 22.6 | 22.5, 22.2, 23.6, 23.0 | 23.1, 23.3 |
| i8 dot | 60.6, 57.7 | 94.2, 83.6 | 92.3, 89.1, 91.2 | 93.8, 78.0 |

A 192 KB block fits only in L2. A 32 KB block fits the L1 data cache of nearly every current core: 32 KB or more on x86, 64 to 128 KB on Apple cores. f16 and bf16 changed little (17 to 21 Gelem/s at every size). One 48 KB i8 run fell to 25.9 while the load average was 12, and is left out of the table. neondist now uses 32 KB.

### Tried and dropped: two queries per pass for i8

[`i8_tile.txt`](i8_tile.txt): a kernel taking two queries and four rows per pass needs 12 loads for 16 `SDOT`s, where the four-row kernel needs 10 loads for 8. On 32 queries it ran at 89 Gelem/s against 97 for the four-row kernel in the same runs, so it was dropped. The assembly had no spills. At 97 Gelem/s the four-row kernel issues about 1.9 `SDOT`s per cycle at 3.2 GHz, and NumKong's 103 to 104 is just above 2 per cycle. An `SDOT` throughput of two per cycle on the M1's performance cores would explain both numbers, and would mean that fewer loads cannot help; this was not checked against a reference.

## What this does not show

* Speed on x86. The AVX2 four-row kernels are untimed: f32, f16 and bf16 take two rows per pass, and i8 and Hamming call the pairwise kernels four times.
* Multi-thread scaling of the library itself; only Python `cdist` uses threads.
* Absolute numbers on an idle machine. The ratios rest on interleaved rounds, and absolute throughput may be higher when the machine is idle.

Open question at the time: f16 kernels that use `FMLAL` where FEAT_FHM exists (the M1 has it); see the [next session](../2026-12-20_apple-m1_f16-fmlal/).
