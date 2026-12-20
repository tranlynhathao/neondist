# 2026-12-20 — Apple M1, f32 accumulated in f64

The `*_f32_f64` kernels widen f32 inputs to f64 and accumulate in f64, as NumKong's f32 kernels do. This session measures their rounding error and compares their speed with NumKong at equal accuracy. The earlier f32 comparisons set neondist's f32 accumulators against NumKong's f64 ones.

## Conditions

Apple M1, rustc 1.99.0 stable, NumKong 7.8.7 with capabilities `0x73` (`neon`, `neonhalf`, `neonsdot`, `neonfhm`), code at commit `6287315`. The machine was busy: load averages 9 to 11 on 8 cores, recorded in the file. The timing method rotates the candidates within each round, so ratios within a case are more reliable than absolute numbers.

Raw outputs:

* [`matrix_ab_wide.txt`](matrix_ab_wide.txt): `cargo run --release -p neondist-compare --example matrix_ab -- 25 wide`. Single thread, 768 dimensions, 25 rounds of about 10 ms per candidate, median. NumKong packs the rows once, before timing.
* [`accuracy.txt`](accuracy.txt): `cargo run --release -p neondist-compare --example accuracy`. Worst error of 20 trials against a compensated f64 reference of the exact products.

## Rounding error

Worst relative error of the dot product on positive data, from `accuracy.txt`:

| n | neondist f32 | neondist f64 | NumKong | plain f32 loop |
|---:|---:|---:|---:|---:|
| 1536 | 1.0e-7 | 1.5e-16 | 4.5e-16 | 1.2e-6 |
| 65,536 | 2.9e-7 | 8.9e-16 | 2.7e-15 | 5.2e-6 |
| 1,048,576 | 2.4e-6 | 3.1e-15 | 1.2e-14 | 1.7e-4 |

Both f64 kernels are eight to nine orders of magnitude more accurate than f32 accumulation. neondist's was 3 to 4 times more accurate than NumKong's in these trials. A plausible reason is that neondist's NEON kernel splits the sum over 16 f64 lanes, so each lane adds fewer terms; NumKong's kernel was not read to confirm this.

## Speed at equal accuracy

From `matrix_ab_wide.txt`, in Gelem/s:

| kernel | shape | neondist all-pairs | neondist pairwise | NumKong pairwise | NumKong packed |
|---|---|---:|---:|---:|---:|
| dot | 1×1000 | 10.1 | 7.9 | 3.8 | 9.6 |
| dot | 1×20,000 | 8.2 | 7.5 | 3.6 | 3.9 |
| dot | 32×4096 | 9.9 | 7.5 | 3.6 | 10.3 |
| l2sq | 1×1000 | 7.3 | 6.0 | 1.7 | |
| l2sq | 1×20,000 | 6.7 | 5.8 | 1.7 | |
| l2sq | 32×4096 | 7.2 | 5.8 | 1.7 | |
| cosine | 1×1000 | 6.7 | 4.7 | 1.6 | 9.4 |
| cosine | 1×20,000 | 5.9 | 4.5 | 1.6 | 3.5 |
| cosine | 32×4096 | 6.4 | 4.4 | 1.5 | 10.0 |

NumKong's packed Euclidean kernel returns the square root, not the squared distance, so it has no l2sq column here.

* Pairwise, neondist was 2.1 to 3.5 times as fast as NumKong's pairwise kernels. Its pairwise f64 dot spends 16 widening conversions and 8 FMAs on 16 elements. If the M1's four vector pipes each complete one of these per cycle, that allows about 8.5 Gelem/s at 3.2 GHz; it measured 7.5 to 7.9. The throughput of the conversions was assumed, not measured.
* All-pairs dot matched NumKong's packed kernel on the two cached shapes (the medians differ by 5% and 3%, in opposite directions) and was 2.1 times as fast on 1×20,000. There, 61 MB of rows stream from DRAM and NumKong's packed kernel ran at about the speed of its pairwise one.
* All-pairs cosine was 1.4 to 1.6 times slower than NumKong's packed kernel on the cached shapes and 1.7 times as fast on 1×20,000. NumKong's packed buffer holds 4 bytes per element plus 8 bytes per row (`dots_packed_size`, checked for 1, 1000 and 4096 rows of 768). If those 8 bytes are the row's norm, computed when packing, its cosine costs what its dot costs, which matches its numbers; this was not verified. neondist computes every row's norm in every call, once per query.

## How the all-pairs kernels keep the pairwise bits

The pairwise NEON kernel keeps eight f64x2 accumulators per pair, for 16 elements per step, so that the FMAs do not wait on each other. Four rows would need 32 accumulators, as many as the register file. The four-row kernel therefore makes two passes. The first computes accumulators 0 to 3 and the tail, the second accumulators 4 to 7. The halves are combined in the pairwise kernel's order, so every cell has the pairwise result's bits. At 768 dimensions four rows take 12 KB, so the second pass reads them from L1. Cosine does the same with its three sets of four accumulators, and computes the query's norm once for the four rows.

A test with products of values in [-1, 1] could not tell a changed order of additions from the right one: such short sums are often exact in f64. A planted regrouping of two accumulators passed it. The matrix test now draws significands over exponents from 2^-40 to 2^40, and the same plant fails it.

## What this does not show

* AVX2: its f64 all-pairs kernels call the pairwise kernel four times and were not timed here.
* Whether NumKong's extra bytes per row are norms, and whether its pairwise kernels could be faster when called another way.
* Cost of NumKong's packing, which these numbers leave out; see the [all-pairs session](../2026-12-20_apple-m1_matrix/).
