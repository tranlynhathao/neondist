# 2026-12-20 — Apple M1, f16 kernels on FMLAL

The `neon-fhm` backend is `neon-dotprod` with the f16 dot and cosine kernels, pairwise and all-pairs, rewritten on `FMLAL`/`FMLAL2` (FEAT_FHM). One instruction multiplies four f16 pairs and adds the products to four f32 lanes without rounding the products. The product of two f16 values is exact in f32, so one `FMLAL` gives the same bits as `FCVTL`, `FCVTL` and `FMLA`, the three instructions it replaces. The kernels keep the accumulators and order of additions of the `neon-dotprod` kernels, and `tests/same_bits.rs` checks that both return the same bits on random and special values.

## Conditions

As in the [all-pairs session](../2026-12-20_apple-m1_matrix/), on the same Apple M1 with rustc 1.99.0 stable and NumKong 7.8.7. The machine was quieter for these runs: load averages 3 to 5 on 8 cores, recorded in each file.

Raw outputs:

* [`backends.txt`](backends.txt): `cargo run --release --example backends -- 25 --no-scalar`, every SIMD backend of this CPU in interleaved rounds (25 rounds, about 10 ms each, rotating order, median).
* [`matrix_ab.txt`](matrix_ab.txt): `cargo run --release -p neondist-compare --example matrix_ab -- 25`, with neondist on `neon-fhm`, the method of the all-pairs session.

## FMLAL against FCVTL + FMLA

From `backends.txt`, single thread, 768 dimensions unless stated, in Gelem/s:

| f16 kernel | `neon-dotprod` | `neon-fhm` | speed-up |
|---|---:|---:|---:|
| dot, one pair | 13.0 | 17.5 | 1.35 |
| dot, one pair, 1536 | 13.2 | 17.8 | 1.35 |
| dot, 1×1000 | 20.9 | 31.1 | 1.48 |
| dot, 1×20,000 | 19.2 | 27.5 | 1.44 |
| dot, 32×4096 | 21.2 | 41.8 | 1.97 |
| cosine, one pair | 6.6 | 7.0 | 1.06 |
| cosine, 1×1000 | 12.9 | 19.0 | 1.47 |
| cosine, 32×4096 | 12.6 | 18.7 | 1.48 |

The all-pairs dot gains the most. There the query's conversion is shared by four rows, and each eight f16 elements of a row cost two `FCVTL` and two `FMLA` without FHM but two `FMLAL` with it: half the work for the vector pipes. Pairwise cosine gains only 6%. It is probably bound by its six dependency chains rather than by instruction count; this was not measured.

The other kernels are identical code on `neon-dotprod` and `neon-fhm`, and they measured within 2% of each other in every row of the file. That spread is the noise between candidates in one run.

The absolute numbers moved more than that between runs. `backends.txt` measured i8 dot at 32×4096 at 53 Gelem/s, while `matrix_ab.txt`, two minutes later, measured 96 for the same kernel. The cause was not established. macOS placing the thread on an efficiency core for part of a run is a likely one, but it is untested. Compare candidates within one file, not absolute numbers across files.

## Against NumKong

From `matrix_ab.txt`, in Gelem/s, `neondist / NumKong`:

| kernel | 1×1000 | 1×20,000 | 32×4096 |
|---|---:|---:|---:|
| f16 dot | 30.6 / 24.7 | 21.9 / 17.9 | 40.7 / 25.0 |
| bf16 dot | 20.6 / 22.1 | 18.3 / 17.3 | 21.2 / 22.7 |
| i8 dot | 62.0 / 63.2 | 53.2 / 52.3 | 96.4 / 103.4 |
| Hamming (128 B) | 43.3 / 39.9 | 44.0 / 42.4 | 42.4 / 40.7 |
| f32 dot | 14.5 / 9.8 | 10.6 / 3.8 | 23.2 / 10.5 |

f16 dot moved from a NumKong lead of 6 to 19% to a neondist lead of 23 to 63%. NumKong reports `neonfhm` as well, so the remaining difference lies in the kernels, not the instruction set. NumKong still leads in bf16 and i8 by 2 to 7% except on the DRAM-bound shape. The f32 rows compare different accuracy: NumKong accumulates in f64.

## What this does not show

* CPUs other than the M1. CPUs without FEAT_FHM stay on `neon-dotprod`. CI also runs the bit-identity test on its Linux AArch64 runner.
* Why pairwise f16 cosine stays slow. More accumulators would help, but would change the order of additions in both the pairwise and the all-pairs kernels.
