# Performance log

One folder per measurement session, named `<date>_<machine>_<what changed>`, holding the raw tool output and a short README: conditions, the numbers that matter, what explains them, and what they do not show.

Rules that keep the log honest:

* Keep the raw output next to every table, and the command that produced it.
* Record the machine, toolchain and how busy the machine was.
* Before comparing with another library, check that it ran its SIMD path (`crates/compare/tests/simsimd_caps.rs` does this for SimSIMD; the `accuracy` example prints NumKong's capabilities). Inside a sandbox that hides `sysctl hw.optional.*`, both libraries silently fall back to portable C.
* A speed-up claim names the baseline and the dimension, and says why the gap exists.

| session | summary |
|---|---|
| [2026-12-19 Apple M1, first baseline](2026-12-19_apple-m1_first-baseline/) | v0.1 kernels before tuning; vs SimSIMD 6.5.16; L1-to-DRAM throughput |
| [2026-12-20 Apple M1, against NumKong](2026-12-20_apple-m1_vs-numkong/) | rounding error and i8 limits vs NumKong 7.8.7; speed ordering on a loaded machine |
| [2026-12-20 Apple M1, all-pairs kernels](2026-12-20_apple-m1_matrix/) | all-pairs kernels vs a pairwise loop and NumKong's packed matrices (interleaved rounds); `cdist` vs NumPy; rows per pass and cache block size |
| [2026-12-20 Apple M1, f16 on FMLAL](2026-12-20_apple-m1_f16-fmlal/) | `neon-fhm` against `neon-dotprod` (same bits); all-pairs vs NumKong again with FMLAL |
| [2026-12-20 Apple M1, f32 in f64](2026-12-20_apple-m1_f32-in-f64/) | `*_f32_f64` kernels: rounding error and speed against NumKong at equal accuracy |
