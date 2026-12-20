# neondist

SIMD distance kernels for embedding vectors, written in pure Rust, with Apple Silicon as the first target.

`neondist` computes inner products, squared Euclidean distances, cosine distances and Hamming distances between vectors of `f32`, `f16`, `bf16`, `i8` and packed bits, one pair at a time or between every row of one matrix and every row of another. Its NEON kernels are written by hand for AArch64 (Apple M-series, Graviton, Ampere), with AVX2 kernels for x86-64 and a scalar fallback everywhere else. The best kernel set is picked at run time. There is no C or C++ toolchain to install and no BLAS to link, and the same code builds both a Rust crate and a Python package.

> **Status: 0.1, experimental.** The API may change. CI runs the full test suite on every backend on Linux and Windows x86-64 (`avx2`), Linux AArch64 and macOS on Apple Silicon (`neon-fhm`), and fails when the expected backend is missing. Performance has been measured on Apple M1 only: the AVX2 kernels pass the tests but have not been benchmarked or tuned yet.

## Kernels

| | `scalar` | `neon` | `neon-dotprod` | `neon-fhm` | `avx2` |
|---|:-:|:-:|:-:|:-:|:-:|
| f32: dot, l2sq, cosine | ✓ | ✓ | ✓ | ✓ | ✓ |
| f32 summed in f64: dot, l2sq, cosine | ✓ | ✓ (`fcvtl`) | ✓ | ✓ | ✓ (`vcvtps2pd`) |
| f16: dot, l2sq, cosine | ✓ | ✓ (`fcvtl`) | ✓ | ✓ (`fmlal` for dot, cosine) | ✓ (F16C) |
| bf16: dot, l2sq, cosine | ✓ | ✓ | ✓ | ✓ | ✓ |
| i8: dot, l2sq, cosine | ✓ | ✓ (`smull`/`sadalp`) | ✓ (`sdot`/`udot`) | ✓ | ✓ (`vpmaddwd`) |
| binary: hamming | ✓ | ✓ (`cnt`) | ✓ | ✓ | ✓ (`vpshufb` popcount) |

`neon-dotprod` needs the ARMv8.2 dot-product extension, which every Apple M-series chip has. `neon-fhm` also needs FEAT_FHM, which every Apple M-series chip has too. Its `fmlal` multiplies f16 values and accumulates in f32 in one instruction, and its results have the same bits as those of `neon-dotprod`. `avx2` needs AVX2, FMA and F16C (Intel Haswell and AMD Zen or later).

Every kernel also has an all-pairs form (`Kernels::*_matrix`, e.g. `dot_f32_matrix`) that compares every row of one matrix with every row of another. It shares each query's loads across four rows and keeps blocks of rows in the L1 cache, and every cell has the same bits as the pairwise kernel on that pair. On AVX2 the i8, Hamming and f64-summed f32 forms still call the pairwise kernels four times.

## Rust

```toml
[dependencies]
neondist = { git = "https://github.com/tranlynhathao/neondist" }   # not on crates.io yet
```

```rust
let a = vec![0.1_f32; 768];
let b = vec![0.2_f32; 768];
let d = neondist::l2sq_f32(&a, &b);
let c = neondist::cosine_f32(&a, &b);

// i8 kernels are exact for any length and return 64-bit integers.
let qa = vec![-3_i8; 1536];
let qb = vec![7_i8; 1536];
assert_eq!(neondist::dot_i8(&qa, &qb), -21 * 1536);

// Sums in f64 for long vectors or heavy cancellation; f32 products are exact in f64.
let wide: f64 = neondist::dot_f32_f64(&a, &b);

// Every query against every row, rows stored back to back: out[i * n + j].
// Each cell has the same bits as l2sq_f32 on that pair, only faster.
let queries = vec![0.1_f32; 768 * 4];
let rows = vec![0.5_f32; 768 * 1000];
let mut out = vec![0.0_f32; 4 * 1000];
neondist::l2sq_f32_matrix(&queries, &rows, 768, &mut out);

// Inspect or choose the backend.
println!("{}", neondist::Kernels::best().name());       // e.g. "neon-fhm"
let scalar = neondist::Kernels::scalar();               // for comparisons
```

`f16` and `bf16` are the types from the [`half`](https://crates.io/crates/half) crate, re-exported as `neondist::f16` and `neondist::bf16`.

## Python

```bash
pip install maturin
maturin develop --release -m crates/neondist-py/Cargo.toml   # not on PyPI yet
```

```python
import numpy as np
import neondist

a = np.random.rand(768).astype(np.float32)
b = np.random.rand(768).astype(np.float32)
neondist.cosine(a, b)

q = np.random.rand(1, 768).astype(np.float32)
y = np.random.rand(100_000, 768).astype(np.float32)
d = neondist.cdist(q, y, metric="l2sq")   # (1, 100000) float32, all cores, GIL released
d64 = neondist.cdist(q, y, metric="dot", accumulate="f64")   # float64, sums in float64

neondist.backend()                         # 'neon-fhm'
```

`cdist` runs the all-pairs kernels on all cores and returns, in every cell, the same bits as the pairwise function. On the M1, for squared Euclidean distance at 768 dimensions against 100,000 rows, it took 6.5 ms for one query and 12.5 ms for 16, against 9.4 ms and 13.8 ms for NumPy with Accelerate (`‖x‖² + ‖y‖² - 2·x·yᵀ`). For many float32 queries a BLAS matrix product is faster: 54.6 ms against 241.8 ms for 256 queries ([measurements](docs/perf-log/2026-12-20_apple-m1_matrix/)).

`dot`, `l2sq` and `cosine` take float32, float16 or int8 arrays; `hamming` takes uint8 bit-packed arrays. Arrays are read in place without copying, so they must be C-contiguous. `cdist` returns float32, or int64 for int8 `dot`/`l2sq` and for `hamming`. With `accumulate="f64"`, float32 inputs are summed in float64, and `cdist` returns float64.

## Behaviour

* **Dispatch.** `Kernels::best()` checks CPU features once, caches the fastest backend, and the free functions use it. Set `NEONDIST_BACKEND=scalar` (or `neon`, `neon-dotprod`, `neon-fhm`, `avx2`) before the first call to force a backend.
* **Floating point.** Kernels accumulate in `f32`; `f16` and `bf16` inputs are widened to `f32` exactly first. SIMD kernels add in a different order from a sequential loop, so the last bits can differ from it. Measured on the M1, the worst f32 dot-product error over 20 random trials stayed below one f32 epsilon of Σ|a·b| up to 1536 dimensions and reached 20 epsilon for a million positive terms; a sequential f32 loop reached 1440. The `*_f32_f64` kernels sum in f64 instead: their worst relative error for a million positive terms was 3.1e-15, against 1.2e-14 for NumKong, which also sums f32 in f64 ([measurements](docs/perf-log/2026-12-20_apple-m1_vs-numkong/), [f64 sums](docs/perf-log/2026-12-20_apple-m1_f32-in-f64/)).
* **Integers.** Narrow SIMD lanes are flushed into a 64-bit total long before any can overflow (every 65,536 elements for `i8`, every 32,768 bytes for NEON Hamming), so `dot_i8`, `l2sq_i8` and `hamming_bits` are exact for any length.
* **Cosine.** `1 - cos(a, b)` clamped to `[0, 2]`; `0` when both vectors are zero, `1` when exactly one is, NaN if an input contains NaN.
* **Lengths.** Every function panics in Rust (raises `ValueError` in Python) when the two inputs differ in length.
* **Stable Rust only.** The f16 conversion instruction `fcvtl` has no stable intrinsic yet, so it is emitted with `asm!`.

## Performance

These were measured on an Apple M1 at 1536 dimensions, with one run on a machine that was not isolated. The raw output and the conditions are in [`docs/perf-log`](docs/perf-log/2026-12-19_apple-m1_first-baseline/).

| kernel | neondist | SimSIMD 6.5.16 |
|---|---:|---:|
| f32 dot | 102 ns | 433 ns |
| f16 dot | 116 ns | 453 ns |
| f32 cosine | 234 ns | 464 ns |
| hamming (1024 bytes) | 21 ns | 40 ns |

SimSIMD 6.5.16 runs a single FMA dependency chain in its NEON f32 kernels, while neondist keeps four. On the M1, SimSIMD's bf16 and i8 kernels fall back to portable C, because they require FEAT_BF16 and I8MM, which the M1 lacks, so those rows are left out here.

Against NumKong 7.8.7, SimSIMD's successor, neondist was faster in every kernel at 768 and 1536 dimensions in two runs, but those runs were on a heavily loaded M1, so only the ordering is reported until an idle run replaces them. Part of that f32 gap is a trade, since NumKong sums f32 in f64. At equal accuracy, neondist's `*_f32_f64` kernels were 2.1 to 3.5 times as fast as NumKong's pairwise kernels ([measurements](docs/perf-log/2026-12-20_apple-m1_f32-in-f64/)). For f16, bf16, i8 and Hamming neondist was faster with equal or lower error, and its 64-bit integer results stay exact on vectors long enough to overflow NumKong's 32-bit ones ([measurements](docs/perf-log/2026-12-20_apple-m1_vs-numkong/)).

The all-pairs kernels were timed on one thread against NumKong's packed-matrix kernels, at 768 dimensions (128 bytes for Hamming). Every candidate ran once per round, in rotating order, and the table gives the median of 25 rounds in Gelem/s. NumKong's one-time packing of the rows is not counted ([measurements](docs/perf-log/2026-12-20_apple-m1_f16-fmlal/), [f64 sums](docs/perf-log/2026-12-20_apple-m1_f32-in-f64/), [method](docs/perf-log/2026-12-20_apple-m1_matrix/)).

| kernel | 1 query × 20,000 rows: neondist | NumKong | 32 queries × 4096 rows: neondist | NumKong |
|---|---:|---:|---:|---:|
| f32 dot | 10.6 | 3.8 | 23.2 | 10.5 |
| f32 cosine | 11.2 | 4.3 | 18.4 | 10.7 |
| f32 dot, both in f64 | 8.2 | 3.9 | 9.9 | 10.3 |
| f32 cosine, both in f64 | 5.9 | 3.5 | 6.4 | 10.0 |
| f16 dot | 21.9 | 17.9 | 40.7 | 25.0 |
| bf16 dot | 18.3 | 17.3 | 21.2 | 22.7 |
| i8 dot | 53.2 | 52.3 | 96.4 | 103.4 |
| Hamming | 44.0 | 42.4 | 42.4 | 40.7 |

neondist leads in f16 dot by 23 to 63% and in Hamming by 4 to 9%. NumKong leads in bf16 and i8 by 2 to 7%, except on the shape that streams from DRAM. The first two f32 rows set neondist's f32 sums against NumKong's f64 sums. With both in f64, dot is within 5% on cached rows. NumKong's packed cosine leads there by 1.6 times; it may store each row's norm when packing (not verified), while neondist computes each row's norm again for every query. On the shape that streams from DRAM, neondist is 1.7 to 2.1 times as fast in both.

Reproduce with:

```bash
cargo bench -p neondist                                  # every backend, every kernel
cargo run --release -p neondist-compare --example matrix_ab   # all-pairs against NumKong, interleaved rounds
cargo run --release --example backends                   # every backend of this CPU against the others, interleaved
cargo bench -p neondist-compare --bench vs_simsimd       # against SimSIMD (builds its C code)
cargo bench -p neondist-compare --bench vs_numkong       # against NumKong (builds its C code)
cargo run --release -p neondist-compare --example accuracy   # rounding error and integer limits vs NumKong
cargo run --release --example throughput                 # GB/s from L1 to DRAM
```

## Layout

```
crates/neondist/        the library: src/{dispatch,scalar,aarch64,x86_64}.rs, tests, benches, examples
crates/neondist-py/     PyO3 + maturin bindings, Python tests and type stubs
crates/compare/         benchmarks against other libraries (not published)
fuzz/                   cargo-fuzz targets that check every kernel on arbitrary bytes
docs/perf-log/          dated measurement sessions with raw outputs
```

## Development

```bash
cargo test --release                    # core tests on every backend this CPU supports
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target x86_64-apple-darwin -p neondist --all-targets   # type-check the AVX2 code from a Mac
```

The tests run every kernel of every available backend against an `f64`/`i64` reference, including exact checks on integer-valued data and overflow checks on 200,000-element `i8` vectors. CI sets `NEONDIST_REQUIRE_BACKEND` so that a runner missing the expected SIMD backend fails instead of quietly testing scalar code.

The `unsafe` SIMD code is checked four more ways, all in CI:

* **Differential tests** (`tests/differential.rs`) run random cases with random lengths, unaligned starts, aliased inputs and special values (NaN, infinities, signed zeros, subnormals, products that overflow). The rules in `tests/oracle/` say what each result must be in any summation order: exact for integers, within a rounding bound for floats when nothing can overflow, and the forced NaN or infinity otherwise.
* **Miri** interprets the scalar and AVX2 kernels and reports any out-of-bounds read or other undefined behaviour. It cannot run NEON intrinsics or the inline assembly that `half` uses for f16 on AArch64, so it runs with an x86-64 target, which also works from a Mac.
* **AddressSanitizer** runs the test suite on x86-64 and AArch64 Linux, so a read one element past an input fails.
* **Fuzzing** (`fuzz/`) feeds arbitrary bytes through the same rules under AddressSanitizer, with each input at the end of its own allocation. A second target checks that every cell of the all-pairs kernels has the bits of the pairwise kernel.

```bash
NEONDIST_DIFF_ITERS=1000000 cargo test --release --test differential     # longer random run
RUSTFLAGS="-Ctarget-feature=+avx2,+fma,+f16c" \
  cargo +nightly miri test -p neondist --target x86_64-apple-darwin --tests   # Miri on the AVX2 kernels, also from a Mac
RUSTFLAGS=-Zsanitizer=address \
  cargo +nightly test -Zbuild-std -p neondist --target aarch64-apple-darwin --release --tests
cd fuzz && cargo +nightly fuzz run kernels -- -max_total_time=300         # needs `cargo install cargo-fuzz`
cd fuzz && cargo +nightly fuzz run matrix -- -max_total_time=300
```

## Roadmap

1. Benchmark and tune the AVX2 kernels on x86 hardware, with four-row AVX2 kernels for i8, Hamming and f64-summed f32; add AVX-512 (VNNI for i8, VPOPCNTDQ for hamming).
2. The last few percent in bf16 and i8 all-pairs, where NumKong leads by up to 7% (two-query i8 tiles were tried and were slower on the M1).
3. All-pairs cosine that computes each row's norm once per call rather than once per query, where NumKong's packed kernel leads at f64 accuracy.
4. Close the open questions in the perf log: unrolling and load pairing on M1, f16 conversion cost, i8 throughput dips, and why four row streams from DRAM are slower than two.
5. Compare against FAISS and BLAS `sgemv` for the one-to-many case.
6. Wheels for PyPI (maturin-action) and a crates.io release.
7. SVE/SVE2 kernels (Graviton 3/4) and a `no_std` build with compile-time dispatch.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
