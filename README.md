# neondist

SIMD distance kernels for embedding vectors, written in pure Rust, with Apple Silicon as the first target.

`neondist` computes inner products, squared Euclidean distances, cosine distances and Hamming distances between vectors of `f32`, `f16`, `bf16`, `i8` and packed bits. Its NEON kernels are written by hand for AArch64 (Apple M-series, Graviton, Ampere), with AVX2 kernels for x86-64 and a scalar fallback everywhere else. The best kernel set is picked at run time. There is no C or C++ toolchain to install and no BLAS to link, and the same code builds both a Rust crate and a Python package.

> **Status: 0.1, experimental.** The API may change. CI runs the full test suite on every backend on Linux and Windows x86-64 (`avx2`), Linux AArch64 and macOS on Apple Silicon (`neon-dotprod`), and fails when the expected backend is missing. Performance has been measured on Apple M1 only: the AVX2 kernels pass the tests but have not been benchmarked or tuned yet.

## Kernels

| | `scalar` | `neon` | `neon-dotprod` | `avx2` |
|---|:-:|:-:|:-:|:-:|
| f32: dot, l2sq, cosine | ✓ | ✓ | ✓ | ✓ |
| f16: dot, l2sq, cosine | ✓ | ✓ (`fcvtl`) | ✓ | ✓ (F16C) |
| bf16: dot, l2sq, cosine | ✓ | ✓ | ✓ | ✓ |
| i8: dot, l2sq, cosine | ✓ | ✓ (`smull`/`sadalp`) | ✓ (`sdot`/`udot`) | ✓ (`vpmaddwd`) |
| binary: hamming | ✓ | ✓ (`cnt`) | ✓ | ✓ (`vpshufb` popcount) |

`neon-dotprod` needs the ARMv8.2 dot-product extension, which every Apple M-series chip has. `avx2` needs AVX2, FMA and F16C (Intel Haswell and AMD Zen or later).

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

// One query against many rows stored back to back.
let rows = vec![0.5_f32; 768 * 1000];
let dists: Vec<f32> = rows.chunks_exact(768).map(|r| neondist::l2sq_f32(&a, r)).collect();

// Inspect or choose the backend.
println!("{}", neondist::Kernels::best().name());       // e.g. "neon-dotprod"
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

neondist.backend()                         # 'neon-dotprod'
```

`cdist` loops over pairs. That suits one or a few queries against many rows, where the scan is memory-bound. With many float32 queries a BLAS matrix product (`x @ y.T`) is much faster: on the M1, NumPy with Accelerate beat `cdist` 3x to 30x for 16 to 256 queries, while `cdist` was ahead for a single query ([measurements](docs/perf-log/2026-12-19_apple-m1_first-baseline/)). A blocked many-to-many kernel is on the roadmap.

`dot`, `l2sq` and `cosine` take float32, float16 or int8 arrays; `hamming` takes uint8 bit-packed arrays. Arrays are read in place without copying, so they must be C-contiguous. `cdist` returns float32, or int64 for int8 `dot`/`l2sq` and for `hamming`.

## Behaviour

* **Dispatch.** `Kernels::best()` checks CPU features once, caches the fastest backend, and the free functions use it. Set `NEONDIST_BACKEND=scalar` (or `neon`, `neon-dotprod`, `avx2`) before the first call to force a backend.
* **Floating point.** Kernels accumulate in `f32`; `f16` and `bf16` inputs are widened to `f32` exactly first. SIMD kernels add in a different order from a sequential loop, so the last bits can differ from it. Measured on the M1, the worst f32 dot-product error over 20 random trials stayed below one f32 epsilon of Σ|a·b| up to 1536 dimensions and reached 20 epsilon for a million positive terms; a sequential f32 loop reached 1440. Libraries that accumulate f32 in f64, such as NumKong, are more accurate on very long vectors ([measurements](docs/perf-log/2026-12-20_apple-m1_vs-numkong/)).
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

Against NumKong 7.8.7, SimSIMD's successor, neondist was faster in every kernel at 768 and 1536 dimensions in two runs, but those runs were on a heavily loaded M1, so only the ordering is reported until an idle run replaces them. Part of the f32 gap is a trade: NumKong accumulates f32 in f64. For f16, bf16, i8 and Hamming neondist was faster with equal or lower error, and its 64-bit integer results stay exact on vectors long enough to overflow NumKong's 32-bit ones ([measurements](docs/perf-log/2026-12-20_apple-m1_vs-numkong/)).

Reproduce with:

```bash
cargo bench -p neondist                                  # every backend, every kernel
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

1. Benchmark and tune the AVX2 kernels on x86 hardware; add AVX-512 (VNNI for i8, VPOPCNTDQ for hamming).
2. Close the open questions in the perf log: unrolling and load pairing on M1, f16 conversion cost, i8 throughput dips.
3. An f32 mode that accumulates in f64, to reach NumKong's accuracy on long vectors without its speed cost.
4. One-to-many and many-to-many kernels that block for cache instead of looping over pairs.
5. Compare against NumKong, FAISS and BLAS `sgemv` for the one-to-many case.
6. Wheels for PyPI (maturin-action) and a crates.io release.
7. SVE/SVE2 kernels (Graviton 3/4) and a `no_std` build with compile-time dispatch.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
