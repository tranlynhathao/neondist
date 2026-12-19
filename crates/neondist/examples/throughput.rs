//! Achieved bandwidth of the dot-product kernels as the working set grows
//! from L1 to DRAM, for every backend and three element widths.
//!
//! cargo run --release --example throughput
//!
//! Small vectors show the compute ceiling of a kernel; large ones show the
//! memory ceiling, where narrower types (f16, i8) win by moving fewer bytes
//! per element. Compare the DRAM rows with your machine's memory bandwidth.

use std::hint::black_box;
use std::time::Instant;

use neondist::{Kernels, f16};

/// Elements per vector; two vectors are read per call.
const SIZES: [usize; 4] = [1 << 10, 1 << 14, 1 << 18, 1 << 25];

fn human(bytes: usize) -> String {
    match bytes {
        b if b >= 1 << 20 => format!("{} MiB", b >> 20),
        b => format!("{} KiB", b >> 10),
    }
}

/// Best-of-5 seconds per call, each trial covering about 2^28 elements.
fn time_per_call(n: usize, mut f: impl FnMut()) -> f64 {
    let reps = ((1_usize << 28) / n).max(1);
    f(); // warm caches and the dispatch table
    (0..5)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_secs_f64() / reps as f64
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    println!(
        "{:<13} {:<5} {:>9} {:>12} {:>10} {:>12}",
        "backend", "type", "elements", "working set", "GB/s", "Gelem/s"
    );
    for k in Kernels::available() {
        for n in SIZES {
            let a32 = vec![0.5_f32; n];
            let b32 = vec![0.25_f32; n];
            let a16 = vec![f16::from_f32(0.5); n];
            let b16 = vec![f16::from_f32(0.25); n];
            let a8 = vec![3_i8; n];
            let b8 = vec![-2_i8; n];

            let rows = [
                (
                    "f32",
                    4,
                    time_per_call(n, || {
                        black_box(k.dot_f32(black_box(&a32), black_box(&b32)));
                    }),
                ),
                (
                    "f16",
                    2,
                    time_per_call(n, || {
                        black_box(k.dot_f16(black_box(&a16), black_box(&b16)));
                    }),
                ),
                (
                    "i8",
                    1,
                    time_per_call(n, || {
                        black_box(k.dot_i8(black_box(&a8), black_box(&b8)));
                    }),
                ),
            ];
            for (ty, width, secs) in rows {
                let gbs = (2 * n * width) as f64 / secs / 1e9;
                let gelem = n as f64 / secs / 1e9;
                let set = human(2 * n * width);
                println!(
                    "{:<13} {:<5} {:>9} {:>12} {:>10.1} {:>12.2}",
                    k.name(),
                    ty,
                    n,
                    set,
                    gbs,
                    gelem
                );
            }
        }
    }
}
