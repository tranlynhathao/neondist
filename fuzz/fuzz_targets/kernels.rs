//! Feeds arbitrary bytes to every kernel of every backend this CPU can run and
//! checks each result with the rules of `crates/neondist/tests/oracle`.
//!
//! `cargo fuzz` builds with AddressSanitizer, and each input sits at the very
//! end of its own allocation, so a kernel that reads one element past either
//! slice fails here even where a normal run would not crash.
//!
//! Input layout: byte 0 selects the element type (low bits) and whether `b`
//! aliases `a` (high bit); byte 1 holds the start offsets of `a` and `b` in
//! elements (0 to 15 each); the remaining bytes are split in two halves that
//! decode to `a` and `b`.

#![no_main]

use libfuzzer_sys::fuzz_target;
use neondist::{Kernels, bf16, f16};

#[path = "../../crates/neondist/tests/oracle/mod.rs"]
mod oracle;

type Check<T> = fn(&Kernels, &[T], &[T]) -> Result<(), String>;

fn run<T: Copy + Default, const N: usize>(
    halves: (&[u8], &[u8]),
    offsets: (usize, usize),
    alias: bool,
    decode: fn([u8; N]) -> T,
    check: Check<T>,
) {
    let len = halves.0.len().min(halves.1.len()) / N;
    // `Box<[T]>` allocates exactly the padding plus the decoded elements.
    let place = |bytes: &[u8], offset: usize| -> Box<[T]> {
        let (chunks, _) = bytes.as_chunks::<N>();
        std::iter::repeat_n(T::default(), offset)
            .chain(chunks[..len].iter().map(|c| decode(*c)))
            .collect()
    };
    let a = place(halves.0, offsets.0);
    let b = place(halves.1, offsets.1);
    let a = &a[offsets.0..];
    let b = if alias { a } else { &b[offsets.1..] };
    for k in Kernels::available() {
        if let Err(e) = check(k, a, b) {
            panic!("{e}");
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&[kind, offsets], rest)) = data.split_first_chunk::<2>() else {
        return;
    };
    let offsets = ((offsets & 15) as usize, (offsets >> 4) as usize);
    let alias = kind & 0x80 != 0;
    let halves = rest.split_at(rest.len() / 2);
    match (kind & 0x7f) % 5 {
        0 => run(
            halves,
            offsets,
            alias,
            f32::from_le_bytes,
            oracle::check_float::<f32>,
        ),
        1 => run(
            halves,
            offsets,
            alias,
            |c| f16::from_bits(u16::from_le_bytes(c)),
            oracle::check_float::<f16>,
        ),
        2 => run(
            halves,
            offsets,
            alias,
            |c| bf16::from_bits(u16::from_le_bytes(c)),
            oracle::check_float::<bf16>,
        ),
        3 => run(halves, offsets, alias, |[c]| c as i8, oracle::check_i8),
        _ => run(halves, offsets, alias, |[c]| c, oracle::check_bits),
    }
});
