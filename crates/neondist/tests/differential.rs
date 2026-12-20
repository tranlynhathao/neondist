//! Random differential tests: every backend this CPU can run, on random
//! lengths, unaligned starts, aliased inputs and special values (NaN,
//! infinities, signed zeros, subnormals, products that overflow), checked with
//! the rules in `oracle/mod.rs`.
//!
//! `NEONDIST_DIFF_ITERS` sets the number of random cases (default 3000, 40
//! under Miri); `NEONDIST_DIFF_SEED` changes the seed. A failure prints the
//! seed and case number needed to replay it.

mod oracle;

use neondist::{Kernels, bf16, f16};
use oracle::{Float, check_bits, check_float, check_i8, f16_from_f32, f16_to_f64, pow2};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn backends() -> Vec<&'static Kernels> {
    Kernels::available()
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[derive(Debug, Clone, Copy)]
enum Mode {
    /// Uniform in [-1, 1).
    Uniform,
    /// Magnitudes from subnormal to 2^50: products never overflow, so results
    /// are checked against the rounding bound, subnormal range included.
    Wide,
    /// Mostly small values, mixed with NaN, infinities, signed zeros,
    /// subnormals and values whose products overflow.
    Special,
    /// Arbitrary bit patterns.
    Raw,
}

const MODES: [Mode; 4] = [Mode::Uniform, Mode::Wide, Mode::Special, Mode::Raw];

const SPECIAL_F32: [f32; 14] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    -3.0,
    1e-40,
    -1e-45,
    f32::MIN_POSITIVE,
    1e30,
    -1e30,
    f32::MAX,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

fn gen_f32(rng: &mut Rng, mode: Mode) -> f32 {
    match mode {
        Mode::Uniform => (rng.unit() * 2.0 - 1.0) as f32,
        Mode::Wide => {
            let exp = rng.below(200) as i32 - 149;
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            (sign * (1.0 + rng.unit()) * pow2(exp)) as f32
        }
        Mode::Special => {
            if rng.below(4) == 0 {
                SPECIAL_F32[rng.below(SPECIAL_F32.len() as u64) as usize]
            } else {
                (rng.unit() * 8.0 - 4.0) as f32
            }
        }
        Mode::Raw => f32::from_bits(rng.next() as u32),
    }
}

fn gen_f16(rng: &mut Rng, mode: Mode) -> f16 {
    match mode {
        Mode::Wide => {
            // Any finite f16: products stay below 2^32.
            let bits = rng.next() as u16;
            f16::from_bits(if bits & 0x7c00 == 0x7c00 {
                bits & 0x83ff
            } else {
                bits
            })
        }
        Mode::Raw => f16::from_bits(rng.next() as u16),
        Mode::Special if rng.below(4) == 0 => {
            const BITS: [u16; 9] = [
                0, 0x8000, 0x3c00, 0xbc00, 0x7bff, 0x0001, 0x7c00, 0xfc00, 0x7e00,
            ];
            f16::from_bits(BITS[rng.below(BITS.len() as u64) as usize])
        }
        _ => f16_from_f32(gen_f32(rng, mode)),
    }
}

fn gen_bf16(rng: &mut Rng, mode: Mode) -> bf16 {
    match mode {
        Mode::Raw => bf16::from_bits(rng.next() as u16),
        _ => bf16::from_f32(gen_f32(rng, mode)),
    }
}

fn gen_i8(rng: &mut Rng, mode: Mode) -> i8 {
    match mode {
        Mode::Special => [-128, 127, -1, 0, 1][rng.below(5) as usize],
        _ => rng.next() as i8,
    }
}

fn gen_byte(rng: &mut Rng, mode: Mode) -> u8 {
    match mode {
        Mode::Special => [0x00, 0xff][rng.below(2) as usize],
        _ => rng.next() as u8,
    }
}

/// A length that is usually short, sometimes long, and sometimes sits on a
/// boundary where integer kernels flush their narrow lanes.
fn gen_len(rng: &mut Rng) -> usize {
    if cfg!(miri) {
        return rng.below(48) as usize;
    }
    match rng.below(40) {
        0 => [
            32_767, 32_768, 32_769, 32_800, 65_535, 65_536, 65_537, 65_568, 131_103,
        ][rng.below(9) as usize],
        1..=4 => rng.below(5000) as usize,
        _ => rng.below(300) as usize,
    }
}

/// Fills `len` elements after `offset` padding elements, so that the slice
/// starts at any alignment and ends exactly at the end of its allocation.
fn padded<T: Copy>(len: usize, offset: usize, mut gen_one: impl FnMut() -> T) -> Box<[T]> {
    (0..offset + len).map(|_| gen_one()).collect()
}

struct Case {
    len: usize,
    offsets: (usize, usize),
    alias: bool,
    mode: Mode,
}

fn run_case<T: Copy>(
    rng: &mut Rng,
    case: &Case,
    mut gen_one: impl FnMut(&mut Rng, Mode) -> T,
    check: impl Fn(&Kernels, &[T], &[T]) -> Result<(), String>,
) -> Result<(), String> {
    let a = padded(case.len, case.offsets.0, || gen_one(rng, case.mode));
    let b = padded(case.len, case.offsets.1, || gen_one(rng, case.mode));
    let a = &a[case.offsets.0..];
    let b = if case.alias { a } else { &b[case.offsets.1..] };
    for k in backends() {
        check(k, a, b)?;
    }
    Ok(())
}

fn float_case<T: Float>(
    rng: &mut Rng,
    case: &Case,
    gen_one: impl FnMut(&mut Rng, Mode) -> T,
) -> Result<(), String> {
    run_case(rng, case, gen_one, check_float::<T>)
}

#[test]
fn backends_agree_with_reference_on_random_inputs() {
    let iters = env_u64("NEONDIST_DIFF_ITERS", if cfg!(miri) { 40 } else { 3000 });
    let seed = env_u64("NEONDIST_DIFF_SEED", 0x5DEE_CE66_D1CE_4E5B);
    eprintln!(
        "backends under test: {:?}, {iters} cases, seed {seed:#x}",
        backends().iter().map(|k| k.name()).collect::<Vec<_>>()
    );
    for i in 0..iters {
        // Each case has its own generator, so a failure replays on its own.
        let mut rng = Rng(seed ^ (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let case = Case {
            len: gen_len(&mut rng),
            offsets: (rng.below(16) as usize, rng.below(16) as usize),
            alias: rng.below(8) == 0,
            mode: MODES[rng.below(4) as usize],
        };
        let result = match rng.below(5) {
            0 => float_case(&mut rng, &case, gen_f32),
            1 => float_case(&mut rng, &case, gen_f16),
            2 => float_case(&mut rng, &case, gen_bf16),
            3 => run_case(&mut rng, &case, gen_i8, check_i8),
            _ => run_case(&mut rng, &case, gen_byte, check_bits),
        };
        if let Err(e) = result {
            panic!(
                "case {i} (seed {seed:#x}, len {}, offsets {:?}, alias {}, mode {:?}): {e}",
                case.len, case.offsets, case.alias, case.mode
            );
        }
    }
}

/// The software f16 conversions the tests use agree with `half` on every f16
/// and on every rounding boundary between neighbouring f16 values.
#[test]
#[cfg_attr(miri, ignore = "half uses F16C, which Miri cannot run")]
fn software_f16_conversion_matches_half() {
    let same = |x: f32| {
        let (ours, theirs) = (f16_from_f32(x), f16::from_f32(x));
        assert!(
            ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
            "{x:e} ({:#010x}): ours {:#06x}, half {:#06x}",
            x.to_bits(),
            ours.to_bits(),
            theirs.to_bits()
        );
    };
    for bits in 0..=u16::MAX {
        let h = f16::from_bits(bits);
        let (ours, theirs) = (f16_to_f64(h), h.to_f64());
        assert!(
            ours == theirs || (ours.is_nan() && theirs.is_nan()),
            "{bits:#06x}"
        );
        if h.is_finite() {
            // Values around h and halfway to its upper neighbour.
            let x = h.to_f32();
            let next = f16::from_bits(bits.wrapping_add(1)).to_f32();
            let mid = ((x as f64 + next as f64) / 2.0) as f32;
            for v in [x, mid] {
                for step in -2_i32..=2 {
                    same(f32::from_bits(v.to_bits().wrapping_add_signed(step)));
                }
            }
        }
    }
    for bits in (0..=u32::MAX).step_by(4099) {
        same(f32::from_bits(bits));
    }
    for x in [
        65_504.0_f32,
        65_519.0,
        65_520.0,
        1e10,
        -1e10,
        f32::INFINITY,
        f32::NAN,
    ] {
        same(x);
    }
}
