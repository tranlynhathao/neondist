//! Backends that differ from another only in the instructions they use must
//! return the same bits as it (any NaN counts as equal to any NaN, since Rust
//! leaves NaN payloads unspecified).

use neondist::{Kernels, f16};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Arbitrary f16 bit patterns (NaN, infinities, subnormals included) or,
    /// half of the time, finite values of moderate size.
    fn f16s(&mut self, len: usize) -> Vec<f16> {
        let raw = self.next().is_multiple_of(2);
        (0..len)
            .map(|_| {
                let bits = self.next() as u16;
                if raw {
                    f16::from_bits(bits)
                } else {
                    // exponent field 9..=20: magnitudes from about 2^-6 to 2^5
                    f16::from_bits((bits & 0x83ff) | ((9 + (bits >> 10) % 12) << 10))
                }
            })
            .collect()
    }
}

fn same(x: f32, y: f32) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

fn lengths() -> Vec<usize> {
    let mut v: Vec<usize> = (0..=40).collect();
    v.extend([
        63, 64, 65, 127, 128, 129, 255, 256, 257, 767, 768, 769, 1536, 4099,
    ]);
    v
}

#[test]
fn neon_fhm_f16_matches_neon_dotprod() {
    let (Some(fhm), Some(base)) = (
        Kernels::by_name("neon-fhm"),
        Kernels::by_name("neon-dotprod"),
    ) else {
        return;
    };
    let mut rng = Rng(0x5EED_F16F_00D5_1234);
    for n in lengths() {
        for _ in 0..20 {
            let a = rng.f16s(n);
            let b = rng.f16s(n);
            for (name, x, y) in [
                ("dot_f16", fhm.dot_f16(&a, &b), base.dot_f16(&a, &b)),
                (
                    "cosine_f16",
                    fhm.cosine_f16(&a, &b),
                    base.cosine_f16(&a, &b),
                ),
            ] {
                assert!(
                    same(x, y),
                    "{name}, n = {n}: neon-fhm {x:e}, neon-dotprod {y:e}"
                );
            }
        }
    }
    for dim in [1, 3, 4, 8, 15, 16, 17, 33, 768] {
        let (m, n) = (3, 9);
        let a = rng.f16s(m * dim);
        let b = rng.f16s(n * dim);
        let mut x = vec![0.0; m * n];
        let mut y = vec![0.0; m * n];
        fhm.dot_f16_matrix(&a, &b, dim, &mut x);
        base.dot_f16_matrix(&a, &b, dim, &mut y);
        assert!(
            x.iter().zip(&y).all(|(&p, &q)| same(p, q)),
            "dot_f16_matrix, dim {dim}"
        );
        fhm.cosine_f16_matrix(&a, &b, dim, &mut x);
        base.cosine_f16_matrix(&a, &b, dim, &mut y);
        assert!(
            x.iter().zip(&y).all(|(&p, &q)| same(p, q)),
            "cosine_f16_matrix, dim {dim}"
        );
    }
}
