//! Run-time selection of a kernel table.
//!
//! Each backend is a `static` table of `unsafe fn` pointers. A table that
//! needs CPU features is only handed out by [`Kernels::available`] after those
//! features were detected, which is what makes the safe methods sound.

use std::sync::OnceLock;

use half::{bf16, f16};

pub(crate) type FloatFn<T> = unsafe fn(*const T, *const T, usize) -> f32;
pub(crate) type DotI8Fn = unsafe fn(*const i8, *const i8, usize) -> i64;
pub(crate) type L2I8Fn = unsafe fn(*const i8, *const i8, usize) -> u64;
pub(crate) type BitsFn = unsafe fn(*const u8, *const u8, usize) -> u64;

/// A set of distance kernels for one instruction-set backend.
///
/// Obtain one with [`Kernels::best`] (what the free functions use),
/// [`Kernels::scalar`], [`Kernels::by_name`] or [`Kernels::available`].
///
/// | name           | needs                         |
/// |----------------|-------------------------------|
/// | `scalar`       | nothing                       |
/// | `neon`         | AArch64 Advanced SIMD         |
/// | `neon-dotprod` | AArch64 Advanced SIMD + `dotprod` (ARMv8.2; all Apple M-series) |
/// | `avx2`         | x86-64 AVX2 + FMA + F16C      |
///
/// `neon-dotprod` differs from `neon` only in the `i8` kernels.
pub struct Kernels {
    pub(crate) name: &'static str,
    pub(crate) dot_f32: FloatFn<f32>,
    pub(crate) l2sq_f32: FloatFn<f32>,
    pub(crate) cosine_f32: FloatFn<f32>,
    pub(crate) dot_f16: FloatFn<f16>,
    pub(crate) l2sq_f16: FloatFn<f16>,
    pub(crate) cosine_f16: FloatFn<f16>,
    pub(crate) dot_bf16: FloatFn<bf16>,
    pub(crate) l2sq_bf16: FloatFn<bf16>,
    pub(crate) cosine_bf16: FloatFn<bf16>,
    pub(crate) dot_i8: DotI8Fn,
    pub(crate) l2sq_i8: L2I8Fn,
    pub(crate) cosine_i8: FloatFn<i8>,
    pub(crate) hamming_bits: BitsFn,
}

impl core::fmt::Debug for Kernels {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Kernels").field("name", &self.name).finish()
    }
}

pub(crate) static SCALAR: Kernels = Kernels {
    name: "scalar",
    dot_f32: crate::scalar::dot::<f32>,
    l2sq_f32: crate::scalar::l2sq::<f32>,
    cosine_f32: crate::scalar::cosine::<f32>,
    dot_f16: crate::scalar::dot::<f16>,
    l2sq_f16: crate::scalar::l2sq::<f16>,
    cosine_f16: crate::scalar::cosine::<f16>,
    dot_bf16: crate::scalar::dot::<bf16>,
    l2sq_bf16: crate::scalar::l2sq::<bf16>,
    cosine_bf16: crate::scalar::cosine::<bf16>,
    dot_i8: crate::scalar::dot_i8,
    l2sq_i8: crate::scalar::l2sq_i8,
    cosine_i8: crate::scalar::cosine_i8,
    hamming_bits: crate::scalar::hamming_bits,
};

macro_rules! methods {
    ($( $(#[$doc:meta])* $name:ident($T:ty) -> $R:ty; )*) => {$(
        $(#[$doc])*
        ///
        /// # Panics
        ///
        /// If `a` and `b` have different lengths.
        #[inline]
        pub fn $name(&self, a: &[$T], b: &[$T]) -> $R {
            assert_eq!(
                a.len(),
                b.len(),
                concat!("neondist::", stringify!($name), ": slices differ in length")
            );
            // SAFETY: both pointers are valid for `a.len()` reads, and this
            // table was only reachable after its CPU features were detected.
            unsafe { (self.$name)(a.as_ptr(), b.as_ptr(), a.len()) }
        }
    )*};
}

impl Kernels {
    methods! {
        /// Inner product of two `f32` vectors.
        dot_f32(f32) -> f32;
        /// Squared Euclidean distance between two `f32` vectors.
        l2sq_f32(f32) -> f32;
        /// Cosine distance `1 - cos(a, b)` between two `f32` vectors.
        cosine_f32(f32) -> f32;
        /// Inner product of two `f16` vectors, accumulated in `f32`.
        dot_f16(f16) -> f32;
        /// Squared Euclidean distance between two `f16` vectors.
        l2sq_f16(f16) -> f32;
        /// Cosine distance between two `f16` vectors.
        cosine_f16(f16) -> f32;
        /// Inner product of two `bf16` vectors, accumulated in `f32`.
        dot_bf16(bf16) -> f32;
        /// Squared Euclidean distance between two `bf16` vectors.
        l2sq_bf16(bf16) -> f32;
        /// Cosine distance between two `bf16` vectors.
        cosine_bf16(bf16) -> f32;
        /// Exact inner product of two `i8` vectors.
        dot_i8(i8) -> i64;
        /// Exact squared Euclidean distance between two `i8` vectors.
        l2sq_i8(i8) -> u64;
        /// Cosine distance between two `i8` vectors.
        cosine_i8(i8) -> f32;
        /// Number of differing bits between two bit-packed vectors.
        hamming_bits(u8) -> u64;
    }

    /// The backend's name, e.g. `"neon-dotprod"`.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The portable scalar kernels. Always available.
    pub fn scalar() -> &'static Kernels {
        &SCALAR
    }

    /// Every backend this CPU can run, from the most portable to the fastest.
    pub fn available() -> Vec<&'static Kernels> {
        #[allow(unused_mut)]
        let mut out = vec![&SCALAR];

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            out.push(&crate::aarch64::NEON);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                out.push(&crate::aarch64::NEON_DOTPROD);
            }
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            out.push(&crate::x86_64::AVX2);
        }

        out
    }

    /// The backend with the given name, if this CPU can run it.
    pub fn by_name(name: &str) -> Option<&'static Kernels> {
        Self::available()
            .into_iter()
            .find(|k| k.name.eq_ignore_ascii_case(name.trim()))
    }

    /// The fastest available backend, chosen on first use and cached.
    ///
    /// Setting the environment variable `NEONDIST_BACKEND` to a backend name
    /// (for example `scalar`) before the first call forces that backend; an
    /// unknown or unsupported name is ignored.
    pub fn best() -> &'static Kernels {
        static BEST: OnceLock<&'static Kernels> = OnceLock::new();
        BEST.get_or_init(|| {
            std::env::var("NEONDIST_BACKEND")
                .ok()
                .and_then(|want| Self::by_name(&want))
                .unwrap_or_else(|| {
                    *Self::available()
                        .last()
                        .expect("scalar is always available")
                })
        })
    }
}
