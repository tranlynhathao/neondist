//! Prints which SimSIMD kernels were compiled and are in use, so that a
//! comparison is never made against SimSIMD's scalar fallback by accident.

#[test]
fn simsimd_uses_simd() {
    use simsimd::capabilities as c;
    let caps = [
        ("dynamic_dispatch", c::uses_dynamic_dispatch()),
        ("neon", c::uses_neon()),
        ("neon_f16", c::uses_neon_f16()),
        ("neon_bf16", c::uses_neon_bf16()),
        ("neon_i8", c::uses_neon_i8()),
        ("haswell", c::uses_haswell()),
        ("skylake", c::uses_skylake()),
    ];
    eprintln!("simsimd capabilities: {caps:?}");
    if cfg!(target_arch = "aarch64") {
        assert!(
            c::uses_neon(),
            "SimSIMD was built without NEON kernels: {caps:?}"
        );
    }
}
