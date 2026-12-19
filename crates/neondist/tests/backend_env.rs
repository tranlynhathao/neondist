//! Kept in its own test binary: it changes the process environment before the
//! first call to `Kernels::best`, which caches its choice.

#[test]
fn env_var_forces_backend() {
    // SAFETY: this binary has a single test, so no other thread reads the environment.
    unsafe { std::env::set_var("NEONDIST_BACKEND", "scalar") };
    assert_eq!(neondist::Kernels::best().name(), "scalar");
    assert_eq!(neondist::dot_f32(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
}
