"""Checks the bindings against NumPy references."""

import numpy as np
import pytest

import neondist

RNG = np.random.default_rng(0)
DIMS = [0, 1, 7, 16, 33, 128, 769, 1536]


def ints(shape, dtype):
    # Small integers keep every f32 sum exact, so results must match NumPy exactly.
    return RNG.integers(-8, 9, size=shape).astype(dtype)


def test_backend_is_reported():
    assert neondist.backend() in neondist.backends()
    assert neondist.backends()[0] == "scalar"


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("d", DIMS)
def test_float_pairs_exact(dtype, d):
    a, b = ints(d, dtype), ints(d, dtype)
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    assert neondist.dot(a, b) == a64 @ b64
    assert neondist.l2sq(a, b) == ((a64 - b64) ** 2).sum()


def test_int8_pairs_exact():
    a = RNG.integers(-128, 128, size=100_003).astype(np.int8)
    b = RNG.integers(-128, 128, size=100_003).astype(np.int8)
    a64, b64 = a.astype(np.int64), b.astype(np.int64)
    assert neondist.dot(a, b) == int(a64 @ b64)
    assert neondist.l2sq(a, b) == int(((a64 - b64) ** 2).sum())
    assert isinstance(neondist.dot(a, b), int)


def test_cosine_close():
    a = RNG.standard_normal(768).astype(np.float32)
    b = RNG.standard_normal(768).astype(np.float32)
    want = 1 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert neondist.cosine(a, b) == pytest.approx(want, abs=1e-5)


def test_hamming_exact():
    a = RNG.integers(0, 256, size=1027, dtype=np.uint8)
    b = RNG.integers(0, 256, size=1027, dtype=np.uint8)
    assert neondist.hamming(a, b) == int(np.unpackbits(a ^ b).sum())


@pytest.mark.parametrize("metric", ["dot", "l2sq", "cosine"])
def test_cdist_float32(metric):
    x = RNG.standard_normal((70, 129)).astype(np.float32)
    y = RNG.standard_normal((300, 129)).astype(np.float32)
    got = neondist.cdist(x, y, metric=metric)
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    ip = x64 @ y64.T
    if metric == "dot":
        want = ip
    elif metric == "l2sq":
        want = (x64**2).sum(1)[:, None] + (y64**2).sum(1)[None, :] - 2 * ip
    else:
        want = 1 - ip / np.outer(np.linalg.norm(x64, axis=1), np.linalg.norm(y64, axis=1))
    assert got.shape == (70, 300) and got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_cdist_int8_and_hamming_dtypes():
    x = RNG.integers(-128, 128, size=(5, 64)).astype(np.int8)
    y = RNG.integers(-128, 128, size=(9, 64)).astype(np.int8)
    got = neondist.cdist(x, y, metric="dot")
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, x.astype(np.int64) @ y.astype(np.int64).T)
    bx, by = x.view(np.uint8), y.view(np.uint8)
    h = neondist.cdist(bx, by, metric="hamming")
    want = np.array([[np.unpackbits(r ^ s).sum() for s in by] for r in bx])
    np.testing.assert_array_equal(h, want)


def test_errors():
    a = np.ones(4, np.float32)
    with pytest.raises(ValueError, match="length mismatch"):
        neondist.dot(a, np.ones(5, np.float32))
    with pytest.raises(TypeError, match="same dtype"):
        neondist.dot(a, np.ones(4, np.float16))
    with pytest.raises(TypeError, match="1-D numpy array"):
        neondist.dot(np.ones(4, np.float64), np.ones(4, np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        neondist.dot(np.ones(8, np.float32)[::2], a)
    with pytest.raises(TypeError, match="not defined"):
        neondist.hamming(a, a)
    with pytest.raises(ValueError, match="unknown metric"):
        neondist.cdist(a[None, :], a[None, :], metric="manhattan")
    with pytest.raises(ValueError, match="unknown accumulator"):
        neondist.dot(a, a, accumulate="f16")
    h = np.ones(4, np.float16)
    with pytest.raises(TypeError, match="applies to float32"):
        neondist.dot(h, h, accumulate="f64")
    with pytest.raises(TypeError, match="applies to float32"):
        neondist.cdist(h[None, :], h[None, :], metric="dot", accumulate="f64")


@pytest.mark.parametrize("d", DIMS)
def test_f64_accumulation_close_to_float64(d):
    a = RNG.standard_normal(d).astype(np.float32)
    b = RNG.standard_normal(d).astype(np.float32)
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    scale = np.abs(a64 * b64).sum() + np.abs(a64 - b64).max(initial=0.0) ** 2 * d
    tol = 1e-13 * max(scale, 1.0)
    assert abs(neondist.dot(a, b, accumulate="f64") - a64 @ b64) <= tol
    assert abs(neondist.l2sq(a, b, accumulate="f64") - ((a64 - b64) ** 2).sum()) <= tol
    if d:
        want = 1 - a64 @ b64 / np.sqrt((a64 @ a64) * (b64 @ b64))
        assert abs(neondist.cosine(a, b, accumulate="f64") - want) <= 1e-12


def test_f64_accumulation_keeps_small_terms():
    # Next to 1e8 the f32 spacing is 8, so 1.0 is lost in any f32 sum that
    # adds it to 1e8 first; every partial sum here is exact in f64.
    a = np.array([1e8, 1.0, -1e8] * 5, np.float32)
    assert neondist.dot(a, np.ones_like(a), accumulate="f64") == 5.0


# (1, 30000) and (40, 2000) split y across threads, (3000, 9) splits x, the rest run on one thread.
@pytest.mark.parametrize("shape", [(1, 30000), (40, 2000), (3000, 9), (3, 50), (0, 5), (5, 0)])
@pytest.mark.parametrize("metric", ["dot", "l2sq", "cosine"])
@pytest.mark.parametrize("acc", ["f32", "f64"])
def test_cdist_matches_pairwise_bit_for_bit(shape, metric, acc):
    # Every threading split of cdist must give the pairwise kernel's exact value.
    m, n = shape
    x = RNG.standard_normal((m, 99)).astype(np.float32)
    y = RNG.standard_normal((n, 99)).astype(np.float32)
    got = neondist.cdist(x, y, metric=metric, accumulate=acc)
    fn = getattr(neondist, metric)
    dtype = np.float32 if acc == "f32" else np.float64
    want = np.array([[fn(a, b, accumulate=acc) for b in y] for a in x], dtype=dtype).reshape(m, n)
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, want)


def test_cdist_zero_columns():
    x, y = np.ones((2, 0), np.float32), np.ones((3, 0), np.float32)
    np.testing.assert_array_equal(neondist.cdist(x, y, metric="dot"), np.zeros((2, 3)))
    np.testing.assert_array_equal(neondist.cdist(x, y, metric="cosine"), np.zeros((2, 3)))
