//! Python bindings: `neondist.dot`, `l2sq`, `cosine`, `hamming`, `cdist`.
//!
//! Arrays are borrowed from NumPy without copying; they must be C-contiguous.
//! `cdist` releases the GIL and splits the output matrix across threads.

use neondist::{Kernels, f16};
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Below this many element operations, `cdist` stays on the calling thread.
const PARALLEL_MIN_WORK: usize = 1 << 18;

#[derive(IntoPyObject)]
enum Scalar {
    Float(f64),
    Int(i64),
}

enum Vector<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F16(PyReadonlyArray1<'py, f16>),
    I8(PyReadonlyArray1<'py, i8>),
    U8(PyReadonlyArray1<'py, u8>),
}

enum Matrix<'py> {
    F32(PyReadonlyArray2<'py, f32>),
    F16(PyReadonlyArray2<'py, f16>),
    I8(PyReadonlyArray2<'py, i8>),
    U8(PyReadonlyArray2<'py, u8>),
}

const DTYPES: &str = "float32, float16, int8 or uint8 (bit-packed, hamming only)";

fn vector<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vector<'py>> {
    if let Ok(a) = obj.cast::<PyArray1<f32>>() {
        return Ok(Vector::F32(a.readonly()));
    }
    if let Ok(a) = obj.cast::<PyArray1<f16>>() {
        return Ok(Vector::F16(a.readonly()));
    }
    if let Ok(a) = obj.cast::<PyArray1<i8>>() {
        return Ok(Vector::I8(a.readonly()));
    }
    if let Ok(a) = obj.cast::<PyArray1<u8>>() {
        return Ok(Vector::U8(a.readonly()));
    }
    Err(PyTypeError::new_err(format!(
        "expected a 1-D numpy array of {DTYPES}"
    )))
}

fn matrix<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Matrix<'py>> {
    if let Ok(a) = obj.cast::<PyArray2<f32>>() {
        return Ok(Matrix::F32(a.readonly()));
    }
    if let Ok(a) = obj.cast::<PyArray2<f16>>() {
        return Ok(Matrix::F16(a.readonly()));
    }
    if let Ok(a) = obj.cast::<PyArray2<i8>>() {
        return Ok(Matrix::I8(a.readonly()));
    }
    if let Ok(a) = obj.cast::<PyArray2<u8>>() {
        return Ok(Matrix::U8(a.readonly()));
    }
    Err(PyTypeError::new_err(format!(
        "expected a 2-D numpy array of {DTYPES}"
    )))
}

fn contiguous<T>(r: Result<&[T], numpy::AsSliceError>) -> PyResult<&[T]> {
    r.map_err(|_| PyValueError::new_err("array must be C-contiguous (use numpy.ascontiguousarray)"))
}

fn same_len<T>(a: &[T], b: &[T]) -> PyResult<()> {
    if a.len() == b.len() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "length mismatch: {} vs {}",
            a.len(),
            b.len()
        )))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Metric {
    Dot,
    L2sq,
    Cosine,
    Hamming,
}

impl Metric {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "dot" | "inner" => Ok(Metric::Dot),
            "l2sq" | "sqeuclidean" => Ok(Metric::L2sq),
            "cosine" => Ok(Metric::Cosine),
            "hamming" => Ok(Metric::Hamming),
            _ => Err(PyValueError::new_err(format!(
                "unknown metric {name:?}; expected 'dot', 'l2sq', 'cosine' or 'hamming'"
            ))),
        }
    }
}

/// What float32 sums accumulate in.
#[derive(Clone, Copy, PartialEq)]
enum Acc {
    F32,
    F64,
}

impl Acc {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "f32" | "float32" => Ok(Acc::F32),
            "f64" | "float64" => Ok(Acc::F64),
            _ => Err(PyValueError::new_err(format!(
                "unknown accumulator {name:?}; expected 'f32' or 'f64'"
            ))),
        }
    }

    /// Refuses `f64` for inputs that have only one mode.
    fn only_f32(self, dtype: &str) -> PyResult<()> {
        match self {
            Acc::F32 => Ok(()),
            Acc::F64 => Err(PyTypeError::new_err(format!(
                "accumulate='f64' applies to float32 arrays, not {dtype}"
            ))),
        }
    }
}

fn unsupported(metric: &str, dtype: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "metric {metric:?} is not defined for {dtype} arrays"
    ))
}

fn pair(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    metric: &str,
    accumulate: &str,
) -> PyResult<Scalar> {
    let m = Metric::parse(metric)?;
    let acc = Acc::parse(accumulate)?;
    let k = Kernels::best();
    Ok(match (vector(a)?, vector(b)?) {
        (Vector::F32(x), Vector::F32(y)) => {
            let (x, y) = (contiguous(x.as_slice())?, contiguous(y.as_slice())?);
            same_len(x, y)?;
            Scalar::Float(match (m, acc) {
                (Metric::Dot, Acc::F32) => k.dot_f32(x, y) as f64,
                (Metric::L2sq, Acc::F32) => k.l2sq_f32(x, y) as f64,
                (Metric::Cosine, Acc::F32) => k.cosine_f32(x, y) as f64,
                (Metric::Dot, Acc::F64) => k.dot_f32_f64(x, y),
                (Metric::L2sq, Acc::F64) => k.l2sq_f32_f64(x, y),
                (Metric::Cosine, Acc::F64) => k.cosine_f32_f64(x, y),
                (Metric::Hamming, _) => return Err(unsupported(metric, "float32")),
            })
        }
        (Vector::F16(x), Vector::F16(y)) => {
            acc.only_f32("float16")?;
            let (x, y) = (contiguous(x.as_slice())?, contiguous(y.as_slice())?);
            same_len(x, y)?;
            Scalar::Float(match m {
                Metric::Dot => k.dot_f16(x, y),
                Metric::L2sq => k.l2sq_f16(x, y),
                Metric::Cosine => k.cosine_f16(x, y),
                Metric::Hamming => return Err(unsupported(metric, "float16")),
            } as f64)
        }
        (Vector::I8(x), Vector::I8(y)) => {
            acc.only_f32("int8")?;
            let (x, y) = (contiguous(x.as_slice())?, contiguous(y.as_slice())?);
            same_len(x, y)?;
            match m {
                Metric::Dot => Scalar::Int(k.dot_i8(x, y)),
                Metric::L2sq => Scalar::Int(k.l2sq_i8(x, y) as i64),
                Metric::Cosine => Scalar::Float(k.cosine_i8(x, y) as f64),
                Metric::Hamming => return Err(unsupported(metric, "int8")),
            }
        }
        (Vector::U8(x), Vector::U8(y)) => {
            acc.only_f32("uint8")?;
            let (x, y) = (contiguous(x.as_slice())?, contiguous(y.as_slice())?);
            same_len(x, y)?;
            match m {
                Metric::Hamming => Scalar::Int(k.hamming_bits(x, y) as i64),
                _ => return Err(unsupported(metric, "uint8")),
            }
        }
        _ => return Err(PyTypeError::new_err("both arrays must have the same dtype")),
    })
}

/// Inner product of two 1-D arrays (float32, float16 or int8).
///
/// `accumulate="f64"` sums float32 inputs in float64.
#[pyfunction]
#[pyo3(signature = (a, b, *, accumulate = "f32"))]
fn dot(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, accumulate: &str) -> PyResult<Scalar> {
    pair(a, b, "dot", accumulate)
}

/// Squared Euclidean distance between two 1-D arrays (float32, float16 or int8).
///
/// `accumulate="f64"` sums float32 inputs in float64.
#[pyfunction]
#[pyo3(signature = (a, b, *, accumulate = "f32"))]
fn l2sq(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, accumulate: &str) -> PyResult<Scalar> {
    pair(a, b, "l2sq", accumulate)
}

/// Cosine distance `1 - cos(a, b)` between two 1-D arrays (float32, float16 or int8).
///
/// `accumulate="f64"` sums float32 inputs in float64.
#[pyfunction]
#[pyo3(signature = (a, b, *, accumulate = "f32"))]
fn cosine(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, accumulate: &str) -> PyResult<Scalar> {
    pair(a, b, "cosine", accumulate)
}

/// Number of differing bits between two bit-packed uint8 arrays.
#[pyfunction]
fn hamming(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    pair(a, b, "hamming", "f32")
}

/// Fills `out[i * n + j]` with the result for row `i` of `x` and row `j` of
/// `y`, rows of width `d`, using the library's all-pairs kernel `matrix`.
///
/// Large problems are split across threads along the larger input, so that
/// the larger one is read from memory once: by blocks of rows of `y` (the
/// usual case of few queries against a collection), or by rows of `x` when
/// `x` has more rows.
fn all_pairs<T: Sync, R: Send + Sync + Copy + Default>(
    x: &[T],
    y: &[T],
    (m, n, d): (usize, usize, usize),
    out: &mut [R],
    matrix: impl Fn(&[T], &[T], usize, &mut [R]) + Sync,
) {
    if m == 0 || n == 0 {
        return;
    }
    let threads = rayon::current_num_threads();
    if m * n * d < PARALLEL_MIN_WORK || threads == 1 {
        matrix(x, y, d, out);
    } else if m > n {
        let rows = m.div_ceil(4 * threads);
        out.par_chunks_mut(rows * n)
            .zip(x.par_chunks(rows * d))
            .for_each(|(o, xs)| matrix(xs, y, d, o));
    } else {
        let cols = n.div_ceil(4 * threads).next_multiple_of(4);
        let dst = OutPtr(out.as_mut_ptr());
        y.par_chunks(cols * d).enumerate().for_each(|(block, ys)| {
            let w = ys.len() / d;
            let mut part = vec![R::default(); m * w];
            matrix(x, ys, d, &mut part);
            for (i, src) in part.chunks_exact(w).enumerate() {
                // SAFETY: `out` holds m * n results; this task alone writes
                // columns `block * cols .. block * cols + w` of each row.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst.at(i * n + block * cols), w)
                };
            }
        });
    }
}

/// The output buffer, shared by tasks that write disjoint parts of it.
struct OutPtr<R>(*mut R);

// SAFETY: tasks only write through it, each to its own columns, while the
// buffer outlives them.
unsafe impl<R: Send> Send for OutPtr<R> {}
unsafe impl<R: Send> Sync for OutPtr<R> {}

impl<R> OutPtr<R> {
    /// Pointer to element `i`. A method rather than a field access, so that
    /// closures capture the `Sync` wrapper and not the raw pointer.
    ///
    /// # Safety
    ///
    /// `i` must lie inside the buffer.
    unsafe fn at(&self, i: usize) -> *mut R {
        unsafe { self.0.add(i) }
    }
}

/// Lets a kernel with `u64` results fill an `i64` buffer (NumPy's default
/// integer). Hamming and `i8` squared distances stay far below 2^63, so each
/// value reads back unchanged.
fn as_i64(out: &mut [i64], kernel: impl FnOnce(&mut [u64])) {
    // SAFETY: `i64` and `u64` have the same size and alignment, and every bit
    // pattern is valid for both.
    kernel(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u64>(), out.len()) });
}

/// Runs `matrix` on two 2-D arrays, or `pair` on every pair of rows when
/// they have no columns (the all-pairs kernels need a positive width).
fn cdist_typed<'py, T, R>(
    py: Python<'py>,
    x: &PyReadonlyArray2<'py, T>,
    y: &PyReadonlyArray2<'py, T>,
    matrix: impl Fn(&[T], &[T], usize, &mut [R]) + Sync + Send,
    pair: impl Fn(&[T], &[T]) -> R,
) -> PyResult<Bound<'py, PyAny>>
where
    T: Sync + numpy::Element,
    R: Send + Sync + Copy + Default + numpy::Element,
{
    let (xs, ys) = (x.shape(), y.shape());
    if xs[1] != ys[1] {
        return Err(PyValueError::new_err(format!(
            "column mismatch: x has {} columns, y has {}",
            xs[1], ys[1]
        )));
    }
    let dims = (xs[0], ys[0], xs[1]);
    let (xv, yv) = (contiguous(x.as_slice())?, contiguous(y.as_slice())?);
    let out = if dims.2 == 0 {
        vec![pair(&[], &[]); dims.0 * dims.1]
    } else {
        py.detach(|| {
            let mut out = vec![R::default(); dims.0 * dims.1];
            all_pairs(xv, yv, dims, &mut out, matrix);
            out
        })
    };
    let out = Array2::from_shape_vec((dims.0, dims.1), out).expect("shape matches length");
    Ok(out.into_pyarray(py).into_any())
}

/// All-pairs distances between the rows of two 2-D arrays of the same dtype.
///
/// Returns an (m, n) array: float32 for float inputs and int8 cosine,
/// float64 for float32 inputs with `accumulate="f64"`, int64 for int8 dot /
/// l2sq and uint8 hamming. Uses the library's blocked all-pairs kernels; each
/// cell equals the pairwise function on that pair.
#[pyfunction]
#[pyo3(signature = (x, y, metric = "l2sq", *, accumulate = "f32"))]
fn cdist<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    metric: &str,
    accumulate: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let m = Metric::parse(metric)?;
    let acc = Acc::parse(accumulate)?;
    let k = Kernels::best();
    let (x, y) = (matrix(x)?, matrix(y)?);
    match &x {
        Matrix::F32(_) => {}
        Matrix::F16(_) => acc.only_f32("float16")?,
        Matrix::I8(_) => acc.only_f32("int8")?,
        Matrix::U8(_) => acc.only_f32("uint8")?,
    }
    match (x, y) {
        (Matrix::F32(x), Matrix::F32(y)) if acc == Acc::F64 => match m {
            Metric::Dot => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.dot_f32_f64_matrix(a, b, d, o),
                |a, b| k.dot_f32_f64(a, b),
            ),
            Metric::L2sq => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.l2sq_f32_f64_matrix(a, b, d, o),
                |a, b| k.l2sq_f32_f64(a, b),
            ),
            Metric::Cosine => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.cosine_f32_f64_matrix(a, b, d, o),
                |a, b| k.cosine_f32_f64(a, b),
            ),
            Metric::Hamming => Err(unsupported(metric, "float32")),
        },
        (Matrix::F32(x), Matrix::F32(y)) => match m {
            Metric::Dot => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.dot_f32_matrix(a, b, d, o),
                |a, b| k.dot_f32(a, b),
            ),
            Metric::L2sq => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.l2sq_f32_matrix(a, b, d, o),
                |a, b| k.l2sq_f32(a, b),
            ),
            Metric::Cosine => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.cosine_f32_matrix(a, b, d, o),
                |a, b| k.cosine_f32(a, b),
            ),
            Metric::Hamming => Err(unsupported(metric, "float32")),
        },
        (Matrix::F16(x), Matrix::F16(y)) => match m {
            Metric::Dot => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.dot_f16_matrix(a, b, d, o),
                |a, b| k.dot_f16(a, b),
            ),
            Metric::L2sq => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.l2sq_f16_matrix(a, b, d, o),
                |a, b| k.l2sq_f16(a, b),
            ),
            Metric::Cosine => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.cosine_f16_matrix(a, b, d, o),
                |a, b| k.cosine_f16(a, b),
            ),
            Metric::Hamming => Err(unsupported(metric, "float16")),
        },
        (Matrix::I8(x), Matrix::I8(y)) => match m {
            Metric::Dot => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.dot_i8_matrix(a, b, d, o),
                |a, b| k.dot_i8(a, b),
            ),
            Metric::L2sq => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| as_i64(o, |o| k.l2sq_i8_matrix(a, b, d, o)),
                |a, b| k.l2sq_i8(a, b) as i64,
            ),
            Metric::Cosine => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| k.cosine_i8_matrix(a, b, d, o),
                |a, b| k.cosine_i8(a, b),
            ),
            Metric::Hamming => Err(unsupported(metric, "int8")),
        },
        (Matrix::U8(x), Matrix::U8(y)) => match m {
            Metric::Hamming => cdist_typed(
                py,
                &x,
                &y,
                |a, b, d, o| as_i64(o, |o| k.hamming_bits_matrix(a, b, d, o)),
                |a, b| k.hamming_bits(a, b) as i64,
            ),
            _ => Err(unsupported(metric, "uint8")),
        },
        _ => Err(PyTypeError::new_err("x and y must have the same dtype")),
    }
}

/// Name of the kernel backend in use, e.g. "neon-fhm" or "avx2".
#[pyfunction]
fn backend() -> &'static str {
    Kernels::best().name()
}

/// Every backend this CPU can run, from the most portable to the fastest.
#[pyfunction]
fn backends() -> Vec<&'static str> {
    Kernels::available().iter().map(|k| k.name()).collect()
}

#[pymodule]
fn _neondist(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dot, m)?)?;
    m.add_function(wrap_pyfunction!(l2sq, m)?)?;
    m.add_function(wrap_pyfunction!(cosine, m)?)?;
    m.add_function(wrap_pyfunction!(hamming, m)?)?;
    m.add_function(wrap_pyfunction!(cdist, m)?)?;
    m.add_function(wrap_pyfunction!(backend, m)?)?;
    m.add_function(wrap_pyfunction!(backends, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
