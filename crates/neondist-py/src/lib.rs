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

fn unsupported(metric: &str, dtype: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "metric {metric:?} is not defined for {dtype} arrays"
    ))
}

fn pair(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, metric: &str) -> PyResult<Scalar> {
    let m = Metric::parse(metric)?;
    let k = Kernels::best();
    Ok(match (vector(a)?, vector(b)?) {
        (Vector::F32(x), Vector::F32(y)) => {
            let (x, y) = (contiguous(x.as_slice())?, contiguous(y.as_slice())?);
            same_len(x, y)?;
            Scalar::Float(match m {
                Metric::Dot => k.dot_f32(x, y),
                Metric::L2sq => k.l2sq_f32(x, y),
                Metric::Cosine => k.cosine_f32(x, y),
                Metric::Hamming => return Err(unsupported(metric, "float32")),
            } as f64)
        }
        (Vector::F16(x), Vector::F16(y)) => {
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
#[pyfunction]
fn dot(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    pair(a, b, "dot")
}

/// Squared Euclidean distance between two 1-D arrays (float32, float16 or int8).
#[pyfunction]
fn l2sq(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    pair(a, b, "l2sq")
}

/// Cosine distance `1 - cos(a, b)` between two 1-D arrays (float32, float16 or int8).
#[pyfunction]
fn cosine(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    pair(a, b, "cosine")
}

/// Number of differing bits between two bit-packed uint8 arrays.
#[pyfunction]
fn hamming(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    pair(a, b, "hamming")
}

/// Fills `out[i * n + j] = f(x_i, y_j)` for rows of width `d`.
fn all_pairs<T: Sync, R: Send>(
    x: &[T],
    y: &[T],
    (m, n, d): (usize, usize, usize),
    out: &mut [R],
    f: impl Fn(&[T], &[T]) -> R + Sync,
) {
    let cell = |idx: usize| {
        let (i, j) = (idx / n, idx % n);
        f(&x[i * d..(i + 1) * d], &y[j * d..(j + 1) * d])
    };
    if m * n * d.max(1) < PARALLEL_MIN_WORK {
        out.iter_mut()
            .enumerate()
            .for_each(|(idx, o)| *o = cell(idx));
    } else {
        let min_len = (4096 / d.max(1)).max(1);
        out.par_iter_mut()
            .enumerate()
            .with_min_len(min_len)
            .for_each(|(idx, o)| *o = cell(idx));
    }
}

fn cdist_typed<'py, T: Sync + numpy::Element, R: Send + Default + Clone + numpy::Element>(
    py: Python<'py>,
    x: &PyReadonlyArray2<'py, T>,
    y: &PyReadonlyArray2<'py, T>,
    f: impl Fn(&[T], &[T]) -> R + Sync + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let (xs, ys) = (x.shape(), y.shape());
    if xs[1] != ys[1] {
        return Err(PyValueError::new_err(format!(
            "column mismatch: x has {} columns, y has {}",
            xs[1], ys[1]
        )));
    }
    let dims = (xs[0], ys[0], xs[1]);
    let (xv, yv) = (contiguous(x.as_slice())?, contiguous(y.as_slice())?);
    let out = py.detach(|| {
        let mut out = vec![R::default(); dims.0 * dims.1];
        all_pairs(xv, yv, dims, &mut out, f);
        out
    });
    let out = Array2::from_shape_vec((dims.0, dims.1), out).expect("shape matches length");
    Ok(out.into_pyarray(py).into_any())
}

/// All-pairs distances between the rows of two 2-D arrays of the same dtype.
///
/// Returns an (m, n) array: float32 for float inputs and int8 cosine,
/// int64 for int8 dot / l2sq and uint8 hamming.
#[pyfunction]
#[pyo3(signature = (x, y, metric = "l2sq"))]
fn cdist<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    metric: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let m = Metric::parse(metric)?;
    let k = Kernels::best();
    match (matrix(x)?, matrix(y)?) {
        (Matrix::F32(x), Matrix::F32(y)) => match m {
            Metric::Dot => cdist_typed(py, &x, &y, |a, b| k.dot_f32(a, b)),
            Metric::L2sq => cdist_typed(py, &x, &y, |a, b| k.l2sq_f32(a, b)),
            Metric::Cosine => cdist_typed(py, &x, &y, |a, b| k.cosine_f32(a, b)),
            Metric::Hamming => Err(unsupported(metric, "float32")),
        },
        (Matrix::F16(x), Matrix::F16(y)) => match m {
            Metric::Dot => cdist_typed(py, &x, &y, |a, b| k.dot_f16(a, b)),
            Metric::L2sq => cdist_typed(py, &x, &y, |a, b| k.l2sq_f16(a, b)),
            Metric::Cosine => cdist_typed(py, &x, &y, |a, b| k.cosine_f16(a, b)),
            Metric::Hamming => Err(unsupported(metric, "float16")),
        },
        (Matrix::I8(x), Matrix::I8(y)) => match m {
            Metric::Dot => cdist_typed(py, &x, &y, |a, b| k.dot_i8(a, b)),
            Metric::L2sq => cdist_typed(py, &x, &y, |a, b| k.l2sq_i8(a, b) as i64),
            Metric::Cosine => cdist_typed(py, &x, &y, |a, b| k.cosine_i8(a, b)),
            Metric::Hamming => Err(unsupported(metric, "int8")),
        },
        (Matrix::U8(x), Matrix::U8(y)) => match m {
            Metric::Hamming => cdist_typed(py, &x, &y, |a, b| k.hamming_bits(a, b) as i64),
            _ => Err(unsupported(metric, "uint8")),
        },
        _ => Err(PyTypeError::new_err("x and y must have the same dtype")),
    }
}

/// Name of the kernel backend in use, e.g. "neon-dotprod" or "avx2".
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
