from typing import Literal

import numpy as np
import numpy.typing as npt

__version__: str

_Vector = npt.NDArray[np.float32] | npt.NDArray[np.float16] | npt.NDArray[np.int8]
_Metric = Literal["dot", "inner", "l2sq", "sqeuclidean", "cosine", "hamming"]

def dot(a: _Vector, b: _Vector) -> float | int:
    """Inner product. int8 inputs give an exact int."""

def l2sq(a: _Vector, b: _Vector) -> float | int:
    """Squared Euclidean distance. int8 inputs give an exact int."""

def cosine(a: _Vector, b: _Vector) -> float:
    """Cosine distance 1 - cos(a, b), in [0, 2]."""

def hamming(a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8]) -> int:
    """Number of differing bits between two bit-packed arrays."""

def cdist(x: npt.NDArray[np.generic], y: npt.NDArray[np.generic], metric: _Metric = "l2sq") -> npt.NDArray[np.generic]:
    """All-pairs distances between the rows of x (m, d) and y (n, d); returns (m, n).

    float32 for float inputs and int8 cosine; int64 for int8 dot/l2sq and uint8 hamming.
    Each cell equals the pairwise function on that pair of rows.
    Releases the GIL and runs on all cores for large inputs.
    """

def backend() -> str:
    """Name of the kernel backend in use, e.g. "neon-dotprod" or "avx2"."""

def backends() -> list[str]:
    """Every backend this CPU can run, from the most portable to the fastest."""
