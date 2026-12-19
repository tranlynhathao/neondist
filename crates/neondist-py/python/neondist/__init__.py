"""SIMD vector distance kernels (NEON, AVX2) written in Rust.

>>> import numpy as np, neondist
>>> a = np.array([1, 2, 3, 4], dtype=np.float32)
>>> b = np.array([4, 3, 2, 1], dtype=np.float32)
>>> neondist.dot(a, b)
20.0
"""

from ._neondist import (
    __version__,
    backend,
    backends,
    cdist,
    cosine,
    dot,
    hamming,
    l2sq,
)

__all__ = ["__version__", "backend", "backends", "cdist", "cosine", "dot", "hamming", "l2sq"]
