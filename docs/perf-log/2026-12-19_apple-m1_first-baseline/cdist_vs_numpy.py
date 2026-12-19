import time, numpy as np, neondist
rng = np.random.default_rng(0)
def best(f, k=5):
    t = []
    for _ in range(k):
        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return min(t)
d = 768
y = rng.standard_normal((100_000, d)).astype(np.float32)
yy = (y * y).sum(1)
for m in (1, 16, 256):
    x = rng.standard_normal((m, d)).astype(np.float32)
    nd = best(lambda: neondist.cdist(x, y, "l2sq"))
    npy = best(lambda: (x * x).sum(1)[:, None] + yy[None, :] - 2 * (x @ y.T))
    print(f"m={m:>4} n=100000 d=768  neondist.cdist {nd*1e3:8.2f} ms   numpy (GEMM, norms precomputed) {npy*1e3:8.2f} ms")
import numpy; print("numpy", numpy.__version__, "BLAS:", numpy.__config__.CONFIG["Build Dependencies"]["blas"]["name"])
