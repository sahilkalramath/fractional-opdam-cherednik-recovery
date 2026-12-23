"""Continuous kappa^2 and delta for (1/2,-1/2), band mu in (0,W), T=[a,b], by Gauss-Legendre in x and mu."""
import numpy as np, sys
from numpy.polynomial.legendre import leggauss
def gl(a, b, n):
    z, w = leggauss(n); return 0.5*(b-a)*z + 0.5*(a+b), 0.5*(b-a)*w
def consts(a, b, W=3.0, n=240, nm=240, panels=1):
    # composite GL in x (panels) for accuracy near x=0 not needed (kernels smooth)
    xs, wx = [], []
    edges = np.linspace(a, b, panels + 1)
    for i in range(panels):
        x, w = gl(edges[i], edges[i+1], n); xs.append(x); wx.append(w)
    x = np.concatenate(xs); wx = np.concatenate(wx)
    mu, wm = gl(0, W, nm)
    X, M = np.meshgrid(x, mu)
    r1 = np.sin(M*X)/np.sqrt(np.pi)
    r2 = (M*np.cos(M*X) - np.sin(M*X)/np.tanh(X))/np.sqrt(np.pi*(1 + M**2))
    E = np.vstack([r1, r2])*np.sqrt(np.concatenate([wm, wm]))[:, None]*np.sqrt(wx)[None, :]
    return np.sum(E**2), np.linalg.norm(E, 2)
if __name__ == "__main__":
    lines = []
    for (a, b) in [(1, 2), (0, 0.25), (0, 0.5), (0, 1), (0, 1.5), (0, 2), (0, 3), (0, 4), (0, 5)]:
        k1, d1 = consts(a, b, n=240, nm=240, panels=max(1, int(b - a)))
        k2, d2 = consts(a, b, n=400, nm=400, panels=max(1, int(b - a)))
        lines.append(f"T=[{a},{b}]: kappa^2={k2:.6f} (n240: {k1:.6f}), delta={d2:.6f} (n240: {d1:.6f}), 1-delta^2={1-d2**2:.3e} (n240: {1-d1**2:.3e}), sharp noise factor 1/sqrt(1-d^2)={1/np.sqrt(1-d2**2):.4g}")
    print("\n".join(lines))
    open(sys.argv[1] + "/continuous_constants_log.txt", "w").write("\n".join(lines) + "\n")
