"""One-sided K_opt([0,t]) for (1/2,-1/2) via the Sturm-Liouville problem
  -(tanh x v')' + coth x v = sigma v on (0,t), v(0)=0, v'(t)+coth(t) v(t)=0;
K^-2 = 1 - 1/sigma_1.  P1 finite elements (quadratic form incl. boundary term |v(t)|^2).
Also the closed form for symmetric intervals: K^-2 = 1 - (1+4pi^2/t^2)^(-1/2)."""
import numpy as np, sys
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import diags
from scipy.linalg import eigh
def sigma1(t, n=6000):
    # graded mesh: dense near 0
    s = np.linspace(0, 1, n + 1); x = t*s**1.5
    hk = np.diff(x); xm = 0.5*(x[1:] + x[:-1])
    # 3-point Gauss on each element for mass with coth weight and tanh stiffness
    g, gw = np.polynomial.legendre.leggauss(4)
    K = np.zeros((n + 1, n + 1)); M = np.zeros((n + 1, n + 1)); Mc = np.zeros((n + 1, n + 1))
    # assemble tridiagonal
    Kd = np.zeros(n + 1); Ko = np.zeros(n); Md = np.zeros(n + 1); Mo = np.zeros(n)
    for q, wq in zip(g, gw):
        xq = xm + 0.5*hk*q; wqk = 0.5*hk*wq
        N1 = 0.5*(1 - q); N2 = 0.5*(1 + q)
        th = np.tanh(xq); ct = 1/np.tanh(xq)
        # stiffness tanh * (1/hk)^2 * [[1,-1],[-1,1]]
        kk = th*wqk/hk**2
        Kd[:-1] += kk; Kd[1:] += kk; Ko += -kk
        # coth mass
        Kd[:-1] += ct*N1*N1*wqk; Kd[1:] += ct*N2*N2*wqk; Ko += ct*N1*N2*wqk
        # plain mass
        Md[:-1] += N1*N1*wqk; Md[1:] += N2*N2*wqk; Mo += N1*N2*wqk
    Kd[-1] += 1.0                     # boundary term |v(t)|^2
    # Dirichlet v(0)=0: drop node 0
    Kd, Ko, Md, Mo = Kd[1:], Ko[1:], Md[1:], Mo[1:]
    from scipy.sparse.linalg import eigsh
    Ks = diags([Ko, Kd, Ko], [-1, 0, 1], format="csc"); Ms = diags([Mo, Md, Mo], [-1, 0, 1], format="csc")
    val = eigsh(Ks, k=1, M=Ms, sigma=0.9, which="LM", return_eigenvectors=False)
    return val[0]
def K_one(t, n=6000):
    s = sigma1(t, n); return ((s - 1)/s)**-0.5
def K_sym(t):
    return (1 - (1 + 4*np.pi**2/t**2)**-0.5)**-0.5
if __name__ == "__main__":
    lines = []
    for t in [0.5, 1, 2, 4, 8]:
        lines.append(f"t={t}: K_one(SL) n=3000 {K_one(t,3000):.6f} n=12000 {K_one(t,12000):.6f}; K_sym closed form {K_sym(t):.6f}")
    big = []
    for t in [8, 16, 32, 64, 128, 256, 512, 1024]:
        k1 = K_one(t, 20000); k2 = K_sym(t)
        lb = (t/np.pi)/np.sqrt(1 + 1.2021/t)
        big.append((t, k1, k2, lb))
        lines.append(f"t={t}: K_one={k1:.4f} (pi K - t)={np.pi*k1 - t:.4f}  lower bound {lb:.4f};  K_sym={k2:.4f} (sqrt2 pi K - t)={np.sqrt(2)*np.pi*k2 - t:.4f}")
    print("\n".join(lines))
    np.save(sys.argv[1] + "/sl_big.npy", np.array(big))
    open(sys.argv[1] + "/sl_log.txt", "w").write("\n".join(lines) + "\n")
