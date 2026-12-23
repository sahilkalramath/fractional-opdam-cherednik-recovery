"""K_opt for (1/2,-1/2) via the exact cross kernel C(x,y) = -(1/2) sinh x/sinh y 1_{x<y}.
One-sided T=[0,t]:  K^-2 = 1 - lambda_max(L_t), L_t(x,y) = (1/2) sinh(min)/sinh(max).
Symmetric T=[-t/2,t/2]: K^-2 = 1 - ||2C||_{(0,t/2)}."""
import numpy as np, sys
from numpy.polynomial.legendre import leggauss
def gl(a, b, n):
    z, w = leggauss(n); return 0.5*(b-a)*z + 0.5*(a+b), 0.5*(b-a)*w
def L_onesided(t, n):
    x, w = gl(0, t, n)
    X, Y = np.meshgrid(x, x, indexing='ij')
    mn, mx = np.minimum(X, Y), np.maximum(X, Y)
    # sinh(mn)/sinh(mx) computed stably
    K = 0.5*np.exp(mn - mx)*(1 - np.exp(-2*mn))/(1 - np.exp(-2*mx))
    sw = np.sqrt(w); M = sw[:, None]*K*sw[None, :]
    return np.linalg.eigvalsh(M)[-1]
def C_sym(t, n):
    x, w = gl(0, t/2, n)
    X, Y = np.meshgrid(x, x, indexing='ij')
    K = np.where(X < Y, np.exp(X - Y)*(1 - np.exp(-2*X))/(1 - np.exp(-2*Y)), 0.0)  # = 2C (modulus)
    sw = np.sqrt(w); M = sw[:, None]*K*sw[None, :]
    return np.linalg.norm(M, 2)
if __name__ == "__main__":
    out = []
    for t in [0.5, 1, 2, 4, 8]:
        r = []
        for n in [200, 400, 800]:
            r.append(((1 - L_onesided(t, n))**-0.5, (1 - C_sym(t, n))**-0.5))
        out.append(f"t={t}: one-sided " + " ".join(f"{a[0]:.6f}" for a in r) + " | sym " + " ".join(f"{a[1]:.6f}" for a in r))
    big = []
    for t in [8, 16, 32, 64, 128, 256]:
        n = max(800, int(12*t))
        k1 = (1 - L_onesided(t, n))**-0.5; k2 = (1 - C_sym(t, n))**-0.5
        big.append((t, k1, k2))
        out.append(f"t={t}: K_one={k1:.5f} K_one*pi/t={k1*np.pi/t:.5f}  K_sym={k2:.5f} K_sym*sqrt2*pi/t={k2*np.sqrt(2)*np.pi/t:.5f}  ratio={k1/k2:.5f}")
    big = np.array(big)
    # fit K ~ (t + c)/pi
    out.append("one-sided: (pi K - t) = " + " ".join(f"{np.pi*b[1]-b[0]:.4f}" for b in big))
    out.append("sym: (sqrt2 pi K - t) = " + " ".join(f"{np.sqrt(2)*np.pi*b[2]-b[0]:.4f}" for b in big))
    print("\n".join(out))
    np.save(sys.argv[1] + "/exact_kernel_big.npy", big)
