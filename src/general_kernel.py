"""Explicit cross kernel for all (alpha,beta) and exact optimal constants K_opt(T) for intervals.
A. weak-form check of  ||Hf||^2 = ||f||^2 - rho Re int sgn(y) conj f(y) F(|y|) dy,  F(r)=int_{-r}^{r} f A
B. symmetric intervals: K_opt([-R,R]) = (1 - rho/sqrt(mu_R^2+rho^2))^{-1/2}, mu_R = first mu with phi_mu(R)=0
C. direct discretisation of the kernel (independent check of B and D)
D. one-sided intervals: K_opt([0,t])^{-2} = 1 - rho/(2 eps_1(t)), eps_1 = min [int P|f'|^2 + A(t)|f(t)|^2]/int A|f|^2, P=A^2/A'
E. extremal function (phi_mu - phi_mu'/s) 1_[-R,R] gives ratio 1 - c(mu_R)."""
import os, sys
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); out = sys.argv[2]
from jacobi_general import phi_grid, phi_series, nu_dens
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import brentq
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
log = []
LOGF = out + "/general_kernel_log.txt"; open(LOGF, "w").close()
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)
    open(LOGF, "a").write(s + "\n")

def Afun(x, al, be): return np.sinh(np.abs(x))**(2*al + 1)*np.cosh(x)**(2*be + 1)
def gl_panels(a, b, npan, k=10):
    g, w = np.polynomial.legendre.leggauss(k); e = np.linspace(a, b, npan + 1)
    X = ((e[:-1, None] + e[1:, None]) + (e[1:, None] - e[:-1, None])*g[None, :])/2
    W = (e[1:, None] - e[:-1, None])/2*w[None, :]
    return X.ravel(), W.ravel()

# ---------- A
P("A. weak-form check of the cross-kernel identity")
for (al, be) in [(1.0, 0.0), (0.0, 0.0), (0.5, -0.5), (1.5, 0.5)]:
    rho = al + be + 1
    f = lambda x: np.exp(-1.5*(x - 0.4)**2)*(1 + 0.5j*x + 0.2*x**2)
    xs, wx = gl_panels(0.0, 6.0, 120)
    A = Afun(xs, al, be); fe = (f(xs) + f(-xs))/2; fo = (f(xs) - f(-xs))/2
    nf = 2*np.sum((np.abs(fe)**2 + np.abs(fo)**2)*A*wx)
    ms, wm = gl_panels(0.0, 22.0, 44)
    a = np.empty(ms.size, complex); b = np.empty(ms.size, complex)
    for j, m in enumerate(ms):
        Ph, Dh = phi_grid(xs, m, al, be)
        a[j] = 2*np.sum(fe*Ph*A*wx); b[j] = 2*np.sum(fo*Dh*A*wx)/np.sqrt(m**2 + rho**2)
    nu = nu_dens(ms, al, be)*wm; c = rho/np.sqrt(ms**2 + rho**2)
    planch = np.sum((np.abs(a)**2 + np.abs(b)**2)*nu)
    lhs = 2*np.real(np.sum(c*a*np.conj(b)*nu))
    # right side: -rho Re int sgn(y) conj f(y) F(|y|) dy = -4 rho Re int_0^inf conj fo(y) int_0^y fe A dx dy
    xf = np.linspace(0, 8, 400001); Af = Afun(xf, al, be)
    Fe = cumulative_trapezoid((f(xf) + f(-xf))/2*Af, xf, initial=0)
    rhs = -4*rho*np.real(np.trapezoid(np.conj((f(xf) - f(-xf))/2)*Fe, xf))
    P(f"  (a,b)=({al},{be}): Plancherel ||f||^2={nf:.10f} vs {planch:.10f};  cross term via transform {lhs:.10f}, via kernel {rhs:.10f}, diff {abs(lhs-rhs):.1e}")

# ---------- B
def psi_at(R, mu, al, be):
    """psi = e^{rho x} phi_mu(x) at x=R (scaled to avoid underflow)."""
    rho = al + be + 1; x1 = min(0.3, R/2)
    p0, d0 = phi_series(np.array([x1]), mu, al, be)
    y0 = [np.exp(rho*x1)*p0[0], np.exp(rho*x1)*(d0[0] + rho*p0[0])]
    def rhs(x, y):
        g = (2*al + 1)/np.tanh(x) + (2*be + 1)*np.tanh(x)
        return [y[1], -(g - 2*rho)*y[1] - (2*rho**2 - g*rho + mu**2)*y[0]]
    sol = solve_ivp(rhs, (x1, R), y0, method="DOP853", rtol=1e-12, atol=1e-13)
    return sol.y[0, -1]
def mu_R(R, al, be):
    m = 1e-3; f0 = psi_at(R, m, al, be); step = 0.02/R
    while True:
        m2 = m + step; f2 = psi_at(R, m2, al, be)
        if np.sign(f2) != np.sign(f0): return brentq(lambda mm: psi_at(R, mm, al, be), m, m2, xtol=1e-14)
        m, f0 = m2, f2
def Ksym(R, al, be):
    rho = al + be + 1; m = mu_R(R, al, be)
    return (1 - rho/np.sqrt(m**2 + rho**2))**-0.5, m
P("B. symmetric intervals [-R,R]: K = (1-c(mu_R))^{-1/2}")
Rs = [0.25, 0.5, 1, 2, 4, 8, 16, 32]
symres = {}
for (al, be) in [(0.5, -0.5), (0.5, 0.5), (1.0, 0.0), (0.0, 0.0), (1.5, 0.5)]:
    rho = al + be + 1; row = []
    for R in Rs:
        K, m = Ksym(R, al, be)
        cmp = (1 - (1 + np.pi**2/(rho*R)**2)**-0.5)**-0.5
        row.append((R, m, K, cmp))
    symres[(al, be)] = row
    P(f"  (a,b)=({al},{be}) rho={rho}: " + "; ".join(f"R={R}: mu_R={m:.6f} K={K:.6f} [p>=0 bound {cmp:.6f}] K/(sqrt2 rho R/pi)={K/(np.sqrt(2)*rho*R/np.pi):.4f}" for R, m, K, cmp in row))

# ---------- D
def eps1(t, al, be, n=6000):
    rho = al + be + 1
    s = np.linspace(0, 1, n + 1); e = t*s**1.5                       # graded towards 0
    g, w = np.polynomial.legendre.leggauss(5)
    xl, xr = e[:-1], e[1:]; hl = xr - xl
    X = (xl[:, None] + xr[:, None])/2 + hl[:, None]/2*g[None, :]; Wq = hl[:, None]/2*w[None, :]
    lsh = X + np.log1p(-np.exp(-2*X)) - np.log(2); lch = X + np.log1p(np.exp(-2*X)) - np.log(2)
    At = np.exp((2*al + 1)*lsh + (2*be + 1)*lch - 2*rho*X)                  # A e^{-2 rho x}
    lg = (2*al + 1)/np.tanh(X) + (2*be + 1)*np.tanh(X)                      # A'/A
    Pt = At/lg
    N0 = (xr[:, None] - X)/hl[:, None]; N1 = (X - xl[:, None])/hl[:, None]
    dN0 = -1/hl[:, None]; dN1 = 1/hl[:, None]
    B0 = dN0 - rho*N0; B1 = dN1 - rho*N1                                    # (g' - rho g) shape functions
    k00 = np.sum(Pt*B0*B0*Wq, 1); k01 = np.sum(Pt*B0*B1*Wq, 1); k11 = np.sum(Pt*B1*B1*Wq, 1)
    m00 = np.sum(At*N0*N0*Wq, 1); m01 = np.sum(At*N0*N1*Wq, 1); m11 = np.sum(At*N1*N1*Wq, 1)
    i = np.arange(n)
    Kd = np.zeros(n + 1); Kd[:-1] += k00; Kd[1:] += k11; Kd[-1] += np.exp((2*al+1)*(t + np.log1p(-np.exp(-2*t)) - np.log(2)) + (2*be+1)*(t + np.log1p(np.exp(-2*t)) - np.log(2)) - 2*rho*t)
    Md = np.zeros(n + 1); Md[:-1] += m00; Md[1:] += m11
    Km = sp.diags([k01, Kd, k01], [-1, 0, 1], format="csc"); Mm = sp.diags([m01, Md, m01], [-1, 0, 1], format="csc")
    val = eigsh(Km, k=1, M=Mm, sigma=0, which="LM", return_eigenvectors=False)[0]
    return val
def Kone(t, al, be, n=6000):
    rho = al + be + 1; e = eps1(t, al, be, n)
    return (1 - rho/(2*e))**-0.5
P("D. one-sided intervals [0,t]: K^{-2} = 1 - rho/(2 eps_1(t))  (FEM, n and 2n elements)")
ts = [0.5, 1, 2, 4, 8, 16, 32, 64, 128]
oneres = {}
for (al, be) in [(0.5, -0.5), (1.0, 0.0), (0.0, 0.0), (1.5, 0.5)]:
    rho = al + be + 1; row = []
    for t in ts:
        k1 = Kone(t, al, be, 4000); k2 = Kone(t, al, be, 8000)
        row.append((t, k2, k1))
    oneres[(al, be)] = row
    P(f"  (a,b)=({al},{be}) rho={rho}: " + "; ".join(f"t={t}: K={k2:.6f} (n/2: {k1:.6f}) pi K/rho - t={np.pi*k2/rho - t:.4f}" for t, k2, k1 in row))

# ---------- C
P("C. direct discretisation of the kernel -(rho/2) sgn(y) sqrt(A(x)/A(y)) 1{|x|<|y|} (midpoint, Richardson in h)")
def Kdisc(lo, hi, al, be, n):
    rho = al + be + 1; h = (hi - lo)/n; x = lo + (np.arange(n) + 0.5)*h
    la = 0.5*np.log(Afun(x, al, be))
    C = -(rho/2)*np.sign(x)[None, :]*np.exp(la[:, None] - la[None, :])*(np.abs(x)[:, None] < np.abs(x)[None, :])*h
    lam = np.linalg.eigvalsh(C + C.T)[0]
    return (1 + lam)**-0.5
for (al, be) in [(1.0, 0.0), (0.0, 0.0)]:
    for (lo, hi, ref) in [(-1, 1, Ksym(1, al, be)[0]), (0, 2, Kone(2, al, be, 8000)), (-0.5, 2, None)]:
        k1 = Kdisc(lo, hi, al, be, 1500); k2 = Kdisc(lo, hi, al, be, 3000); kr = 2*k2 - k1
        P(f"  (a,b)=({al},{be}) T=[{lo},{hi}]: n=1500 {k1:.6f}, n=3000 {k2:.6f}, Richardson {kr:.6f}" + (f"; exact formula {ref:.6f}" if ref else ""))

# ---------- E
P("E. extremal f = (phi_mu - phi_mu'/s) on [-R,R], mu = mu_R: ratio ||Hf||^2/||f||^2 vs 1 - c(mu_R)")
for (al, be, R) in [(1.0, 0.0, 2.0), (0.0, 0.0, 1.0), (1.5, 0.5, 3.0)]:
    rho = al + be + 1; m = mu_R(R, al, be); s = np.sqrt(m**2 + rho**2)
    xf = np.linspace(1e-7, R, 200001); Ph, Dh = phi_grid(xf, m, al, be); Af = Afun(xf, al, be)
    fe = Ph; fo = -Dh/s
    nf = 2*np.trapezoid((fe**2 + fo**2)*Af, xf)
    Fe = cumulative_trapezoid(fe*Af, xf, initial=0)
    corr = 4*rho*np.trapezoid(fo*Fe, xf)
    P(f"  (a,b)=({al},{be}), R={R}: mu_R={m:.6f}, ratio={(nf - corr)/nf:.8f}, 1-c(mu_R)={1 - rho/s:.8f}")
import pickle; pickle.dump(dict(symres=symres, oneres=oneres), open(out + "/general_kernel.pkl", "wb"))
