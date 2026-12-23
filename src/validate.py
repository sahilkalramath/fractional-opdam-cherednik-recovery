import os, sys
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from froc import *
from scipy.integrate import quad
out = []
# 1. eigen-equation T G_lam = i lam G_lam, Cherednik operator for (1/2,-1/2)
def T_op(f, x, h=1e-5):
    fp = (f(x+h)-f(x-h))/(2*h)
    return fp + 2/np.tanh(x)*(f(x)-f(-x))/2 - RHO*f(-x)
res = 0
for lam in [0.3, 1.0, 2.7, -1.5]:
    for x in [-3.1, -0.7, 0.4, 1.9, 5.0]:
        f = lambda t: G(t, lam)
        res = max(res, abs(T_op(f, x) - 1j*lam*G(x, lam)))
out.append(f"max eigen-equation residual |T G - i lam G| = {res:.2e}")
# 2. Plancherel for f = (1+x) e^{-x^2}: ||f||^2 = int_0^inf (|a|^2+|b|^2) dnu
f = lambda x: (1+x)*np.exp(-x**2)
nf = quad(lambda x: f(x)**2*w(x), -12, 12, limit=400)[0]
def ab(mu):
    a = quad(lambda x: f(x)*phi(x, mu)*w(x), -12, 12, limit=400)[0]
    b = quad(lambda x: f(x)*q(x, mu)*w(x), -12, 12, limit=400)[0]
    return a, b
mus = np.linspace(1e-4, 30, 3001)
AB = np.array([ab(m) for m in mus])
dens = nu_density(mus)
P = np.trapezoid((AB[:,0]**2+AB[:,1]**2)*dens, mus)
out.append(f"Plancherel: ||f||^2={nf:.10f}, int(|a|^2+|b|^2)dnu={P:.10f}, rel.err={abs(P-nf)/nf:.1e}")
# 3. Opdam form: ||f||^2 = 2^{2rho} int_R Hf(l) conj(H fcheck(-l)) dsigma, dsigma=(1-rho/(i l)) dl/(8 pi |C|^2), |C|^{-2}=l^2
Hf = lambda a, b, m: a + omega(m)*b
# fcheck has a -> a, b -> -b
val = 0
for sgn in [1, -1]:
    m = sgn*mus
    a, b = AB[:,0], AB[:,1]
    H = a + omega(m)*b
    Hc_m = a - omega(-m)*b
    integrand = H*np.conj(Hc_m)*(1 - RHO/(1j*m))*m**2/(8*np.pi)
    val += np.trapezoid(integrand, mus)
val *= 4
out.append(f"Opdam Plancherel: 4*int H f conj(H fcheck(-l)) dsigma = {val.real:.10f} (imag {val.imag:.1e})")
# 4. naive int |Hf|^2 dnu~ vs ||f||^2  (nu~ = half nu on each side)
naive = 0.5*np.trapezoid((np.abs(AB[:,0]+omega(mus)*AB[:,1])**2+np.abs(AB[:,0]+np.conj(omega(mus))*AB[:,1])**2)*dens, mus)
out.append(f"int_R |Hf|^2 dnu~ = {naive:.6f}  (differs from ||f||^2: no positive Plancherel measure)")
# 5. inversion at x0: f(x0) = int_0^inf (a phi + b q) dnu
for x0 in [-0.8, 0.5]:
    inv = np.trapezoid((AB[:,0]*phi(x0, mus)+AB[:,1]*q(x0, mus))*dens, mus)
    out.append(f"inversion at x={x0}: {inv:.8f} vs f={f(x0):.8f}")
# 6. sup of (phi^2+q^2) w mu^2 (Lebesgue constant)
X, M = np.meshgrid(np.linspace(-15, 15, 3001), np.linspace(1e-3, 40, 4001))
k1 = phi_sw(X, M)**2*M**2; k2 = q_sw(X, M)**2*M**2
out.append(f"sup phi^2 w mu^2 = {k1.max():.4f}, sup q^2 w mu^2 = {k2.max():.4f}, sup sum = {(k1+k2).max():.4f}")
# 7. C0 = sup |G|
XX, LL = np.meshgrid(np.linspace(-10, 10, 2001), np.linspace(-30, 30, 3001))
out.append(f"C0 = sup|G_lam(x)| ~ {np.abs(G(XX, LL)).max():.4f}")
print("\n".join(out))
