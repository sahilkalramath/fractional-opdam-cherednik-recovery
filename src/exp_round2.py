"""Sharpness and missing-band checks, (alpha,beta)=(1/2,-1/2), theta=pi/3.
(1) Theorem 4.1: sharp rate attained by noiseless band-limited data; worst-case exterior noise D*g.
(2) Section 5.4: continuous d_theta(T,Omega) and K_opt(T) for T=[-1,1.5], Omega=[-0.25,1].
Run: python3 -I exp_round2.py <datadir> <outdir>"""
import os, sys
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); outdir = sys.argv[2]
from froc import *
from scipy.optimize import brentq
log = []
def P(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); log.append(s)
th = np.pi/3; s = np.sin(th)
dmu = 0.05; L = np.pi/dmu; N = 6284; h = 2*L/N
x = -L + (np.arange(N) + 0.5)*h
W = 3.0
mus = np.arange(dmu/2, W, dmu); nu = nu_density(mus)*dmu
ch = chirp(x, th)
Pm = np.sqrt(nu)[:, None]*phi_sw(x[None, :], mus[:, None])*np.sqrt(h)
muo = np.array([brentq(lambda m: m*L - np.arctan(m*np.tanh(L)) - (j - 0.5)*np.pi, 1e-12, 50) for j in range(1, 400)])
muo = muo[muo < W]
# exact derivative-zero condition (mu^2 - csch^2 L) sin(mu L) + mu coth(L) cos(mu L) = 0: residual of our nodes
resid = np.abs((muo**2 - 1/np.sinh(L)**2)*np.sin(muo*L) + muo/np.tanh(L)*np.cos(muo*L))
P(f"odd nodes: max residual in the exact derivative-zero equation {resid.max():.1e}; csch^2(L)={1/np.sinh(L)**2:.1e}")
Qraw = q_sw(x[None, :], muo[:, None])*np.sqrt(h)
nuo = 1/np.linalg.norm(Qraw, axis=1)**2
Qm = Qraw*np.sqrt(nuo)[:, None]
E0 = np.vstack([Pm, Qm])*ch[None, :]
Gram = E0 @ E0.conj().T
ev, V = np.linalg.eigh(Gram); E = (V @ np.diag(ev**-0.5) @ V.conj().T) @ E0
nrm = np.linalg.norm
def bump(m, c, r):
    t = (m - c)/r; out = np.zeros_like(m); i = np.abs(t) < 1
    out[i] = np.exp(-1/(1 - t[i]**2)); return out
a = 1.0*bump(mus, 1.0, 0.8) - 0.6*bump(mus, 2.0, 0.7)
b = 0.8*bump(muo, 1.5, 1.0) + 0.5j*bump(muo, 0.9, 0.6)
coef = np.concatenate([np.sqrt(nu)*a, np.sqrt(nuo)*b])
u = E.conj().T @ coef; u /= nrm(u)
P(f"test signal: max_k |u_k| = {np.abs(u).max():.4f}, ||u||=1 over {N} cells; impulses (N(0,1)+iN(0,1))*0.4 have rms modulus {0.4*np.sqrt(2):.3f}")
# ---------------- (1) Theorem 4.1
Tm = (x >= 1.0) & (x <= 2.0)
ET = E[:, Tm]
C = ET.conj().T @ ET
lam, Vc = np.linalg.eigh(C); d2 = lam[-1]; g = np.zeros(N, complex); g[Tm] = Vc[:, -1]
P(f"gap [1,2]: delta^2 = {d2:.6f}, delta = {np.sqrt(d2):.6f}")
Q = lambda v: E.conj().T @ (E @ v)
PT = lambda v: np.where(Tm, v, 0)
# noiseless attainment: f = Q g, r = (I-P) f
f = Q(g); r = f - PT(f)
fj = r.copy(); ratios = []
for j in range(1, 31):
    fj = r + PT(Q(fj)); ratios.append(nrm(fj - f)/nrm(r - f)/d2**j)
P(f"noiseless attainment: ||f_j-f||/(delta^(2j)||r-f||) for j=1..30 in [{min(ratios):.10f}, {max(ratios):.10f}]")
# worst-case exterior noise m = D* g = (I-P) Q g
M = np.eye(Tm.sum()) - C
def frec_of(rr):
    out = rr.copy(); out[Tm] += np.linalg.solve(M, ET.conj().T @ (E @ rr)); return out
m = Q(g) - PT(Q(g)); m *= 0.03/nrm(m)
rr = PT(np.zeros(N)) + (u + m) - PT(u + m)
err = nrm(frec_of(rr) - u)/nrm(m)
P(f"worst-case noise m = D*g (||m||=0.03): ||f-frec||/||m|| = {err:.6f}; sharp factor (1-delta^2)^(-1/2) = {1/np.sqrt(1-d2):.6f}")
rng = np.random.default_rng(91209)
nz = rng.standard_normal(N) + 1j*rng.standard_normal(N); nz = nz - PT(nz); nz *= 0.03/nrm(nz)
P(f"for comparison, random exterior noise: ratio {nrm(frec_of(u + nz - PT(u + nz)) - u)/nrm(nz):.6f}")
# ---------------- (2) continuous constants for the band experiment
def gl(lo, hi, n):
    t, w = np.polynomial.legendre.leggauss(n); return 0.5*(hi - lo)*t + 0.5*(hi + lo), 0.5*(hi - lo)*w
def dtheta(n):
    # d_theta(T,Omega) = ||1_{Omega/sin th} H P_T|| (chirps are unitary diagonal factors)
    xs, wx = zip(*[gl(lo, hi, n) for lo, hi in [(-1, 0), (0, 1.5)]]); xs = np.concatenate(xs); wx = np.concatenate(wx)
    Om = (-0.25/s, 1.0/s)
    ls, wl = zip(*[gl(lo, hi, n) for lo, hi in [(Om[0], 0), (0, Om[1])]]); ls = np.concatenate(ls); wl = np.concatenate(wl)
    dens = 0.5*nu_density(np.abs(ls))                    # tilde nu = (1/2) nu on each half-line
    Kmat = G(-xs[None, :], ls[:, None])                   # G_lambda(-x)
    Mx = np.sqrt(wl*dens)[:, None]*Kmat*np.sqrt(w(xs)*wx)[None, :]
    return np.linalg.norm(Mx, 2)
for n in (100, 200, 400):
    P(f"continuous d_theta(T,Omega), {n} Gauss-Legendre nodes per piece: {dtheta(n):.10f}")
def logA(xx): return 2*np.log(np.sinh(np.abs(xx)))
def Kset(lo, hi, n):
    hh = (hi - lo)/n; xx = lo + (np.arange(n) + 0.5)*hh
    X, Y = np.meshgrid(xx, xx, indexing='ij')
    Mk = np.where(np.abs(X) < np.abs(Y), np.sign(Y)*np.exp(0.5*(logA(X) - logA(Y))), 0.0)*hh
    S = 0.5*(Mk + Mk.T); return (1 - np.linalg.eigvalsh(S)[-1])**-0.5
k1, k2, k3 = Kset(-1, 1.5, 1000), Kset(-1, 1.5, 2000), Kset(-1, 1.5, 4000)
P(f"K_opt([-1,1.5]) midpoint 1000/2000/4000: {k1:.7f} {k2:.7f} {k3:.7f}; Richardson {2*k3-k2:.7f}")
Ko = 2*k3 - k2; dc = dtheta(400)
P(f"continuous lower bound sqrt(K^-2 - d^2) = {np.sqrt(Ko**-2 - dc**2):.5f}")
open(outdir + "/exp_round2_log.txt", "w").write("\n".join(log) + "\n")
