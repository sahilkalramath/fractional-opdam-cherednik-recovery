"""Recovery experiments of Sections 5.3-5.5, (alpha,beta)=(1/2,-1/2), theta=pi/3."""
import os, sys
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); outdir = sys.argv[2]
from froc import *
from scipy.optimize import brentq
rng = np.random.default_rng(20261207)
th = np.pi/3; s = np.sin(th)
dmu = 0.05; L = np.pi/dmu; N = 6284; h = 2*L/N
x = -L + (np.arange(N) + 0.5)*h                   # symmetric midpoint grid, x=0 is not a node
W = 3.0
mus = np.arange(dmu/2, W, dmu); nu = nu_density(mus)*dmu
ch = chirp(x, th)
Pm = np.sqrt(nu)[:, None]*phi_sw(x[None, :], mus[:, None])*np.sqrt(h)
# odd nodes: exact amplitude-extremum condition at x=L: mu L - arctan(mu tanh L) = (j-1/2) pi
muo = np.array([brentq(lambda m: m*L - np.arctan(m*np.tanh(L)) - (j - 0.5)*np.pi, 1e-12, 50) for j in range(1, 400)])
muo = muo[muo < W]
Qraw = q_sw(x[None, :], muo[:, None])*np.sqrt(h)
nuo = 1/np.linalg.norm(Qraw, axis=1)**2
Qm = Qraw*np.sqrt(nuo)[:, None]
E0 = np.vstack([Pm, Qm])*ch[None, :]
G = E0 @ E0.conj().T
class LogL(list):
    def append(self, x):
        super().append(x); print(x, flush=True)
log = [f"grid: N={N}, h={h:.6f}, L={L:.4f}; even nodes {mus.size}, odd nodes {muo.size}; implied odd weights/(dnu*spacing) in [{(nuo/(nu_density(muo)*np.gradient(muo))).min():.6f},{(nuo/(nu_density(muo)*np.gradient(muo))).max():.6f}]",
       f"orthonormality before correction: ||EE*-I||_2={np.linalg.norm(G-np.eye(G.shape[0]),2):.3e}, ||EE*-I||_F={np.linalg.norm(G-np.eye(G.shape[0])):.3e}"]
log = LogL(log); [print(l, flush=True) for l in log]
ev, V = np.linalg.eigh(G); E = (V @ np.diag(ev**-0.5) @ V.conj().T) @ E0
log.append(f"Loewdin correction ||E-E0||_2={np.linalg.norm(E-E0,2):.3e}; after: ||EE*-I||_2={np.linalg.norm(E@E.conj().T-np.eye(G.shape[0]),2):.1e}")
def bump(m, c, r):
    t = (m - c)/r; out = np.zeros_like(m); i = np.abs(t) < 1
    out[i] = np.exp(-1/(1 - t[i]**2)); return out
a = 1.0*bump(mus, 1.0, 0.8) - 0.6*bump(mus, 2.0, 0.7)
b = 0.8*bump(muo, 1.5, 1.0) + 0.5j*bump(muo, 0.9, 0.6)
coef = np.concatenate([np.sqrt(nu)*a, np.sqrt(nuo)*b])
u = E.conj().T @ coef; u /= np.linalg.norm(u)
nrm = np.linalg.norm
snr = lambda f, g: 10*np.log10(nrm(f)**2/nrm(f - g)**2)
res = {"x": x, "u": u, "h": h}

# ---- missing data on T=[1,2]
Tm = (x >= 1.0) & (x <= 2.0)
ET = E[:, Tm]; delta = nrm(ET, 2); kappa = nrm(ET, 'fro')
noise = rng.standard_normal(N) + 1j*rng.standard_normal(N); noise *= 0.03/nrm(noise)
nTc = np.where(Tm, 0, noise)
r = np.where(Tm, 0, u + noise)
M = np.eye(Tm.sum()) - ET.conj().T @ ET
solve = lambda rr: np.where(Tm, 0, rr) + np.where(Tm, 1, 0)*0 + np.concatenate([np.zeros(0)]) if False else None
def frec_of(rr):
    f = rr.copy(); f[Tm] += np.linalg.solve(M, ET.conj().T @ (E @ rr)); return f
frec = frec_of(r)
PT = lambda v: np.where(Tm, v, 0)
fj = r.copy(); err = []; efix = []
for j in range(60):
    err.append(nrm(fj - u)); efix.append(nrm(fj - frec)); fj = r + PT(E.conj().T @ (E @ fj))
# band-limited least-squares estimator on the observed set
Ec = E.conj().T
cLS = np.linalg.lstsq(Ec[~Tm], r[~Tm], rcond=None)[0]; fLS = Ec @ cLS
sharp = 1/np.sqrt(1 - delta**2); neu = 1 + delta/(1 - delta**2)
log.append(f"gap [1,2] (discrete model): delta={delta:.6f}, kappa^2={kappa**2:.6f}; observed rate={np.mean(np.array(efix[11:41])/np.array(efix[10:40])):.6f} vs delta^2={delta**2:.6f}")
log.append(f"gap: ||1_Tc n||={nrm(nTc):.4f}; ||f-frec||={nrm(u-frec):.4f} = {nrm(u-frec)/nrm(nTc):.4f} x ||1_Tc n|| (sharp bound factor {sharp:.4f}, Neumann {neu:.4f}); SNR data {snr(u,r):.2f} dB, rec {snr(u,frec):.2f} dB, gain {snr(u,frec)-snr(u,r):.2f} dB")
log.append(f"gap: band-limited LS estimator: ||f-fLS||={nrm(u-fLS):.4f}, SNR {snr(u,fLS):.2f} dB")
log.append(f"gap noiseless: ||f-frec||={nrm(u-frec_of(np.where(Tm,0,u))):.2e}")
res.update(dict(r=r, frec=frec, fLS=fLS, err=np.array(err), efix=np.array(efix), delta=delta, nbound=sharp*nrm(nTc)))
lev = np.geomspace(1e-4, 0.3, 12); rat = []; ratLS = []
for e in lev:
    nz = rng.standard_normal(N) + 1j*rng.standard_normal(N); nz *= e/nrm(nz); nzc = np.where(Tm, 0, nz)
    rr = np.where(Tm, 0, u + nz); ff = frec_of(rr)
    cc = np.linalg.lstsq(Ec[~Tm], rr[~Tm], rcond=None)[0]
    rat.append(nrm(u - ff)/nrm(nzc)); ratLS.append(nrm(u - Ec @ cc)/nrm(nzc))
log.append("noise sweep, ||f-frec||/||1_Tc n||: " + " ".join(f"{v:.4f}" for v in rat) + f"  (sharp bound {sharp:.4f})")
log.append("noise sweep, ||f-fLS||/||1_Tc n||: " + " ".join(f"{v:.4f}" for v in ratLS))
res.update(dict(lev=lev, rat=np.array(rat), ratLS=np.array(ratLS), sharp=sharp))

# ---- sparse errors with the reproducing-kernel weight (discrete diagonal = column norms of E)
wt = nrm(E, axis=0)            # |u_k| * a_Sigma(x_k) sqrt(A) sqrt(h)  <->  int |F| a_Sigma A dx
from scipy.linalg import cho_factor, cho_solve
def irls(rE, iters=300):
    # IRLS for min sum_k wt_k |r_k - (Ec c)_k|; weights wt_k/max(|res_k|,eps), eps decreased geometrically (factor 0.85) to 1e-13
    c = Ec.conj().T @ rE; uLS = Ec @ c; eps = 1.0
    for it in range(iters):
        ww = wt/np.maximum(np.abs(rE - Ec @ c), eps)
        G = (Ec.conj().T*ww[None, :]) @ Ec; rhs = Ec.conj().T @ (ww*rE)
        try:
            c = cho_solve(cho_factor(G), rhs)
        except Exception:
            c = np.linalg.lstsq(Ec*np.sqrt(ww)[:, None], rE*np.sqrt(ww), rcond=None)[0]
        eps = max(eps*0.85, 1e-13)
    return uLS, Ec @ c
def gamma_of(idx):
    EtT = E[:, idx]; return nrm(EtT, 2)*nrm(EtT, 'fro')
# case A: guaranteed
idx = rng.choice(np.where(np.abs(x) <= 1.5)[0], 6, replace=False)
nimp = np.zeros(N, complex); nimp[idx] = (rng.standard_normal(6) + 1j*rng.standard_normal(6))*0.4
uLS, uL1 = irls(u + nimp)
log.append(f"sparse A: 6 errors in |x|<=1.5: gamma=delta*kappa={gamma_of(idx):.4f} (<1/2); LS err {nrm(uLS-u):.3e}; weighted L1 err {nrm(uL1-u):.3e}")
# case B: 60 errors
idx = rng.choice(np.where(np.abs(x) <= 12)[0], 60, replace=False)
nimp = np.zeros(N, complex); nimp[idx] = (rng.standard_normal(60) + 1j*rng.standard_normal(60))*0.4
rE = u + nimp; uLS, uL1 = irls(rE)
log.append(f"sparse B: 60 errors in |x|<=12, ||n||/||f||={nrm(nimp)/nrm(u):.2f}: gamma={gamma_of(idx):.3f}; LS err {nrm(uLS-u):.3e}; weighted L1 err {nrm(uL1-u):.3e}")
res.update(dict(rE=rE, uLS=uLS, uL1=uL1, idx=idx))
# independent convex solver (CVXPY/Clarabel) for case B
try:
    import cvxpy as cp
    cr = cp.Variable(Ec.shape[1]); ci = cp.Variable(Ec.shape[1])
    Er, Ei = Ec.real, Ec.imag
    resr = rE.real - (Er @ cr - Ei @ ci); resi = rE.imag - (Er @ ci + Ei @ cr)
    obj = cp.sum(cp.multiply(wt, cp.norm(cp.vstack([resr, resi]), 2, axis=0)))
    prob = cp.Problem(cp.Minimize(obj)); prob.solve(solver="CLARABEL")
    ucv = Ec @ (cr.value + 1j*ci.value)
    log.append(f"sparse B, CVXPY/Clarabel (SOCP): status {prob.status}, err {nrm(ucv-u):.3e}")
except Exception as ex:
    log.append(f"cvxpy failed: {ex}")
def checkpoint():
    np.savez(outdir + "/exp_recovery_v2.npz", **res)
    open(outdir + "/exp_recovery_v2_log.txt", "w").write("\n".join(log) + "\n")
# robustness: impulses (case A positions) + dense 1% noise
idx = rng.choice(np.where(np.abs(x) <= 1.5)[0], 6, replace=False)
nimp = np.zeros(N, complex); nimp[idx] = (rng.standard_normal(6) + 1j*rng.standard_normal(6))*0.4
xi = rng.standard_normal(N) + 1j*rng.standard_normal(N); xi *= 0.01/nrm(xi)
_, uR = irls(u + nimp + xi)
g = gamma_of(idx); xiTc = xi.copy(); xiTc[idx] = 0
L1w = lambda v: np.sum(np.abs(v)*wt)
log.append(f"robustness: 6 impulses + dense noise ||xi||=0.01: gamma={g:.4f}; ||h-f||={nrm(uR-u):.3e}, ||h-f||_L1(w)={L1w(uR-u):.3e} <= bound 2||1_Tc xi||_L1(w)/(1-2gamma)={2*L1w(xiTc)/(1-2*g):.3e}")

checkpoint()
# ---- missing band: independent continuous signal, fine quadrature for the data, coarse model
Om = (-0.25, 1.0)
def uT_fun(xx):
    sgn = (xx - 0.25)/1.25; out = np.zeros_like(xx, dtype=complex); i = np.abs(sgn) < 1
    out[i] = np.exp(-1/(1 - sgn[i]**2))*(1 + 0.8*np.sin(2.5*xx[i]))*np.exp(0.7j*xx[i]); return out
dm2 = 0.01; m2 = np.arange(dm2/2, 100, dm2); nu2 = nu_density(m2)*dm2
def Hmat(xx, hx):
    P2 = phi_sw(xx[None, :], m2[:, None])*np.sqrt(hx); Q2 = q_sw(xx[None, :], m2[:, None])*np.sqrt(hx)
    c = chirp(xx, th)[None, :]
    Hp = np.sqrt(nu2/2)[:, None]*(P2 + omega(m2)[:, None]*Q2)*c
    Hn = np.sqrt(nu2/2)[:, None]*(P2 + np.conj(omega(m2))[:, None]*Q2)*c
    return Hp, Hn
# fine data (h=0.0005, Gauss-like midpoint), signal given in unitary density u(x)=sqrt(A) f
hf = 0.0005; xf = np.arange(-1 + hf/2, 1.5, hf)
uf = uT_fun(xf); nf = np.sqrt(np.sum(np.abs(uf)**2)*hf)
Hpf, Hnf = Hmat(xf, hf)
dat_p = Hpf @ (uf*np.sqrt(hf))/nf; dat_n = Hnf @ (uf*np.sqrt(hf))/nf      # transform samples x sqrt(weights)
# omitted energy above mu_max (energy beyond the spectral window)
af = (phi_sw(xf[None, :], m2[:, None]) @ (uf*hf*chirp(xf, th)))/nf
bf = (q_sw(xf[None, :], m2[:, None]) @ (uf*hf*chirp(xf, th)))/nf
captured = np.sum((np.abs(af)**2 + np.abs(bf)**2)*nu2)
lam_p = m2*s; lam_n = -m2*s
inp = (lam_p >= Om[0]) & (lam_p <= Om[1]); inn = (lam_n >= Om[0]) & (lam_n <= Om[1])
dobs = np.concatenate([dat_p[~inp], dat_n[~inn]])
# coarse model: 40 sine modes on a different grid
hT = 0.005; xT = np.arange(-1 + hT/2, 1.5, hT); Tlen = 2.5; nb = 40
Bas = np.array([np.sqrt(2/Tlen)*np.sin(n*np.pi*(xT + 1)/Tlen)*np.sqrt(hT) for n in range(1, nb + 1)]).T
Hp, Hn = Hmat(xT, hT); Hp = Hp @ Bas; Hn = Hn @ Bas
Aobs = np.vstack([Hp[~inp], Hn[~inn]]); Amis = np.vstack([Hp[inp], Hn[inn]]); Afull = np.vstack([Hp, Hn])
svo = np.linalg.svd(Aobs, compute_uv=False).min(); svf = np.linalg.svd(Afull, compute_uv=False).min(); dOm = nrm(Amis, 2)
uTt = uT_fun(xT)*np.sqrt(hT)/nf                                    # true signal on coarse grid (unitary)
c0 = np.linalg.lstsq(Aobs, dobs, rcond=None)[0]
eta = rng.standard_normal(dobs.size) + 1j*rng.standard_normal(dobs.size); eta *= 0.03*nrm(dobs)/nrm(eta)
c1 = np.linalg.lstsq(Aobs, dobs + eta, rcond=None)[0]
best = Bas @ (Bas.T @ uTt)                                          # best approximation in the model space
Ko = 1.2892
log.append(f"band: Omega={Om}; energy captured by mu<=100: {captured:.8f} (omitted {1-captured:.1e}); best-approx error of the 40-mode model {nrm(best-uTt):.2e}")
log.append(f"band: model operator: sigma_min(observed)={svo:.4f}, sigma_min(full)={svf:.4f} (1/K_opt={1/Ko:.4f}), ||1_Om H P_T||={dOm:.4f}; sqrt(K^-2-d^2)={np.sqrt(Ko**-2-dOm**2):.4f}, 1/K-d={1/Ko-dOm:.4f}")
log.append(f"band: noiseless recovery from independent fine-quadrature data: rel err {nrm(Bas@c0-uTt):.2e}; with 3% noise: rel err {nrm(Bas@c1-uTt):.3e}; bound ||eta||/sigma_min={nrm(eta)/svo:.3e}")
res.update(dict(xT=xT, uT=uTt, urec=Bas@c1, lam_p=lam_p, lam_n=lam_n, Hf_p=dat_p, Hf_n=dat_n, nu2=nu2, Om=np.array(Om), hT=hT))
checkpoint()
# success-rate study: random and clustered errors (parallel over trials, results checkpointed)
counts = [20, 40, 80, 160, 320, 640, 960]; trials = 20
win = np.where(np.abs(x) <= 12)[0]
jobs = []
for sct in counts:
    for tr in range(trials):
        idx = rng.choice(win, sct, replace=False)
        vr = (rng.standard_normal(sct) + 1j*rng.standard_normal(sct))*0.4
        st = rng.integers(win[0], win[-1] - sct)
        vc = (rng.standard_normal(sct) + 1j*rng.standard_normal(sct))*0.4
        jobs.append((sct, idx, vr, np.arange(st, st + sct), vc))
def one(job):
    sct, idx, vr, idc, vc = job
    n1 = np.zeros(N, complex); n1[idx] = vr; n2 = np.zeros(N, complex); n2[idc] = vc
    return (sct, nrm(irls(u + n1, 180)[1] - u) < 1e-6, nrm(irls(u + n2, 180)[1] - u) < 1e-6)
import multiprocessing as mp
with mp.get_context("fork").Pool(4) as pool:
    out = pool.map(one, jobs, chunksize=1)
succ_r, succ_c = [], []
for sct in counts:
    sr = sum(o[1] for o in out if o[0] == sct); sc = sum(o[2] for o in out if o[0] == sct)
    succ_r.append(sr/trials); succ_c.append(sc/trials)
    log.append(f"success rate, {sct} errors ({sct*h:.2f} length units): random {sr}/{trials}, clustered burst {sc}/{trials}")
res.update(dict(counts=np.array(counts), succ_r=np.array(succ_r), succ_c=np.array(succ_c)))
checkpoint()
print("\n".join(log))
