"""Table 1 and Figure 2: optimal localised Plancherel constant K_opt(T) against the explicit bounds of Theorem 3.6. Saves expB.npz"""
import os, sys
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); outdir = sys.argv[2]
from froc import *
from scipy.linalg import eigh

def mats(T, h=0.01, dmu=0.005, mumax=80.0):
    xs = np.concatenate([np.arange(a + h/2, b, h) for a, b in T])
    mus = np.arange(dmu/2, mumax, dmu)
    nu = nu_density(mus)*dmu
    P = (np.sqrt(nu)[:, None]*phi_sw(xs[None, :], mus[:, None]))*np.sqrt(h)
    Qm = (np.sqrt(nu)[:, None]*q_sw(xs[None, :], mus[:, None]))*np.sqrt(h)
    return xs, mus, nu, P, Qm

def Kopt(T, **kw):
    xs, mus, nu, P, Qm = mats(T, **kw)
    c = cfun(mus)
    S = P.T @ (c[:, None]*Qm); S = 0.5*(S + S.T)
    # ratio = 1 + 2 u^T S u /|u|^2  (exact Plancherel used for the |a|^2+|b|^2 part)
    lmin = eigh(S, eigvals_only=True, subset_by_index=[0, 0])[0]
    ratio_min = 1 + 2*lmin
    # check: Plancherel part in the discretisation
    G = P.T @ P + Qm.T @ Qm
    pl = eigh(G, eigvals_only=True)
    return 1/np.sqrt(ratio_min), (pl.min(), pl.max())

def kappa0sq(T, mu0, h=0.01, dmu=0.0025):
    xs = np.concatenate([np.arange(a + h/2, b, h) for a, b in T])
    mus = np.arange(dmu/2, mu0, dmu)
    X, M = np.meshgrid(xs, mus)
    k = (phi_sw(X, M)**2 + q_sw(X, M)**2)*nu_density(M)
    return k.sum()*h*dmu

def delta0sq(T, mu0, h=0.01, dmu=0.0025):
    xs, mus, nu, P, Qm = mats(T, h=h, dmu=dmu, mumax=mu0)
    E = np.vstack([P, Qm])
    return np.linalg.norm(E, 2)**2

def Kbound(T, use='kappa'):
    best = np.inf; arg = None
    for mu0 in np.geomspace(0.01, 20, 120):
        k2 = kappa0sq(T, mu0) if use == 'kappa' else delta0sq(T, mu0)
        if k2 < 1:
            val = 1/((1 - k2)*(1 - cfun(mu0)))
            if val < best: best, arg = val, mu0
    return np.sqrt(best), arg

def Kexplicit(lebT):
    best = np.inf
    for mu0 in np.geomspace(1e-3, 50, 4000):
        k2 = 6*lebT*mu0/np.pi
        if k2 < 1: best = min(best, 1/((1 - k2)*(1 - cfun(mu0))))
    return np.sqrt(best)

if __name__ == "__main__":
    ts = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8])
    rows = []
    for t in ts:
        for name, T in [("sym", [(-t/2, t/2)]), ("one", [(0, t)])]:
            K, pl = Kopt(T)
            Kk, m0 = Kbound(T, 'kappa'); Kd, m1 = Kbound(T, 'delta')
            Ke = Kexplicit(t)
            rows.append((t, name, K, Kd, Kk, Ke, pl[0], pl[1]))
            print(f"|T|={t:5.2f} {name}: Kopt={K:8.3f}  K_delta={Kd:8.3f}  K_kappa={Kk:8.3f}  K_explicit={Ke:9.3f}  planch.eig in [{pl[0]:.4f},{pl[1]:.4f}]", flush=True)
    # convergence check of Kopt for |T|=2 sym
    for kw in [dict(h=0.02, dmu=0.01, mumax=40), dict(h=0.01, dmu=0.005, mumax=80), dict(h=0.005, dmu=0.0025, mumax=120)]:
        print("refine", kw, Kopt([(-1, 1)], **kw)[0])
    np.savez(outdir + "/expB.npz", rows=np.array([(r[0], r[1] == 'sym', *r[2:]) for r in rows], float))
