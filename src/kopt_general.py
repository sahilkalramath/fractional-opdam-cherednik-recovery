"""Optimal localised Plancherel constant for general (alpha,beta) via the cross form; Plancherel check."""
import os, sys
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); out = sys.argv[2]
from jacobi_general import phi_grid, nu_dens
from scipy.linalg import eigh

def tables(al, be, X, h, dmu, mumax):
    xs = np.arange(h/2, X, h)
    mus = np.arange(dmu/2, mumax, dmu)
    Ph = np.empty((mus.size, xs.size)); Dh = np.empty_like(Ph)
    for j, m in enumerate(mus):
        Ph[j], Dh[j] = phi_grid(xs, m, al, be)
    return xs, mus, Ph, Dh

def kopt_from(al, be, xs, mus, Ph, Dh, h, dmu, t, kind):
    rho = al + be + 1
    A = np.sinh(xs)**(2*al + 1)*np.cosh(xs)**(2*be + 1)
    s = np.sqrt(mus**2 + rho**2); c = rho/s
    nu = nu_dens(mus, al, be)*dmu
    if kind == "one":
        m = xs < t; xx = xs[m]; sgn = np.ones(m.sum())
        P = Ph[:, m]; Q = Dh[:, m]/s[:, None]; w = np.sqrt(A[m]*h)
        Pm = np.sqrt(nu)[:, None]*P*w[None, :]; Qm = np.sqrt(nu)[:, None]*Q*w[None, :]
    else:
        m = xs < t/2
        P = Ph[:, m]; Q = Dh[:, m]/s[:, None]; w = np.sqrt(A[m]*h)
        Pp = np.sqrt(nu)[:, None]*P*w[None, :]; Qp = np.sqrt(nu)[:, None]*Q*w[None, :]
        Pm = np.hstack([Pp[:, ::-1], Pp]); Qm = np.hstack([-Qp[:, ::-1], Qp])   # grid on [-t/2,t/2]
    S = Pm.T @ (c[:, None]*Qm); S = 0.5*(S + S.T)
    lmin = eigh(S, eigvals_only=True, subset_by_index=[0, 0])[0]
    return (1 + 2*lmin)**-0.5

if __name__ == "__main__":
    res = {}
    lines = []
    for (al, be) in [(1.0, 0.0), (0.0, 0.0), (0.5, -0.5)]:
        rho = al + be + 1
        for (h, dmu, mumax) in [(0.02, 0.02, 30.0), (0.01, 0.01, 60.0)]:
            xs, mus, Ph, Dh = tables(al, be, 8.0, h, dmu, mumax)
            row = []
            for t in [1, 2, 4, 8]:
                k1 = kopt_from(al, be, xs, mus, Ph, Dh, h, dmu, t, "one")
                k2 = kopt_from(al, be, xs, mus, Ph, Dh, h, dmu, t, "sym")
                row.append((t, k2, k1))
            lines.append(f"(a,b)=({al},{be}) rho={rho} grid h={h} dmu={dmu} mumax={mumax}: " + "; ".join(f"t={t}: sym {k2:.4f} one {k1:.4f}" for t, k2, k1 in row))
            res[(al, be, h)] = row
        # Plancherel check
        f = lambda x: (1 + x)*np.exp(-x**2)
        hh = 0.005; xg = np.arange(hh/2, 6, hh); A = np.sinh(xg)**(2*al+1)*np.cosh(xg)**(2*be+1)
        fe = 0.5*(f(xg) + f(-xg)); fo = 0.5*(f(xg) - f(-xg))
        nf = 2*np.sum((fe**2 + fo**2)*A)*hh
        mg = np.arange(0.005, 25, 0.01); tot = 0
        for m in mg:
            P, D = phi_grid(xg, m, al, be)
            a = 2*np.sum(fe*P*A)*hh; b = 2*np.sum(fo*D*A)*hh/np.sqrt(m**2 + rho**2)
            tot += (a**2 + b**2)*nu_dens(m, al, be)*0.01
        lines.append(f"  Plancherel check (a,b)=({al},{be}): ||f||^2={nf:.8f}, int(|a|^2+|b|^2)dnu={tot:.8f}")
        print(lines[-3]); print(lines[-2]); print(lines[-1], flush=True)
    open(out + "/kopt_general_log.txt", "w").write("\n".join(lines) + "\n")
    import pickle; pickle.dump(res, open(out + "/kopt_general.pkl", "wb"))
