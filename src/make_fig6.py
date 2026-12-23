"""Figure 6 (3D views), (alpha,beta)=(1/2,-1/2).
(a) energy density of e_theta f in mu=lambda/sin(theta) for a signal chirped at theta0=pi/3;
(b) K_opt([s,s+tau]) over (s,tau) with the supremum K_+(tau) (Theorem 3.12);
(c) delta_theta([0,t],Sigma)^2 over (theta,t) for the fixed band Sigma=(0,3 sin(pi/3)].
Usage: python3 make_fig6.py <outdir>   (caches the surfaces in <outdir>/fig6_data.npz)"""
import os, sys, time, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from froc import *
from scipy.linalg import eigh, svdvals
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
O = sys.argv[1] + "/"
def gl(a, b, n):
    z, w = leggauss(n); return 0.5*(b-a)*z+0.5*(a+b), 0.5*(b-a)*w
if not os.path.exists(O + "fig6_data.npz"):
    t0 = time.time()
    # (a)
    th0 = np.pi/3; L, N = 40.0, 8000; h = 2*L/N; x = -L + (np.arange(N)+0.5)*h
    mu, wm = gl(0.0, 2.6, 200)
    bump = lambda m, c, r: np.where(np.abs(m-c) < r, np.exp(-1/np.maximum(1-((m-c)/r)**2, 1e-300)), 0.0)
    A_ = bump(mu, 1.3, 1.1); B_ = 0.7*bump(mu, 1.0, 0.8); nu = nu_density(mu)*wm
    u0 = phi_sw(x[:, None], mu[None, :]) @ (A_*nu) + q_sw(x[:, None], mu[None, :]) @ (B_*nu)
    u0 = u0/np.sqrt(np.sum(np.abs(u0)**2)*h); uf = np.conj(chirp(x, th0))*u0
    thetas = np.linspace(0.18*np.pi, 0.82*np.pi, 97); ms = np.linspace(0.0125, 5, 400)
    mq, wq = gl(1e-6, 60, 1500); nq = nu_density(mq)*wq
    Hm = np.zeros((thetas.size, ms.size)); frac = []
    for i, th in enumerate(thetas):
        g = chirp(x, th)*uf*h
        a = phi_sw(x[None, :], ms[:, None]) @ g; b = q_sw(x[None, :], ms[:, None]) @ g
        Hm[i] = (np.abs(a)**2 + np.abs(b)**2)*nu_density(ms)
        aq = phi_sw(x[None, :], mq[:, None]) @ g; bq = q_sw(x[None, :], mq[:, None]) @ g
        e = (np.abs(aq)**2 + np.abs(bq)**2)*nq; frac.append(e[mq > 2.6].sum()/e.sum())
    print("(a) energy fraction above mu=2.6 at theta = 0.18pi, pi/3, pi/2, 0.82pi:",
          frac[0], frac[np.argmin(np.abs(thetas-th0))], frac[np.argmin(np.abs(thetas-np.pi/2))], frac[-1], flush=True)
    # (b)
    def K_int(s, tau, n=500):
        xx, ww = gl(s, s+tau, n); Lh = np.log(np.sinh(xx))
        M = np.sqrt(ww)[:, None]*0.5*np.exp(-np.abs(Lh[:, None]-Lh[None, :]))*np.sqrt(ww)[None, :]
        return (1 - eigh(M, eigvals_only=True, subset_by_index=[n-1, n-1])[0])**-0.5
    def Kplus(t, rho=1.0):
        k = brentq(lambda k: k*t+2*np.arctan(k/rho)-np.pi, 1e-12, np.pi/t); return np.sqrt(rho**2+k**2)/k
    ss = np.linspace(0, 5, 26); taus = np.linspace(0.25, 5, 26)
    Kb = np.array([[K_int(s, t) for t in taus] for s in ss]); Kp = np.array([Kplus(t) for t in taus])
    print("(b) max |K_opt([5,5+tau]) - K_+(tau)| =", np.abs(Kb[-1]-Kp).max(), flush=True)
    # (c)
    def delta(t, Wb, nx=140, nm=160):
        xx, wx = gl(0, t, nx); mm, wmm = gl(0, Wb, nm); nn = nu_density(mm)*wmm
        P = np.sqrt(wx)[:, None]*phi_sw(xx[:, None], mm[None, :])*np.sqrt(nn)[None, :]
        Q = np.sqrt(wx)[:, None]*q_sw(xx[:, None], mm[None, :])*np.sqrt(nn)[None, :]
        return svdvals(np.hstack([P, Q]))[0]
    thc = np.linspace(np.pi/6, 5*np.pi/6, 41); tc = np.linspace(0.1, 3, 30); Sig = 3*np.sin(np.pi/3)
    Dc = np.array([[delta(t, Sig/np.sin(th))**2 for t in tc] for th in thc])
    j = np.argmin(np.abs(tc-1))
    print("(c) delta^2 at t=1: theta=pi/3:", Dc[np.argmin(np.abs(thc-np.pi/3)), j], " min/max over theta:", Dc[:, j].min(), Dc[:, j].max(), flush=True)
    np.savez(O + "fig6_data.npz", thetas=thetas, lams=ms, Hm=Hm, frac=np.array(frac), ss=ss, taus=taus, Kb=Kb, Kp=Kp, thc=thc, tc=tc, Dc=Dc)
    print("computed in %.0f s" % (time.time()-t0))
d = np.load(O + "fig6_data.npz"); globals().update({k: d[k] for k in d.files})
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib import cm
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif",
    "pgf.preamble": r"\usepackage{amsmath,amssymb}", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "lines.linewidth": 1.0,
    "axes.labelpad": 0, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
def style(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0)); axis.pane.set_edgecolor("0.6")
        axis._axinfo["grid"].update(color="0.85", linewidth=0.3); axis.set_tick_params(pad=-2)
fig = plt.figure(figsize=(6.6, 2.45))
ax = fig.add_subplot(1, 3, 1, projection="3d")
TT, LL = np.meshgrid(thetas/np.pi, lams, indexing="ij")
ax.plot_surface(TT, LL, Hm, cmap=cm.viridis, linewidth=0, antialiased=True, rasterized=True, rcount=97, ccount=200)
ax.set_xlabel(r"$\theta/\pi$"); ax.set_ylabel(r"$\mu=\lambda/\sin\theta$")
ax.set_title(r"(a) energy density of $e_\theta f$", fontsize=8, pad=-2); ax.view_init(elev=38, azim=-28); style(ax)
ax = fig.add_subplot(1, 3, 2, projection="3d")
SS, TA = np.meshgrid(ss, taus, indexing="ij")
ax.plot_surface(SS, TA, Kb, cmap=cm.viridis, linewidth=0.15, edgecolor="0.3", antialiased=True, rasterized=True)
ax.plot(np.full_like(taus, ss[-1]), taus, Kp, color="#D55E00", lw=1.2, zorder=10)
ax.set_xlabel(r"$s$"); ax.set_ylabel(r"$\tau$")
ax.set_title(r"(b) $K_{\rm opt}([s,s+\tau])$", fontsize=8, pad=-2); ax.view_init(elev=22, azim=-125); style(ax)
ax = fig.add_subplot(1, 3, 3, projection="3d")
TH, TC = np.meshgrid(thc/np.pi, tc, indexing="ij")
ax.plot_surface(TH, TC, Dc, cmap=cm.viridis, linewidth=0.15, edgecolor="0.3", antialiased=True, rasterized=True)
ax.set_xlabel(r"$\theta/\pi$"); ax.set_ylabel(r"$t$"); ax.set_zlim(0, 1)
ax.set_title(r"(c) $\delta_\theta([0,t],\Sigma)^2$", fontsize=8, pad=-2); ax.view_init(elev=24, azim=-130); style(ax)
fig.subplots_adjust(left=0.0, right=0.97, bottom=0.04, top=0.93, wspace=0.18)
fig.savefig(O + "fig6_3d.pdf"); fig.savefig(O + "fig6_3d_preview.png", dpi=200)
