"""Figures 1-5 of the paper (Computer Modern fonts via the pgf backend).
Reads expB.npz, general_kernel.pkl and exp_recovery_v2.npz from <datadir>. Usage: python3 make_figures_v3.py <datadir> <outdir>"""
import os, sys
from scipy.optimize import brentq
from scipy.special import digamma
import sys, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); D = sys.argv[1] + "/"; O = sys.argv[2] + "/"
from froc import *
from scipy.linalg import eigh
import pickle
from numpy.polynomial.legendre import leggauss
matplotlib.use("pgf")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif",
    "pgf.preamble": r"\usepackage{amsmath,amssymb}",
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.5, "lines.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.grid": False, "axes.labelpad": 2,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3, "legend.labelspacing": 0.25,
    "figure.constrained_layout.use": True, "figure.constrained_layout.w_pad": 0.03,
    "figure.constrained_layout.wspace": 0.04, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
K, BL, VE, GR, GN = "#000000", "#0072B2", "#D55E00", "0.45", "#009E73"
DASH, DOT, DD = (0, (4.5, 2)), (0, (1, 1.3)), (0, (5, 1.5, 1, 1.5))
W = 6.3
def lab(ax, s, x=0.035, y=0.955, ha="left"): ax.text(x, y, s, transform=ax.transAxes, ha=ha, va="top", fontsize=9)
def save(fig, n): fig.savefig(O + n + ".pdf"); fig.savefig(O + n + "_preview.png", dpi=200); plt.close(fig)

# ---------- Figure 1: the poorly seen band
fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
a = ax[0]; lam = np.linspace(0, 4, 800)
for th, st, nm in [(np.pi/2, "-", r"\theta=\pi/2"), (np.pi/4, DASH, r"\theta=\pi/4"), (np.pi/8, DOT, r"\theta=\pi/8")]:
    cc = cfun(lam/np.sin(th))
    a.plot(lam, 1 - cc, color=K, ls=st, label=f"${nm}$"); a.plot(lam, 1 + cc, color=GR, ls=st)
a.set_xlim(0, 4); a.set_ylim(0, 2.05); a.set_xlabel(r"$\lambda$"); a.set_ylabel(r"$1\mp c(\lambda/\sin\theta)$")
a.text(2.9, 1.42, r"upper factor", fontsize=7.5, color=GR); a.text(2.9, 0.955, r"lower factor", fontsize=7.5)
a.legend(loc="lower right"); lab(a, "(a)", x=0.965, ha="right")
# extremal signal for T=[0,4]
h, dmu = 0.01, 0.005; xs = np.arange(h/2, 4, h); mus = np.arange(dmu/2, 60, dmu); nu = nu_density(mus)*dmu
P = np.sqrt(nu)[:, None]*phi_sw(xs[None, :], mus[:, None])*np.sqrt(h)
Q = np.sqrt(nu)[:, None]*q_sw(xs[None, :], mus[:, None])*np.sqrt(h)
S = P.T @ (cfun(mus)[:, None]*Q); S = 0.5*(S + S.T)
lmin, v = eigh(S, subset_by_index=[0, 0]); v = v[:, 0]
aa, bb = P @ v, Q @ v                      # sqrt(nu_j) a(mu_j), sqrt(nu_j) b(mu_j)
en = (aa**2 + bb**2)/dmu
hh = 0.5*(np.abs(aa + omega(mus)*bb)**2 + np.abs(aa + np.conj(omega(mus))*bb)**2)/dmu
a = ax[1]; m = mus <= 3
a.plot(mus[m], en[m], color=K, label=r"energy density $|Uf|^2\,d\nu/d\mu$")
a.plot(mus[m], hh[m], color=VE, ls=DASH, label=r"$\tfrac12(|\mathcal H f(\mu)|^2+|\mathcal H f(-\mu)|^2)\,d\nu/d\mu$")
a.fill_between(mus[m], hh[m], en[m], color="0.88", lw=0)
a.set_xlim(0, 3); a.set_ylim(0, en.max()*1.45); a.set_xlabel(r"$\mu$"); a.set_yticks([])
a.legend(loc="upper right"); lab(a, "(b)", y=0.75)
save(fig, "fig1_blindzone")
print("fig1: ratio for extremal f =", 1 + 2*lmin[0], " Kopt=", (1 + 2*lmin[0])**-0.5)

# ---------- Figure 2: optimal constants
rows = np.load(D + "expB.npz")["rows"]; gk = pickle.load(open(D + "general_kernel.pkl", "rb"))
def gl(a, b, n):
    z, w = leggauss(n); return 0.5*(b - a)*z + 0.5*(a + b), 0.5*(b - a)*w
def K_one(t, n=500):     # (1/2,-1/2): K^-2 = 1 - ||G_t||, kernel (1/2) sinh(min)/sinh(max)
    x, w = gl(0, t, n); X, Y = np.meshgrid(x, x, indexing="ij"); mn, mx = np.minimum(X, Y), np.maximum(X, Y)
    Kk = 0.5*np.exp(mn - mx)*(1 - np.exp(-2*mn))/(1 - np.exp(-2*mx)); sw = np.sqrt(w)
    return (1 - np.linalg.eigvalsh(sw[:, None]*Kk*sw[None, :])[-1])**-0.5
fig, ax = plt.subplots(1, 3, figsize=(W, 2.25))
a = ax[0]; R = np.linspace(0.05, 8, 400); Ks = (1 - (1 + np.pi**2/R**2)**-0.5)**-0.5
r = rows[rows[:, 1] == 1]
a.plot(R, Ks, color=K, label=r"$K_{\rm opt}$ (exact)")
a.plot(r[:, 0]/2, r[:, 3], color=BL, ls="none", marker="s", ms=2.6, mfc="white", mew=0.7, label=r"$K(T)$ via $\delta_0$")
a.plot(r[:, 0]/2, r[:, 4], color=VE, ls="none", marker="^", ms=2.8, mfc="white", mew=0.7, label=r"$K(T)$ via $\kappa_0$")
a.plot(R, np.sqrt(2)*R/np.pi, color=GR, ls=DASH, label=r"$\sqrt2R/\pi$")
a.set_xlim(0, 8); a.set_ylim(0, 5.2); a.set_xlabel(r"$R$, \ $T=[-R,R]$"); a.set_ylabel(r"localisation constant")
a.legend(loc="lower right"); lab(a, "(a)")
a = ax[1]; tt = np.linspace(0.1, 16, 60); Ko = np.array([K_one(t) for t in tt]); r = rows[rows[:, 1] == 0]
a.plot(tt, Ko, color=K, label=r"$K_{\rm opt}$ (exact)")
a.plot(r[:, 0], r[:, 3], color=BL, ls="none", marker="s", ms=2.6, mfc="white", mew=0.7, label=r"$K(T)$ via $\delta_0$")
a.plot(r[:, 0], r[:, 4], color=VE, ls="none", marker="^", ms=2.8, mfc="white", mew=0.7, label=r"$K(T)$ via $\kappa_0$")
kt = np.array([brentq(lambda k: k*t + 2*np.arctan(k) - np.pi, 1e-12, np.pi/t) for t in tt])
a.plot(tt, np.sqrt(1 + kt**2)/kt, color=GN, ls=DD, label=r"$K_+(t)$")
a.plot(tt, tt/np.pi, color=GR, ls=DASH, label=r"$t/\pi$")
a.set_xlim(0, 16); a.set_ylim(0, 7.2); a.set_xlabel(r"$t$, \ $T=[0,t]$")
a.legend(loc="lower right"); lab(a, "(b)")
a = ax[2]; cols = {(0.5, -0.5): K, (0.0, 0.0): BL, (1.0, 0.0): VE, (1.5, 0.5): GN}
nm = {(0.5, -0.5): r"$(\frac12,-\frac12)$", (0.0, 0.0): r"$(0,0)$", (1.0, 0.0): r"$(1,0)$", (1.5, 0.5): r"$(\frac32,\frac12)$"}
for pr, c in cols.items():
    rho = pr[0] + pr[1] + 1
    s = np.array([(2*e[0], e[2]) for e in gk["symres"][pr] if 2*e[0] >= 8])
    o = np.array([(e[0], e[1]) for e in gk["oneres"][pr] if e[0] >= 8])
    dd = -np.log(2) - np.euler_gamma - 0.5*digamma(rho/2) - 0.5*digamma((pr[0] - pr[1] + 1)/2)
    a.plot(s[:, 0], s[:, 1]/(np.sqrt(2)*rho*(s[:, 0]/2 + dd)/np.pi), color=c, marker="o", ms=2.2, label=nm[pr])
    a.plot(o[:, 0], o[:, 1]/(rho*o[:, 0]/np.pi), color=c, ls=DASH, marker="s", ms=2.0, mfc="white", mew=0.6)
a.axhline(1, color=GR, lw=0.5)
a.set_xscale("log", base=2); a.set_xlim(7, 140); a.set_xticks([8, 16, 32, 64, 128]); a.set_xticklabels(["8", "16", "32", "64", "128"])
a.set_xlabel(r"length of $T$"); a.set_ylabel(r"$K_{\rm opt}$ / leading term", labelpad=1); a.set_ylim(0.92, 1.37)
a.legend(loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.6); lab(a, "(c)", y=0.955, x=0.035)
save(fig, "fig2_Kconst")

# ---------- Figure 3: missing data
d = np.load(D + "exp_recovery_v2.npz"); x = d["x"]; h = float(d["h"])
sc = 1/np.sqrt(h)
u, r, fr, fl = [np.real(d[k])*sc for k in ["u", "r", "frec", "fLS"]]
m = np.abs(x) <= 6; gap = (x >= 1) & (x <= 2); obs = m & ~gap
fig, ax = plt.subplots(1, 3, figsize=(W, 2.2))
YL = r"$\operatorname{Re}\,(A_{\alpha,\beta}^{1/2}f)(x)$"
for a in ax[:2]:
    a.axvspan(1, 2, color="0.9", lw=0, zorder=0); a.set_xlim(-6, 6); a.set_xticks([-6, -3, 0, 3, 6]); a.set_xlabel(r"$x$")
    lo, hi = u[m].min(), u[m].max(); a.set_ylim(lo - 0.15*(hi - lo), hi + 0.55*(hi - lo))
a = ax[0]; a.plot(x[m], u[m], color=K, label=r"signal $f$")
a.plot(x[obs][::8], r[obs][::8], ls="none", marker="o", ms=2.2, mfc="white", mew=0.6, color=VE, label=r"data $r$")
a.set_ylabel(YL); a.legend(loc="upper right"); lab(a, "(a)")
a = ax[1]; a.plot(x[m], u[m], color=K, label=r"signal $f$"); a.plot(x[m], fr[m], color=BL, ls=DASH, lw=1.1, label=r"$f_{\rm rec}$")
a.plot(x[m], fl[m], color=VE, ls=DOT, lw=1.2, label=r"$f_{\rm LS}$")
a.set_yticklabels([]); a.legend(loc="upper right"); lab(a, "(b)")
a = ax[2]; j = np.arange(d["err"].size); de = float(d["delta"])
a.semilogy(j, d["err"], color=K, label=r"$\|f_j-f\|$"); a.semilogy(j, d["efix"], color=BL, label=r"$\|f_j-f_{\rm rec}\|$")
a.semilogy(j, d["efix"][0]*de**(2*j), color=VE, ls=DASH, label=r"$\delta^{2j}\|f_0-f_{\rm rec}\|$")
a.semilogy(j, float(d["nbound"])*np.ones_like(j, float), color=GR, ls=DOT, lw=1.2, label="sharp noise bound")
a.set_xlabel(r"iteration $j$"); a.set_ylabel("error", labelpad=1); a.set_xlim(0, j[-1]); a.set_ylim(1e-10, 10)
a.legend(loc="lower left"); lab(a, "(c)", x=0.965, ha="right")
save(fig, "fig3_gap")

# ---------- Figure 4: missing fractional band
fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
lp, ln, Hp, Hn, nu2 = d["lam_p"], d["lam_n"], d["Hf_p"], d["Hf_n"], d["nu2"]
lamg = np.concatenate([ln[::-1], lp]); Hg = np.concatenate([Hn[::-1], Hp]); nug = np.concatenate([nu2[::-1], nu2])/2
Om = d["Om"]; mm = np.abs(lamg) <= 8
a = ax[0]; a.axvspan(Om[0], Om[1], color="0.9", lw=0)
a.plot(lamg[mm], np.abs(Hg[mm])/np.sqrt(nug[mm]), color=K)
a.set_xlim(-8, 8); a.set_xlabel(r"$\lambda$"); a.set_ylabel(r"$|\mathcal H^{\theta}_{\alpha,\beta}f(\lambda)|$")
a.text(0.5*(Om[0] + Om[1]), 0.04, r"$\Omega$", ha="center", transform=a.get_xaxis_transform(), fontsize=8)
lab(a, "(a)")
xT, uT, ur = d["xT"], d["uT"], d["urec"]; scT = 1/np.sqrt(float(d["hT"]))
a = ax[1]
a.plot(xT, np.real(uT)*scT, color=K, label=r"$\operatorname{Re}$, signal"); a.plot(xT, np.real(ur)*scT, color=BL, ls=DASH, label=r"$\operatorname{Re}$, recovered")
a.plot(xT, np.imag(uT)*scT, color=GR, label=r"$\operatorname{Im}$, signal"); a.plot(xT, np.imag(ur)*scT, color=VE, ls=DOT, lw=1.2, label=r"$\operatorname{Im}$, recovered")
a.set_xlim(-1, 1.5); a.set_xlabel(r"$x$"); a.set_ylabel(r"$(A_{\alpha,\beta}^{1/2}f)(x)$")
lo = min(np.real(uT).min(), np.imag(uT).min())*scT; hi = max(np.real(uT).max(), np.imag(uT).max())*scT
a.set_ylim(lo - 0.1*(hi - lo), hi + 0.45*(hi - lo)); a.legend(loc="upper left", bbox_to_anchor=(0.1, 1.0), ncol=2, fontsize=7); lab(a, "(b)")
save(fig, "fig4_band")

# ---------- Figure 5: sparse errors
fig, ax = plt.subplots(1, 3, figsize=(W, 2.25))
rE, uLS, uL1 = [np.real(d[k])*sc for k in ["rE", "uLS", "uL1"]]; m = np.abs(x) <= 12
a = ax[0]; a.plot(x[m], u[m], color=K, label=r"signal $f$")
sp = d["idx"]
a.plot(x[sp], rE[sp], ls="none", marker="o", ms=2.3, mfc="white", mew=0.6, color=VE, label=r"corrupted samples")
a.set_xlim(-12, 12); a.set_xlabel(r"$x$"); a.set_ylabel(YL); a.legend(loc="upper right"); lab(a, "(a)")
a = ax[1]; a.plot(x[m], u[m], color=K, label=r"signal $f$"); a.plot(x[m], uLS[m], color=GR, ls=DOT, lw=1.2, label="least squares")
a.plot(x[m], uL1[m], color=BL, ls=DASH, label=r"weighted $L^1$")
a.set_xlim(-12, 12); a.set_xlabel(r"$x$"); a.legend(loc="upper right"); lab(a, "(b)")
lo, hi = u[m].min(), u[m].max(); yl = (min(lo, rE[sp].min()) - 0.5, max(hi, rE[sp].max()) + 4.5)
ax[0].set_ylim(*yl); ax[1].set_ylim(lo - 0.15*(hi - lo), hi + 0.75*(hi - lo))
a = ax[2]; c = d["counts"]
a.plot(c, d["succ_r"], color=BL, marker="o", ms=2.6, label="random positions")
a.plot(c, d["succ_c"], color=VE, ls=DASH, marker="s", ms=2.4, mfc="white", mew=0.7, label="one burst")
a.set_xscale("log", base=2); a.set_xticks(c); a.set_xticklabels([str(int(v)) if v in (20, 80, 320, 960) else "" for v in c])
a.set_ylim(-0.05, 1.4); a.set_yticks([0,0.2,0.4,0.6,0.8,1.0]); a.set_xlabel(r"corrupted samples in $[-12,12]$"); a.set_ylabel("exact recovery rate", labelpad=1)
a.legend(loc="upper left"); lab(a, "(c)", x=0.965, ha="right")
save(fig, "fig5_sparse")
