"""Jacobi functions phi_mu^{(a,b)} and derivatives for general (alpha,beta) by ODE integration
(power series start), Harish-Chandra c-function, Plancherel density nu = 2^{2rho+1}/(8pi)|c|^-2."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import loggamma

def cfun_hc(mu, al, be):
    rho = al + be + 1
    z = 1j*np.asarray(mu, float)
    lc = (rho - z)*np.log(2) + loggamma(al + 1) + loggamma(z) - loggamma((rho + z)/2) - loggamma((al - be + 1 + z)/2)
    return np.exp(lc)

def nu_dens(mu, al, be):
    rho = al + be + 1
    return 2**(2*rho + 1)/(8*np.pi)/np.abs(cfun_hc(mu, al, be))**2

def phi_series(x, mu, al, be, nterms=60):
    rho = al + be + 1
    z = -np.sinh(x)**2
    s = np.ones_like(x); ds = np.zeros_like(x); term = np.ones_like(x); dterm = 0
    # phi = sum c_n z^n, c_n = prod_{k<n} ((rho/2+k)^2 + mu^2/4)/((al+1+k)(k+1))
    c = 1.0; out = np.ones_like(x); dout = np.zeros_like(x)
    dz = -2*np.sinh(x)*np.cosh(x)
    for n in range(1, nterms):
        c *= (((rho/2 + n - 1)**2 + mu**2/4)/((al + n)*n))
        out = out + c*z**n
        dout = dout + c*n*z**(n - 1)*dz
    return out, dout

def phi_grid(xs, mu, al, be):
    """phi_mu and phi_mu' on increasing grid xs>0."""
    rho = al + be + 1
    x1 = min(0.3, 0.5/max(mu, 1e-9)) if mu > 0.6 else 0.3
    x1 = min(x1, xs[0]) if xs[0] > 0 else x1
    p0, d0 = phi_series(np.array([x1]), mu, al, be)
    lam2 = mu**2 + rho**2
    def rhs(x, y):
        g = (2*al + 1)/np.tanh(x) + (2*be + 1)*np.tanh(x)
        return [y[1], -lam2*y[0] - g*y[1]]
    pts = xs[xs > x1]
    sol = solve_ivp(rhs, (x1, xs[-1]), [p0[0], d0[0]], method="DOP853", rtol=1e-11, atol=1e-14, t_eval=pts)
    P = np.empty_like(xs); D = np.empty_like(xs)
    m = xs <= x1
    if m.any():
        P[m], D[m] = phi_series(xs[m], mu, al, be)
    P[~m] = sol.y[0]; D[~m] = sol.y[1]
    return P, D

if __name__ == "__main__":
    # validation against the elementary case
    xs = np.linspace(0.01, 6, 600)
    err = 0
    for mu in [0.05, 0.7, 3.0, 15.0, 40.0]:
        P, D = phi_grid(xs, mu, 0.5, -0.5)
        ex = np.sin(mu*xs)/(mu*np.sinh(xs))
        exd = (mu*np.cos(mu*xs)*np.sinh(xs) - np.sin(mu*xs)*np.cosh(xs))/(mu*np.sinh(xs)**2)
        err = max(err, np.max(np.abs(P - ex)), np.max(np.abs(D - exd)/np.maximum(1, mu)))
    print("max error vs elementary case:", err)
    print("c-function (1/2,-1/2) at mu=0.7:", cfun_hc(0.7, .5, -.5), " expected 1/(i mu) =", 1/(0.7j))
