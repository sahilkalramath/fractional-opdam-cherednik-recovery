import os, sys
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jacobi_general import phi_series
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import digamma
def psi_at(R, mu, al, be):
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
def d(a,b):
    rho=a+b+1; return -np.log(2)-np.euler_gamma-0.5*digamma(rho/2)-0.5*digamma((a-b+1)/2)
for (a,b) in [(0,-0.5),(1,1),(2,-0.5),(0.25,0.0)]:
    rho=a+b+1; dd=d(a,b)
    for R in [8,16,32]:
        m=mu_R(R,a,b); K=(1-rho/np.sqrt(m*m+rho*rho))**-0.5
        lead=np.sqrt(2)*rho*(R+dd)/np.pi; corr=3*np.sqrt(2)*np.pi/(8*rho*R)
        print((a,b),"d=%.5f R=%d  mu_R(R+d)/pi=%.7f  R^4(mu_R-pi/(R+d))=%.3f  K-lead-corr=%.2e (R^2*: %.3f)"%(dd,R,m*(R+dd)/np.pi,R**4*(m-np.pi/(R+dd)),K-lead-corr,R*R*(K-lead-corr)))
rng=np.random.default_rng(0); worst=-9
for _ in range(20000):
    a=rng.uniform(0.5,20); b=rng.uniform(-0.5,a); worst=max(worst,d(a,b))
print("max d over random alpha>=1/2, -1/2<=beta<=alpha:",worst)
print("check hyperbolic formula: d(0,-1/2)=",d(0,-0.5)," -gamma-psi(rho)=",-np.euler_gamma-digamma(0.5))
