import os, sys
import sys, numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jacobi_general import phi_series, nu_dens
def Afun(x,a,b): return np.sinh(x)**(2*a+1)*np.cosh(x)**(2*b+1)
xs=np.concatenate([np.geomspace(1e-3,0.5,200),np.linspace(0.5,15,2000)[1:]])
mus=np.concatenate([np.geomspace(1e-3,1,60),np.linspace(1,40,400)[1:]])
for (a,b) in [(0.5,-0.5),(0.0,0.0),(1.0,0.0),(1.5,0.5)]:
    rho=a+b+1; best=(0,None,None)
    ell=lambda x:(a+.5)/np.tanh(x)+(b+.5)*np.tanh(x)
    p=lambda x:(a*a-.25)/np.sinh(x)**2-(b*b-.25)/np.cosh(x)**2
    for mu in mus:
        x1=min(0.05,0.3/mu); s=np.sqrt(mu**2+rho**2)
        P0,D0=phi_series(np.array([x1]),mu,a,b); A1=Afun(x1,a,b)
        U0=np.sqrt(A1)*P0[0]; U1=np.sqrt(A1)*(D0[0]+ell(x1)*P0[0])
        m=xs<=x1; Pm,Dm=phi_series(xs[m],mu,a,b)
        sol=solve_ivp(lambda x,y:[y[1],(p(x)-mu**2)*y[0]],(x1,15),[U0,U1],method="DOP853",rtol=1e-12,atol=1e-14,t_eval=xs[~m])
        U=np.empty_like(xs); Up=np.empty_like(xs)
        U[m]=np.sqrt(Afun(xs[m],a,b))*Pm; Up[m]=np.sqrt(Afun(xs[m],a,b))*(Dm+ell(xs[m])*Pm)
        U[~m]=sol.y[0]; Up[~m]=sol.y[1]
        val=(U**2+((Up-ell(xs)*U)/s)**2)*nu_dens(mu,a,b)
        i=np.argmax(val)
        if val[i]>best[0]: best=(val[i],xs[i],mu)
    print((a,b),"grid max of k*A*dnu/dmu = %.4f at x=%.3f mu=%.3f   (2/pi=%.4f)"%(*best,2/np.pi), flush=True)
