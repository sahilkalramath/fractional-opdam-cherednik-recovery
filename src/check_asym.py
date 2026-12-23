import os, sys
import pickle, numpy as np
from scipy.special import digamma
from scipy.optimize import brentq
d=pickle.load(open(os.path.join(sys.argv[1],'general_kernel.pkl'),'rb'))
gE=np.euler_gamma
def dconst(a,b):
    rho=a+b+1
    return -np.log(2)-gE-0.5*digamma(rho/2)-0.5*digamma((a-b+1)/2)
print("== symmetric: K vs sqrt2 rho/pi (R+d); also mu_R vs pi/(R+d)")
for (a,b),rows in d['symres'].items():
    rho=a+b+1; dd=dconst(a,b)
    print((a,b),"d=%.6f"%dd)
    for r in rows:
        R,mu,K=r[0],r[1],r[2]
        # mu stored seems to be something else (12.57 at R=.25 = pi/R)?  print
        approx=np.sqrt(2)*rho/np.pi*(R+dd)
        print("  R=%5.2f K=%.6f  lead=%.6f  diff=%.2e  R*diff=%.3f  stored2=%.6f mu*R=%.4f"%(R,K,approx,K-approx,R*(K-approx),r[3],r[1]*R))
print("== one-sided: K vs Robin bound sqrt(rho^2+k^2)/k")
def kt(t,rho): return brentq(lambda k: k*t+2*np.arctan(k/rho)-np.pi, 1e-12, np.pi/t)
for (a,b),rows in d['oneres'].items():
    rho=a+b+1
    print((a,b))
    for r in rows:
        t,K=r[0],r[1]; k=kt(t,rho); B=np.sqrt(rho**2+k**2)/k
        print("  t=%6.1f K=%.6f  Robin=%.6f  ok=%s  piK/rho - t=%.4f   (2/rho=%.3f)"%(t,K,B,K<=B+1e-9,np.pi*K/rho-t,2/rho))
