import numpy as np
from scipy.optimize import brentq
def logA(x,a,b):
    ax=np.abs(x); return (2*a+1)*np.log(np.sinh(ax))+(2*b+1)*np.log(np.cosh(ax))
def Kset(pieces,a,b,n):
    rho=a+b+1; xs=[];ws=[]
    for lo,hi in pieces:
        m=max(2,int(round(n*(hi-lo)/sum(h-l for l,h in pieces)))); h=(hi-lo)/m
        xs.append(lo+(np.arange(m)+.5)*h); ws.append(np.full(m,h))
    x=np.concatenate(xs); w=np.concatenate(ws)
    X,Y=np.meshgrid(x,x,indexing='ij'); lx,ly=logA(X,a,b),logA(Y,a,b)
    M=np.where(np.abs(X)<np.abs(Y),np.sign(Y)*np.exp(0.5*(lx-ly)),0.0)
    S=0.5*(M+M.T); sw=np.sqrt(w); S=sw[:,None]*S*sw[None,:]
    lam=np.linalg.eigvalsh(S)[-1]; return (1-rho*lam)**-0.5
def KR(pieces,a,b,n=1500): return 2*Kset(pieces,a,b,2*n)-Kset(pieces,a,b,n)
def Kplus(tau,rho):
    k=brentq(lambda k:k*tau+2*np.arctan(k/rho)-np.pi,1e-12,np.pi/tau); return np.sqrt(rho**2+k**2)/k
for (a,b) in [(0.5,-0.5),(0,0),(1,0),(1.5,0.5)]:
    rho=a+b+1; tau=2.5
    vals=[KR([(s,s+tau)],a,b) for s in [0,1,3,6]]
    print((a,b),"translates s=0,1,3,6:",["%.5f"%v for v in vals],"limit %.5f"%Kplus(tau,rho))
    # random unions in (0,inf) of total measure 2.5
    rng=np.random.default_rng(1)
    for trial in range(3):
        cuts=np.sort(rng.uniform(0,8,6)); pcs=[(cuts[0],cuts[1]),(cuts[2],cuts[3]),(cuts[4],cuts[5])]
        tot=sum(h-l for l,h in pcs); pcs=[(l,l+(h-l)*tau/tot) for l,h in pcs]
        print("   union",[(round(l,2),round(h,2)) for l,h in pcs],"K=%.5f"%KR(pcs,a,b,1000))
    # mixed sets of measure 2.5
    for pcs in [[(-0.5,2)],[(-1.25,1.25)],[(-3,-2),(4,5.5)],[(-1,-0.5),(3,5)],[(-0.2,0),(5,7.3)]]:
        print("   mixed",pcs,"K=%.5f"%KR(pcs,a,b,1000))
