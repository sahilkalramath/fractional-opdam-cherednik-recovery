"""Core formulas for the (fractional) Opdam-Cherednik transform, (alpha,beta)=(1/2,-1/2), rho=1.
w(x)=sinh^2|x|, phi_mu(x)=sin(mu x)/(mu sinh x), q=phi'/sqrt(mu^2+1),
G_mu(-x)=phi+omega q, omega=(1+i mu)/sqrt(1+mu^2), dnu=mu^2/pi dmu on (0,inf)."""
import numpy as np
RHO = 1.0

def w(x):
    return np.sinh(np.abs(x))**2

def phi(x, mu):
    x = np.asarray(x, float); mu = np.asarray(mu, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.sin(mu*x)/(mu*np.sinh(x))
    return np.where(np.abs(x) < 1e-12, 1.0, r)

def dphi(x, mu):
    x = np.asarray(x, float); mu = np.asarray(mu, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (mu*np.cos(mu*x)*np.sinh(x) - np.sin(mu*x)*np.cosh(x))/(mu*np.sinh(x)**2)
    return np.where(np.abs(x) < 1e-12, 0.0, r)

def q(x, mu):
    return dphi(x, mu)/np.sqrt(mu**2 + RHO**2)

# kernels multiplied by sqrt(w) (bounded, used in unitary coordinates)
def phi_sw(x, mu):
    return np.sin(mu*np.abs(x))/mu

def q_sw(x, mu):
    x = np.asarray(x, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.sign(x)*(mu*np.cos(mu*x) - np.sin(mu*x)/np.tanh(x))/(mu*np.sqrt(mu**2+1))
    return np.where(np.abs(x) < 1e-12, 0.0, r)

def omega(mu):
    return (RHO + 1j*mu)/np.sqrt(mu**2 + RHO**2)

def cfun(mu):
    return RHO/np.sqrt(mu**2 + RHO**2)

def G(x, lam):
    """Opdam-Cherednik kernel G_lam(x), real lam."""
    return phi(x, lam) - dphi(x, lam)/(RHO - 1j*lam)

def chirp(t, theta):
    return np.exp(-0.5j*np.asarray(t)**2/np.tan(theta))

def nu_density(mu):
    return mu**2/np.pi
