"""How steep is a typical seed? Conditional mean overdensity around a point of a Gaussian LambdaCDM field, against
the common-energy seed of the model (<delta> ~ M^-2/3 at every radius).

    python3 seed_profile.py      -> seed_profile_out.txt   (last line: how much the core size is an output)

For a Gaussian field, the mean linear overdensity inside mass M, given the overdensity delta_0 inside a smaller,
concentric mass M_0, is  E[delta_M | delta_M0] = delta_M0 * C(M, M_0) / sigma^2(M_0),  with C the covariance of the
two top-hat averages. Its local slope beta = -dln E/dln M is compared with 2/3. With the halting rule (A3), a seed
with <delta> ~ M^-beta gives M ~ R^(3/(1+3 beta)) (peak-collapse relation of the main text), i.e. a flat curve only for
beta = 2/3. Power spectrum: Eisenstein & Hu (1998) no-wiggle, n_s = 0.965, sigma_8 = 0.81, Omega_m = 0.3,
Omega_b = 0.045, h = 0.7 (as in make_figures.py). Masses in Msun.
"""
import numpy as np
from scipy.integrate import quad

OM, OB_, NS_, S8_, HH = 0.3, 0.045, 0.965, 0.81, 0.7
omh2, obh2, fbar = OM*HH**2, OB_*HH**2, OB_/OM
s_EH = 44.5*np.log(9.83/omh2)/np.sqrt(1+10*obh2**0.75)
aG_EH = 1-0.328*np.log(431*omh2)*fbar+0.38*np.log(22.3*omh2)*fbar**2
def T_EH(k):                                               # k in h/Mpc
    Gam = OM*HH*(aG_EH+(1-aG_EH)/(1+(0.43*k*HH*s_EH)**4))
    q = k*(2.7255/2.7)**2/Gam
    L_ = np.log(2*np.e+1.8*q); C_ = 14.2+731/(1+62.5*q)
    return L_/(L_+C_*q*q)
Wth = lambda x: 3*(np.sin(x)-x*np.cos(x))/x**3
def cov(R1, R2, A=1.0):                                    # R in Mpc/h
    f = lambda lk: A*np.exp(lk)**(NS_+3)*T_EH(np.exp(lk))**2*Wth(np.exp(lk)*R1)*Wth(np.exp(lk)*R2)/(2*np.pi**2)
    return quad(f, np.log(1e-5), np.log(1e4), limit=800)[0]
A_PS = S8_**2/cov(8.0, 8.0)
R_of_M = lambda M: (3*M*HH/(4*np.pi*2.775e11*OM))**(1/3)
sig2 = lambda M: cov(R_of_M(M), R_of_M(M), A_PS)

if __name__ == "__main__":
    out = []
    def rep(s): print(s, flush=True); out.append(s)
    MTOT = 7.1e10
    rep(f"sigma(M_tot = {MTOT:.1e}) = {np.sqrt(sig2(MTOT)):.2f}  (main text: 3.1)")
    for M in (1e9, 1e10, MTOT, 1e12):
        d = 0.05
        s = (np.log(sig2(M*np.exp(d)))-np.log(sig2(M*np.exp(-d))))/(2*d)
        rep(f"  M = {M:.1e}: dln sigma^2/dln M = {s:+.3f}, n_eff = {-3-3*s:+.2f}")
    rep("Conditional mean profile E[delta_M | delta_M0]/delta_M0 around the seed centre, local slope beta:")
    for f0 in (0.01, 0.05):
        M0 = f0*MTOT; R0 = R_of_M(M0); s0 = cov(R0, R0, A_PS)
        Ms = MTOT*np.array([0.1, 0.2, 0.5, 1.0])
        E = np.array([cov(R_of_M(M), R0, A_PS)/s0 for M in Ms])
        lb = -np.gradient(np.log(E), np.log(Ms))
        rep(f"  M_0 = {f0:.2f} M_tot: " + ", ".join(f"M/M_tot={m/MTOT:.1f}: {e:.3f} (beta {b:.2f})" for m, e, b in zip(Ms, E, lb)))
        bm = -np.log(E[-1]/E[0])/np.log(Ms[-1]/Ms[0])
        p = 3/(1+3*bm)
        rep(f"    mean beta over 0.1-1 M_tot = {bm:.2f}; with the halting rule M ~ R^{p:.2f}, v_c ~ R^{(p-1)/2:.2f}")
    rep("Common-energy seed of the model: beta = 2/3 at every radius, M ~ R, flat curve.")
    import recipe
    q0 = 73.0/recipe.grow(73.0, 0.035, 1e-3)[0]
    rep(f"Core size as an output: v/r_c of galaxies still growing today = {q0:.1f}; with cores 3x smaller at every epoch "
        f"{3*q0:.1f}, above the observed median 28.7, so no end of growth up to today would match it.")
    open("seed_profile_out.txt", "w").write("\n".join(out) + "\n")
