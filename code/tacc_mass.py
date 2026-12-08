"""Does the end of core growth depend on mass in LCDM, and what does that do to b and to the lensing fronts? (referee M3)

    python3 tacc_mass.py        -> tacc_mass_out.txt

The model reads t_acc from the clock and does not predict it. To see how it would scale with mass if it followed the
assembly of LCDM halos, we use extended Press-Schechter (Lacey & Cole 1993) main-progenitor histories: the epoch z_f
at which the main progenitor of a halo of mass M today first exceeded a fraction f of M (f >= 1/2, so that at most one
progenitor can exceed it; the median of z_f from P(z_f > z) = int (M/M1) f(S1|S0) dS1 over M1 > f M). Linear power:
Eisenstein & Hu (1998) without wiggles, Omega_m = 0.3, h = 0.7, Omega_b = 0.045, n_s = 0.965, sigma_8 = 0.81; growth
factor of flat LCDM; delta_c = 1.686. The fraction f is fixed so that a halo of the median dwarf mass (v = 60 km/s,
M = 7.1e10 Msun inside R_b) ends at the median clock reading, z = 0.64; that f is then used at every mass.
Printed: z_f(M), the logarithmic slope d ln t_f / d ln M at the dwarf masses, the resulting exponent
b = 1 + 3 (d ln t_f/d ln M)(d ln r_c/d ln t_acc), with d ln r_c/d ln t_acc at fixed v from the core equation (median
spin), and the end epochs this scaling gives for the lensing disks (v = 140-240 km/s).
"""
import io, contextlib, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfc
with contextlib.redirect_stdout(io.StringIO()):
    from recipe import t_of_z, L3, CE, CL, K
from scipy.special import lambertw

OM, OB, H, NS, S8, DC = 0.3, 0.045, 0.7, 0.965, 0.81, 1.686
out = []
def report(s): print(s); out.append(s)

# ---------------------------------------------------------------- linear power spectrum and sigma(M)
def T_eh(k):                                   # Eisenstein & Hu 1998 no-wiggle; k in h/Mpc
    th = 2.725/2.7; omh2 = OM*H*H; obh2 = OB*H*H; fb = OB/OM
    s = 44.5*np.log(9.83/omh2)/np.sqrt(1 + 10*obh2**0.75)
    a = 1 - 0.328*np.log(431*omh2)*fb + 0.38*np.log(22.3*omh2)*fb**2
    kk = k*H
    gam = OM*H*(a + (1 - a)/(1 + (0.43*kk*s)**4))
    q = k*th**2/gam
    L0 = np.log(2*np.e + 1.8*q); C0 = 14.2 + 731/(1 + 62.5*q)
    return L0/(L0 + C0*q*q)
RHO = 2.775e11*OM                              # h^2 Msun / Mpc^3 -> mean matter density in h^2 Msun/Mpc^3
def sig2_raw(R):                               # R in Mpc/h
    W = lambda x: 3*(np.sin(x) - x*np.cos(x))/x**3
    f = lambda lk: (np.exp(lk))**(3 + NS)*T_eh(np.exp(lk))**2*W(np.exp(lk)*R)**2/(2*np.pi**2)
    return quad(f, np.log(1e-4), np.log(1e4/R), limit=400)[0]
NORM = S8**2/sig2_raw(8.0)
def S_of_M(M):                                 # M in Msun (h = 0.7)
    R = (3*M*H/(4*np.pi*RHO))**(1/3)
    return NORM*sig2_raw(R)
def D(z):                                      # flat LCDM growth, D(0) = 1
    g = lambda a: quad(lambda x: (OM/x + (1 - OM)*x*x)**-1.5, 1e-6, a)[0]*2.5*OM*np.sqrt(OM/a**3 + 1 - OM)
    return g(1/(1 + z))/g(1.0)

# ---------------------------------------------------------------- EPS formation epochs
lgM = np.linspace(9.0, 13.5, 46); Stab = np.array([S_of_M(10**x) for x in lgM])
S = lambda M: np.interp(np.log10(M), lgM, Stab)
def P_form(z, M, f):                           # probability that the main progenitor exceeded f M at z
    S0, Sf = S(M), S(f*M); dw = DC*(1/D(z) - 1)
    if dw <= 0: return 1.0
    # substitute u = dw / sqrt(2 (S1 - S0)): P = (2/sqrt(pi)) int_{u_f}^inf exp(-u^2) (M/M1) du
    w = lambda S1: M/10**np.interp(S1, Stab[::-1], lgM[::-1])
    g = lambda u: np.exp(-u*u)*w(S0 + dw*dw/(2*u*u))
    return 2/np.sqrt(np.pi)*quad(g, dw/np.sqrt(2*(Sf - S0)), np.inf, limit=200)[0]
def zf(M, f): return brentq(lambda z: P_form(z, M, f) - 0.5, 1e-3, 10)

if __name__ == "__main__":
    M_DW = 7.1e10
    fcal = brentq(lambda f: zf(M_DW, f) - 0.64, 0.5, 0.95)
    report(f"EPS main-progenitor epochs, calibrated: f = {fcal:.3f} gives the median end z = 0.64 at M = {M_DW:.1e} Msun")
    report(f"  (for comparison, the half-mass epoch of this halo: z = {zf(M_DW, 0.5):.2f})")
    Ms = [1e10, 3e10, 7.1e10, 2e11, 6.4e11, 2e12, 4e12]
    zs = {M: zf(M, fcal) for M in Ms}
    report("  M [Msun]   v [km/s] (M = v^3 t/(5.71 G))   z_f   t_f [Gyr]")
    G = 4.30091e-6
    for M in Ms:
        t = t_of_z(zs[M]); v = (5.712*G*M/(t*1.0227))**(1/3)        # t in Gyr -> kpc/(km/s): 1 Gyr = 1.0227 kpc s/km
        report(f"  {M:9.1e}   {v:6.0f}                              {zs[M]:5.2f}  {t:5.2f}")
    lt = lambda M: np.log(t_of_z(zs[M]))
    slope = (lt(6.4e11) - lt(1e10))/np.log(6.4e11/1e10)
    report(f"  d ln t_f / d ln M over the dwarfs (1e10 - 6.4e11 Msun): {slope:.3f}")

    # ---------------------------------------------------------------- b with this t_acc(M)
    lam = 0.035
    def rc_over_v(t):                              # r_c / v at the end of growth (kpc per km/s), median spin
        l0 = L3*t**2/K**2; Rb1 = t/(K*(1 + CL*l0)); ell = L3*Rb1**2
        A = 3*lam**2 + 2*ell/3; B = 0.25 - CE - 0.75*lam**2
        y = lambertw(4*A*np.exp(4*B)).real/(4*A)
        return Rb1/y
    t0 = t_of_z(0.64)
    drc = (np.log(rc_over_v(t0*1.01)) - np.log(rc_over_v(t0*0.99)))/(np.log(1.01/0.99))
    b = 1 + 3*slope*drc
    report(f"  d ln r_c / d ln t_acc at fixed v (z = 0.64): {drc:.2f}  ->  b = 1 + 3 x {slope:.3f} x {drc:.2f} = {b:.2f}")

    # ---------------------------------------------------------------- the spread of v/r_c at fixed v
    report("")
    zq = {q: brentq(lambda z: P_form(z, M_DW, fcal) - q, 1e-3, 10) for q in (0.84, 0.5, 0.16)}
    lt16, lt84 = np.log10(t_of_z(zq[0.84])), np.log10(t_of_z(zq[0.16]))
    sig_t = abs(lt84 - lt16)/2
    sig_end = drc*sig_t
    report(f"Spread of the end epoch at M = {M_DW:.1e}: z_f 16-84% = {min(zq[0.16], zq[0.84]):.2f}-{max(zq[0.16], zq[0.84]):.2f}, "
           f"sigma(log t_f) = {sig_t:.3f} dex")
    report(f"  -> spread of log(v/r_c) from the end epoch: {sig_end:.2f} dex; with the spin spread (0.13 dex, Sec. VI C) in "
           f"quadrature: {np.hypot(sig_end, 0.13):.2f} dex (observed 0.29 dex)")
    report(f"  matter gained after the end of core growth, by today (median): 1/f - 1 = {1/fcal - 1:.2f} of the mass then")

    # ---------------------------------------------------------------- the lensing disks
    report("")
    report("End of growth this scaling gives for the lensing disks (M ~ v^3 t; iterated):")
    for v in (140, 190, 240):
        M = 7.1e10*(v/60)**3
        for _ in range(5):
            z = zf(M, fcal) if M < 10**13.4 else 0.0
            M = 7.1e10*(v/60)**3*t_of_z(z)/t_of_z(0.64)
        report(f"  v = {v} km/s: M = {M:.1e} Msun, end at z = {z:.2f}")
    report("(lensing_stacks_out.txt: fronts frozen at z_end with nothing beyond give chi2 = 31.8, 45.7, 63.3 for z_end = 0, 0.3, 0.6)")
    open("tacc_mass_out.txt", "w").write("\n".join(out) + "\n")
