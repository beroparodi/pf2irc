"""LCDM halos with their infall region and surroundings against the stacked lensing speeds (referee M5; Sec. VII E,
Fig. 7, lower panel).

    python3 lensing_lcdm.py      -> lensing_lcdm_out.txt

Data and fit as in lensing_stacks.py: Table 1 of Mistele et al. (2024), late types, four bins of baryonic mass, radii
rescaled from H0 = 73 to 70, errors with the covariance of the statistical errors between radii (Mistele, Dec 2026)
plus the systematic errors on the diagonal (lensing_stacks.read), one free mass per bin. Lensing measures the excess surface density, so the circular speed is that of the mass in excess of
the cosmic mean, v_c^2 = G M_exc(<r)/r, and stacking averages v_c^2 over the halo masses in a bin.

Halo (Diemer & Kravtsov 2014, DK14): Delta rho = rho_Einasto(r) f_trans(r) + rho_outer(r), with
    rho_Einasto: alpha = 0.155 + 0.0095 nu^2 (Gao et al. 2008), r_-2 = R200c/c200c (Dutton & Maccio 2014 concentration),
                 normalized to M200c inside R200c;
    f_trans = [1 + (r/r_t)^4]^(-2), r_t = (1.9 - 0.18 nu) R200m (DK14, halos selected by mass);
    rho_outer = rho_m b_e / [1/Delta_max + (r/5 R200m)^s_e], b_e = 1, s_e = 1.5, Delta_max = 1000 (DK14; Diemer 2018),
                 which describes the infalling matter and the neighboring halos around an average halo;
    nu = delta_c/sigma(M200m, z) from the power spectrum of tacc_mass.py (sigma_8 = 0.81).
Two bounds for isolated lenses: (i) the orbiting term alone (nothing outside the splashback region), (ii) with the
outer term of an average halo (lenses no more isolated than average). Stacking: lognormal halo masses with 0.2 dex
scatter about the fitted mass (also 0 and 0.3). Redshift z = 0 (as for the other halo fits) and 0.3. Fit ranges:
50 kpc - 1 Mpc, and 50-300 kpc, where the isolation of the lenses is certain (Mistele et al. 2024). Our curve is
printed without and with the same outer term (outer_curve.ours_surroundings), for a like-for-like comparison.
"""
import io, contextlib
import numpy as np
from scipy.special import gammainc, gamma as Gam
from scipy.optimize import minimize_scalar, brentq
with contextlib.redirect_stdout(io.StringIO()):
    import tacc_mass as tm
    from lensing_stacks import read, fit, SHAPES, gnfw, fit_halo, HALOS, chi2, select, err
from sidm_compare import c200_DM14, G

H0, Om = 0.07, 0.3                                   # km/s/kpc
RHO_C0 = 3*H0**2/(8*np.pi*G)                         # Msun/kpc^3
rho_m = lambda z: Om*RHO_C0*(1 + z)**3
rho_c = lambda z: RHO_C0*(Om*(1 + z)**3 + 1 - Om)
BE, SE, DMAX = 1.0, 1.5, 1000.0
RG = np.geomspace(1e-2, 4000.0, 3000)                # kpc, integration grid

_LG = np.linspace(10.0, 15.5, 56); _S = np.array([tm.S_of_M(10**x) for x in _LG])
_DZ = {}
def sigma(M, z):                                      # M in Msun; table of sigma^2(M) at z = 0
    if z not in _DZ: _DZ[z] = tm.D(z)
    return np.sqrt(np.interp(np.log10(M), _LG, _S))*_DZ[z]

def halo(M200c, z, outer=True):
    """Return (r grid, M_exc(<r)) for a DK14 halo of mass M200c [Msun] at redshift z."""
    R200c = (3*M200c/(4*np.pi*200*rho_c(z)))**(1/3)
    rs = R200c/c200_DM14(M200c, z)
    nu = 1.686/sigma(M200c, z)
    for _ in range(3):                                # alpha(nu), nu from M200m: iterate
        al = 0.155 + 0.0095*nu**2
        Mein = lambda r: gammainc(3/al, 2/al*(r/rs)**al)          # shape of enclosed Einasto mass
        norm = M200c/Mein(R200c)
        R200m = brentq(lambda r: norm*Mein(r) - 200*rho_m(z)*4*np.pi/3*r**3, 0.5*R200c, 5*R200c)
        nu = 1.686/sigma(norm*Mein(R200m), z)
    rt = (1.9 - 0.18*nu)*R200m
    # rho_s from the normalization: M(<r) = 4 pi rho_s rs^3 e^{2/al} al^{-1} (al/2)^{3/al} Gamma(3/al) gammainc
    rhos = norm/(4*np.pi*rs**3*np.exp(2/al)/al*(al/2)**(3/al)*Gam(3/al))
    rho = rhos*np.exp(-2/al*((RG/rs)**al - 1))*(1 + (RG/rt)**4)**(-2.0)
    if outer:
        rho = rho + rho_m(z)*BE/(1/DMAX + (RG/(5*R200m))**SE)
    dM = 4*np.pi*RG**3*rho*np.gradient(np.log(RG))
    return RG, np.cumsum(dM), dict(R200m=R200m, nu=nu, rt=rt, alpha=al, c=R200c/rs)

def vc_stack(R, lgM, z, outer=True, scatter=0.2):
    """Circular speed of the excess mass, averaged in v^2 over lognormal halo masses."""
    if scatter == 0:
        r, M, _ = halo(10**lgM, z, outer); return np.sqrt(G*np.interp(R, r, M)/R)
    x, w = np.polynomial.hermite_e.hermegauss(7); w = w/w.sum()
    v2 = sum(wi*G*np.interp(R, *halo(10**(lgM + scatter*xi), z, outer)[:2])/R for xi, wi in zip(x, w))
    return np.sqrt(v2)

def fit_lcdm(R, Vd, s, z, outer, scatter):
    f = lambda lg: chi2(Vd - vc_stack(R, lg, z, outer, scatter), s)
    r = minimize_scalar(f, bounds=(11.0, 14.5), method="bounded", options={"xatol": 1e-3})
    return r.x, r.fun

if __name__ == "__main__":
    out = []
    def rep(s): print(s); out.append(s)
    d = read()
    ours = "seed used up at the LCDM epoch, later accretion"
    rep("Late types, chi2 with one free parameter per mass bin (covariance between radii; see lensing_stacks.py)")
    for rmax in (1100.0, 320.0):
        sub = {b: select(d[("LTG", b)], d[("LTG", b)][0] < rmax) for b in range(1, 5)}
        n = sum(len(sub[b][0]) for b in sub)
        rep(f"\n=== fit range 50 kpc - {'1 Mpc' if rmax > 1000 else '300 kpc'} ({n} points) ===")
        for k in ("flat", ours, "seed used up at the LCDM epoch, with surroundings", "seed used up at z=0.6, later LCDM accretion",
                  "seed used up at z=0.6, nothing after"):
            rep(f"{k:62s} chi2 = {sum(fit(*sub[b], SHAPES[k])[1] for b in sub):6.1f}")
        f, bnds = HALOS["NFW, CDM concentration (1 parameter)"]
        rep(f"{'NFW, CDM concentration, single mass':62s} chi2 = {sum(fit_halo(*sub[b], f, bnds)[1] for b in sub):6.1f}")
        for z in (0.0, 0.3):
            for outer in (False, True):
                for sc in ((0.0, 0.2, 0.3) if (z == 0 and rmax > 1000) else (0.2,)):
                    res = [fit_lcdm(*sub[b], z, outer, sc) for b in sub]
                    lab = f"DK14, {'with outer term' if outer else 'orbiting term only'}, z = {z}, scatter {sc} dex"
                    rep(f"{lab:62s} chi2 = {sum(c for _, c in res):6.1f};  log M200c = "
                        + ", ".join(f"{m:.2f}" for m, _ in res))
    rep("\nDK14 halo parameters at the best-fit masses (z = 0, 0.2 dex, with outer term, 1 Mpc range):")
    for b in range(1, 5):
        lg, _ = fit_lcdm(*d[("LTG", b)], 0.0, True, 0.2)
        _, _, p = halo(10**lg, 0.0)
        Rt = np.array([100.0, 300.0, 1000.0])
        rep(f"bin {b}: log M200c = {lg:.2f}, c200c = {p['c']:.1f}, nu = {p['nu']:.2f}, alpha = {p['alpha']:.3f}, "
            f"R200m = {p['R200m']:.0f} kpc, r_t = {p['rt']:.0f} kpc; v_c at 100/300/1000 kpc = "
            + "/".join(f"{x:.0f}" for x in vc_stack(Rt, lg, 0.0, True)) + " km/s (orbiting only: "
            + "/".join(f"{x:.0f}" for x in vc_stack(Rt, lg, 0.0, False)) + ")")
    # the heaviest bin at the outermost fitted radius (about 1 Mpc): data of the three samples, and our curve with the
    # surroundings and the LCDM halo (with outer term, 0.2 dex), both fitted to the late types (Sec. VII E)
    from outer_curve import ours_surroundings
    from lensing_stacks import SURR, z_lcdm
    R4, V4, s4 = d[("LTG", 4)]
    vo, _ = fit(R4, V4, s4, SHAPES[SURR]); lg4, _ = fit_lcdm(R4, V4, s4, 0.0, True, 0.2)
    Rl = R4[-1:]
    rep(f"\nHeaviest bin at R = {Rl[0]:.0f} kpc: data " + ", ".join(f"{smp} {d[(smp, 4)][1][-1]:.0f} +- {err(d[(smp, 4)][2])[-1]:.0f}"
        for smp in ("LTG", "All", "ETG")) + f" km/s; late-type fits: ours with surroundings v = {vo:.1f}, v_c = "
        f"{vo*ours_surroundings(Rl, vo, z_lcdm(vo))[0][0]:.0f} km/s = {ours_surroundings(Rl, vo, z_lcdm(vo))[0][0]:.2f} v; "
        f"LCDM halo {vc_stack(Rl, lg4, 0.0, True, 0.2)[0]:.0f} km/s")
    # the dwarf of Fig. 7, left: v = 73 km/s, the CDM halo with the same inner P18 speed (V200 = 62 km/s,
    # outer_curve_out.txt), as NFW and with the infall region and surroundings (z = 0)
    from outer_curve import nfw_curve, ours_seed_lcdm, ours_surroundings
    V, V200 = 73.0, 62.0
    lgM = np.log10(V200**2*(V200/(10*H0))/G)
    Rd = np.array([20.0, 50.0, 100.0, 150.0, 200.0, 300.0, 1000.0])
    rep(f"\nDwarf of Fig. 7 (left), v = 73 km/s, CDM halo with the same inner v (log M200c = {lgM:.2f}): v_c/v at "
        + ", ".join(f"{r:.0f}" for r in Rd) + " kpc")
    rep("  this model (seed used up at z = 0.6, later infall): " + " ".join(f"{x:.2f}" for x in ours_seed_lcdm(Rd, V, 0.6)[0]))
    rep("  this model, with the surroundings of an average halo: " + " ".join(f"{x:.2f}" for x in ours_surroundings(Rd, V, 0.6)[0]))
    rep("  NFW:                                             " + " ".join(f"{x:.2f}" for x in nfw_curve(Rd, V200)[0]/V))
    for outer in (False, True):
        for sc in (0.0, 0.2):
            lab = f"DK14 {'with outer term' if outer else 'orbiting only'}, scatter {sc} dex:"
            rep(f"  {lab:49s}" + " ".join(f"{x:.2f}" for x in vc_stack(Rd, lgM, 0.0, outer, sc)/V))
    open("lensing_lcdm_out.txt", "w").write("\n".join(out) + "\n")
