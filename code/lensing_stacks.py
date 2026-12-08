"""The model against stacked weak lensing (Sec. VII E, Fig. 7, points).

    python3 lensing_stacks.py      -> lensing_stacks_out.txt

Data: Table 1 of T. Mistele et al., Astrophys. J. Lett. 969, L3 (2024), machine-readable version
(lensing_data/apjlad54b0t1_mrt.txt, open access): circular speeds from weak lensing of isolated KiDS galaxies,
stacked in four bins of baryonic mass, for late types (LTG), early types (ETG) and both (All).
Their radii assume H0 = 73; we rescale them to H0 = 70 (R x 73/70); the circular speeds do not depend on H0.
Fit range 50 kpc - 1 Mpc (inside 50 kpc the lenses are not point masses); errors: statistical and systematic
in quadrature; the covariances between radii are not in the table (Mistele et al. offer them on request), so chi2
compares models but is not a probability.
Model: R_b grows in proportion to v (Eq. 8), so its curve in units of v and R/v is the same for every galaxy
(outer_curve.py). The core and the front of the seed stop growing when the seed is used up (z = 0.6 for the dwarfs);
afterward less bound matter keeps arriving and halts outside the seed's front: (i) the LCDM amount, 35% more mass by
today (ours_seed_lcdm; the curve of Fig. 7), with the seed used up at z = 0.6 or at the epoch LCDM assembly gives these
disks (tacc_mass.py); (ii) nothing after the seed: flat to the front, Keplerian beyond; (iii) for comparison,
accretion at the seed's energy until today, i.e. a seed not yet used up. One free speed v per mass bin, as for a flat
line. Also: chi2 for fronts frozen at other epochs, v/r_c of a core still growing today, and CDM halos (NFW with the
Dutton & Maccio concentration or a free one; generalized NFW with a free inner slope) fitted the same way (Sec. VII E).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.optimize import minimize
from scipy.special import hyp2f1
from outer_curve import ours_continuing, ours_ended, ours_seed_lcdm
from sidm_compare import c200_DM14, Hz, G

FILE = "lensing_data/apjlad54b0t1_mrt.txt"

def read(fn=FILE):
    data = {}
    for l in open(fn):
        if l[:3] not in ("All", "LTG", "ETG") or "not split" in l: continue
        l = l.rstrip("\n").ljust(116); smp = l[0:24].strip(); R = float(l[25:32])
        for b in range(4):
            o = 33 + 21*b; s = [l[o:o+6].strip(), l[o+7:o+13].strip(), l[o+14:o+20].strip()]
            if s[0]: data.setdefault((smp, b+1), []).append((R*73/70, float(s[0]), float(s[1]), float(s[2])))
    out = {}
    for k, d in data.items():
        d = np.array(d); m = (d[:, 0] > 50) & (d[:, 0] < 1100)
        out[k] = (d[m, 0], d[m, 1], np.hypot(d[m, 2], d[m, 3]))
    return out

def fit(R, Vd, s, shape):
    w = 1/s**2
    r = minimize_scalar(lambda v: np.sum(w*(Vd - v*shape(R, v))**2), bounds=(50, 400), method="bounded")
    return r.x, r.fun

# End of core growth of the lensing disks if it followed LCDM assembly calibrated on the dwarfs' clocks
# (tacc_mass_out.txt: z = 0.51, 0.47, 0.43 for v = 140, 190, 240 km/s)
def z_lcdm(v): return float(np.interp(np.log(v), np.log([140, 190, 240]), [0.51, 0.47, 0.43]))

SHAPES = {"flat": lambda R, v: np.ones_like(R),
          "seed used up at z=0.6, later LCDM accretion": lambda R, v: ours_seed_lcdm(R, v, 0.6)[0],
          "seed used up at the LCDM epoch, later accretion": lambda R, v: ours_seed_lcdm(R, v, z_lcdm(v))[0],
          "seed used up at z=0.6, nothing after": lambda R, v: ours_ended(R, v)[0],
          "accretion at the seed's energy until today": lambda R, v: ours_continuing(R, v)[0]}
REF = "seed used up at z=0.6, later LCDM accretion"     # the curve of Fig. 7

def gnfw(R, V200, g, c=None):
    """Circular speed of a generalized NFW halo, rho ~ r^-g (1 + r/r_s)^(g-3) (g = 1: NFW), of virial speed V200
    (R200 = V200/(10 H0)); c = R200/r_-2 with r_-2 = (2 - g) r_s, from Dutton & Maccio (2014) unless given."""
    R200 = V200/(10*Hz(0.0)); M200 = V200**2*R200/G
    if c is None: c = c200_DM14(M200, 0.0)
    rs = R200/c/(2 - g)
    F = lambda x: x**(3 - g)/(3 - g)*hyp2f1(3 - g, 3 - g, 4 - g, -x)
    return np.sqrt(G*M200*F(R/rs)/F(R200/rs)/R)

HALOS = {"NFW, CDM concentration (1 parameter)": (lambda p, R: gnfw(R, p[0], 1.0), [(50, 600)]),
         "NFW, free concentration (2)": (lambda p, R: gnfw(R, p[0], 1.0, p[1]), [(50, 600), (1, 40)]),
         "gNFW, free inner slope, CDM concentration (2)": (lambda p, R: gnfw(R, p[0], p[1]), [(50, 600), (0, 1.95)]),
         "gNFW, free slope and concentration (3)": (lambda p, R: gnfw(R, p[0], p[1], p[2]), [(50, 600), (0, 1.95), (1, 40)])}

def fit_halo(R, Vd, s, f, bnds):
    w = 1/s**2; best = None
    for m in (0.5, 0.25, 0.75, 0.95, 0.05):
        p0 = [lo + m*(hi - lo) for lo, hi in bnds]; p0[0] = np.sum(w*Vd)/np.sum(w)
        r = minimize(lambda p: np.sum(w*(Vd - f(p, R))**2), p0, bounds=bnds, method="L-BFGS-B")
        if best is None or r.fun < best.fun: best = r
    return best.x, best.fun

# Published errors of radially averaged speeds (Mistele et al. 2024, Table 2, late types, statistical; R < 300 kpc and
# R < 1000 kpc) against an independent combination of the same radial points: the ratio measures the correlation between
# radii, for which the table gives no covariance. Fig. 7 enlarges the bars of its averaged points by this factor.
PUB_VFLAT_ERR = {300: [11.9, 13.6, 11.9, 15.9], 1000: [10.4, 12.1, 10.1, 12.8]}

def correlation_factor():
    rat = []
    for lim, pub in PUB_VFLAT_ERR.items():
        for b in range(4):
            R, Vd, es = [], [], []
            for l in open(FILE):
                if not l.startswith("LTG"): continue
                l = l.rstrip("\n").ljust(116); o = 33 + 21*b; x = l[o:o+6].strip()
                if x: R.append(float(l[25:32])); es.append(float(l[o+7:o+13]))
            R, es = np.array(R), np.array(es); m = (R > 50) & (R < 1.05*lim)
            rat.append(pub[b]*np.sqrt(np.sum(1/es[m]**2)))
    return np.array(rat)

CORR = 1.5                                   # rounded mean of correlation_factor() (1.43-1.58)

def stacked_points(vref=73.0, sample="LTG", edges=(18, 30, 50, 80, 130, 210, 340, 600), corr=CORR):
    """Points for Fig. 7: each mass bin in units of the v fitted with our curve (REF), its radii
    multiplied by vref/v (in the model a faster galaxy has the same curve stretched in radius in proportion to v);
    then averaged over the four bins in intervals of scaled radius (inverse-variance weights); the formal error of
    each average is enlarged by corr for the correlation between radii."""
    d = read(); x, y, e = [], [], []
    for b in range(1, 5):
        R, Vd, s = d[(sample, b)]
        v, _ = fit(R, Vd, s, SHAPES[REF])
        x += list(R*vref/v); y += list(Vd/v); e += list(s/v)
    x, y, e = map(np.array, (x, y, e)); P = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if not m.any(): continue
        w = 1/e[m]**2
        P.append((np.exp(np.sum(w*np.log(x[m]))/np.sum(w)), np.sum(w*y[m])/np.sum(w), corr/np.sqrt(np.sum(w)), m.sum()))
    return np.array(P)

if __name__ == "__main__":
    out = []
    def rep(s): print(s); out.append(s)
    d = read()
    for smp in ("LTG", "All", "ETG"):
        rep(f"=== {smp}: chi2 over 50 kpc - 1 Mpc, one free v per mass bin ===")
        tot = {k: 0.0 for k in SHAPES}; n = 0
        for b in range(1, 5):
            if (smp, b) not in d: continue
            R, Vd, s = d[(smp, b)]; n += len(R); line = f"bin {b} ({len(R)} radii):"
            for k, sh in SHAPES.items():
                v, c = fit(R, Vd, s, sh); tot[k] += c
                extra = ""
                if k == REF:
                    c1, Rb = ours_seed_lcdm(np.array([1000.0]), v, 0.6); extra = f", R_b = {Rb:.0f} kpc, v_c(1 Mpc) = {c1[0]:.2f} v"
                line += f"\n    {k:46s} v = {v:5.1f} km/s, chi2 = {c:5.1f}{extra}"
            rep(line)
        rep(f"total over {n} points: " + ", ".join(f"{k}: {c:.1f}" for k, c in tot.items()))
    rep("\nLate types, data at the outermost radius relative to the mean inside 300 kpc:")
    for b in range(1, 5):
        R, Vd, s = d[("LTG", b)]; i = R < 320; w = 1/s[i]**2; vin = np.sum(w*Vd[i])/np.sum(w)
        rep(f"bin {b}: v_in = {vin:5.1f} km/s, at {R[-1]:.0f} kpc: {Vd[-1]/vin:.2f} +- {s[-1]/vin:.2f}")
    rep("\nLate types, CDM halos fitted the same way (chi2 over 40 points; fitted parameters per mass bin):")
    for k, (f, bnds) in HALOS.items():
        tot = 0; P = []
        for b in range(1, 5):
            p, c = fit_halo(*d[("LTG", b)], f, bnds); tot += c; P.append(" ".join(f"{x:.2f}" for x in p))
        rep(f"{k:48s} chi2 = {tot:5.1f};  " + " | ".join(P))
    rep("CDM concentrations c200 (Dutton & Maccio 2014) for V200 = 140, 175, 205, 240 km/s: " + ", ".join(
        f"{c200_DM14((V/(10*Hz(0.0)))*V**2/G, 0.0):.1f}" for V in (140, 175, 205, 240)))
    rep("\nLate types, front frozen at z_end with nothing beyond (total chi2 over 40 points):")
    for z in (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0):
        c = sum(fit(*d[("LTG", b)], lambda R, v: ours_ended(R, v, z)[0])[1] for b in range(1, 5))
        rep(f"z_end = {z:4.2f}: chi2 = {c:5.1f}")
    import recipe
    rc0 = recipe.grow(73.0, 0.035, 0.0)[0]
    rep(f"A core still growing today (median spin 0.035) has v/r_c = {73.0/rc0:.1f} km/s/kpc, for every v (Sec. VII E)")
    # Not adopted (referee M3): a core frozen at z = 0.64 while matter of the seed's energy extends the front to today
    # would need the net energy eps (units 1/2 v^2 M); matter of the seed's energy would instead keep the core growing
    lam = 0.035; rc_f = recipe.grow(73.0, lam, 0.64)[0]
    for zz in (0.3, 0.0):
        t = recipe.t_of_z(zz); l0 = recipe.L3*t**2/recipe.K**2; Rb = 73.0*t/(recipe.K*(1 + recipe.CL*l0))
        ell = recipe.L3*Rb**2/73.0**2; y = Rb/rc_f
        g = (1 - 3*lam**2)*(y + 0.25) - (y + 0.25*np.log(y) + recipe.CE + 2*ell*y/3)
        rep(f"core frozen at z = 0.64, front grown to z = {zz:.1f} (R_b = {Rb:.0f} kpc for v = 73, y = {y:.1f}): eps = {g/(y + 0.25):+.4f}")
    cf = correlation_factor()
    rep("\nCorrelation between radii: published error of averaged speeds / independent combination = "
        + ", ".join(f"{x:.2f}" for x in cf) + f" (mean {cf.mean():.2f}); Fig. 7 bars x {CORR}; with errors x {CORR} all chi2 / {CORR**2:.2f}")
    rep("\nFig. 7 points (late types; v fitted with our curve; R x 73/v): R_scaled [kpc], v_c/v, error, number of values,"
        " our curve there; bars enlarged by CORR")
    for p in stacked_points():
        m = ours_seed_lcdm(np.array([p[0]]), 73.0, 0.6)[0][0]
        rep(f"{p[0]:6.0f}  {p[1]:.3f}  {p[2]:.3f}  {int(p[3])}   {m:.3f}")
    open("lensing_stacks_out.txt", "w").write("\n".join(out) + "\n")
