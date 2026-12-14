"""The model against stacked weak lensing (Sec. VII E; Fig. 7, lower panel, is drawn by fig_lensing.py).

    python3 lensing_stacks.py      -> lensing_stacks_out.txt

Data: Table 1 of T. Mistele et al., Astrophys. J. Lett. 969, L3 (2024), machine-readable version
(lensing_data/apjlad54b0t1_mrt.txt, open access): circular speeds from weak lensing of isolated KiDS galaxies,
stacked in four bins of baryonic mass, for late types (LTG), early types (ETG) and both (All).
Their radii assume H0 = 73; we rescale them to H0 = 70 (R x 73/70); the circular speeds do not depend on H0.
Fit range 50 kpc - 1 Mpc (inside 50 kpc the lenses are not point masses). Errors: the covariance matrices of the
statistical errors between radii, provided by T. Mistele (MPCDF DataShare, Dec 2026; lensing_data/covariance/, one file
per sample and mass bin; the early-type files are numbered from the second mass bin), plus the published systematic
errors on the diagonal, C = C_stat + diag(sys^2), so that chi2 = r^T C^-1 r. Without the covariance files the code
falls back to the published errors in quadrature (diagonal), as in earlier versions. The diagonal results are printed
for comparison, and a variant with the systematic errors fully correlated within a bin as a check.
Model: R_b grows in proportion to v (Eq. 8), so its curve in units of v and R/v is the same for every galaxy
(outer_curve.py). The core and the front of the seed stop growing when the seed is used up (z = 0.6 for the dwarfs);
afterward less bound matter keeps arriving and halts outside the seed's front: (i) the LCDM amount, 35% more mass by
today (ours_seed_lcdm; the solid curve of Fig. 7, upper panel), with the seed used up at z = 0.6 or at the epoch LCDM assembly gives these
disks (tacc_mass.py); (ii) nothing after the seed: flat to the front, Keplerian beyond; (iii) for comparison,
accretion at the seed's energy until today, i.e. a seed not yet used up. One free speed v per mass bin, as for a flat
line. (iv) The surroundings: the LCDM halo of lensing_lcdm.py carries the outer term of Diemer & Kravtsov (2014),
the infalling matter and the neighbors of an average halo; for a like-for-like comparison our curve gets the same term
(outer_curve.ours_surroundings: the matter halted by today plus that term; the infall beyond today's front is then part
of the term). Also printed: chi2 inside and beyond 300 kpc, bin by bin, for the flat line and our curve without and
with the surroundings (the lowest mass bin of all lenses has no separate stack of early types in the table).
Also: chi2 for fronts frozen at other epochs, v/r_c of a core still growing today, and CDM halos (NFW with the
Dutton & Maccio concentration or a free one; generalized NFW with a free inner slope) fitted the same way (Sec. VII E).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.optimize import minimize
from scipy.special import hyp2f1
from outer_curve import ours_continuing, ours_ended, ours_seed_lcdm, ours_surroundings
from sidm_compare import c200_DM14, Hz, G

FILE = "lensing_data/apjlad54b0t1_mrt.txt"

COVDIR = "lensing_data/covariance"
SYS_MODE = "diagonal"           # systematic errors: "diagonal" (adopted) or "correlated" (fully correlated within a bin)

def _cov_file(smp, b):
    import os
    name = {"All": "all", "LTG": "LTG", "ETG": "ETG"}[smp]
    j = b - 1 if smp == "ETG" else b                  # early types: files numbered from the second mass bin
    f = os.path.join(COVDIR, f"{name}-massbin{j}")
    return (f + ".csv", f + "-covariance.csv") if os.path.exists(f + "-covariance.csv") else None

def read(fn=FILE, cov=True):
    """(R [kpc, H0 = 70], v_c [km/s], errors) per (sample, bin) inside 50 kpc - 1 Mpc; errors are the full covariance
    matrix (2-D) if the covariance files are present and cov is True, else the diagonal errors (1-D)."""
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
        files = _cov_file(*k) if cov else None
        if files:
            a = np.loadtxt(files[0], delimiter=",", skiprows=1); C = np.loadtxt(files[1], delimiter=",")
            assert len(a) == len(d) and np.allclose(a[:, 1], d[:, 1], atol=0.01) and np.allclose(np.sqrt(np.diag(C)), d[:, 2], atol=0.01)
            sys_ = d[m, 3]; Cs = C[np.ix_(m, m)]
            Ct = Cs + (np.outer(sys_, sys_) if SYS_MODE == "correlated" else np.diag(sys_**2))
            out[k] = (d[m, 0], d[m, 1], Ct)
    return out

def select(entry, m):
    """The radii m of one stack; for a covariance matrix, its submatrix (the marginal covariance)."""
    R, Vd, s = entry
    return R[m], Vd[m], (s[np.ix_(m, m)] if np.ndim(s) == 2 else s[m])

def chi2(r, s):
    """r^T C^-1 r for a covariance matrix s, or sum (r/s)^2 for diagonal errors s."""
    return float(r @ np.linalg.solve(s, r)) if np.ndim(s) == 2 else float(np.sum((r/s)**2))

def err(s):
    """The diagonal errors (for weights and plotting)."""
    return np.sqrt(np.diag(s)) if np.ndim(s) == 2 else s

def fit(R, Vd, s, shape):
    r = minimize_scalar(lambda v: chi2(Vd - v*shape(R, v), s), bounds=(50, 400), method="bounded")
    return r.x, r.fun

# End of core growth of the lensing disks if it followed LCDM assembly calibrated on the dwarfs' clocks
# (tacc_mass_out.txt: z = 0.51, 0.47, 0.43 for v = 140, 190, 240 km/s)
def z_lcdm(v): return float(np.interp(np.log(v), np.log([140, 190, 240]), [0.51, 0.47, 0.43]))

SHAPES = {"flat": lambda R, v: np.ones_like(R),
          "seed used up at z=0.6, later LCDM accretion": lambda R, v: ours_seed_lcdm(R, v, 0.6)[0],
          "seed used up at the LCDM epoch, later accretion": lambda R, v: ours_seed_lcdm(R, v, z_lcdm(v))[0],
          "seed used up at z=0.6, nothing after": lambda R, v: ours_ended(R, v)[0],
          "accretion at the seed's energy until today": lambda R, v: ours_continuing(R, v)[0],
          "seed used up at the LCDM epoch, with surroundings": lambda R, v: ours_surroundings(R, v, z_lcdm(v))[0]}
OURS, SURR = "seed used up at the LCDM epoch, later accretion", "seed used up at the LCDM epoch, with surroundings"
REF = "seed used up at z=0.6, later LCDM accretion"     # the solid curve of Fig. 7, upper panel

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
    w = 1/err(s)**2; best = None
    for m in (0.5, 0.25, 0.75, 0.95, 0.05):
        p0 = [lo + m*(hi - lo) for lo, hi in bnds]; p0[0] = np.sum(w*Vd)/np.sum(w)
        r = minimize(lambda p: chi2(Vd - f(p, R), s), p0, bounds=bnds, method="L-BFGS-B")
        if best is None or r.fun < best.fun: best = r
    return best.x, best.fun

# Published errors of radially averaged speeds (Mistele et al. 2024, Table 2, late types, statistical; R < 300 kpc and
# R < 1000 kpc) against an independent combination of the same radial points: the ratio measures the correlation between
# radii, for which the table gives no covariance. This estimate (chi2 / 2) preceded the covariances and is kept only for
# comparison: the covariances leave chi2 of the late types nearly unchanged and shrink the differences by about 40%.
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
    rep("\nchi2 bin by bin, fit over 50 kpc - 1 Mpc; then, with that fit, chi2 of the radii inside 300 kpc (< 320 kpc) and"
        "\nbeyond, each with its own (marginal) covariance, so the two need not add up; flat / ours / ours with surroundings:")
    for smp in ("LTG", "All", "ETG"):
        for b in range(1, 5):
            if (smp, b) not in d: continue
            R, Vd, s = d[(smp, b)]; m = R < 320; tot, ins, bey = [], [], []
            for k in ("flat", OURS, SURR):
                v, c = fit(R, Vd, s, SHAPES[k]); r = Vd - v*SHAPES[k](R, v)
                Ri, _, si = select(d[(smp, b)], m); Ro, _, so = select(d[(smp, b)], ~m)
                tot.append(c); ins.append(chi2(r[m], si)); bey.append(chi2(r[~m], so))
            f = lambda a: " / ".join(f"{x:4.1f}" for x in a)
            rep(f"{smp} bin {b}: total {f(tot)}; inside ({m.sum()} radii) {f(ins)}; beyond ({(~m).sum()} radii) {f(bey)}")
    rep("\nLate types, data at the outermost radius relative to the mean inside 300 kpc:")
    for b in range(1, 5):
        R, Vd, s = d[("LTG", b)]; e = err(s); i = R < 320; w = 1/e[i]**2; vin = np.sum(w*Vd[i])/np.sum(w)
        rep(f"bin {b}: v_in = {vin:5.1f} km/s, at {R[-1]:.0f} kpc: {Vd[-1]/vin:.2f} +- {e[-1]/vin:.2f}")
    rep("\nLate types, CDM halos fitted the same way (chi2 over 40 points, with the covariance; fitted parameters per mass bin):")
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
    # the lensing bins against our sample (Sec. VII E): baryonic masses of our dwarfs from Lelli et al. (2016, BTFR
    # table; only galaxies with a measured flat speed), speeds from our fits
    import csv
    names = [r["name"] for r in csv.DictReader(open("sparc_data/sparc79_fits.csv"))]
    vs = np.array([float(r["v"]) for r in csv.DictReader(open("sparc_data/sparc79_fits.csv"))])
    mb = {}
    for l in open("sparc_data/BTFR_Lelli2016a.mrt"):
        p = l.split()
        if len(p) > 4 and p[0] in names:
            try: mb[p[0]] = float(p[4])
            except ValueError: pass
    m = np.array(list(mb.values()))
    rep(f"\nOur dwarfs against the lensing bins (log Mb = 9.0-10.5, 10.5-10.8, 10.8-11.1, 11.1-11.5): {len(m)} of 79 with "
        f"SPARC baryonic masses, log Mb median {np.median(m):.2f}, range {m.min():.2f}-{m.max():.2f}, {((m >= 9) & (m < 10.5)).sum()} "
        f"inside the lowest bin; v median {np.median(vs):.0f}, maximum {vs.max():.0f} km/s, {(vs > 110).sum()} above 110 km/s; "
        "flat speeds of the lowest bin: " + ", ".join(f"{smp} {fit(*d[(smp, 1)], SHAPES['flat'])[0]:.0f}" for smp in ("LTG", "All")) + " km/s")
    cf = correlation_factor()
    rep("\nCorrelation between radii: published error of averaged speeds / independent combination = "
        + ", ".join(f"{x:.2f}" for x in cf) + f" (mean {cf.mean():.2f}); estimate before the covariances: chi2 / {CORR**2:.2f}")
    # with and without the covariances, and with the systematic errors fully correlated within a bin
    dd = read(cov=False); SYS_MODE = "correlated"; dc = read(); SYS_MODE = "diagonal"
    rep("\nTotals over 50 kpc - 1 Mpc: covariance (adopted) | diagonal errors (before) | systematics fully correlated:")
    for smp in ("LTG", "All", "ETG"):
        for k in ("flat", OURS, SURR, REF, "seed used up at z=0.6, nothing after"):
            t = [sum(fit(*D[(smp, b)], SHAPES[k])[1] for b in range(1, 5) if (smp, b) in D) for D in (d, dd, dc)]
            npt = sum(len(d[(smp, b)][0]) for b in range(1, 5) if (smp, b) in d); nb = sum((smp, b) in d for b in range(1, 5))
            from scipy.stats import chi2 as _c2
            rep(f"{smp} {k:48s} {t[0]:6.1f} (p = {_c2.sf(t[0], npt - nb):.3f}, {npt - nb} dof) | {t[1]:6.1f} | {t[2]:6.1f}")
    for smp in ("LTG", "All"):
        t = [[fit(*D[(smp, 1)], SHAPES[k])[1] for k in ("flat", OURS, SURR)] for D in (d, dd)]
        from scipy.stats import chi2 as _c2
        rep(f"{smp} bin 1 (p for 9 dof: " + " / ".join(f"{_c2.sf(x, 9):.2f}" for x in t[0]) + ")")
        rep(f"{smp} bin 1, flat / ours / ours with surroundings: covariance {t[0][0]:.1f} / {t[0][1]:.1f} / {t[0][2]:.1f};"
            f" diagonal {t[1][0]:.1f} / {t[1][1]:.1f} / {t[1][2]:.1f}")
    for smp in ("LTG", "All", "ETG"):
        for b in range(1, 5):
            if (smp, b) not in d: continue
            C = d[(smp, b)][2]; e = err(C); cr = C/np.outer(e, e)
            rep(f"{smp} bin {b}: correlation of neighbouring radii {np.mean(np.diag(cr, 1)):.2f}, of radii two apart {np.mean(np.diag(cr, 2)):.2f}")
    open("lensing_stacks_out.txt", "w").write("\n".join(out) + "\n")
