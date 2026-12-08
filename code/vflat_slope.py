"""The slope b with v tied to an independently measured flat speed, and its own mock calibration (referee M4 b).

    python3 vflat_slope.py      -> vflat_slope_out.txt

robustness.py regresses the fitted r_c on V_flat, but that r_c comes from the fit with v free, which carries the
v-r_c degeneracy of curves still rising at their last point. Here r_c is refitted with the P18 profile (n = 2) and v
fixed at the measured flat speed, so the degeneracy is removed:
  (a) V_flat of P18 (Table B3; error 0.03 dex as in robustness.py), 54 galaxies;
  (b) V_flat of SPARC (Lelli et al. 2016b, BTFR table, with its error of log V_flat), 34 galaxies.
The error of log r_c combines the fit error (scaled by sqrt(chi2_nu) when above 1), the distance error (as in
robustness.py) and the response to the error of V_flat, d log r_c / d log v from refits at V_flat (1 +- 5%), which
also gives the covariance with x = log V_flat. Estimator: maximum likelihood with intrinsic scatter in log r_c
(ml_y of robustness.py); errors by bootstrap.
Mock calibration: each galaxy keeps its V_flat as the true v, receives r_c from a relation of slope b_true through
the median with 0.29 dex of Gaussian scatter, and a P18 curve at its observed radii plus noise (independent, with the
full errors; or its own residual pattern, shifted, reversed and sign-flipped, as in mock_calib2.py); r_c is refitted
with v fixed at V_flat perturbed by its error, and the slope recovered with the same estimator.
"""
import sys, numpy as np
from scipy.optimize import least_squares
sys.argv = [sys.argv[0], "0"]
import robustness as R

out = []
def report(s): print(s); out.append(s)
rng = np.random.default_rng(23)
L10 = np.log(10)

def fit_rc(g, v):
    """P18 with v fixed: best r_c and the error of ln r_c."""
    res = lambda p: (v*R.vn(g["R"]/np.exp(p[0])) - g["V"])/g["e"]
    def _try(r0):
        try: return least_squares(res, [np.log(r0)], bounds=([np.log(0.01)], [np.log(100)]))
        except ValueError: return None
    s = min((s_ for s_ in map(_try, (0.3, 1, 3, 10)) if s_ is not None), key=lambda s: s.cost)
    chi2, dof = 2*s.cost, max(len(g["R"]) - 1, 1)
    J = s.jac
    sl = np.sqrt(1/max((J.T@J)[0, 0], 1e-12))*np.sqrt(max(1.0, chi2/dof))
    return np.exp(s.x[0]), sl

def sample(which):
    if which == "P18":
        sel = [k for k, g in enumerate(R.GAL) if np.isfinite(g["vf"])]
        vf = np.array([R.GAL[k]["vf"] for k in sel]); elv = np.full(len(sel), 0.03)
    else:
        sel = [k for k, g in enumerate(R.GAL) if g["name"] in R.BT and R.BT[g["name"]][3] > 0]
        vf = np.array([10**R.BT[R.GAL[k]["name"]][3] for k in sel]); elv = np.array([R.BT[R.GAL[k]["name"]][4] for k in sel])
    return np.array(sel), vf, elv

def measure(sel, vf, elv, curves=None, dresp=None):
    lrc, sy, cxy = [], [], []
    for j, k in enumerate(sel):
        g = dict(R.GAL[k]) if curves is None else dict(R.GAL[k], V=curves[j])
        rc, sl = fit_rc(g, vf[j])
        if dresp is None:
            rp, _ = fit_rc(g, vf[j]*1.05); rm, _ = fit_rc(g, vf[j]/1.05)
            d = (np.log(rp) - np.log(rm))/(2*np.log(1.05))              # d ln r_c / d ln v
        else: d = dresp[j]                                               # mocks: the response of the real curve
        lrc.append(np.log10(rc))
        sy.append(np.sqrt((sl/L10)**2 + R.sD[k]**2 + (d*elv[j])**2)); cxy.append(d*elv[j]**2)
    x = np.log10(vf); x = x - np.median(x)
    D_LAST[:] = [cxy[j]/elv[j]**2 for j in range(len(sel))]
    return x, np.array(lrc), np.minimum(np.array(sy), 0.5), np.array(cxy)
D_LAST = []

RES = [g["V"] - g["v"]*R.vn(g["R"]/g["rc"]) for g in R.GAL]
def mock_curves(sel, vf, lrc_true, noise):
    C = []
    for j, k in enumerate(sel):
        g = R.GAL[k]; Vm = vf[j]*R.vn(g["R"]/10**lrc_true[j])
        if noise == "W": Vm = Vm + rng.normal(0, 1, len(g["R"]))*g["e"]
        else:
            r = np.roll(RES[k], rng.integers(len(g["R"])))
            if rng.random() < 0.5: r = r[::-1]
            Vm = Vm + r*rng.choice([-1, 1])
        C.append(Vm)
    return C

for which in ("P18", "SPARC"):
    sel, vf, elv = sample(which)
    x, y, sx_, cxy = measure(sel, vf, elv); dresp = list(D_LAST)
    report(f"  ({which}) d ln r_c / d ln v: median {np.median(dresp):.2f}")
    b = R.ml_y(x, y, elv, sx_, cxy)
    e = R.boot(lambda *a: R.ml_y(*a)[1], x, y, elv, sx_, cxy)
    report(f"v fixed at V_flat of {which} (N = {len(sel)}), r_c refitted: b = {b[1]:.2f} +- {e:.2f}, "
           f"intrinsic scatter {np.exp(b[2]):.2f} dex (b = 1 at {(b[1]-1)/e:+.1f} sigma, b = 2 at {(2-b[1])/e:.1f} sigma)")
    a0 = np.median(y)
    for bt in (0.5, 1.0, 1.5, 2.0):
        for noise in ("W", "r"):
            rec = []
            for _ in range(60):
                lt = a0 + bt*x + rng.normal(0, 0.29, len(sel))
                C = mock_curves(sel, vf, lt, noise)
                vfo = vf*10**(elv*rng.standard_normal(len(sel)))        # the measured V_flat scatters about the true v
                xm, ym, sym, cm = measure(sel, vfo, elv, C, dresp)
                rec.append(R.ml_y(xm, ym, elv, sym, cm)[1])
            rec = np.array(rec)
            report(f"  mocks b_true = {bt:.1f}, noise {noise}: recovered b median {np.median(rec):.2f} "
                   f"(16-84% {np.percentile(rec,16):.2f}-{np.percentile(rec,84):.2f}); fraction <= data {np.mean(rec <= b[1]):.2f}")
open("vflat_slope_out.txt", "w").write("\n".join(out) + "\n")
