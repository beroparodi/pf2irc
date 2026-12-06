"""Generalized NFW (free inner slope gamma) fitted to the total rotation curves of the 79 dwarfs (paper, Sec. VI A).

    python3 gnfw_check.py      -> gnfw_check_out.txt

rho = rho_s / [(r/r_s)^gamma (1 + r/r_s)^(3-gamma)], three free parameters per galaxy (amplitude, r_s, 0 <= gamma <= 1.95),
fitted to the TOTAL rotation curve with the errors of the paper (SPARC errors, 3% of V and 1 km/s in quadrature),
as the two-parameter profiles in make_figures.py (P18 389, pseudo-isothermal 378, Burkert 480, NFW 965) and the
three-parameter family rho = [v^2/(4 pi G R^2)] u^n of Sec. VI A (n free for each galaxy: 168).
M(<x) / (4 pi rho_s r_s^3) = x^(3-g) 2F1(3-g, 3-g; 4-g; -x) / (3-g),  x = r/r_s.
"""
import csv, os
import numpy as np
from scipy.optimize import least_squares
from scipy.special import hyp2f1
from scipy.integrate import quad

SP = "sparc_data"
B2 = list(csv.DictReader(open(os.path.join(SP, "parodi2018_B2.csv"))))

def f_g(x, g):                       # v_c^2 / (4 pi G rho_s r_s^2), dimensionless
    return x**(2-g)*hyp2f1(3-g, 3-g, 4-g, -x)/(3-g)
for g_, x_ in ((0.0, 3.0), (1.0, 0.5), (1.5, 20.0)):   # check against direct integration
    q = quad(lambda s: s**(2-g_)*(1+s)**(g_-3), 0, x_)[0]/x_
    assert abs(f_g(x_, g_)/q-1) < 1e-6, (g_, x_)
vc = lambda R, lA, lrs, g: np.exp(lA)*np.sqrt(f_g(R/np.exp(lrs), g))

def fit(R, V, e):
    res = lambda p: (vc(R, *p)-V)/e
    best = None
    for g0 in (0.1, 0.6, 1.2):
        for s in (0.3, 1, 3, 10, 30):
            for a in (1, 3, 10):
                try:
                    q = least_squares(res, [np.log(a*V.max()), np.log(s), g0], bounds=([-5, -7, 0.0], [14, 9, 1.95]))
                except ValueError:
                    continue
                if best is None or q.cost < best.cost:
                    best = q
    return best

rows, chi, npt = [], 0.0, 0
for b in B2:
    name = b["name"].replace("UGC0786", "UGC07866")
    d = np.loadtxt(os.path.join(SP, "rotmod", name+"_rotmod.dat"), ndmin=2)
    R, V = d[:, 0], d[:, 1]; e = np.sqrt(d[:, 2]**2+(0.03*V)**2+1.0)
    q = fit(R, V, e)
    chi += 2*q.cost; npt += len(R)
    rows.append((name, q.x[2], np.exp(q.x[1]), 2*q.cost, len(R)))
g = np.array([r[1] for r in rows])
out = ["Generalized NFW fitted to the total rotation curves of the 79 dwarfs (3 free parameters each)",
       "sum chi2 = %.1f for %d points, %d dof" % (chi, npt, npt-3*len(rows)),
       "for comparison (make_figures.py, robustness.py, fit_exponent.py): P18 389 (2 parameters), pseudo-isothermal 378,"
       " Burkert 480, NFW 965; P18 family with n free per galaxy 168 (3 parameters)",
       "inner slope gamma: median %.2f, 16-84%% %.2f-%.2f; gamma < 0.25: %d, gamma > 1: %d, at the bound 1.95: %d"
       % (np.median(g), *np.percentile(g, [16, 84]), np.sum(g < 0.25), np.sum(g > 1), np.sum(g > 1.94)), "",
       "name          gamma   r_s[kpc]   chi2   N"]
out += ["%-12s  %5.2f  %8.2f  %6.1f  %3d" % r for r in rows]
open("gnfw_check_out.txt", "w").write("\n".join(out)+"\n")
print("\n".join(out[:4]))
