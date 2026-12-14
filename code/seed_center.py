"""A flat-topped center of the seed (paper, Sec. III B; Fig. 6, dashed; Fig. 2 caption).

    python3 seed_center.py   -> seed_center_out.txt

Taken to the center, assumption (A2) makes the seed singular (delta ~ r^-2). Replace the innermost mass M0 by a
flat top with the same mass: its shells share one mean overdensity, so their energies scale as M^(2/3) instead of
being equal, and the seed is less bound by 0.4 f of its binding energy, f = M0/M (mass inside the front). In the
core equation this acts like the gain eps = 0.4 f of Sec. V B. Two normalizations:
  (a) f given at the end of growth (the core and the clock reading of the median dwarf);
  (b) a center of fixed mass, f = f05 * R_b(0.5)/R_b(z), i.e. 1% of the mass at z = 0.5 (the dashed curve of Fig. 6).
"""
import numpy as np
from scipy.optimize import brentq
import recipe as R

V, LAM, MED = 73.0, 0.035, 28.7

def front(z):
    t = R.t_of_z(z); l0 = R.L3*t**2/R.K**2
    Rb = V*t/(R.K*(1 + R.CL*l0)); return Rb, R.L3*Rb**2/V**2

def rc(z, eps):
    Rb, ell = front(z); return Rb/R.y_of(LAM, ell, eps)

def rc_fixed_center(z, f05=0.01):
    Rb05, _ = front(0.5); Rb, _ = front(z)
    return rc(z, 0.4*f05*Rb05/Rb)

out = []
# the factor 0.4 and its partial-flattening version
for beta in (0.0, 0.2):
    out.append("inner slope beta = %.1f: eps/f = %.3f" % (beta, (2/3 - beta)/(5/3 - beta)))
z0 = brentq(lambda z: V/rc(z, 0) - MED, 0, 5)
out.append("singular seed: median v/r_c = %.1f read at z_end = %.2f" % (MED, z0))
for f in (0.005, 0.01, 0.02, 0.0225, 0.05, 0.1):
    e = 0.4*f
    out.append("f = %5.2f%% at the end of growth (eps = %.4f): core x%.3f at z_end = %.2f; median read at z_end = %.2f"
               % (100*f, e, rc(z0, e)/rc(z0, 0), z0, brentq(lambda z: V/rc(z, e) - MED, 0, 20)))
for f05 in (0.005, 0.01, 0.02):
    a, b = V/rc_fixed_center(0.5, f05), V/rc_fixed_center(2.0, f05)
    out.append("fixed central mass, f = %.1f%% at z = 0.5: v/r_c = %.1f (z = 0.5), %.1f (z = 2); rise %.2f "
               "(singular seed %.2f); median read at z_end = %.2f"
               % (100*f05, a, b, b/a, rc(0.5, 0)/rc(2.0, 0), brentq(lambda z: V/rc_fixed_center(z, f05) - MED, 0, 20)))
open("seed_center_out.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
