"""The centrifugal term that Eq. (5) omits (Sec. III A): how much does the seed's spin change a shell's fall before it halts?

    python3 spin_collapse.py      -> spin_collapse_out.txt

Eq. (5) is the radial equation of a non-rotating shell; the spin enters the model at turnaround and only through the
energy budget [Eq. (12)]. Here each shell instead obeys  R'' = -GM/R^2 + j^2/R^3  with the specific angular momentum of
(A2), j = sqrt2 lambda v R_ta, switched on at turnaround as in the paper ('ta'), or growing as t until turnaround as
in tidal torque theory ('ttt'), and falls until it halts at R = GM/v^2 = R_ta/2 (A3). Reported: the change of the
halting time (and so of the front coefficient xi_b), of the turnaround radius, and of the infall speed at halting,
for the median spin and the 84th percentile (sigma_ln lambda = 0.5); and the pericentre that the angular momentum
would set if the shell did not halt (point mass M, first infall).
Units G = M = v = 1: radial energy E = -1/2, cycloid R = 1 - cos eta, t = eta - sin eta, R_ta = 2, t_ta = pi.
"""
import numpy as np
from scipy.integrate import solve_ivp

LAM_MED = 0.035
LAM_84 = LAM_MED*np.exp(0.5)


def run(mode, lam, jfac=1.0):
    """Fall of one shell until it halts at R = 1; returns halting time, turnaround radius, infall speed at halting."""
    jta = np.sqrt(2)*lam*2.0                      # j = sqrt2 lambda v R_ta
    t0 = 1e-6; eta0 = (6*t0)**(1/3); R0 = 1 - np.cos(eta0); V0 = np.sin(eta0)/(1 - np.cos(eta0))
    j = lambda t: jfac*jta*(0 if (mode == 'ta' and t < np.pi) else (min(t/np.pi, 1) if mode == 'ttt' else 1))
    f = lambda t, y: [y[1], -1/y[0]**2 + j(t)**2/y[0]**3]
    ev = lambda t, y: y[0] - 1.0
    ev.direction = -1; ev.terminal = True
    s = solve_ivp(f, [t0, 20], [R0, V0], events=ev, rtol=1e-11, atol=1e-13, max_step=0.01)
    return s.t_events[0][0], s.y[0].max(), abs(s.y_events[0][0][1])


out = []
th0, _, u0 = run('ta', LAM_MED, 0.0)
out.append(f"no spin: t_halt = {th0:.6f} (1 + 3pi/2 = {1 + 1.5*np.pi:.6f}), infall speed at halting = {u0:.6f} v, "
           f"xi_b = {1/th0:.4f}")
for lam, lbl in ((LAM_MED, "median spin, lambda = 0.035"), (LAM_84, f"84th percentile, lambda = {LAM_84:.4f}")):
    for m in ('ta', 'ttt'):
        th, Rm, u = run(m, lam)
        out.append(f"{lbl}, j {'from turnaround' if m == 'ta' else 'growing as t (TTT)'}: "
                   f"xi_b {100*(th0/th - 1):+.2f}%, R_ta {100*(Rm/2 - 1):+.3f}%, infall speed at halting {100*(u/u0 - 1):+.2f}%")
# pericentre after turnaround with constant j_ta in the potential of a point mass M (first infall, no galaxy inside).
# The pericentre in the potential of the settled P18 galaxy (Sec. VIII) is computed in checks_sec6to8.py, part (4).
jta = np.sqrt(2)*LAM_MED*2.0
for fac, lbl in [(1, 'seed lambda = 0.035'), (2, 'lambda = 0.07'),
                 (1/(2*np.sqrt(2)*LAM_MED), 'circular at R_ta/2 (about ten times the seed spin)')]:
    j = jta*fac; E = -1/2.0 + j**2/(2*4)          # at turnaround, Rdot = 0: E = -GM/R_ta + j^2/2R_ta^2
    r = np.roots([2*E, 2, -j**2]); rp = min(r[r > 0])
    out.append(f"{lbl}: j = {j:.3f} GM/v, pericentre r_p = {rp:.4f} GM/v^2 = R_b/{1/rp:.0f}")
open("spin_collapse_out.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
