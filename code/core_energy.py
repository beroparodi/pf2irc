"""What the growing core needs, and whether spin should shape the inner halo (referee point M2; Sec. VIII).

    python3 core_energy.py        -> core_energy_out.txt

(1) Energy to grow the core. When r_c grows by a factor e at fixed v, the bottom of the P18 potential rises by v^2
    (SM Sec. S9), and the matter in the core, (v^2 r_c/G) m(1) with m(1) = 0.48, must be lifted with it. Growing the
    core to r_c therefore needs about E_core = m(1) v^4 r_c/G delivered to the core in total (each e-fold costs
    m(1) v^4 r_c/G at the r_c of that time, so the last e-fold dominates). We compare it, galaxy by galaxy, with the
    energy of the supernovae of the observed stars: M_* from the SPARC 3.6-micron surface-brightness profile
    (mass-to-light ratio 0.5, exponential tail beyond the last point), stars formed = M_*/0.6 (40% returned), one
    supernova of 1e51 erg per 100 Msun formed. The ratio is the coupling a feedback-driven transport would need.
    Cross-check of M_*: the baryonic masses and gas fractions of Lelli et al. (2016a) where available.
(2) Spin and the inner halo with a hot edge. With the cold edge of (A4) the large terms of the balance cancel and
    spin enters the core term directly: for a cusp (c = 0) A y = 3/4, y ~ lambda^-2 where Lambda is negligible.
    With the hot edge of collisionless halos, E = U/2 + s (1/2) v^2 M with s = 0.14-0.28 (edge_check.py), the large
    terms no longer cancel and spin only shifts U: Delta U = 3 Delta(lambda^2) in units of (1/2) v^2 M. For an NFW
    halo of fixed mass and radius, U = -2 F(c), so the concentration moves by Delta c = -3 Delta(lambda^2)/(2 F'(c)).
"""
import os, numpy as np

G = 4.30091e-6                      # kpc (km/s)^2 / Msun
MSUN_ERG = 1.989e33*1e10            # Msun (km/s)^2 in erg
M1 = 0.48
out = []
def report(s): print(s); out.append(s)

here = os.path.dirname(os.path.abspath(__file__))
fits = {}
for l in open(os.path.join(here, "sparc_data", "sparc79_fits.csv")).read().split("\n")[1:]:
    if l.strip():
        p = l.split(","); fits[p[0]] = (float(p[2]), float(p[4]))      # v [km/s], r_c [kpc]

def mstar(name):
    d = np.loadtxt(os.path.join(here, "sparc_data", "rotmod", name + "_rotmod.dat"))
    R, SB = d[:, 0]*1e3, d[:, 6] + d[:, 7]                              # pc, Lsun/pc^2
    Rr = np.concatenate([[0], R]); SBr = np.concatenate([[SB[0]], SB])
    L = np.trapezoid(2*np.pi*Rr*SBr, Rr)
    if SB[-1] > 0 and SB[-2] > SB[-1]:                                  # exponential tail
        h = (R[-1] - R[-2])/np.log(SB[-2]/SB[-1]); L += 2*np.pi*SB[-1]*h*(R[-1] + h)
    return 0.5*L

btfr = {}
for l in open(os.path.join(here, "sparc_data", "BTFR_Lelli2016a.mrt")).read().split("\n"):
    p = l.split()
    if len(p) == 11:
        try: btfr[p[0]] = 10**float(p[4])*(1 - float(p[8]))
        except ValueError: pass

names = sorted(fits); v = np.array([fits[n][0] for n in names]); rc = np.array([fits[n][1] for n in names])
Ms = np.array([mstar(n) for n in names])
Ecore = M1*v**4*rc/G*MSUN_ERG                                           # erg
Esn = 1e51*(Ms/0.6)/100
f = Ecore/Esn
pc = lambda a: np.percentile(a, [16, 50, 84])
report("(1) Energy to grow the core against the supernova energy of the observed stars (79 SPARC dwarfs)")
report(f"  E_core = 0.48 v^4 r_c/G: median {np.median(Ecore):.2e} erg (16-84%: {pc(Ecore)[0]:.1e}-{pc(Ecore)[2]:.1e})")
report(f"  M_* (0.5 Msun/Lsun at 3.6 um): median {np.median(Ms):.2e} Msun; supernova energy median {np.median(Esn):.2e} erg")
report(f"  coupling needed E_core/E_SN: median {np.median(f):.3f}, 16-84% {pc(f)[0]:.3f}-{pc(f)[2]:.3f}; "
       f"above 0.1 in {np.sum(f > 0.1)} galaxies, above 1 in {np.sum(f > 1)}")
fv = np.polyfit(np.log10(v), np.log10(f), 1)[0]
report(f"  trend: coupling ~ v^{fv:.1f}")
both = [k for k, n in enumerate(names) if n in btfr]
ratio = np.array([Ms[k]/btfr[names[k]] for k in both])
report(f"  check of M_*: {len(both)} galaxies also in Lelli et al. (2016a); our M_* / theirs: median {np.median(ratio):.2f}")

# ---------------------------------------------------------------- (2) spin and the inner halo
report("")
report("(2) Spin and the inner scale: cold edge (cusp closure) against hot edge (NFW)")
lam16, lam84 = 0.035*np.exp(-0.5), 0.035*np.exp(0.5)
report(f"  spins of 16-84%: lambda = {lam16:.4f}-{lam84:.4f}")
report(f"  cold edge, cusp, Lambda negligible: y = 1/(4 lambda^2) ratio between them = {(lam84/lam16)**2:.1f}")
F = lambda c: c*(1 - 1/(1+c)**2 - 2*np.log(1+c)/(1+c))/(2*(np.log(1+c) - c/(1+c))**2)
dlam2 = lam84**2 - lam16**2
for c in (5, 10, 15):
    dF = (F(c*1.001) - F(c*0.999))/(0.002*c)
    dc = -3*dlam2/(2*dF)
    report(f"  hot edge, NFW c = {c:2d}: U = -2F(c) = {-2*F(c):.2f} (1/2)v^2M; spin range moves c by {dc:+.2f} "
           f"({100*dc/c:+.1f}%)")
open(os.path.join(here, "core_energy_out.txt"), "w").write("\n".join(out) + "\n")
