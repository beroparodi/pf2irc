"""The edge of the settled galaxy and the robustness of the z ~ 2 test (referee point M1; Sec. IV A, Sec. VII C).

    python3 edge_check.py          -> edge_check_out.txt

(1) Edge term. Eq. (10) assumes no pressure at the front. A radial velocity dispersion sigma_r of the halted
    matter at R_b adds the surface term 4 pi R_b^3 rho sigma_r^2 to the virial theorem; with the SIS density at the
    front, rho = v^2/(4 pi G R_b^2), and M = v^2 R_b/G this is s = sigma_r^2/v^2 of the binding energy (1/2) v^2 M,
    and E_gal = U/2 + s (1/2) v^2 M. Energy conservation then acts like a net loss eps = -s during growth.
    Printed: the end of core growth that gives the observed median v/r_c = 28.7 km/s/kpc, the last epoch at which a
    P18 core exists, and v/r_c at z = 2 for galaxies still growing (median spin, nominal choices).
(2) The rise of v/r_c between z = 0.5 and 2 for galaxies still growing at fixed v, under every open choice of
    Table II, over the spin distribution and over a net energy during growth from +0.02 to the bound of a loss;
    the halo models (dark matter only, v = 73 km/s) on the same baseline from sidm_compare_out.txt and
    corenfw_track_out.txt.
(3) How hot the edge of an NFW halo is: isotropic and beta = 0.25 Jeans equilibrium, sigma_r / V_c and s at the
    virial radius for concentrations 5, 10, 15. The collisionless shell run is analysed in shells/edge_terms.py.
"""
import re, io, contextlib
import numpy as np
from scipy.integrate import quad
with contextlib.redirect_stdout(io.StringIO()):          # y_band.py prints its own table on import
    from y_band import vrc_model, z_end, LAM

out = []
def report(s): print(s); out.append(s)

# ---------------------------------------------------------------- (1) edge term
report("(1) Edge term s = sigma_r^2/v^2 at the front (a net loss during growth; median spin, nominal choices)")
report("  sigma_r/v     s      end of core growth for v/r_c = 28.7    v/r_c at z = 2 (still growing)   last epoch with a P18 core")
zz = np.linspace(0, 4, 801)
for sr in [0.0, 0.03, 0.05, 0.07, 0.09, 0.095, 0.10, 0.11]:
    s = sr**2
    ze = z_end(eps=-s)
    q2 = vrc_model(2.0, eps=-s)[0]
    ok = [z for z in zz if np.isfinite(vrc_model(z, eps=-s)[0])]
    report(f"  {sr:5.3f}      {s:.4f}   {('z = %.2f' % ze) if np.isfinite(ze) else 'none':>12s}"
           f"                      {q2:7.1f}                       {('z <= %.2f' % max(ok)) if ok else 'none'}")

# ---------------------------------------------------------------- (2) the rise from z = 0.5 to 2
report("")
report("(2) Rise of v/r_c from z = 0.5 to z = 2 for galaxies still growing (fixed v)")
cases = [("nominal", {}), ("Lambda coefficient 1", {"k": 1.0}), ("spin inside -v^2/2", {"s": 0}),
         ("inner exponent 1.76", {"n": 1.76}), ("spin 16th percentile", {"lam": LAM*np.exp(-0.5)}),
         ("spin 84th percentile", {"lam": LAM*np.exp(0.5)})]
for d in [0.02, 0.009, 0.0, -0.002, -0.004]:
    cases.append((f"net energy during growth {d:+.3f}", {"eps": d}))
rat = []
for lab, kw in cases:
    a, b = vrc_model(0.5, **kw)[0], vrc_model(2.0, **kw)[0]
    rat.append(b/a)
    report(f"  {lab:34s} v/r_c(0.5) = {a:6.1f}   v/r_c(2) = {b:6.1f}   ratio {b/a:.2f}")
report(f"  range over these cases: {min(rat):.2f}-{max(rat):.2f}")
halo, disk = {}, {}
for fn in ("sidm_compare_out.txt", "corenfw_track_out.txt"):
    tab = None
    for line in open(fn):
        if line.startswith("Clock:") or line.startswith("CDM with feedback cores"): tab = halo
        elif line.startswith("Massive discs"): tab = disk
        elif line.startswith("Sensitivity") or line.startswith("Velocity-dependent"): tab = None
        m = re.match(r"\s+(CDM \(NFW\)|SIDM [^ ]+ ?[^ ]*|full core, sizes \w+ \w* ?\w*|Read\+16\s+, sizes \w+ \w* ?\w*)\s+"
                     r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m and tab is not None and m.group(1).strip() not in tab:
            tab[m.group(1).strip()] = float(m.group(5))/float(m.group(3))
report("  halo models, dark matter only, v = 73 km/s, same baseline: " +
       "; ".join(f"{k} {v:.2f}" for k, v in halo.items()))
report("  massive disks, v = 150 km/s: " + "; ".join(f"{k} {v:.2f}" for k, v in disk.items()))
report(f"  halo range {min(halo.values()):.2f}-{max(halo.values()):.2f} (v = 73), {min(disk.values()):.2f}-{max(disk.values()):.2f} (v = 150); ours does not depend on v")

# ---------------------------------------------------------------- (3) NFW edge
report("")
report("(3) Edge of an NFW halo in Jeans equilibrium (radius in r_s, G M(r) = ln(1+r) - r/(1+r) in these units)")
Mn = lambda r: np.log(1+r) - r/(1+r); rho = lambda r: 1/(4*np.pi*r*(1+r)**2)
for c in (5, 10, 15):
    V2 = Mn(c)/c
    for beta in (0.0, 0.25):
        P = c**(-2*beta)*quad(lambda x: rho(x)*Mn(x)*x**(2*beta-2), c, np.inf, limit=400)[0]
        report(f"  c = {c:2d}, beta = {beta:.2f}: sigma_r/V_c(R_vir) = {np.sqrt(P/rho(c)/V2):.2f}, "
               f"s = {4*np.pi*c**3*P/(V2*Mn(c)):.2f}")

open("edge_check_out.txt", "w").write("\n".join(out) + "\n")
