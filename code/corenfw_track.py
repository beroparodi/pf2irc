"""CDM with feedback cores seen at redshift z: v/r_c at fixed P18 speed v = 73 km/s, dark matter only, as for the
CDM and SIDM halos of sidm_compare.py. Does the feedback core give a clock?

    python3 corenfw_track.py      -> corenfw_track_out.txt   (needs corenfw_baryons_out.txt)

coreNFW halo (Read, Agertz & Collins 2016) on the NFW halo of sidm_compare.py (Dutton & Maccio 2014 at z), core
radius r_c = eta R_eff, fitted with P18 between 0.05 and 1 times 2.163 r_s like the other halos.
Galaxy size R_eff = k R200, with k the median R_eff/R200 of our 79 dwarfs in corenfw_baryons.py; two bounds for
its evolution at fixed halo speed V200:
  sizes scale with the halo   R_eff = k R200(z)       (R200 = V200/(10 H(z)): sizes shrink as 1/H(z))
  sizes fixed                 R_eff = k R200(z = 0)   (no size evolution)
Core: full core (n = 1, eta = 1.5) or Read+16 (eta = 1.75, n = tanh(0.04 t_SF/t_dyn) with t_SF = t(z)).
Units: kpc, km/s, Msun, Gyr.
"""
import re
import numpy as np
from sidm_compare import nfw_from_V200, p18_fit, Hz, tz, G
from corenfw_baryons import core_params, M_cnfw

TXT = open("corenfw_baryons_out.txt").read()
K = {"full": float(re.search(r"full core.*?\n.*?median R_eff/R200 = ([\d.]+)", TXT).group(1)),
     "read16": float(re.search(r"Read\+16.*?\n.*?median R_eff/R200 = ([\d.]+)", TXT).group(1))}

def halo_cnfw(V200, z, choice, size="scale", rng=(0.05, 1.0)):
    rhos, rs, M200 = nfw_from_V200(V200, z)
    R200 = V200/(10*Hz(z if size == "scale" else 0.0))
    n, rc = core_params(rhos, rs, K[choice]*R200, choice, t_sf=tz(z))
    R = np.linspace(rng[0], rng[1], 60)*2.163*rs
    v, rcp, rms = p18_fit(R, np.sqrt(G*M_cnfw(R, rhos, rs, n, rc)/R))
    return v, rcp, rms, n, rc, rs

def q_at(z, choice, size="scale", vq=73.0):
    Vs = np.geomspace(15, 260, 16)
    rows = [halo_cnfw(V, z, choice, size) for V in Vs]
    v = np.array([r[0] for r in rows]); rc = np.array([r[1] for r in rows])
    i = np.argmin(abs(np.log(v/vq)))
    return np.interp(np.log10(vq), np.log10(v), v/rc), rows[i]

if __name__ == "__main__":
    out = []
    def rep(s): print(s, flush=True); out.append(s)
    rep("CDM with feedback cores (coreNFW), dark matter only, v/r_c at fixed P18 v = 73 km/s against redshift.")
    rep(f"R_eff/R200 from the 79 dwarfs: full core {K['full']:.4f}, Read+16 {K['read16']:.4f}.")
    V200s = np.geomspace(18, 140, 12)
    for choice, lab in (("full", "full core (n=1, eta=1.5)"), ("read16", "Read+16 (eta=1.75, n(t))")):
        rows = [halo_cnfw(V, 0.0, choice) for V in V200s]
        v = np.array([r[0] for r in rows]); rc = np.array([r[1] for r in rows])
        ok = (v > 20) & (v < 160)
        b = np.polyfit(np.log10(v[ok]), np.log10(rc[ok]), 1)[0]
        rep(f"  {lab:26s} z = 0: slope b = {b:.2f}; fit rms {max(r[2] for r in rows)*100:.1f}% of V")
    zs = [0, 0.5, 1, 2, 3, 6]
    rep("")
    rep("  z:                                    " + "".join(f"{z:>8}" for z in zs))
    for choice, lab in (("full", "full core"), ("read16", "Read+16")):
        for size, slab in (("scale", "sizes scale with halo"), ("fixed", "sizes fixed")):
            res = [q_at(z, choice, size) for z in zs]
            qs = [r[0] for r in res]
            rep(f"  {lab:9s}, {slab:22s}    " + "".join(f"{q:8.1f}" for q in qs) + f"   (z=2/z=0: {qs[3]/qs[0]:.2f})")
            if choice == "read16":
                rep(f"  {'':35s} n:  " + "".join(f"{r[1][3]:8.2f}" for r in res))
                rep(f"  {'':29s} core/r_s:  " + "".join(f"{r[1][4]/r[1][5]:8.2f}" for r in res))
    rep("")
    rep("Outer curve today: circular speed of the halo with P18 v = 73 km/s (as outer_curve.py does for NFW)")
    from sidm_compare import halo_p18
    from corenfw_baryons import M_cnfw
    Vg = np.geomspace(20, 160, 40)
    for lab, choice in (("NFW", None), ("full core", "full"), ("Read+16", "read16")):
        vp = np.array([halo_p18(x, 0.0, 0.0)[0] if choice is None else halo_cnfw(x, 0.0, choice)[0] for x in Vg])
        V200 = np.interp(73.0, vp, Vg)
        rhos, rs, _ = nfw_from_V200(V200, 0.0)
        n, rc = (0.0, 1.0) if choice is None else core_params(rhos, rs, K[choice]*V200/(10*Hz(0.0)), choice)
        vc = [np.sqrt(G*M_cnfw(np.array([R]), rhos, rs, n, rc)/R)[0]/73.0 for R in (50.0, 100.0)]
        rep(f"  {lab:10s} V200 = {V200:5.1f} km/s: v_c/v = {vc[0]:.2f} at 50 kpc, {vc[1]:.2f} at 100 kpc")
    open("corenfw_track_out.txt", "w").write("\n".join(out) + "\n")
