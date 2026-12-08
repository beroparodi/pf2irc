"""SIDM with baryons: the other branch of the isothermal matching (referee minor 14; Sec. VII A).

    python3 sidm_branch.py      -> sidm_branch_out.txt

sidm_baryons.py takes, for each halo, the cored solution of lowest central density. The matching of the isothermal
core to the NFW halo at r_1 has a second, denser solution (the branch toward core collapse). Here the denser branch is
preferred: the joint solution (density and mass at r_1) is started from the second density root, and only a solution
denser than the cored one by more than 5% counts as distinct; otherwise the galaxy keeps its cored solution. The rest
is as in sidm_baryons.py (halo mass chosen so that the P18 fit of the model curve at the observed radii returns the
observed v).
"""
import csv, os
import numpy as np
from scipy.optimize import root
import sidm_baryons as SB
ORIG = SB.sidm_halo                                   # the cored (lowest-density) solution

def sidm_halo_dense(V200, sm, Mb_of):
    low = ORIG(V200, sm, Mb_of)
    if low is None or low[0] == "cdm": return low
    rhos, rs = low[1], low[2]
    for s in np.linspace(0.3, 1.4, 45)*V200:
        m1 = SB.match(s, rhos, rs, sm, Mb_of, 1)
        if not m1: continue
        def eqs(p):
            s0, rho0 = np.exp(p)
            r1 = SB.r1_of(s0, rhos, rs, sm)
            if r1 is None: return [10, 10]
            dens, M = SB.iso_solve([rho0], s0, r1, Mb_of)
            return [np.log(dens[0]/SB.nfw_rho(r1, rhos, rs)), M[0]/SB.nfw_M(r1, rhos, rs) - 1]
        sol = root(eqs, np.log([s, m1[0]]), method="hybr")
        if sol.success and max(abs(np.array(eqs(sol.x)))) < 1e-4:
            s0, rho0 = np.exp(sol.x)
            if rho0 > 1.05*low[3]:
                return ("sidm", rhos, rs, rho0, s0, SB.r1_of(s0, rhos, rs, sm))
        break
    return low

if __name__ == "__main__":
    F = list(csv.DictReader(open(os.path.join(SB.SP, "sparc79_fits.csv"))))
    names = [f["name"] for f in F]; vobs = np.array([float(f["v"]) for f in F])
    rcobs = np.array([float(f["rc"]) for f in F])
    low_pred = {r["name"]: r for r in csv.DictReader(open("sidm_baryons_pred.csv"))}
    out = []
    def rep(s): print(s, flush=True); out.append(s)
    rep("SIDM with baryons, denser branch of the matching preferred (cored branch from sidm_baryons_pred.csv)")
    SB.sidm_halo = sidm_halo_dense                    # model_galaxy looks it up at call time
    for label, sm, key in (("SIDM 1 cm2/g", 1.0, "SIDM_1_cm2/g"), ("SIDM 3 cm2/g", 3.0, "SIDM_3_cm2/g")):
        q = np.full(len(F), np.nan); distinct = 0
        for i, n in enumerate(names):
            r = SB.model_galaxy(n, vobs[i], sm)
            if r:
                q[i] = r[0]/r[1]
                lq = float(low_pred[n][key]) if low_pred[n][key] not in ("", "nan") else np.nan
                if np.isfinite(lq) and abs(q[i]/lq - 1) > 0.02: distinct += 1
        lowq = np.array([float(low_pred[n][key]) if low_pred[n][key] not in ("", "nan") else np.nan for n in names])
        ok = np.isfinite(q); okl = np.isfinite(lowq)
        rep(f"{label}: denser branch N = {ok.sum()}, median v/r_c = {np.median(q[ok]):.1f} (cored branch: N = "
            f"{okl.sum()}, {np.median(lowq[okl]):.1f}; observed {np.median(vobs/rcobs):.1f}); galaxies whose v/r_c "
            f"changes by more than 2%: {distinct}")
    open("sidm_branch_out.txt", "w").write("\n".join(out) + "\n")
