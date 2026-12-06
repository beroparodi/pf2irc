"""CDM with feedback cores for our 79 dwarfs: the coreNFW halo of Read, Agertz & Collins (2016, MNRAS 459, 2573)
with each galaxy's own baryons. What v/r_c, slope b and correlation with central surface brightness does it give?

    python3 corenfw_baryons.py      -> corenfw_baryons_out.txt, corenfw_baryons_pred.csv

coreNFW: M(<r) = M_NFW(<r) f^n, f = tanh(r/r_c), r_c = eta R_eff (projected stellar half-mass radius).
NFW with the median concentration of Dutton & Maccio (2014) at z = 0, as in sidm_compare.py and sidm_baryons.py.
R_eff = 1.678 R_d for an exponential disc, R_d from the SPARC table (parodi2018_B1.csv).
Two choices of the core:
  full core   n = 1, eta = 1.5      (the fixed eta of Mancera Pina et al. 2026, A&A, arXiv:2609.25220; n = 1 as in
                                     their literature models)
  Read+16     eta = 1.75, n = tanh(q), q = kappa t_SF/t_dyn, kappa = 0.04, t_dyn = 2 pi sqrt(r_s^3/(G M_NFW(r_s))),
              t_SF = t(z = 0) = 13.5 Gyr (star formation over the whole cosmic age)
Baryons as in sidm_baryons.py (gas x1, disc 0.5, bulge 0.7, spherical). The halo mass is chosen so that the P18 fit
of the model curve at the observed radii has the observed v; the fit then gives the model's r_c. No contraction.
Units: kpc, km/s, Msun, Gyr.
"""
import csv, os, numpy as np
from scipy.optimize import brentq
from scipy import stats as st
import recipe
from sidm_compare import nfw_from_V200, G
from sidm_baryons import baryons, nfw_M, p18

SP = "sparc_data"
GYR = 0.9778                                # Gyr per kpc/(km/s)
T_SF = recipe.t_of_z(0.0)*GYR               # Gyr
KAPPA = 0.04

def t_dyn(rhos, rs):                        # Gyr
    return 2*np.pi*np.sqrt(rs**3/(G*nfw_M(rs, rhos, rs)))*GYR

def core_params(rhos, rs, Reff, choice, t_sf=T_SF):
    if choice == "full":
        return 1.0, 1.5*Reff
    return np.tanh(KAPPA*t_sf/t_dyn(rhos, rs)), 1.75*Reff

def M_cnfw(r, rhos, rs, n, rc):
    return nfw_M(r, rhos, rs)*np.tanh(r/rc)**n

def model_galaxy(name, v_obs, Reff, choice):
    R, V, e, Mb_of = baryons(name)
    def curve(lV200, dm_only=False):
        rhos, rs, M200 = nfw_from_V200(np.exp(lV200), 0.0)
        n, rc = core_params(rhos, rs, Reff, choice)
        Mdm = M_cnfw(R, rhos, rs, n, rc)
        return np.sqrt(G*(Mdm + (0 if dm_only else Mb_of(R)))/R), (n, rc, rhos, rs, M200)
    f = lambda lV: p18(R, curve(lV)[0])[0] - v_obs
    try:
        lV = brentq(f, np.log(0.4*v_obs), np.log(1.6*v_obs), xtol=2e-3)
    except Exception:
        return None
    Vm, par = curve(lV)
    v, rcp = p18(R, Vm)
    vd, rcd = p18(R, curve(lV, dm_only=True)[0])
    R200 = np.exp(lV)/(10*recipe_H0())
    return dict(v=v, rc=rcp, vrc_dm=vd/rcd, V200=np.exp(lV), n=par[0], rcore=par[1], R200=R200)

def recipe_H0():
    from sidm_compare import Hz
    return Hz(0.0)

if __name__ == "__main__":
    F = list(csv.DictReader(open(os.path.join(SP, "sparc79_fits.csv"))))
    names = [f["name"] for f in F]
    vobs = np.array([float(f["v"]) for f in F]); rcobs = np.array([float(f["rc"]) for f in F])
    B1L = list(csv.DictReader(open(os.path.join(SP, "parodi2018_B1.csv"))))
    import re
    norm = lambda s: re.sub(r'(?<![0-9])0+(?=[0-9])', '', re.sub(r'\s+', '', s.upper()).replace('-G', '-'))
    assert [norm(b["name"]) for b in B1L] == [norm(n) for n in names]      # same galaxies, same order
    Reff = 1.678*np.array([float(b["Rd"]) for b in B1L])
    def mu0_faceon(name, Rd):                 # as in sidm_baryons.py
        d = np.loadtxt(os.path.join(SP, "rotmod", name+"_rotmod.dat"), ndmin=2); R, SB = d[:, 0], d[:, 6]; ok = SB > 0
        msk = ok & (R <= 2.5*Rd)
        if msk.sum() < 2: msk = ok.copy(); msk[4:] = False
        return 3.24 + 21.572 - 2.5*np.polyfit(R[msk], np.log(SB[msk]), 1)[1]/np.log(10)
    mu = np.array([mu0_faceon(n, float(b["Rd"])) for n, b in zip(names, B1L)])
    out = []
    def rep(s): print(s, flush=True); out.append(s)
    rep("CDM with feedback cores (coreNFW, Read et al. 2016) and each galaxy's baryons; P18 fit of the model curve at")
    rep(f"the observed radii, v matched. R_eff = 1.678 R_d: median {np.median(Reff):.2f} kpc. t_SF = {T_SF:.1f} Gyr.")
    pred = {}
    for label, choice in (("full core (n=1, eta=1.5)", "full"), ("Read+16 (eta=1.75, n(t_SF))", "read16")):
        q = np.full(len(F), np.nan); rcp = np.full(len(F), np.nan); qd = np.full(len(F), np.nan)
        nn = np.full(len(F), np.nan); k = np.full(len(F), np.nan); rco = np.full(len(F), np.nan)
        for i, nm in enumerate(names):
            r = model_galaxy(nm, vobs[i], Reff[i], choice)
            if r:
                q[i] = r["v"]/r["rc"]; rcp[i] = r["rc"]; qd[i] = r["vrc_dm"]; nn[i] = r["n"]
                k[i] = Reff[i]/r["R200"]; rco[i] = r["rcore"]
        ok = np.isfinite(q)
        lq, lqo = np.log10(q[ok]), np.log10(vobs[ok]/rcobs[ok])
        b = np.polyfit(np.log10(vobs[ok]), np.log10(rcp[ok]), 1)[0]
        rp = st.pearsonr(lq, lqo)[0]; rmu = st.pearsonr(mu[ok], lq); rmd = st.pearsonr(mu[ok], np.log10(qd[ok]))
        rep(f"  {label:28s} N={ok.sum()}: median v/r_c {np.median(q[ok]):5.1f} (observed {np.median(vobs/rcobs):.1f}); "
            f"16-84%: {np.percentile(q[ok], 16):.1f}-{np.percentile(q[ok], 84):.1f}; "
            f"scatter of log(pred/obs) {np.std(lq-lqo):.2f} dex; r(pred, obs) = {rp:+.2f}; slope b = {b:.2f} "
            f"(observed 0.95 +- 0.19); r(log v/r_c, mu0) = {rmu[0]:+.2f} (p = {rmu[1]:.0e}; observed -0.60)")
        rep(f"  {'':28s} dark matter alone: r(log v/r_c, mu0) = {rmd[0]:+.2f} (p = {rmd[1]:.0e}); "
            f"median n = {np.nanmedian(nn):.2f} ({np.nanmin(nn):.2f}-{np.nanmax(nn):.2f}); "
            f"median core r_c = {np.nanmedian(rco):.2f} kpc; median R_eff/R200 = {np.nanmedian(k):.4f}")
        pred[label.split(" (")[0].replace(" ", "_").replace("+", "p")] = q
        pred[label.split(" (")[0].replace(" ", "_").replace("+", "p") + "_DM"] = qd
    with open("corenfw_baryons_pred.csv", "w") as fo:
        fo.write("name,v_obs,vrc_obs,Reff," + ",".join(pred) + "\n")
        for i, nm in enumerate(names):
            fo.write(f"{nm},{vobs[i]:.1f},{vobs[i]/rcobs[i]:.2f},{Reff[i]:.3f}," + ",".join(f"{pred[k][i]:.2f}" for k in pred) + "\n")
    open("corenfw_baryons_out.txt", "w").write("\n".join(out) + "\n")
