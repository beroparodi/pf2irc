"""SIDM with baryons for our 79 dwarfs: what v/r_c would self-interacting dark matter give each galaxy, and does it
reproduce the observed slope b and the correlation with central surface brightness?

    python3 sidm_baryons.py      -> sidm_baryons_out.txt, sidm_baryons_pred.csv

For each galaxy: the baryons of the SPARC mass model (gas x1, disc 0.5, bulge 0.7 at 3.6 um), taken as spherical,
M_b(r) = r V_bar^2/G. The halo: NFW with the median concentration of Dutton & Maccio (2014) at z = 0; inside r_1 the
isothermal Jeans model of Kaplinghat et al. (2014, 2016) and Kamada et al. (2017): the dark matter is isothermal in
the total potential, rho = rho_0 exp(-Phi/sigma_0^2), and matches the NFW density and mass at r_1, where the
scattering rate times the halo age is one, rho(r_1) (sigma/m) (4/sqrt(pi)) sigma_0 t_age = 1, t_age = 10 Gyr.
The halo mass is chosen so that the model curve, fitted with P18 at the observed radii, has the observed v; the
P18 fit then gives the model's r_c. CDM: the same NFW halo without self-interaction (no contraction).
Lowest-density (cored) solution of the matching. Units: kpc, km/s, Msun.
"""
import csv, os, numpy as np
from scipy.optimize import brentq, least_squares
from scipy import stats as st
import recipe
from sidm_compare import nfw_from_V200, G

SP = "sparc_data"
CM2G = 2.0889e-10                         # 1 cm^2/g in kpc^2/Msun
T_AGE = 10.0/0.9778                       # 10 Gyr in kpc/(km/s)

def nfw_rho(r, rhos, rs): x = r/rs; return rhos/(x*(1+x)**2)
def nfw_M(r, rhos, rs): x = r/rs; return 4*np.pi*rhos*rs**3*(np.log(1+x) - x/(1+x))

def baryons(name):
    d = np.loadtxt(os.path.join(SP, "rotmod", name+"_rotmod.dat"))
    R, V, e, Vg, Vd, Vb = d.T[:6]
    Mb = R*(Vg*np.abs(Vg) + 0.5*Vd**2 + 0.7*Vb**2)/G
    Mb = np.maximum.accumulate(np.clip(Mb, 0, None))
    def M_of(r):
        r = np.asarray(r, float)
        inner = Mb[0]*(r/R[0])**3
        mid = np.interp(r, R, Mb)
        return np.where(r < R[0], inner, np.where(r > R[-1], Mb[-1], mid))
    return R, V, e, M_of

def iso_solve(rho0s, sig0, r1, Mb_of, n=400):
    """RK4 for (psi, M_dm) on a log grid to r1, vectorised over central densities rho0s"""
    r = np.geomspace(1e-3*r1, r1, n)
    rho0s = np.asarray(rho0s, float)
    psi = np.zeros_like(rho0s); M = 4/3*np.pi*rho0s*r[0]**3
    def f(rr, psi, M):
        rho = rho0s*np.exp(-psi/sig0**2)
        return G*(M + Mb_of(rr))/rr**2, 4*np.pi*rr**2*rho
    for i in range(n-1):
        h = r[i+1]-r[i]; ri = r[i]
        k1 = f(ri, psi, M); k2 = f(ri+h/2, psi+h/2*k1[0], M+h/2*k1[1])
        k3 = f(ri+h/2, psi+h/2*k2[0], M+h/2*k2[1]); k4 = f(ri+h, psi+h*k3[0], M+h*k3[1])
        psi = psi + h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); M = M + h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    return rho0s*np.exp(-psi/sig0**2), M

def r1_of(sig0, rhos, rs, sm):
    target = 1/(sm*CM2G*4/np.sqrt(np.pi)*sig0*T_AGE)
    f = lambda r: np.log(nfw_rho(r, rhos, rs)/target)
    return brentq(f, 1e-4*rs, 1e3*rs) if f(1e-4*rs) > 0 > f(1e3*rs) else None

def match(sig0, rhos, rs, sm, Mb_of, branch=0):
    """for a given sigma_0: the central densities rho_0 (up to 1e4 rho(r_1)) at which the isothermal density
    matches the NFW density at r_1, ordered by rho_0, and the relative mass mismatch there; branch selects one"""
    r1 = r1_of(sig0, rhos, rs, sm)
    if r1 is None: return None
    rho0s = nfw_rho(r1, rhos, rs)*np.geomspace(1, 1e4, 400)
    dens, M = iso_solve(rho0s, sig0, r1, Mb_of)
    dd = np.log(dens/nfw_rho(r1, rhos, rs))
    k = np.where(np.sign(dd[:-1]) != np.sign(dd[1:]))[0]
    if len(k) <= branch: return None
    k = k[branch]; w = dd[k]/(dd[k]-dd[k+1])
    rho0 = np.exp(np.log(rho0s[k]) + w*(np.log(rho0s[k+1])-np.log(rho0s[k])))
    Mk = M[k] + w*(M[k+1]-M[k])
    return rho0, r1, Mk/nfw_M(r1, rhos, rs) - 1

def sidm_halo(V200, sm, Mb_of):
    """Solution of the matching: for each branch of density roots (lowest rho_0 first), the sigma_0 at which
    the mass inside r_1 matches too. The lowest-density branch that has a solution is taken."""
    rhos, rs, _ = nfw_from_V200(V200, 0.0)
    if sm == 0: return ("cdm", rhos, rs)
    sigs = np.linspace(0.3, 1.4, 45)*V200
    # the matched solution often lies close to the fold where the two density branches meet: solve the two
    # conditions (density and mass at r_1) jointly, starting there
    from scipy.optimize import root
    first = next((s for s in sigs if match(s, rhos, rs, sm, Mb_of, 0)), None)
    if first is not None:
        def eqs(p):
            s0, rho0 = np.exp(p)
            r1 = r1_of(s0, rhos, rs, sm)
            if r1 is None: return [10, 10]
            dens, M = iso_solve([rho0], s0, r1, Mb_of)
            return [np.log(dens[0]/nfw_rho(r1, rhos, rs)), M[0]/nfw_M(r1, rhos, rs) - 1]
        m0, m1 = match(first, rhos, rs, sm, Mb_of, 0), match(first, rhos, rs, sm, Mb_of, 1)
        rho_guess = np.sqrt(m0[0]*m1[0]) if m1 else m0[0]
        sol = root(eqs, np.log([first, rho_guess]), method="hybr")
        if sol.success and max(abs(np.array(eqs(sol.x)))) < 1e-4:
            s0, rho0 = np.exp(sol.x)
            return ("sidm", rhos, rs, rho0, s0, r1_of(s0, rhos, rs, sm))
    for branch in (0, 1):
        mm = [match(s, rhos, rs, sm, Mb_of, branch) for s in sigs]
        vals = [m[2] if m else np.nan for m in mm]
        for i in range(len(sigs)-1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0:
                g = lambda s: (match(s, rhos, rs, sm, Mb_of, branch) or (0, 0, np.nan))[2]
                try:
                    s0 = brentq(g, sigs[i], sigs[i+1], xtol=1e-3)
                except ValueError:
                    continue
                rho0, r1, _ = match(s0, rhos, rs, sm, Mb_of, branch)
                return ("sidm", rhos, rs, rho0, s0, r1)
    return None

def iso_profile(rho0, sig0, r1, Mb_of, n=600):
    r = np.geomspace(1e-3*r1, r1, n); psi = 0.0; M = 4/3*np.pi*rho0*r[0]**3; Ms = [M]
    f = lambda rr, psi, M: (G*(M + Mb_of(rr))/rr**2, 4*np.pi*rr**2*rho0*np.exp(-psi/sig0**2))
    for i in range(n-1):
        h = r[i+1]-r[i]; ri = r[i]
        k1 = f(ri, psi, M); k2 = f(ri+h/2, psi+h/2*k1[0], M+h/2*k1[1])
        k3 = f(ri+h/2, psi+h/2*k2[0], M+h/2*k2[1]); k4 = f(ri+h, psi+h*k3[0], M+h*k3[1])
        psi += h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); M += h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]); Ms.append(M)
    return r, np.array(Ms)

def vtot(R, halo, Mb_of, dm_only=False):
    if halo[0] == "cdm":
        Mdm = nfw_M(R, halo[1], halo[2])
    else:
        _, rhos, rs, rho0, s0, r1 = halo
        rg, Mg = iso_profile(rho0, s0, r1, Mb_of)
        Mdm = np.where(R < r1, np.interp(R, rg, Mg), nfw_M(R, rhos, rs))
    return np.sqrt(G*(Mdm + (0 if dm_only else Mb_of(R)))/R)

def p18(R, V):
    res = lambda p: recipe.irc(R, np.exp(p[0]), np.exp(p[1])) - V
    s = min((least_squares(res, [np.log(V.max()), np.log(r0)]) for r0 in (0.3, 1, 3, 10)), key=lambda s: s.cost)
    return np.exp(s.x)

def model_galaxy(name, v_obs, sm):
    R, V, e, Mb_of = baryons(name)
    def vfit(lV200):
        h = sidm_halo(np.exp(lV200), sm, Mb_of)
        if h is None: return None
        return p18(R, vtot(R, h, Mb_of)), h
    f = lambda lV: (vfit(lV) or ((np.nan, np.nan),))[0][0] - v_obs
    lo, hi = np.log(0.4*v_obs), np.log(1.6*v_obs)
    try:
        lV = brentq(f, lo, hi, xtol=2e-3)
    except Exception:
        return None
    (v, rc), h = vfit(lV)
    vd, rcd = p18(R, vtot(R, h, Mb_of, dm_only=True))
    return v, rc, np.exp(lV), h, vd/rcd

if __name__ == "__main__":
    import sys
    F = list(csv.DictReader(open(os.path.join(SP, "sparc79_fits.csv"))))
    names = [f["name"] for f in F]
    vobs = np.array([float(f["v"]) for f in F]); rcobs = np.array([float(f["rc"]) for f in F])
    B1L = list(csv.DictReader(open(os.path.join(SP, "parodi2018_B1.csv"))))
    def mu0_faceon(name, Rd):                 # as in make_figures.py and compactness_check.py
        d = np.loadtxt(os.path.join(SP, "rotmod", name+"_rotmod.dat"), ndmin=2); R, SB = d[:, 0], d[:, 6]; ok = SB > 0
        msk = ok & (R <= 2.5*Rd)
        if msk.sum() < 2: msk = ok.copy(); msk[4:] = False
        return 3.24 + 21.572 - 2.5*np.polyfit(R[msk], np.log(SB[msk]), 1)[1]/np.log(10)
    mu = np.array([mu0_faceon(n, float(b["Rd"])) for n, b in zip(names, B1L)])
    out = []
    def rep(s): print(s, flush=True); out.append(s)
    rep("Predicted v/r_c for each of the 79 dwarfs (P18 fit of the model curve at the observed radii, v matched):")
    pred = {}
    for label, sm in (("CDM", 0.0), ("SIDM 1 cm2/g", 1.0), ("SIDM 3 cm2/g", 3.0)):
        q = np.full(len(F), np.nan); rcp = np.full(len(F), np.nan); qd = np.full(len(F), np.nan)
        for i, n in enumerate(names):
            r = model_galaxy(n, vobs[i], sm)
            if r: q[i] = r[0]/r[1]; rcp[i] = r[1]; qd[i] = r[4]
        ok = np.isfinite(q)
        lq, lqo = np.log10(q[ok]), np.log10(vobs[ok]/rcobs[ok])
        b = np.polyfit(np.log10(vobs[ok]), np.log10(rcp[ok]), 1)[0]
        rp = st.pearsonr(lq, lqo)[0]; rmu = st.pearsonr(mu[ok], lq)
        rep(f"  {label:13s} N={ok.sum()}: median v/r_c {np.median(q[ok]):5.1f} (observed {np.median(vobs/rcobs):.1f}); "
            f"scatter of log(pred/obs) {np.std(lq-lqo):.2f} dex; r(pred, obs) = {rp:+.2f}; slope b = {b:.2f} "
            f"(observed 0.95 +- 0.19); r(log v/r_c, mu0) = {rmu[0]:+.2f} (p = {rmu[1]:.0e}; observed -0.60)")
        rmd = st.pearsonr(mu[ok], np.log10(qd[ok]))
        rep(f"  {'':13s} dark matter alone (baryons subtracted from the model): r(log v/r_c, mu0) = {rmd[0]:+.2f} "
            f"(p = {rmd[1]:.0e}); observed -0.53 for disc 0.5 (compactness_check_out.txt)")
        pred[label] = q; pred[label+" DM"] = qd
    with open("sidm_baryons_pred.csv", "w") as fo:
        fo.write("name,v_obs,vrc_obs," + ",".join(k.replace(' ', '_') for k in pred) + "\n")
        for i, n in enumerate(names):
            fo.write(f"{n},{vobs[i]:.1f},{vobs[i]/rcobs[i]:.2f}," + ",".join(f"{pred[k][i]:.2f}" for k in pred) + "\n")
    open("sidm_baryons_out.txt", "w").write("\n".join(out) + "\n")
