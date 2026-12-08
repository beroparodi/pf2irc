"""The distribution of v/r_c with LCDM-distributed end epochs (referee M4 g; Sec. VI C).

    python3 population_check.py      -> population_check_out.txt

make_figures.py fits one end epoch plus the spin distribution (and an extra Gaussian scatter) to the 79 values of
log(r_c/v); that model fails a calibrated KS test. Here the end epoch of each galaxy is drawn instead from the
extended Press-Schechter distribution of the epoch at which the main progenitor of its halo had a fraction f of its
present mass (tacc_mass.py), with the halo mass M = 7.1e10 (v/60)^3 Msun; the spin from the lognormal of halos
(median 0.035, sigma_ln = 0.5); each galaxy's measurement error of log(r_c/v) as in make_figures.py. The only free
parameter is f, set so that the predicted median of log(r_c/v) equals the observed one. The KS statistic is
calibrated with a parametric bootstrap that refits f to every simulated sample. No net energy after growth.
"""
import io, contextlib, csv, os, numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.stats import kstest
with contextlib.redirect_stdout(io.StringIO()):
    import tacc_mass as TM
    from recipe import t_of_z, L3, CE, CL, K
from scipy.special import lambertw

out = []
def report(s): print(s); out.append(s)
rng = np.random.default_rng(11)

rows = list(csv.DictReader(open(os.path.join("sparc_data", "sparc79_fits.csv"))))
v = np.array([float(r["v"]) for r in rows]); rc = np.array([float(r["rc"]) for r in rows])
ev = np.array([float(r["ev"]) for r in rows]); erc = np.array([float(r["erc"]) for r in rows])
lq_obs = np.log10(rc/v)
sm = np.minimum(np.sqrt((erc/rc)**2 + (ev/v)**2)/np.log(10), 0.5)
M = 7.1e10*(v/60)**3

def lq_model(z, lam):                           # log10(r_c/v) at the end of growth, no net energy afterward
    t = t_of_z(z); l0 = L3*t**2/K**2; Rb1 = t/(K*(1 + CL*l0)); ell = L3*Rb1**2
    A = 3*lam**2 + 2*ell/3; B = 0.25 - CE - 0.75*lam**2
    return np.log10(Rb1/(lambertw(4*A*np.exp(4*B)).real/(4*A)))

# inverse CDFs of z_f on a grid of f and of mass
FG = np.linspace(0.60, 0.90, 13); MG = np.geomspace(M.min()*0.9, M.max()*1.1, 7); ZG = np.linspace(0.0, 6.0, 121)
def inv_cdf(f, m):
    P = np.array([TM.P_form(z, m, f) if z > 0 else 1.0 for z in ZG])     # P(z_f > z), decreasing from 1
    P = np.minimum.accumulate(P); u = 1 - P                               # CDF of z_f
    keep = np.concatenate([[True], np.diff(u) > 1e-9])
    return interp1d(u[keep], ZG[keep], bounds_error=False, fill_value=(0.0, ZG[-1]))
INV = {(i, j): inv_cdf(f, m) for i, f in enumerate(FG) for j, m in enumerate(MG)}
jm = np.clip(np.searchsorted(MG, M), 1, len(MG) - 1) - 1                  # mass cell of each galaxy (nearest below)
lgrid = np.exp(np.linspace(np.log(0.004), np.log(0.3), 60))
zgrid = np.linspace(0.0, 6.0, 121)
LQ = np.array([[lq_model(max(z, 1e-3), l) for l in lgrid] for z in zgrid])
from scipy.interpolate import RectBivariateSpline
LQS = RectBivariateSpline(zgrid, np.log(lgrid), LQ, kx=1, ky=1)

def draw(fi, n_per=400, noise=True):            # model sample: n_per values per galaxy
    u = rng.random((len(M), n_per)); lam = 0.035*np.exp(0.5*rng.standard_normal((len(M), n_per)))
    z = np.vstack([INV[(fi, jm[k])](u[k]) for k in range(len(M))])
    lq = LQS(z.ravel(), np.log(lam.ravel()), grid=False).reshape(z.shape)
    if noise: lq = lq + sm[:, None]*rng.standard_normal(lq.shape)
    return lq

# fit f to the observed median
med = np.array([np.median(draw(i, 200)) for i in range(len(FG))])
fi_best = int(np.argmin(abs(med - np.median(lq_obs))))
report(f"Median of log(r_c/v): observed {np.median(lq_obs):.3f}; model for f = " +
       ", ".join(f"{f:.3f}: {m:.3f}" for f, m in zip(FG, med)))
report(f"  adopted f = {FG[fi_best]:.3f} (grid step 0.025)")
ref = np.sort(draw(fi_best, 2000).ravel())
cdf = lambda x: np.searchsorted(ref, x)/len(ref)
ks = kstest(lq_obs, cdf)
report(f"  spread: observed std {lq_obs.std():.3f} dex, model {ref.std():.3f} dex; "
       f"16-50-84%: observed {np.percentile(lq_obs, [16, 50, 84]).round(3)}, model {np.percentile(ref, [16, 50, 84]).round(3)}")
report(f"  KS: D = {ks.statistic:.3f}, naive p = {ks.pvalue:.3f}")
# parametric bootstrap with f refitted to each simulated sample
Ds = []
pool = {i: np.sort(draw(i, 1000).ravel()) for i in range(len(FG))}
for _ in range(300):
    k = rng.integers(0, 1000, len(M))
    sim = draw(fi_best, 1)[:, 0]
    fj = int(np.argmin(abs(med - np.median(sim))))
    Ds.append(kstest(sim, lambda x: np.searchsorted(pool[fj], x)/len(pool[fj])).statistic)
report(f"  calibrated p (parametric bootstrap, 300 samples, f refitted): {np.mean(np.array(Ds) >= ks.statistic):.3f}")
report("  (make_figures.py, for comparison: one end epoch + spin + errors, KS p = 0.000; with a free extra Gaussian "
       "scatter, calibrated p = 0.000)")
open("population_check_out.txt", "w").write("\n".join(out) + "\n")
