"""CDM and SIDM haloes seen through the P18 profile: what slope b (r_c ~ v^b) and what clock (v/r_c against
redshift) do they give, compared with the 79 SPARC dwarfs and with our model?

    python3 sidm_compare.py      -> sidm_compare_out.txt

Haloes: NFW with the concentration-mass relation of Dutton & Maccio (2014, Planck, c200 at redshift z).
SIDM: the parametric model of Yang, Nadler, Yu & Zhong (2023, arXiv:2305.16176), Eqs. (2.1)-(2.3): an NFW halo
of age t_age evolves with tau = t_age/t_c, t_c = (150/C) / [(sigma/m) rho_s r_s sqrt(4 pi G rho_s)], C = 0.75,
for constant cross sections sigma/m = 1, 3, 10 cm^2/g. The halo age is taken as t_age = 0.75 t(z) (formation at a
quarter of the cosmic age); varying this is part of the output.
Each halo's dark-matter rotation curve (no baryons) is fitted with the P18 curve between 0.05 and 1 times the radius
of the NFW maximum, 2.163 r_s, to give the P18-equivalent v and r_c. Units: kpc, km/s, Msun, Gyr.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
import recipe

G = 4.30091e-6                       # kpc (km/s)^2 / Msun
H0, Om, OL = 70.0, 0.3, 0.7          # as in recipe.py
h = H0/100
GYR = 0.9778                         # Gyr per kpc/(km/s)
MSUN_KPC3 = 6.768e-32                # g/cm^3
KPC = 3.0857e21                      # cm
GCGS = 6.674e-8

def Hz(z): return H0*1e-3*np.sqrt(Om*(1+z)**3 + OL)          # km/s/kpc
def tz(z): return recipe.t_of_z(z)*GYR                        # Gyr
def rho_crit(z): return 3*Hz(z)**2/(8*np.pi*G)                # Msun/kpc^3

def c200_DM14(M200, z):
    a = 0.520 + (0.905 - 0.520)*np.exp(-0.617*z**1.21)
    b = -0.101 + 0.026*z
    return 10**(a + b*np.log10(M200*h/1e12))

def nfw_from_V200(V200, z):
    R200 = V200/(10*Hz(z))                                   # from M200 = 100 H^2 R^3 / G
    M200 = V200**2*R200/G
    c = c200_DM14(M200, z)
    rs = R200/c
    rhos = 200*rho_crit(z)/3*c**3/(np.log(1+c) - c/(1+c))
    return rhos, rs, M200

def tc_gyr(rhos, rs, sigma):
    """collapse time, Eq. (2.2), sigma in cm^2/g"""
    rho = rhos*MSUN_KPC3; r = rs*KPC
    t = (150/0.75)/(sigma*rho*r)/np.sqrt(4*np.pi*GCGS*rho)
    return t/3.156e16

def sidm_params(rhos0, rs0, tau):
    L = np.log(0.001)
    rhos = rhos0*(2.033 + 0.7381*tau + 7.264*tau**5 - 12.73*tau**7 + 9.915*tau**9
                  + (1 - 2.033)/L*np.log(tau + 0.001))
    rs = rs0*(0.7178 - 0.1026*tau + 0.2474*tau**2 - 0.4079*tau**3 + (1 - 0.7178)/L*np.log(tau + 0.001))
    rc = rs0*(2.555*np.sqrt(tau) - 3.632*tau + 2.131*tau**2 - 1.415*tau**3 + 0.4683*tau**4)
    return rhos, rs, rc

def vcirc(R, rhos, rs, rc, beta=4):
    r = np.linspace(1e-4*rs, R.max(), 20000)
    rho = rhos/(((r**beta + rc**beta)**(1/beta))/rs*(1 + r/rs)**2)
    M = cumulative_trapezoid(4*np.pi*r**2*rho, r, initial=0)
    return np.sqrt(G*np.interp(R, r, M)/R)

def p18_fit(R, V):
    res = lambda p: recipe.irc(R, np.exp(p[0]), np.exp(p[1])) - V
    best = min((least_squares(res, [np.log(V.max()), np.log(r0)]) for r0 in (0.1*R.max(), 0.3*R.max(), R.max())),
               key=lambda s: s.cost)
    v, rc = np.exp(best.x)
    return v, rc, np.sqrt(2*best.cost/len(R))/V.max()

def sigma_vd(Vmax, s0=147.1, w=24.33):
    """velocity-dependent (Rutherford-like) benchmark of Yang, Nadler & Yu (2023), evaluated at v ~ V_max"""
    return s0/(1 + (Vmax/w)**2)**2

def halo_p18(V200, z, sigma, age_frac=0.75, rng=(0.05, 1.0)):
    rhos0, rs0, M200 = nfw_from_V200(V200, z)
    if callable(sigma) or sigma == "vd":          # velocity-dependent: evaluated at the NFW V_max (or f V_max)
        c = 2.163; Vmax = np.sqrt(G*4*np.pi*rhos0*rs0**3*(np.log(1+c) - c/(1+c))/(c*rs0))
        sigma = (sigma if callable(sigma) else sigma_vd)(Vmax)
    rhos, rs, rc = rhos0, rs0, 0.0
    tau = 0.0
    if sigma > 0:
        tau = age_frac*tz(z)/tc_gyr(rhos0, rs0, sigma)
        rhos, rs, rc = sidm_params(rhos0, rs0, min(tau, 1.0))
    R = np.linspace(rng[0], rng[1], 60)*2.163*rs0
    V = vcirc(R, rhos, rs, max(rc, 1e-6*rs0))
    v, rcp, rms = p18_fit(R, V)
    return v, rcp, rms, tau, M200

def q_at(z, sig, age_frac=0.75, vq=73, rng=(0.05, 1.0)):
    Vs = np.geomspace(15, 260, 16)
    rows = [halo_p18(V, z, sig, age_frac, rng) for V in Vs]
    v = np.array([r[0] for r in rows]); rc = np.array([r[1] for r in rows])
    return np.interp(np.log10(vq), np.log10(v), v/rc)

if __name__ == "__main__":
    out = []
    def rep(s): print(s); out.append(s)
    models = [("CDM (NFW)", 0.0), ("SIDM 1 cm2/g", 1.0), ("SIDM 3 cm2/g", 3.0), ("SIDM 10 cm2/g", 10.0),
              ("SIDM v-dep.", "vd")]
    V200s = np.geomspace(18, 140, 12)
    rep("Haloes fitted with the P18 curve (dark matter only). b: slope of log r_c on log v at z = 0 over the halo range;")
    rep("v/r_c at v = 73 km/s (the sample median) by interpolation; the SPARC dwarfs give b = 0.95 +- 0.19, median 28.7.")
    for name, sig in models:
        rows = [halo_p18(V, 0.0, sig) for V in V200s]
        v = np.array([r[0] for r in rows]); rc = np.array([r[1] for r in rows])
        ok = (v > 20) & (v < 160)
        b = np.polyfit(np.log10(v[ok]), np.log10(rc[ok]), 1)[0]
        q73 = np.interp(np.log10(73), np.log10(v), v/rc)
        taus = [r[3] for r in rows]
        rep(f"  {name:15s} b = {b:.2f}; v/r_c(73) = {q73:5.1f} km/s/kpc; r_c(73) = {73/q73:.2f} kpc; "
            f"tau = {min(taus):.3f}-{max(taus):.3f}; fit rms {max(r[2] for r in rows)*100:.1f}% of V")
    rep("")
    rep("Clock: v/r_c at fixed P18 v = 73 km/s for haloes seen at redshift z (age 0.75 t(z)), against our model")
    rep("(galaxies still growing at z, median spin, nominal choices; recipe.grow).")
    zs = [0, 0.5, 1, 2, 3, 6]
    hdr = "  z:            " + "".join(f"{z:>8}" for z in zs); rep(hdr)
    ours = [73/recipe.grow(73, 0.035, max(z, 1e-3))[0] for z in zs]
    rep("  our model     " + "".join(f"{q:8.1f}" for q in ours))
    for name, sig in models:
        qs = [q_at(z, sig) for z in zs]
        rep(f"  {name:13s} " + "".join(f"{q:8.1f}" for q in qs) + f"   (z=2/z=0: {qs[3]/qs[0]:.2f}; ours {ours[3]/ours[0]:.2f})")
    rep("")
    rep("Sensitivity to the assumed halo age (SIDM 3 cm2/g, v/r_c at 73 km/s):")
    for af in (0.5, 0.75, 0.9):
        rep(f"  age = {af:.2f} t(z): " + "".join(f"{q_at(z, 3.0, af):8.1f}" for z in zs))
    rep("")
    rep("Sensitivity to the fitted radial range (0.05-0.5 r_max instead of 0.05-1), v/r_c at 73 km/s:")
    for name, sig in models[:3]:
        rep(f"  {name:13s} " + "".join(f"{q_at(z, sig, rng=(0.05, 0.5)):8.1f}" for z in zs))
    rep("")
    rep("Massive discs (v = 150 km/s): v/r_c against z")
    ours150 = [150/recipe.grow(150, 0.035, max(z, 1e-3))[0] for z in zs]
    rep("  our model     " + "".join(f"{q:8.1f}" for q in ours150))
    for name, sig in models[:3]:
        rep(f"  {name:13s} " + "".join(f"{q_at(z, sig, vq=150):8.1f}" for z in zs))
    rep("")
    rep("Velocity-dependent cross section evaluated at f V_max instead of V_max (Yang et al. average over a Maxwellian")
    rep("centred on 0.64 V_max): slope b at z = 0 and v/r_c at 73 km/s for z = 0 and 2")
    for f in (1.0, 0.64):
        sigf = lambda Vm, f=f: sigma_vd(f*Vm)
        rows = [halo_p18(V, 0.0, sigf) for V in V200s]
        v = np.array([r[0] for r in rows]); rc = np.array([r[1] for r in rows])
        ok = (v > 20) & (v < 160)
        b = np.polyfit(np.log10(v[ok]), np.log10(rc[ok]), 1)[0]
        q0 = np.interp(np.log10(73), np.log10(v), v/rc)
        rows2 = [halo_p18(V, 2.0, sigf) for V in V200s]
        v2 = np.array([r[0] for r in rows2]); rc2 = np.array([r[1] for r in rows2])
        q2 = np.interp(np.log10(73), np.log10(v2), v2/rc2)
        rep(f"  f = {f:.2f}: b = {b:.2f}; v/r_c(73) = {q0:.1f} (z = 0), {q2:.1f} (z = 2), ratio {q2/q0:.2f}")
    open("sidm_compare_out.txt", "w").write("\n".join(out) + "\n")
