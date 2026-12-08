"""The clock against the truncated isothermal sphere (TIS) of Iliev & Shapiro (2001, ApJ 546, L5; Sec. I, M7).

    python3 tis_epoch.py      -> tis_epoch_out.txt

Iliev & Shapiro date a dark-matter-dominated galaxy from its rotation curve: the TIS central density is a fixed
multiple of the critical density at the collapse epoch. Their recipe, applied here to the Burkert halos fitted by P18
to the same 79 SPARC dwarfs (sparc_data/sparc79_fits.csv, columns r0B [kpc] and rhoB [Msun/pc^3]):
    Burkert -> TIS:  r_0,TIS = 0.3276 r_0,B,   rho_0,TIS = 0.7790 rho_0,B
    sigma_V = (4 pi G rho_0)^(1/2) r_0,   v_max = 1.5867 sigma_V,   r_max = 8.99 r_0
    F(z_coll) = 2.284 [(v_max/100 km/s)/(r_max/10 h^-1 kpc)]^(2/3),
    F(z) = {[Omega_0/Omega(z)] [Delta_c(z)/18 pi^2]}^(1/3) (1 + z),
with Delta_c the top-hat virial overdensity relative to the critical density (Bryan & Norman 1998 fit, accurate to
about 1%; it enters as the cube root). Cosmology as in recipe.py (Omega_m = 0.3, flat, h = 0.7), the one Iliev &
Shapiro favored. Our clock: the end of core growth from (v, r_c) of the P18 fits at median spin (recipe.z_end).
"""
import csv, os
import numpy as np
from scipy.optimize import brentq
import recipe

h, Om = 0.7, recipe.Om
G = 4.30091e-6                                   # kpc (km/s)^2 / Msun

def Omega(z):
    a3 = (1 + z)**3
    return Om*a3/(Om*a3 + 1 - Om)

def F(z):
    x = Omega(z) - 1
    Dc = 18*np.pi**2 + 82*x - 39*x**2           # Bryan & Norman (1998), flat universe
    return ((Om/Omega(z))*(Dc/(18*np.pi**2)))**(1/3)*(1 + z)

def z_tis(r0B, rhoB):
    r0 = 0.3276*r0B; rho0 = 0.7790*rhoB*1e9      # kpc, Msun/kpc^3
    sig = np.sqrt(4*np.pi*G*rho0)*r0
    vmax, rmax = 1.5867*sig, 8.99*r0
    target = 2.284*((vmax/100)/(rmax*h/10))**(2/3)
    if target <= F(0):
        return -1.0, vmax, rmax                  # would collapse in the future
    return brentq(lambda z: F(z) - target, 0, 100), vmax, rmax

rows = list(csv.DictReader(open(os.path.join("sparc_data", "sparc79_fits.csv"))))
zt, zo, vm, rm = [], [], [], []
for r in rows:
    z1, vmax, rmax = z_tis(float(r["r0B"]), float(r["rhoB"]))
    z2 = recipe.z_end(float(r["v"]), float(r["rc"]))
    zt.append(z1); vm.append(vmax); rm.append(rmax)
    zo.append(np.nan if z2 is None else z2)
zt, zo = np.array(zt), np.array(zo)
ok = np.isfinite(zo) & (zt > 0)
tG = lambda z: recipe.t_of_z(z)*0.9778           # Gyr
pct = lambda a: np.percentile(a, [16, 50, 84])

out = []
out.append("TIS epochs (Iliev & Shapiro 2001) for the P18 Burkert halos of the 79 SPARC dwarfs, against our clock\n")
out.append("TIS collapse redshift: 16/50/84%% = %.2f / %.2f / %.2f  (range %.2f-%.2f; %d galaxies would collapse"
           " in the future)\n" % (*pct(zt[zt > 0]), zt[zt > 0].min(), zt.max(), int((zt <= 0).sum())))
out.append("our end of core growth (median spin): 16/50/84%% = %.2f / %.2f / %.2f  (%d without a solution)\n"
           % (*pct(zo[np.isfinite(zo)]), int((~np.isfinite(zo)).sum())))
out.append("cosmic time [Gyr]: TIS median %.2f, ours median %.2f; per galaxy t_ours/t_TIS 16/50/84%% = "
           "%.2f / %.2f / %.2f (N = %d)\n" % (tG(np.median(zt[zt > 0])), tG(np.nanmedian(zo)),
                                             *pct(tG(zo[ok])/tG(zt[ok])), ok.sum()))
out.append("rank correlation of the two epochs: %.2f\n"
           % np.corrcoef(np.argsort(np.argsort(zt[ok])), np.argsort(np.argsort(zo[ok])))[0, 1])
out.append("TIS v_max [km/s] median %.1f, r_max [kpc] median %.2f\n" % (np.median(vm), np.median(rm)))
open("tis_epoch_out.txt", "w").write("".join(out))
print("".join(out), end="")
