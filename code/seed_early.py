"""How small the seed was early on ("A picture", Sec. III B).

    python3 seed_early.py      -> seed_early_out.txt

The example galaxy of Sec. V (v = 60 km/s, total mass 7.1e10 Msun) has, extrapolated linearly to today, the mean
overdensity delta_0 = 2.07 inside the whole seed (make_figures.py, results.txt: "fiducial seed: delta_lin,0").
Back in time the growing mode scales with the linear growth factor D(a) of flat LCDM (Omega_m = 0.3), and inside the
inner fraction f of the seed's mass the mean overdensity is larger by f^(-2/3) (assumption A2).
The same number follows from the early limit of the top-hat formula, <delta> = (3/20)(6 v^3 t/GM)^(2/3).
The comoving radius of the seed follows from its mass at the mean matter density (H0 = 70).
"""
import numpy as np
from scipy.integrate import quad
Om, OL, h = 0.3, 0.7, 0.7
E = lambda a: np.sqrt(Om/a**3 + OL)
def D(a):                                    # normalized to D -> a at early times
    return 2.5*Om*E(a)*quad(lambda x: 1/(x*E(x))**3, 0, a)[0]
delta0, M = 2.07, 7.1e10
out = []
def rep(s): print(s); out.append(s)
rep(f"D(today) = {D(1.0):.4f} (growth suppressed by Lambda)")
for z in (1100, 100, 30, 10):
    d = delta0*D(1/(1 + z))/D(1.0)
    rep(f"z = {z:5d}: whole seed {100*d:6.2f}%, inner tenth {100*d*10**(2/3):6.2f}%, inner hundredth {100*d*100**(2/3):6.1f}%")
# the same from the top-hat formula of Sec. III B: for eta << 1, <delta> = (3/20) eta^2 = (3/20)(6 v^3 t/GM)^(2/3),
# with t(z = 1100) from the matter-dominated Friedmann solution (Lambda negligible then)
G, v = 4.30091e-6, 60.0
H0 = 70/977.8                                 # 1/Gyr
t_rec = (2/3)/(H0*np.sqrt(Om))*1101**-1.5     # Gyr
eta = (6*v**3*t_rec*1.0227/(G*M))**(1/3)      # v t in kpc
exact = 4.5*(eta - np.sin(eta))**2/(1 - np.cos(eta))**3 - 1
rep(f"top-hat formula at recombination (t = {t_rec*1e9:.2e} yr, eta = {eta:.4f}): <delta> = {100*exact:.2f}% "
    f"(3 eta^2/20 = {100*0.15*eta**2:.2f}%)")
rho_m = Om*2.775e11*h**2                     # Msun/Mpc^3
Rc = (3*M/(4*np.pi*rho_m))**(1/3)
rep(f"comoving radius of the seed {1e3*Rc:.0f} kpc (diameter {2*Rc:.2f} Mpc); physical radius at z = 1100: {1e3*Rc/1101:.2f} kpc")
open("seed_early_out.txt", "w").write("\n".join(out) + "\n")
