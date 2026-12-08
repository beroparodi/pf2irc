"""Where the flat curve ends: our model against CDM/SIDM haloes, for dwarfs of P18 speed v = 50, 73, 100 km/s.

    python3 outer_curve.py      -> outer_curve_out.txt

Our model: the curve is flat (v_c = v) out to the front R_b = xi_b v t /(1 + c_Lambda l0), Eq. (8), at the end of
growth. Two bounds beyond it: (i) accretion continuing until today (front today, infall beyond it; the circular
speed of the mass in excess of the cosmic mean, as in lensing_check.py), (ii) growth ended at z_acc = 0.6 (the
median epoch), the seed's mass M = v^2 R_b/G (P18 mass excess neglected) and no excess beyond R_b: v_c = v sqrt(R_b/R).
CDM/SIDM: the NFW halo (Dutton & Maccio 2014 concentration) whose P18 fit (0.05-1 r_max) gives the same v; outside
the SIDM core the curve is the NFW curve. Units: kpc, km/s.
"""
import numpy as np
import recipe
from sidm_compare import nfw_from_V200, halo_p18, G

xb = 1/(1 + 1.5*np.pi); cL = 9.640
eta = np.linspace(1e-3, 1.5*np.pi, 400000)
xi = (1 - np.cos(eta))/(eta - np.sin(eta)); M = 1/(eta - np.sin(eta)); dM = M - (2/9)*xi**3

def front(v, z):
    t = recipe.t_of_z(z)                      # kpc/(km/s)
    l0 = recipe.L3*t**2/recipe.K**2
    return v*t/(recipe.K*(1 + cL*l0))         # kpc

def ours_continuing(R, v):
    Rb = front(v, 0.0)
    out = np.ones_like(R)
    m = R > Rb
    for j in np.where(m)[0]:
        i = np.argmin(abs(xi - R[j]/Rb*xb)); out[j] = np.sqrt(dM[i]/xi[i])
    return out, Rb

def ours_ended(R, v, z_acc=0.6):
    Rb = front(v, z_acc)
    return np.where(R <= Rb, 1.0, np.sqrt(Rb/R)), Rb

# Matter gained after the end of core growth, by today, as a fraction of the mass then: the LCDM median for the
# main progenitor of a dwarf halo when the end of growth is calibrated on the clock (tacc_mass.py: 1/f - 1 = 0.35).
LATER = 0.35

def ours_seed_lcdm(R, v, z_acc=0.6, later=LATER):
    """The seed used up at z_acc (core and front of the seed fixed then); afterward less bound matter adds a fraction
    `later` of the seed's mass by today. It halts outside the seed's front and is spread like continuing accretion,
    scaled down: M(R) = M_seed + w [M_cont(R) - M_seed], i.e. v_c^2 = (1 - w) v_ended^2 + w v_cont^2, with
    w = later / (R_b(today)/R_b(z_acc) - 1), the ratio of the mass gained to what accretion at the seed's energy
    would have added."""
    ve, Rbe = ours_ended(R, v, z_acc); vc, Rb0 = ours_continuing(R, v)
    w = later/(Rb0/Rbe - 1)
    return np.sqrt((1 - w)*ve**2 + w*vc**2), Rbe

def nfw_curve(R, V200):
    rhos, rs, M200 = nfw_from_V200(V200, 0.0)
    x = R/rs
    return np.sqrt(G*4*np.pi*rhos*rs**3*(np.log(1+x) - x/(1+x))/R), rs

if __name__ == "__main__":
    out = []
    def rep(s): print(s); out.append(s)
    Rs = np.array([10, 20, 50, 100, 150, 200, 300, 1000.0])
    rep("v_c(R)/v, with v the P18 speed fitted to the inner curve; R in kpc")
    rep("  model                                            " + "".join(f"{r:7.0f}" for r in Rs))
    Vgrid = np.geomspace(20, 160, 30)
    vp18 = np.array([halo_p18(V, 0.0, 0.0)[0] for V in Vgrid])
    for v in (50, 73, 100):
        V200 = np.interp(v, vp18, Vgrid)
        c1, Rb0 = ours_continuing(Rs, v)
        c2, Rb6 = ours_ended(Rs, v)
        c3, _ = ours_seed_lcdm(Rs, v, 0.6)
        cn, rs = nfw_curve(Rs, V200)
        rep(f"v = {v} km/s:")
        rep(f"  ours, seed used up at z = 0.6, later LCDM infall " + "".join(f"{x:7.2f}" for x in c3))
        rep(f"  ours, nothing after the seed (R_b = {Rb6:3.0f})  " + "".join(f"{x:7.2f}" for x in c2))
        rep(f"  ours, seed's energy until today (R_b = {Rb0:3.0f}) " + "".join(f"{x:7.2f}" for x in c1))
        rep(f"  CDM/SIDM NFW (V200 = {V200:3.0f}, r_s = {rs:4.1f})   " + "".join(f"{x/v:7.2f}" for x in cn))
    open("outer_curve_out.txt", "w").write("\n".join(out) + "\n")
