"""The extended URC in units of the optical radius against one IRC shape in units of r_c (paper, Sec. VI A).

    python3 urc_bhatia.py      -> urc_bhatia_out.txt

Bhatia, Salucci, Schiavone & Haridasu (2026, Discover Space 130, 14; arXiv:2604.27320) coadd the HI rotation
curves of 105 SPARC galaxies in units of R_opt = 3.2 R_d and V_opt = V(R_opt), in eight bins of V_opt, out to
about 1.85 R_opt (their Tables 1 and 4, copied below). In the slowest bins the curves still rise there, near
110 km/s they are flat, in massive spirals they decline.
Here: for our 79 dwarfs, the IRC with each galaxy's fitted v and r_c (sparc79_fits.csv) and R_d from the SPARC
table (parodi2018_B1.csv, same order), normalized at R_opt, evaluated at the radii of their coadded points and
binned like theirs. Bins use the observed V_opt (the SPARC curve interpolated at R_opt; galaxies whose curve does
not reach R_opt are skipped). Also the observed curves of our galaxies, where they reach the radius.
Reported per bin: number of galaxies, median R_opt/r_c, and the medians of V(r R_opt)/V_opt.
Last: the deviation V_obs/V_IRC - 1 of all 964 points of the 79 dwarfs in bins of x = R/r_c (no trend = one shape).
"""
import csv, os, numpy as np

SP = "sparc_data"
m = lambda x: x*(1 - np.exp(-x))**2 + 0.25*(1 - (1 + 2*x + 2*x*x)*np.exp(-2*x))      # Eq. (2)
vc = lambda v, rc, R: v*np.sqrt(m(R/rc)/(R/rc))                                      # Eq. (3)

# Bhatia et al. 2026, Table 1 (V_opt bins, km/s) and Table 4 (r_i, v_i, sigma_i), the four bins our dwarfs reach
BH = {42.9:  (20.8, 57.4,  [(1.031, 1.012, .007), (1.129, 1.035, .017), (1.274, 1.077, .019), (1.481, 1.139, .022),
                            (1.664, 1.194, .043), (1.824, 1.261, .064)]),
      68.7:  (60.5, 76.8,  [(1.050, 1.030, .010), (1.142, 1.058, .010), (1.288, 1.061, .010), (1.505, 1.101, .021),
                            (1.699, 1.109, .046), (1.832, 1.134, .024)]),
      81.8:  (77.4, 90.4,  [(1.079, 1.033, .009), (1.141, 1.039, .017), (1.300, 1.076, .012), (1.512, 1.095, .013),
                            (1.712, 1.153, .014), (1.843, 1.135, .018)]),
      112.5: (103.9, 126.3, [(1.058, 1.008, .003), (1.138, 1.011, .007), (1.297, 1.009, .009), (1.504, 1.014, .012),
                            (1.710, 1.013, .016), (1.855, 1.065, .056)])}

F = list(csv.DictReader(open(os.path.join(SP, "sparc79_fits.csv"))))
B = list(csv.DictReader(open(os.path.join(SP, "parodi2018_B1.csv"))))
G = []
for f, b in zip(F, B):
    v, rc, Ro = float(f["v"]), float(f["rc"]), 3.2*float(b["Rd"])
    d = np.loadtxt(os.path.join(SP, "rotmod", f["name"] + "_rotmod.dat"), ndmin=2)
    R, V = d[:, 0], d[:, 1]
    if R.max() < Ro or R.min() > Ro:
        continue
    G.append(dict(v=v, rc=rc, Ro=Ro, x=Ro/rc, Vo=np.interp(Ro, R, V), R=R, V=V))

out = ["Extended URC (Bhatia et al. 2026) against the IRC of our dwarfs, in units of R_opt = 3.2 R_d and V_opt",
       "%d of 79 dwarfs have data at R_opt" % len(G), ""]
for mean, (lo, hi, pts) in BH.items():
    S = [g for g in G if lo <= g["Vo"] <= hi]
    out.append("V_opt bin %.1f km/s (%.1f-%.1f): %d of our galaxies, median R_opt/r_c = %.2f"
               % (mean, lo, hi, len(S), np.median([g["x"] for g in S])))
    out.append("   r = R/R_opt   Bhatia+26 v_i +- s_i   IRC median   observed median (N)")
    for r, vb, sb in pts:
        irc = np.median([vc(g["v"], g["rc"], r*g["Ro"])/vc(g["v"], g["rc"], g["Ro"]) for g in S])
        ob = [np.interp(r*g["Ro"], g["R"], g["V"])/g["Vo"] for g in S if g["R"].max() >= r*g["Ro"]]
        out.append("   %.3f         %.3f +- %.3f          %.3f        %s (%d)"
                   % (r, vb, sb, irc, ("%.3f" % np.median(ob)) if ob else "  -  ", len(ob)))
    out.append("")
# deviation from the IRC against radius, all 79 dwarfs
X, D = [], []
for f in F:
    v, rc = float(f["v"]), float(f["rc"])
    d = np.loadtxt(os.path.join(SP, "rotmod", f["name"] + "_rotmod.dat"), ndmin=2)
    X += list(d[:, 0]/rc); D += list(d[:, 1]/vc(v, rc, d[:, 0]) - 1)
X, D = np.array(X), np.array(D)
out.append("Deviation V_obs/V_IRC - 1 of the %d points against x = R/r_c" % len(X))
for a, b in ((0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, 10), (10, 20)):
    k = (X >= a) & (X < b)
    out.append("   x = %4.1f-%4.1f   N = %3d   median %+.3f   mean %+.3f" % (a, b, k.sum(), np.median(D[k]), D[k].mean()))
k = (X >= 0.5) & (X < 20)
out.append("   largest |median| for x = 0.5-20 (bins above): %.3f" % max(abs(np.median(D[(X >= a) & (X < b)]))
           for a, b in ((0.5, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, 10), (10, 20))))
open("urc_bhatia_out.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
