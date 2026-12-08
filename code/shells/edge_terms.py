"""Energy terms at the front in the collisionless shell run (referee M1): does the run have a cold edge?

    python3 driver2.py seed035 "dict(jmode='seed',lam=0.035)"   (the run of SM Sec. S8, about 17 min)
    python3 edge_terms.py seed035 [f10 ...]      -> edge_terms_out.txt (reads run_<name>.pkl)

Units G = v = 1. The model's front is R_b = xi_b t with xi_b = 0.1751; a shell of mass M reaches it on its first
infall at t_h = M (3 pi/2 + 1). "Halted" matter H: the shells with t >= t_h, i.e. the matter the model would have
halted (total mass ~ R_b). For H, wherever it is, and for the matter inside R_b, the script measures, stacked over
the 16 snapshots in units that are constant in self-similar growth (energies / t):
  K_r, K_t (= sum dm j^2/2r^2), U (= -sum dm M_enc/r, the run's own potential), E = K + U, the seed energy of H
  (-1/2 per unit mass plus j^2/2R_ta^2 at turnaround), the radial dispersion sigma_r(r) of H in bins of r/R_b,
  the radial pressure at R_b and its surface term s = 4 pi R_b^3 P / (v^2 M_b) in units of the binding energy
  (1/2) v^2 M_b, with H alone and with all shells (adds the ram pressure of the infall), and the mass of H beyond R_b.
"""
import pickle, sys, numpy as np

LOG = []
def print_(x): print(x); LOG.append(x)

XIB = 1/(1 + 1.5*np.pi)
TH = 1.5*np.pi + 1                      # t_h / M

def terms(s):
    t, r, vr, j, M, dm = s["t"], s["r"], s["vr"], s["L"], s["M"], s["dm"]
    Mf = M - 0.5*dm
    o = np.argsort(r); cm = np.cumsum(dm[o]); Menc = np.empty_like(cm); Menc[o] = cm - 0.5*dm[o]
    Rb = XIB*t
    H = t >= TH*Mf
    kr = 0.5*dm*vr**2; kt = 0.5*dm*j**2/r**2; u = -dm*Menc/r
    eseed = dm*(-0.5 + 0.5*j**2/(2*Mf)**2)              # j given at R_ta = 2 M
    inside = r < Rb
    out = dict(t=t, Rb=Rb, MH=dm[H].sum(), Mb=dm[inside].sum(),
               KrH=kr[H].sum(), KtH=kt[H].sum(), UH=u[H].sum(), EseedH=eseed[H].sum(),
               Kin=(kr+kt)[inside].sum(), Uin=u[inside].sum(),
               fout=dm[H & ~inside].sum()/dm[H].sum(), fin_infall=dm[inside & ~H].sum()/dm[inside].sum())
    # radial pressure in a shell 0.9-1.1 R_b
    w = (r > 0.9*Rb) & (r < 1.1*Rb); vol = 4/3*np.pi*((1.1*Rb)**3 - (0.9*Rb)**3)
    for lab, sel in (("H", w & H), ("all", w)):
        P = (dm[sel]*vr[sel]**2).sum()/vol
        out["s_"+lab] = 4*np.pi*Rb**3*P/out["Mb"]       # v = 1
    # sigma_r of H in bins of r/R_b
    edges = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5])
    sig = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = H & (r > a*Rb) & (r < b*Rb)
        sig.append(np.sqrt((dm[k]*vr[k]**2).sum()/dm[k].sum()) if k.sum() > 5 else np.nan)
    out["sig"] = np.array(sig); out["edges"] = edges
    return out

for name in sys.argv[1:]:
    runs = pickle.load(open(f"run_{name}.pkl", "rb"))
    T = [terms(s) for _, s in sorted(runs.items())]
    avg = lambda k: np.mean([x[k]/x["t"] for x in T])          # per unit t (self-similar)
    MH, Mb = avg("MH"), avg("Mb")
    KrH, KtH, UH, EsH = avg("KrH"), avg("KtH"), avg("UH"), avg("EseedH")
    print_(f"=== {name}: {len(T)} snapshots; per unit t (v = G = 1)")
    print_(f"halted matter H: M = {MH:.4f} (model R_b = M = {XIB:.4f}); inside R_b: M = {Mb:.4f} "
          f"(of which still on first infall {np.mean([x['fin_infall'] for x in T]):.1%})")
    print_(f"  fraction of H beyond R_b: {np.mean([x['fout'] for x in T]):.1%}")
    bind = 0.5*MH
    print_(f"  energies of H in units of the binding energy (1/2) v^2 M_H:  K_r {KrH/bind:+.3f}  K_t {KtH/bind:+.3f}  "
          f"U {UH/bind:+.3f}  E = K+U {(KrH+KtH+UH)/bind:+.3f}  seed {EsH/bind:+.3f}")
    print_(f"  virial: (2K+U)/|U| = {(2*(KrH+KtH)+UH)/abs(UH):+.3f}   (0 for a cold, isolated equilibrium); "
          f"radial share of K: {KrH/(KrH+KtH):.2f}")
    print_(f"  edge: surface term s = 4 pi R_b^3 P_r(R_b)/(v^2 M_b): H alone {np.mean([x['s_H'] for x in T]):.3f}, "
          f"with the infall {np.mean([x['s_all'] for x in T]):.3f}   (closure tolerates <~0.009)")
    sig = np.nanmean([x["sig"] for x in T], axis=0); e = T[0]["edges"]
    print_("  sigma_r / v of H at r/R_b = " + ", ".join(f"{0.5*(a+b):.1f}: {s:.2f}" for a, b, s in zip(e[:-1], e[1:], sig)))

open("edge_terms_out.txt", "w").write("\n".join(LOG) + "\n")
