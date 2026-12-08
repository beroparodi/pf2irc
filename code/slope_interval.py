"""A calibrated interval for the slope b of the full sample (referee M4 a; Sec. VI B, Appendix A).

    python3 slope_interval.py      -> slope_interval_out.txt

The maximum-likelihood slope of the 79 galaxies responds only weakly to the true slope (mock_calib2_summary.txt:
recovered medians 0.95-1.13 for b_true = 0.5, 1.15-1.18 for 1, 1.38-1.51 for 2), so it cannot be inverted into a
useful interval. The Spearman rank correlation of log r_c with log v responds strongly (0.36-0.44 at b_true = 0.5,
0.54-0.56 at 1, 0.74 at 2; data 0.54). Neyman construction: for each noise model, the fraction p(b) of mock samples
with a rank correlation at or below the data's, interpolated linearly in b_true between the simulated values; the
central 68% (95%) interval is where 0.16 < p < 0.84 (0.025 < p < 0.975), and the point estimate where p = 0.5.
Noise models: w (independent, errors x 0.69; b_true = 1 from the first calibration, mock_calib_1.0_0.29_23.npy),
W (independent, full errors), r (each galaxy's own residual pattern).
"""
import glob, numpy as np

DATA_RHO = 0.54
out = []
def report(s): print(s); out.append(s)

def load(noise):
    P = {}
    for f in glob.glob(f"mock2_{noise}_*_0.29_*.npy"):
        bt = float(f.split("_")[2]); M = np.load(f); P[bt] = np.mean(M[:, 4] <= DATA_RHO)
    if noise == "white069":
        M = np.load("mock_calib_1.0_0.29_23.npy"); col = 4 if M.shape[1] > 4 else -1
        P.setdefault(1.0, np.mean(M[:, col] <= DATA_RHO))
    b = np.array(sorted(P)); return b, np.array([P[x] for x in b])

def cross(b, p, level):                     # p decreases with b; first crossing of the level
    for i in range(len(b) - 1):
        if (p[i] - level)*(p[i+1] - level) <= 0 and p[i] != p[i+1]:
            return b[i] + (b[i+1] - b[i])*(p[i] - level)/(p[i] - p[i+1])
    return np.nan if level < p.min() else -np.inf

report(f"Rank correlation of the data: {DATA_RHO}; p(b) = fraction of mocks with rank correlation <= data")
lo68, hi68, mid, lo95, hi95 = [], [], [], [], []
for noise in ("white069", "white1", "resid"):
    b, p = load(noise)
    report(f"  {noise:8s} " + ", ".join(f"b={x:g}: {y:.3f}" for x, y in zip(b, p)))
    r = [cross(b, p, L) for L in (0.975, 0.84, 0.5, 0.16, 0.025)]
    lo95.append(r[0]); lo68.append(r[1]); mid.append(r[2]); hi68.append(r[3]); hi95.append(r[4])
    report(f"           point {r[2]:.2f}; 68%: {r[1]:.2f}-{r[3]:.2f}; 95%: "
           f"{'<0.5' if not np.isfinite(r[0]) else f'{r[0]:.2f}'}-{r[4]:.2f}")
report(f"Over the three noise models: point {min(mid):.2f}-{max(mid):.2f}; 68% interval from {min(lo68):.2f}-{max(lo68):.2f} "
       f"to {min(hi68):.2f}-{max(hi68):.2f}; 95% upper end {min(hi95):.2f}-{max(hi95):.2f}")
open("slope_interval_out.txt", "w").write("\n".join(out) + "\n")
