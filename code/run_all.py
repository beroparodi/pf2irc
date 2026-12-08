"""Run every script of the paper in order, from this folder, and report failures.

    python3 run_all.py            # everything (the mock calibrations take hours)
    python3 run_all.py --quick    # skips the mock calibrations and the slow halo fits with baryons

Each script writes its own outputs (*_out.txt, figures); see README.md for which section each serves. The numbers of
the LambdaLTB check of Sec. III (83.6 kpc, y = 34.6, r_c = 2.42 kpc) are in results.txt, written by make_figures.py.
Tested with the versions in requirements.txt.
"""
import subprocess, sys, time

ORDER = ["make_figures.py", "fig_grow.py", "seed_profile.py", "spin_collapse.py", "lag_check.py", "y_band.py",
         "edge_check.py", "core_energy.py", "tacc_mass.py", "tis_epoch.py", "population_check.py", "c_family.py",
         "robustness.py", "gnfw_check.py", "mock_calib2.py", "mock_calib.py", "mock_calib2_summary.py",
         "vflat_slope.py", "slope_interval.py", "rar_check.py", "compactness_check.py", "r1_size.py",
         "checks_sec6to8.py", "seed_early.py", "lensing_check.py", "outer_resid.py", "urc_bhatia.py",
         "fit_exponent.py", "n_vflat.py", "fig_nfree.py", "baryon_share.py", "make_table.py", "data_checks.py",
         "sidm_compare.py", "sidm_baryons.py", "sidm_branch.py", "corenfw_baryons.py", "corenfw_track.py",
         "outer_curve.py", "lensing_stacks.py", "lensing_lcdm.py", "fig_lensing.py", "fig_sidm.py"]
SLOW = {"mock_calib2.py", "mock_calib.py", "sidm_baryons.py", "sidm_branch.py", "corenfw_baryons.py"}

if __name__ == "__main__":
    quick = "--quick" in sys.argv
    failed = []
    for s in ORDER:
        if quick and s in SLOW:
            print(f"skip  {s}"); continue
        t = time.time()
        r = subprocess.run([sys.executable, s], capture_output=True, text=True)
        print(f"{'ok  ' if r.returncode == 0 else 'FAIL'}  {s}  ({time.time() - t:.0f} s)", flush=True)
        if r.returncode: failed.append(s); print(r.stderr[-600:])
    # shells/: the collisionless run itself is slow (driver2.py writes run_<name>.pkl, not in the repository);
    # edge_terms.py reads it, so it runs only if the run is there
    import os
    if os.path.exists(os.path.join("shells", "run_seed035.pkl")):
        t = time.time()
        r = subprocess.run([sys.executable, "edge_terms.py", "seed035"], cwd="shells", capture_output=True, text=True)
        print(f"{'ok  ' if r.returncode == 0 else 'FAIL'}  shells/edge_terms.py  ({time.time() - t:.0f} s)")
        if r.returncode: failed.append("shells/edge_terms.py")
    else:
        print("skip  shells/edge_terms.py (needs the shell run shells/run_seed035.pkl; see README)")
    print("all scripts ran" if not failed else "failed: " + ", ".join(failed))
