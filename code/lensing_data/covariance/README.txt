Covariance matrices of the lensing circular speeds of Mistele et al., ApJL 969, L3 (2024), Table 1, provided by
T. Mistele (Max Planck Institute for Extraterrestrial Physics) in December 2026 through an MPCDF DataShare link, on
request for this paper.

Files, one pair per sample and mass bin:
  <sample>-massbin<j>.csv             R_kpc, Vc_kms, Vc_err_stat_kms, Vc_err_syst_kms (radii for H0 = 73, as in the table)
  <sample>-massbin<j>-covariance.csv  covariance matrix of the statistical errors of Vc between radii [(km/s)^2]
Samples: all, LTG, ETG. The early-type files are numbered from the second mass bin (ETG-massbin1 = mass bin 2 of the
table, ..., ETG-massbin3 = mass bin 4); all and LTG follow the table's numbering. The diagonal of each covariance equals
the squared statistical error of the table, and Vc agrees with the table to 0.01 km/s (checked by
../../lensing_stacks.py, which uses C = C_stat + diag(sys^2) between 50 kpc and 1 Mpc after rescaling the radii to H0 = 70).

The files are not part of the public repository; they are available from T. Mistele on request. Place them in this
folder to reproduce the paper's fits. Without them lensing_stacks.read() falls back to the published errors in
quadrature (diagonal), and the chi2 values differ from those in the paper (lensing_stacks_out.txt lists both).
