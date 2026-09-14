"""
PID flag performance vs momentum, restricted to the 3-prong hemisphere
branch pfcand3_isChargedHad.

For this flag and its associated truth species (charged hadrons, from
pfcand3_mc_pdg), computes, in bins of momentum:

  - efficiency(p)  = P(F fires | true species == S)      "selection power"
  - rejection(p)   = 1 - P(F fires | true species != S)  "rejection power"

Since pfcand3_* branches are already sliced to the selected 3-prong jet
(pfcand_*[j3]), this automatically restricts the study to events
surviving your full selection chain (2jets, 1p3p_topology,
3prong_hadronic, IP_cuts, TPC_hits, per_track_energy, total_energy).

Requires MC (pfcand3_mc_pdg only exists when doData is False in your
treemaker). Run with the ROOT Python interpreter (PyROOT) available on
lxplus, e.g.:

    python3 pid_flag_efficiency_vs_p.py

Adjust INFILE, TREE_NAME, P_BINS, and the SPECIES sentinel handling
below to match your ntuple.
"""

import ROOT
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

# ----------------------------------------------------------------------
# Configuration - edit these for your setup
# ----------------------------------------------------------------------
INFILE = "/eos/user/s/sjamoldi/stage1_Ztautau/E/MC.root"
TREE_NAME = "events"
# Fine binning 0-2 GeV (0.1 GeV steps), coarser 2-25 GeV (1 GeV steps)
P_BINS = np.concatenate([
    np.arange(0.0, 2.0, 0.1),
    np.arange(2.0, 25.0 + 1.0, 1.0),
])

# Truth PDG codes defining each species. abs() is taken so charge doesn't
# matter. Unmatched candidates should carry a sentinel PDG (commonly 0)
# from your MC-truth-matching helper; adjust UNMATCHED_PDG if different.
UNMATCHED_PDG = 0
SPECIES = {
    "isChargedHad": {211, 321, 2212},   # pi+/-, K+/-, p/pbar
}

# ----------------------------------------------------------------------
# pfcand3_* branches are RVec<T> per event (already sliced to the j3
# hemisphere) - a plain AsNumpy + concatenate flattens across events,
# no custom C++ flattening helper needed here.
# ----------------------------------------------------------------------
df = ROOT.RDataFrame(TREE_NAME, INFILE)

cols = ["pfcand3_p", "pfcand3_mc_pdg", "pfcand3_isChargedHad"]
data = df.AsNumpy(cols)

p            = np.concatenate(data["pfcand3_p"])
pdg          = np.concatenate(data["pfcand3_mc_pdg"]).astype(int)
isChargedHad = np.concatenate(data["pfcand3_isChargedHad"]).astype(bool)

FLAGS = {"isChargedHad": isChargedHad}

# Only consider truth-matched candidates for both efficiency and
# rejection, so an unmatched candidate never silently pads either
# numerator or denominator.
matched = np.abs(pdg) != UNMATCHED_PDG


def clopper_pearson(k, n, cl=0.68):
    """68% CL Clopper-Pearson interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    lo = beta.ppf((1 - cl) / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - (1 - cl) / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def rate_vs_p(fires, denom_mask, p, bins):
    """Binomial rate of `fires` within `denom_mask`, binned in p, with
    68% CL Clopper-Pearson errors."""
    centres, rates, err_lo, err_hi = [], [], [], []
    for i in range(len(bins) - 1):
        sel = denom_mask & (p >= bins[i]) & (p < bins[i + 1])
        n = int(sel.sum())
        if n == 0:
            continue
        k = int((sel & fires).sum())
        rate = k / n
        lo, hi = clopper_pearson(k, n)
        centres.append(0.5 * (bins[i] + bins[i + 1]))
        rates.append(rate)
        err_lo.append(rate - lo)
        err_hi.append(hi - rate)
    return (np.array(centres), np.array(rates),
            np.array(err_lo), np.array(err_hi))


# ----------------------------------------------------------------------
# Compute and plot
# ----------------------------------------------------------------------
fig, (ax_eff, ax_rej) = plt.subplots(1, 2, figsize=(12, 5))

for flag_name, flag_mask in FLAGS.items():
    signal_pdgs = SPECIES[flag_name]
    is_signal = matched & np.isin(np.abs(pdg), list(signal_pdgs))
    is_background = matched & ~is_signal

    # Efficiency: of true signal candidates, fraction the flag catches.
    c, eff, elo, ehi = rate_vs_p(flag_mask, is_signal, p, P_BINS)
    ax_eff.errorbar(c, eff, yerr=[elo, ehi], marker="o", capsize=3,
                     label=flag_name)

    # Rejection: of true background candidates, fraction correctly
    # NOT flagged, i.e. 1 - mistag rate. Errors propagate unchanged
    # (rejection = 1 - rate, so the CP interval just flips).
    c2, mistag, mlo, mhi = rate_vs_p(flag_mask, is_background, p, P_BINS)
    rej = 1 - mistag
    ax_rej.errorbar(c2, rej, yerr=[mhi, mlo], marker="s", capsize=3,
                     label=flag_name)

ax_eff.set_xlabel("Momentum [GeV]")
ax_eff.set_ylabel("Selection efficiency")
ax_eff.set_ylim(0, 1.05)
ax_eff.legend()
ax_eff.set_title("Efficiency: P(flag | true species), j3 hemisphere")

ax_rej.set_xlabel("Momentum [GeV]")
ax_rej.set_ylabel("Rejection (1 - mistag rate)")
ax_rej.set_ylim(0, 1.05)
ax_rej.legend()
ax_rej.set_title("Rejection: 1 - P(flag | true other species), j3 hemisphere")

plt.tight_layout()
plt.savefig("pid_flag_efficiency_vs_p.png", dpi=150)
print("Saved pid_flag_efficiency_vs_p.png")