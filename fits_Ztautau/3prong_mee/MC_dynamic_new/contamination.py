import os
import numpy as np
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- configuration -------------------------------------------------------
FIT_DIR = "MC_dynamic_new"                      # folder with bin_edges.txt of the 3-prong fit
NTUPLE = "/eos/user/s/sjamoldi/new/mc_try1.root"     # same file as the fit script
TREE = "events"
CUT_HIGH_CHI2, CUT_LOW_CHI2 = 0.139, 0.142      # m_ll cuts, approach 1
OUT_DIR = "contamination_3prong"
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
purple_tecna = (109/255, 92/255, 160/255)
pink_flora   = (211/255, 41/255, 104/255)
green_layla  = (80/255, 173/255, 73/255)
red_musa     = (148/255, 17/255, 59/255)
blue_bloom   = (3/255, 171/255, 197/255)

rows = np.loadtxt(os.path.join("bin_edges.txt"), ndmin=2)
p_low, p_high, n_fit = rows[:, 0], rows[:, 1], rows[:, 2].astype(int)

branches = ["pfcand3_p", "pfcand3_dEdx_wires_value", "pfcand3_mc_pdg", "jet3_same_vertex",
            "tau3_pair_charge", "tau3_pair_converged", "tau3_pair_mee", "tau3_pair_chi2"]
a = uproot.concatenate(f"{NTUPLE}:{TREE}", branches, library="ak")


def veto_mask(a):
    """Exactly two opposite-sign converged pairs; m_ll(lower chi2) > CUT_LOW_CHI2
    and m_ll(higher chi2) > CUT_HIGH_CHI2 (as pass_split in the fit script)."""
    m = (a["tau3_pair_charge"] == 0) & (a["tau3_pair_converged"] == 1)
    n_sel = ak.to_numpy(ak.sum(m, axis=1))
    mee = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_mee"][m], np.float64), 2, axis=1, clip=True), np.nan))
    chi = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_chi2"][m], np.float64), 2, axis=1, clip=True), np.nan))
    first_low = chi[:, 0] <= chi[:, 1]
    mll_low = np.where(first_low, mee[:, 0], mee[:, 1])
    mll_high = np.where(first_low, mee[:, 1], mee[:, 0])
    return (n_sel == 2) & (mll_low > CUT_LOW_CHI2) & (mll_high > CUT_HIGH_CHI2)


ev_sel = ak.to_numpy(ak.num(a["pfcand3_p"], axis=1) > 0) & veto_mask(a)
print(f"Events: {len(ev_sel)}, passing the final selection: {int(ev_sel.sum())}")

# Broadcast the per-jet flag to the tracks, and keep tracks with dE/dx > 0 as in the fit
same_vtx = ak.broadcast_arrays(a["pfcand3_p"], a["jet3_same_vertex"])[1]
trk_sel = ev_sel & (a["pfcand3_dEdx_wires_value"] > 0)

p = ak.to_numpy(ak.flatten(a["pfcand3_p"][trk_sel], axis=None)).astype(np.float64)
apdg = np.abs(ak.to_numpy(ak.flatten(a["pfcand3_mc_pdg"][trk_sel], axis=None))).astype(int)
sv = ak.to_numpy(ak.flatten(same_vtx[trk_sel], axis=None)).astype(int)

is_el = apdg == 11
is_pi = apdg == 211
is_fit_pi = is_pi & (sv == 1)        # the sample that entered the dE/dx fit

n_tot = np.zeros(len(p_low), dtype=int)
n_el = np.zeros(len(p_low), dtype=int)
n_pi = np.zeros(len(p_low), dtype=int)
n_fitpi = np.zeros(len(p_low), dtype=int)
p_mean = np.zeros(len(p_low))
for i, (lo, hi) in enumerate(zip(p_low, p_high)):
    m = (p >= lo) & (p < hi)
    n_tot[i] = m.sum()
    n_el[i] = (m & is_el).sum()
    n_pi[i] = (m & is_pi).sum()
    n_fitpi[i] = (m & is_fit_pi).sum()
    p_mean[i] = p[m].mean() if m.any() else 0.5 * (lo + hi)

frac = np.divide(n_el, n_tot, out=np.zeros(len(p_low)), where=n_tot > 0)
err = np.sqrt(frac * (1.0 - frac) / np.maximum(n_tot, 1))     # binomial uncertainty

print(f"Bins: {len(p_low)}; bins where the fit pion count differs from bin_edges.txt: "
      f"{int(np.sum(n_fitpi != n_fit))}")
print(f"Overall: {n_el.sum()} electrons / {n_tot.sum()} tracks = {100 * n_el.sum() / n_tot.sum():.3f} %")
print(f"{'p_low':>8} {'p_high':>8} {'N':>9} {'N_e':>8} {'N_pi':>9} {'e frac [%]':>11} {'err [%]':>8}")
with open(os.path.join(OUT_DIR, "electron_contamination.txt"), "w") as f:
    f.write("# p_low p_high N N_electron N_pion fraction_percent error_percent\n")
    for i in range(len(p_low)):
        print(f"{p_low[i]:8.3f} {p_high[i]:8.3f} {n_tot[i]:9d} {n_el[i]:8d} {n_pi[i]:9d} "
              f"{100 * frac[i]:11.3f} {100 * err[i]:8.3f}")
        f.write(f"{p_low[i]:.6f} {p_high[i]:.6f} {n_tot[i]} {n_el[i]} {n_pi[i]} "
                f"{100 * frac[i]:.4f} {100 * err[i]:.4f}\n")

fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar(p_mean, 100 * frac, yerr=100 * err, fmt="o", color=pink_flora, ms=4)
ax.set_xscale("log")
ax.set_xlabel("p [GeV]")
ax.set_ylabel("Electron contamination [%]")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "electron_contamination.png"), dpi=150)