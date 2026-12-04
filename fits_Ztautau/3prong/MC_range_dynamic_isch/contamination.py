import os
import numpy as np
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- configuration -------------------------------------------------------
FIT_DIR = "MC_range_dynamic_isch"               # folder with bin_edges.txt of the flag-based fit
NTUPLE = "/eos/user/s/sjamoldi/new/mc.root"     # same file as the fit script
TREE = "events"
OUT_DIR = "contamination_3prong_flag"
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
purple_tecna = (109/255, 92/255, 160/255)
pink_flora   = (211/255, 41/255, 104/255)
green_layla  = (80/255, 173/255, 73/255)
red_musa     = (148/255, 17/255, 59/255)
blue_bloom   = (3/255, 171/255, 197/255)
rows = np.loadtxt(os.path.join("bin_edges.txt"), ndmin=2)
p_low, p_high, n_fit = rows[:, 0], rows[:, 1], rows[:, 2].astype(int)

branches = ["pfcand3_p", "pfcand3_dEdx_wires_value", "pfcand3_mc_pdg",
            "pfcand3_isChargedHad", "jet3_same_vertex"]
a = uproot.concatenate(f"{NTUPLE}:{TREE}", branches, library="ak")

# Event level: at least one track and every track flagged as a charged hadron
has_tracks = ak.to_numpy(ak.num(a["pfcand3_p"], axis=1) > 0)
all_flagged = ak.to_numpy(ak.all(a["pfcand3_isChargedHad"] == 1, axis=1))
ev_sel = has_tracks & all_flagged
print(f"Events: {len(ev_sel)}, passing the flag selection: {int(ev_sel.sum())}")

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
ax.errorbar(p_mean, 100 * frac, yerr=100 * err, fmt="o", color=green_layla, ms=4)
ax.set_xscale("log")
ax.set_xlabel("p [GeV]")
ax.set_ylabel("Electron contamination [%]")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "electron_contamination.png"), dpi=150)