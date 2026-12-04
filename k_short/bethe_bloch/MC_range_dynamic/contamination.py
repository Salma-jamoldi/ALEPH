import os
import numpy as np
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- configuration -------------------------------------------------------
FIT_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/MC_range_dynamic"
NTUPLE = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
TREE = "events"
LXY_MAX, VZ_MAX, QT_MIN = 30.0, 100.0, 0.11
OUT_DIR = "contamination"
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)

purple_tecna = (109/255, 92/255, 160/255)
pink_flora   = (211/255, 41/255, 104/255)
green_layla  = (80/255, 173/255, 73/255)
red_musa     = (148/255, 17/255, 59/255)
blue_bloom   = (3/255, 171/255, 197/255)

# Bins and the candidate counts the fit script recorded for them
rows = np.loadtxt(os.path.join(FIT_DIR, "bin_edges.txt"), ndmin=2)
p_low, p_high, n_fit = rows[:, 0], rows[:, 1], rows[:, 2].astype(int)

branches = ["ks_trk1_p", "ks_trk2_p", "ks_trk1_truePdg", "ks_trk2_truePdg",
            "ks_trk1_dEdx_wires_value", "ks_trk2_dEdx_wires_value",
            "ks_vx", "ks_vy", "ks_vz", "ks_qt"]
a = uproot.concatenate(f"{NTUPLE}:{TREE}", branches, library="ak")

radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
cand_sel = (radius < LXY_MAX) & (abs(a["ks_vz"]) < VZ_MAX) & (a["ks_qt"] > QT_MIN)

p_list, pdg_list = [], []
for t in ("trk1", "trk2"):
    sel = cand_sel & (a[f"ks_{t}_dEdx_wires_value"] > 0)      # same candidates as the fit
    p_list.append(ak.to_numpy(ak.flatten(a[f"ks_{t}_p"][sel], axis=None)).astype(np.float64))
    pdg_list.append(ak.to_numpy(ak.flatten(a[f"ks_{t}_truePdg"][sel], axis=None)))
p = np.concatenate(p_list)
apdg = np.abs(np.concatenate(pdg_list)).astype(int)

is_el = apdg == 11
is_pi = apdg == 211

n_tot = np.zeros(len(p_low), dtype=int)
n_el = np.zeros(len(p_low), dtype=int)
n_pi = np.zeros(len(p_low), dtype=int)
p_mean = np.zeros(len(p_low))
for i, (lo, hi) in enumerate(zip(p_low, p_high)):
    m = (p >= lo) & (p < hi)
    n_tot[i] = m.sum()
    n_el[i] = (m & is_el).sum()
    n_pi[i] = (m & is_pi).sum()
    p_mean[i] = p[m].mean() if m.any() else 0.5 * (lo + hi)

frac = np.divide(n_el, n_tot, out=np.zeros(len(p_low)), where=n_tot > 0)
err = np.sqrt(frac * (1.0 - frac) / np.maximum(n_tot, 1))     # binomial uncertainty

mismatch = np.sum(n_tot != n_fit)
print(f"Bins: {len(p_low)}; bins whose count differs from bin_edges.txt: {mismatch}")
print(f"Overall: {n_el.sum()} electrons / {n_tot.sum()} candidates = {100 * n_el.sum() / n_tot.sum():.3f} %")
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