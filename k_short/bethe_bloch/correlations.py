import os
import numpy as np
import pandas as pd
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- configuration -------------------------------------------------------
NTUPLE_DATA = "/eos/user/s/sjamoldi/k_short/data/data.root"
NTUPLE_MC = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
TREE = "events"
LXY_MAX, VZ_MAX, QT_MIN = 30.0, 100.0, 0.11
MC_REQUIRE_PION = False          # True: |truePdg| == 211 in MC
METHOD = "pearson"               # "pearson" or "spearman"
CMAP = "RdBu_r"                  # diverging map, centred on zero
OUT_DIR = "ks_tpc"
RANGES = [("2 < p < 3 GeV", 2.0, 3.0), ("5 < p < 8 GeV", 5.0, 8.0),
          ("10 < p < 20 GeV", 10.0, 20.0)]
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
NAMES = ["nTPC", "dE/dx", "p", r"cos$\theta_{\pi\pi}$"]


def load(path, truth):
    br = ["ks_vx", "ks_vy", "ks_vz", "ks_qt"]
    for t in ("trk1", "trk2"):
        br += [f"ks_{t}_p", f"ks_{t}_dEdx_wires_value", f"ks_{t}_nTPC",
               f"ks_{t}_costheta", f"ks_{t}_phi"]
        if truth:
            br.append(f"ks_{t}_truePdg")
    a = uproot.concatenate(f"{path}:{TREE}", br, library="ak")

    c1, c2 = a["ks_trk1_costheta"], a["ks_trk2_costheta"]
    cos_open = (c1 * c2 + np.sqrt(1 - c1**2) * np.sqrt(1 - c2**2)
                * np.cos(a["ks_trk1_phi"] - a["ks_trk2_phi"]))

    radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
    cand = (radius < LXY_MAX) & (abs(a["ks_vz"]) < VZ_MAX) & (a["ks_qt"] > QT_MIN)

    cols = {n: [] for n in NAMES}
    for t in ("trk1", "trk2"):
        sel = cand & (a[f"ks_{t}_dEdx_wires_value"] > 0)
        if truth:
            sel = sel & (abs(a[f"ks_{t}_truePdg"]) == 211)
        for n, arr in zip(NAMES, (a[f"ks_{t}_nTPC"], a[f"ks_{t}_dEdx_wires_value"],
                                  a[f"ks_{t}_p"], cos_open)):
            cols[n].append(ak.to_numpy(ak.flatten(arr[sel], axis=None)).astype(np.float64))
    return pd.DataFrame({n: np.concatenate(v) for n, v in cols.items()})


samples = {"Data": load(NTUPLE_DATA, False), "MC": load(NTUPLE_MC, MC_REQUIRE_PION)}

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for i, (name, df) in enumerate(samples.items()):
    for j, (label, lo, hi) in enumerate(RANGES):
        sub = df[(df["p"] >= lo) & (df["p"] < hi)]
        corr = sub.corr(method=METHOD).values
        ax = axes[i, j]
        im = ax.imshow(corr, cmap=CMAP, vmin=-1, vmax=1)
        ax.set_xticks(range(len(NAMES)))
        ax.set_yticks(range(len(NAMES)))
        ax.set_xticklabels(NAMES, rotation=45, ha="right")
        ax.set_yticklabels(NAMES)
        for a_ in range(len(NAMES)):
            for b_ in range(len(NAMES)):
                ax.text(b_, a_, f"{corr[a_, b_]:+.2f}", ha="center", va="center",
                        color="white" if abs(corr[a_, b_]) > 0.6 else "black", fontsize=9)
        ax.set_title(f"{name}, {label} (N = {len(sub)})", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, label=f"{METHOD.capitalize()} r")
        print(f"\n{name}, {label}:\n{sub.corr(method=METHOD).round(3)}")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, f"correlation_matrices_{METHOD}.png"), dpi=150)