import os
import numpy as np
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ---- configuration -------------------------------------------------------
NTUPLE_DATA = "/eos/user/s/sjamoldi/k_short/data/data.root"
NTUPLE_MC = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
TREE = "events"
LXY_MAX, VZ_MAX, QT_MIN = 30.0, 100.0, 0.11
MC_REQUIRE_PION = False        # True: |truePdg| == 211 in MC (cannot be done in data)
OUT_DIR = "ks_tpc"
RANGES = [("2 < p < 3 GeV", 2.0, 3.0), ("5 < p < 8 GeV", 5.0, 8.0),
          ("10 < p < 20 GeV", 10.0, 20.0)]
DEDX_RANGE, DEDX_NBINS = (0.5, 2.0), 80
NORMALISE_OVERLAY = True       # unit area in the TPC-hit overlays
blue, pink = (3/255, 171/255, 197/255), (211/255, 41/255, 104/255)
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)


def load(path, truth):
    br = ["ks_vx", "ks_vy", "ks_vz", "ks_qt"]
    for t in ("trk1", "trk2"):
        br += [f"ks_{t}_p", f"ks_{t}_dEdx_wires_value", f"ks_{t}_nTPC"]
        if truth:
            br.append(f"ks_{t}_truePdg")
    a = uproot.concatenate(f"{path}:{TREE}", br, library="ak")
    radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
    cand = (radius < LXY_MAX) & (abs(a["ks_vz"]) < VZ_MAX) & (a["ks_qt"] > QT_MIN)
    out = {k: [] for k in ("p", "dedx", "ntpc")}
    for t in ("trk1", "trk2"):
        sel = cand & (a[f"ks_{t}_dEdx_wires_value"] > 0)
        if truth:
            sel = sel & (abs(a[f"ks_{t}_truePdg"]) == 211)
        for k, n in (("p", "p"), ("dedx", "dEdx_wires_value"), ("ntpc", "nTPC")):
            out[k].append(ak.to_numpy(ak.flatten(a[f"ks_{t}_{n}"][sel], axis=None)).astype(np.float64))
    return {k: np.concatenate(v) for k, v in out.items()}


samples = {"Data": load(NTUPLE_DATA, False), "MC": load(NTUPLE_MC, MC_REQUIRE_PION)}
for name, s in samples.items():
    print(f"{name}: {len(s['p'])} tracks")

nmax = int(max(s["ntpc"].max() for s in samples.values()))
nmin = int(min(s["ntpc"].min() for s in samples.values()))
xbins = np.arange(nmin, nmax + 2) - 0.5
ybins = np.linspace(*DEDX_RANGE, DEDX_NBINS + 1)

# ---- six 2D plots: rows = data/MC, columns = momentum range --------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
for i, (name, s) in enumerate(samples.items()):
    for j, (label, lo, hi) in enumerate(RANGES):
        m = (s["p"] >= lo) & (s["p"] < hi)
        ax = axes[i, j]
        h = ax.hist2d(s["ntpc"][m], s["dedx"][m], bins=[xbins, ybins], norm=LogNorm(), cmin=1, cmap="plasma")
        r = np.corrcoef(s["ntpc"][m], s["dedx"][m])[0, 1] if m.sum() > 2 else np.nan
        ax.set_title(f"{name}, {label} (N = {int(m.sum())}, r = {r:+.3f})", fontsize=10)
        fig.colorbar(h[3], ax=ax)
        if i == 1:
            ax.set_xlabel("TPC hits")
        if j == 0:
            ax.set_ylabel("dE/dx (wires)")
        print(f"{name}, {label}: Pearson r = {r:+.4f}")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "dedx_vs_ntpc.png"), dpi=150)
plt.close(fig)

# ---- three TPC-hit plots: data and MC overlaid per range -----------------
for label, lo, hi in RANGES:
    fig, ax = plt.subplots(figsize=(7, 5))
    for (name, s), colour in zip(samples.items(), (blue, pink)):
        m = (s["p"] >= lo) & (s["p"] < hi)
        ax.hist(s["ntpc"][m], bins=xbins, density=NORMALISE_OVERLAY, histtype="step", lw=2,
                color=colour, label=f"{name} ({int(m.sum())})")
        print(f"{label}, {name}: mean TPC hits = {s['ntpc'][m].mean():.3f}")
    ax.set_xlabel("TPC hits per track")
    ax.set_ylabel("Normalised entries" if NORMALISE_OVERLAY else "Entries")
    ax.set_title(label)
    ax.legend()
    fig.tight_layout()
    tag = f"{lo:g}_{hi:g}"
    fig.savefig(os.path.join(OUT_DIR, f"ntpc_data_vs_mc_{tag}.png"), dpi=150)
    plt.close(fig)