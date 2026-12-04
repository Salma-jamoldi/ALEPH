import os
import numpy as np
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- configuration -------------------------------------------------------
NTUPLE = "/eos/user/s/sjamoldi/k_short/mc/combined.root"
TREE = "events"
LXY_MAX, VZ_MAX, QT_MIN = 30.0, 100.0, 0.11
OUT_DIR = "ks_regimes_mc"

REGIMES = [            # label, p_low, p_high [GeV], colour
    ("2 < p < 3 GeV",   2.0,  3.0, (3/255, 171/255, 197/255)),
    ("5 < p < 8 GeV",   5.0,  8.0, (211/255, 41/255, 104/255)),
    ("10 < p < 20 GeV", 10.0, 20.0, (109/255, 92/255, 160/255)),
]
# variable: (suffix, axis label, binning, log x)
DEDX_RANGE, DEDX_NBINS = (0.5, 2.0), 100
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)

branches = ["ks_vx", "ks_vy", "ks_vz", "ks_qt"]
for t in ("trk1", "trk2"):
    branches += [f"ks_{t}_p", f"ks_{t}_dEdx_wires_value", f"ks_{t}_nTPC"]
a = uproot.concatenate(f"{NTUPLE}:{TREE}", branches, library="ak")

radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
cand_sel = (radius < LXY_MAX) & (abs(a["ks_vz"]) < VZ_MAX) & (a["ks_qt"] > QT_MIN)


def pooled(name):
    """Both daughters pooled, after the candidate selection and dE/dx > 0."""
    out = []
    for t in ("trk1", "trk2"):
        sel = cand_sel & (a[f"ks_{t}_dEdx_wires_value"] > 0)
        out.append(ak.to_numpy(ak.flatten(a[f"ks_{t}_{name}"][sel], axis=None)).astype(np.float64))
    return np.concatenate(out)


p = pooled("p")
dedx = pooled("dEdx_wires_value")
ntpc = pooled("nTPC")
print(f"Pooled tracks after selection: {len(p)}")

variables = {
    "nTPC": (ntpc, "TPC hits per track",
             np.arange(np.floor(ntpc.min()), np.ceil(ntpc.max()) + 2) - 0.5, False),
    "dEdx": (dedx, "dE/dx (wires)", np.linspace(*DEDX_RANGE, DEDX_NBINS + 1), False),
    "p":    (p, "p [GeV]", np.geomspace(2.0, 20.0, 41), True),
}

for key, (x, xlabel, bins, logx) in variables.items():
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, lo, hi, colour in REGIMES:
        m = (p >= lo) & (p < hi)
        n = int(m.sum())
        if n == 0:
            print(f"{key}, {label}: no tracks")
            continue
        ax.hist(x[m], bins=bins, density=True, histtype="step", lw=2, color=colour,
                label=f"{label} ({n})")
        print(f"{key}, {label}: N = {n}, mean = {x[m].mean():.4f}, std = {x[m].std():.4f}")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalised entries")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"ks_{key}_regimes.png"), dpi=150)
    plt.close(fig)