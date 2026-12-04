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
REGIMES = [
    ("2 < p < 3 GeV",   2.0,  3.0, (3/255, 171/255, 197/255)),
    ("5 < p < 8 GeV",   5.0,  8.0, (211/255, 41/255, 104/255)),
    ("10 < p < 20 GeV", 10.0, 20.0, (109/255, 92/255, 160/255)),
]
NBINS = 200
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)

branches = ["ks_vx", "ks_vy", "ks_vz", "ks_qt"]
for t in ("trk1", "trk2"):
    branches += [f"ks_{t}_p", f"ks_{t}_dEdx_wires_value", f"ks_{t}_costheta", f"ks_{t}_phi"]
a = uproot.concatenate(f"{NTUPLE}:{TREE}", branches, library="ak")

c1, c2 = a["ks_trk1_costheta"], a["ks_trk2_costheta"]
s1, s2 = np.sqrt(1.0 - c1**2), np.sqrt(1.0 - c2**2)
cos_open = c1 * c2 + s1 * s2 * np.cos(a["ks_trk1_phi"] - a["ks_trk2_phi"])

radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
cand_sel = (radius < LXY_MAX) & (abs(a["ks_vz"]) < VZ_MAX) & (a["ks_qt"] > QT_MIN)

# Each daughter enters the regime given by its own momentum, as in the other plots
c_all, p_all = [], []
for t in ("trk1", "trk2"):
    sel = cand_sel & (a[f"ks_{t}_dEdx_wires_value"] > 0)
    c_all.append(ak.to_numpy(ak.flatten(cos_open[sel], axis=None)).astype(np.float64))
    p_all.append(ak.to_numpy(ak.flatten(a[f"ks_{t}_p"][sel], axis=None)).astype(np.float64))
c, p = np.concatenate(c_all), np.concatenate(p_all)

fig, ax = plt.subplots(figsize=(7, 5))
bins = np.linspace(max(c.min(), 0.92), min(c.max(), 1.0), NBINS + 1)
for label, lo, hi, colour in REGIMES:
    m = (p >= lo) & (p < hi)
    if m.sum() == 0:
        continue
    ax.hist(c[m], bins=bins, density=True, histtype="step", lw=2, color=colour,
            label=f"{label} ({int(m.sum())})")
    print(f"{label}: N = {int(m.sum())}, mean cos = {c[m].mean():.4f}")
ax.set_xlabel(r"$\cos\theta_{\pi\pi}$")
ax.set_ylabel("Normalised entries")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ks_cosangle_regimes.png"), dpi=150)