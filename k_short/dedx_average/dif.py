import os
import numpy as np
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- configuration -------------------------------------------------------
NTUPLE = "/eos/user/s/sjamoldi/k_short/data/data.root"
TREE = "events"
LXY_MAX, VZ_MAX, QT_MIN = 30.0, 100.0, 0.11
P_LO, P_HI = 10.0, 20.0
OUT_DIR = "ks_pair_dp"
blue, pink = (3/255, 171/255, 197/255), (211/255, 41/255, 104/255)
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)

br = ["ks_vx", "ks_vy", "ks_vz", "ks_qt", "ks_trk1_p", "ks_trk2_p",
      "ks_trk1_dEdx_wires_value", "ks_trk2_dEdx_wires_value"]
a = uproot.concatenate(f"{NTUPLE}:{TREE}", br, library="ak")

radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
cand = ((radius < LXY_MAX) & (abs(a["ks_vz"]) < VZ_MAX) & (a["ks_qt"] > QT_MIN)
        & (a["ks_trk1_dEdx_wires_value"] > 0) & (a["ks_trk2_dEdx_wires_value"] > 0))


def flat(name):
    return ak.to_numpy(ak.flatten(a[name][cand], axis=None)).astype(np.float64)


p1, p2 = flat("ks_trk1_p"), flat("ks_trk2_p")

# Each track in the range, with its partner. A candidate with both tracks in the
# range contributes twice (once per track), with opposite signed differences.
p_this = np.concatenate([p1, p2])
p_other = np.concatenate([p2, p1])
m = (p_this >= P_LO) & (p_this < P_HI)
p_this, p_other = p_this[m], p_other[m]

dp = p_other - p_this                       # signed
adp = np.abs(dp)
rel = dp / (0.5 * (p_this + p_other))       # relative to the pair mean
partner_in = (p_other >= P_LO) & (p_other < P_HI)

print(f"Tracks with {P_LO:g} <= p < {P_HI:g} GeV: {len(p_this)}")
print(f"  partner below {P_LO:g} GeV: {np.mean(p_other < P_LO):.3f}, "
      f"in range: {np.mean(partner_in):.3f}, above {P_HI:g} GeV: {np.mean(p_other >= P_HI):.3f}")
for label, sel in (("all partners", np.ones_like(partner_in)), ("partner in range", partner_in)):
    x = adp[sel]
    print(f"{label}: N = {int(sel.sum())}, mean |dp| = {x.mean():.3f} GeV, "
          f"median = {np.median(x):.3f} GeV, "
          f"frac |dp| < 1 GeV = {np.mean(x < 1):.3f}, < 2 GeV = {np.mean(x < 2):.3f}")

# 1) |dp|
fig, ax = plt.subplots(figsize=(7, 5))
bins = np.linspace(0, 20, 81)
ax.hist(adp, bins=bins, histtype="step", lw=2, color=blue, label=f"all partners ({len(adp)})")
ax.hist(adp[partner_in], bins=bins, histtype="step", lw=2, color=pink,
        label=f"partner also in range ({int(partner_in.sum())})")
ax.set_xlabel(r"$|p_{\mathrm{partner}} - p_{\mathrm{track}}|$ [GeV]")
ax.set_ylabel("Tracks")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "abs_dp.png"), dpi=150)
plt.close(fig)

# 2) signed difference and relative difference
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(dp, bins=np.linspace(-20, 20, 81), histtype="step", lw=2, color=blue)
axes[0].set_xlabel(r"$p_{\mathrm{partner}} - p_{\mathrm{track}}$ [GeV]")
axes[1].hist(rel, bins=np.linspace(-2, 2, 81), histtype="step", lw=2, color=pink)
axes[1].set_xlabel(r"$\Delta p / \langle p \rangle$")
for ax in axes:
    ax.set_ylabel("Tracks")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "signed_and_relative_dp.png"), dpi=150)
plt.close(fig)

# 3) |dp| against the track momentum
fig, ax = plt.subplots(figsize=(7, 5))
h = ax.hist2d(p_this, adp, bins=[np.linspace(P_LO, P_HI, 41), np.linspace(0, 20, 41)],
              cmap="viridis", cmin=1)
fig.colorbar(h[3], ax=ax, label="Tracks")
ax.set_xlabel("track p [GeV]")
ax.set_ylabel(r"$|\Delta p|$ [GeV]")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "abs_dp_vs_p.png"), dpi=150)
plt.close(fig)