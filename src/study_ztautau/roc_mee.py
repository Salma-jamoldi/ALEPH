import numpy as np
import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration -------------------------------------------------------
FILE = "/eos/user/s/sjamoldi/new/mc_try1.root"
TREE = "events"
MODE = "pair"                      # "pair": one entry per pair; "jet": minimum m_ee per jet
N_THRESHOLDS = 2000
OUT = f"tau3_mee_roc_{MODE}.png"
# ---------------------------------------------------------------------------

df = ROOT.RDataFrame(TREE, FILE)
df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")

# Same selection as the fits: exactly two opposite-sign converged pairs
df = df.Filter("ROOT::VecOps::Sum(m_charge) == 2", "two_selected_pairs")

df = df.Define("m_ee",
               "m_charge && ROOT::VecOps::abs(tau3_pair_mc_pdg_a) == 11 "
               "&& ROOT::VecOps::abs(tau3_pair_mc_pdg_b) == 11")

if MODE == "pair":
    df = df.Define("x_sig", "tau3_pair_mee[m_charge && !m_ee]")
    df = df.Define("x_bkg", "tau3_pair_mee[m_ee]")
    arr = df.AsNumpy(["x_sig", "x_bkg"])
    sig = np.concatenate([np.asarray(v, dtype=float) for v in arr["x_sig"]])
    bkg = np.concatenate([np.asarray(v, dtype=float) for v in arr["x_bkg"]])
else:
    df = df.Define("x", "ROOT::VecOps::Min(tau3_pair_mee[m_charge])")
    df = df.Define("has_ee", "ROOT::VecOps::Sum(m_ee) > 0")
    arr = df.AsNumpy(["x", "has_ee"])
    x_all, flag = arr["x"].astype(float), arr["has_ee"].astype(bool)
    sig, bkg = x_all[~flag], x_all[flag]

if len(sig) == 0 or len(bkg) == 0:
    raise RuntimeError(f"Empty class: signal {len(sig)}, background {len(bkg)}.")# Threshold scan: keep entries with m_ee > c

x_all = np.concatenate([sig, bkg])
thr = np.unique(np.quantile(x_all, np.linspace(0.0, 1.0, N_THRESHOLDS)))
s_sorted, b_sorted = np.sort(sig), np.sort(bkg)
eps_s = 1.0 - np.searchsorted(s_sorted, thr, side="right") / len(sig)   # true positive rate
eps_b = 1.0 - np.searchsorted(b_sorted, thr, side="right") / len(bkg)   # false positive rate

youden = eps_s - eps_b
i_j = np.argmax(youden)
i_eq = np.argmin(np.abs((1.0 - eps_s) - eps_b))      # equal-error point

order = np.argsort(eps_b)
trapz = getattr(np, "trapezoid", None) or np.trapz
auc = trapz(eps_s[order], eps_b[order])

unit = "pairs" if MODE == "pair" else "jets"
print(f"N(signal) = {len(sig)} {unit}, N(background) = {len(bkg)} {unit}, AUC = {auc:.3f}")
print(f"Youden J   : cut m_ee > {thr[i_j]:.4g} GeV, eps_S = {eps_s[i_j]:.3f}, "
      f"eps_B = {eps_b[i_j]:.3f}, J = {youden[i_j]:.3f}")
print(f"Equal error: cut m_ee > {thr[i_eq]:.4g} GeV, eps_S = {eps_s[i_eq]:.3f}, eps_B = {eps_b[i_eq]:.3f}")

# ---- plotting ------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(eps_b, eps_s, color="black", label=f"ROC (AUC = {auc:.3f})")
ax1.plot([0, 1], [0, 1], "--", color="grey", label="No discrimination")
ax1.plot(eps_b[i_j], eps_s[i_j], "o", color="tab:red", label=f"Youden: $m_{{ee}} > {thr[i_j]:.3g}$ GeV")
ax1.set_xlabel("False positive rate (background efficiency)")
ax1.set_ylabel("True positive rate (signal efficiency)")
ax1.set_xlim(0, 1.02); ax1.set_ylim(0, 1.02)
ax1.legend(loc="lower right")

pos = thr > 0
ax2.plot(thr[pos], eps_s[pos], color="tab:green", label="Signal efficiency")
ax2.plot(thr[pos], eps_b[pos], color="tab:orange", label="Background efficiency")
ax2.axvline(thr[i_j], color="tab:red", ls="--", label="Youden optimum")
ax2.axvline(thr[i_eq], color="grey", ls=":", label="Equal error")
ax2.set_xscale("log")
ax2.set_xlabel(r"Cut value $c$ on $m_{ee}$ [GeV] (keep above)")
ax2.set_ylabel("Efficiency (fraction kept)")
ax2.legend(loc="center right")

fig.tight_layout()
fig.savefig(OUT, dpi=150)