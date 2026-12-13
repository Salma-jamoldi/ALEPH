import os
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
PICKS = ["lowest", "highest"]   # tau3_pair_chi2 choice among the selected pairs
OUTDIR = "plots"                # folder for the PNGs, created if missing
N_THRESHOLDS = 2000

# name: (expression, label, keep entries "above" or "below" the cut)
VARIABLES = {
    "pair_mee":    ("tau3_pair_mee", r"$m_{ee}$ [GeV]", "above"),
    "pair_qt":     ("tau3_pair_qt",  r"$q_{T}$ [GeV]",        "above"),
    "pair_radius": ("pair_radius",   "Pair radius [cm]",      "below"),
}
# ---------------------------------------------------------------------------

purple_tecna = (109/255, 92/255, 160/255)
pink_flora   = (211/255, 41/255, 104/255)
green_layla  = (80/255, 173/255, 73/255)
red_musa     = (148/255, 17/255, 59/255)
blue_bloom   = (3/255, 171/255, 197/255)

ROOT.gInterpreter.Declare(r'''
#include "ROOT/RVec.hxx"

template <typename TM, typename TC>
int best_pair(const ROOT::VecOps::RVec<TM>& mask,
              const ROOT::VecOps::RVec<TC>& chi2,
              bool lowest) {
  int best = -1;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (!mask[i]) continue;
    if (best < 0 || (lowest ? chi2[i] < chi2[best] : chi2[i] > chi2[best])) best = (int)i;
  }
  return best;
}
''')

df = ROOT.RDataFrame(TREE, FILE)
df = df.Define("pair_radius",
               "ROOT::VecOps::sqrt(tau3_pair_x*tau3_pair_x + tau3_pair_y*tau3_pair_y)")
df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")
df = df.Define("m_ee",
               "m_charge && ROOT::VecOps::abs(tau3_pair_mc_pdg_a) == 11 "
               "&& ROOT::VecOps::abs(tau3_pair_mc_pdg_b) == 11")
df = df.Filter("ROOT::VecOps::Sum(m_charge) == 2", "two_selected_pairs")

# Book both picks before reading any result, so the file is only read once
booked = {}
for pick in PICKS:
    lowest = "true" if pick == "lowest" else "false"
    df_pick = df.Define("best", f"best_pair(m_charge, tau3_pair_chi2, {lowest})")
    df_pick = df_pick.Filter("best >= 0", "has_selected_pair")
    df_pick = df_pick.Define("sel_is_ee", "(int)m_ee[best]")

    cols = ["sel_is_ee"]
    for key, (expr, _, _) in VARIABLES.items():
        df_pick = df_pick.Define(f"{key}_sel", f"(double)({expr})[best]")
        cols.append(f"{key}_sel")

    booked[pick] = df_pick.AsNumpy(cols, lazy=True)

os.makedirs(OUTDIR, exist_ok=True)

trapz = getattr(np, "trapezoid", None) or np.trapz


def roc(x, is_bkg, direction):
    sig, bkg = x[~is_bkg], x[is_bkg]
    if len(sig) == 0 or len(bkg) == 0:
        raise RuntimeError(f"Empty class: signal {len(sig)}, background {len(bkg)}.")
    thr = np.unique(np.quantile(x, np.linspace(0.0, 1.0, N_THRESHOLDS)))
    s_sorted, b_sorted = np.sort(sig), np.sort(bkg)
    f_s = np.searchsorted(s_sorted, thr, side="right") / len(sig)    # fraction with x <= c
    f_b = np.searchsorted(b_sorted, thr, side="right") / len(bkg)
    if direction == "above":
        eps_s, eps_b = 1.0 - f_s, 1.0 - f_b
    else:
        eps_s, eps_b = f_s, f_b
    order = np.argsort(eps_b)
    auc = trapz(eps_s[order], eps_b[order])
    return thr, eps_s, eps_b, auc


for pick in PICKS:
    arr = booked[pick].GetValue()
    is_ee = arr["sel_is_ee"].astype(bool)
    print(f"\n=== {pick} chi2 pair ===")
    print(f"Jets: {len(is_ee)}, signal (not ee) = {np.sum(~is_ee)}, background (ee) = {np.sum(is_ee)}")

    results = {}
    for key, (_, label, direction) in VARIABLES.items():
        x = arr[f"{key}_sel"]
        thr, eps_s, eps_b, auc = roc(x, is_ee, direction)
        J = eps_s - eps_b
        i_j = np.argmax(J)
        i_eq = np.argmin(np.abs((1.0 - eps_s) - eps_b))
        sign = ">" if direction == "above" else "<"
        print(f"{key}: AUC = {auc:.3f}")
        print(f"  Youden     : keep {sign} {thr[i_j]:.4g}, eps_S = {eps_s[i_j]:.3f}, "
              f"eps_B = {eps_b[i_j]:.3f}, J = {J[i_j]:.3f}")
        print(f"  Equal error: keep {sign} {thr[i_eq]:.4g}, eps_S = {eps_s[i_eq]:.3f}, eps_B = {eps_b[i_eq]:.3f}")
        results[key] = (thr, eps_s, eps_b, auc, i_j, i_eq)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"{pick.capitalize()} $\\chi^2$ pair")
        ax1.plot(eps_b, eps_s, color=purple_tecna, label=f"ROC (AUC = {auc:.3f})")
        ax1.plot([0, 1], [0, 1], "--", color="grey", label="No discrimination")
        ax1.plot(eps_b[i_j], eps_s[i_j], "o", color=red_musa,
                 label=f"Youden: {sign} {thr[i_j]:.3g}")
        ax1.set_xlabel("False positive rate (background efficiency)")
        ax1.set_ylabel("True positive rate (signal efficiency)")
        ax1.set_xlim(0, 1.02); ax1.set_ylim(0, 1.02)
        ax1.legend(loc="lower right")

        ax2.plot(thr, eps_s, color=green_layla, label="Signal efficiency")
        ax2.plot(thr, eps_b, color=pink_flora, label="Background efficiency")
        ax2.axvline(thr[i_j], color= blue_bloom, ls="--", label="Youden optimum")
        #ax2.axvline(thr[i_eq], color="grey", ls=":", label="Equal error")
        if np.all(thr > 0):
            ax2.set_xscale("log")
        ax2.set_xlabel(f"Cut value on {label} (keep {direction})")
        ax2.set_ylabel("Efficiency (fraction kept)")
        ax2.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(OUTDIR, f"roc_{key}_{pick}chi2.png"), dpi=150)
        plt.close(fig)

    colors = [blue_bloom, pink_flora, green_layla]
    # Overlay of the three ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title(f"{pick.capitalize()} $\\chi^2$ pair")
    for (key, (thr, eps_s, eps_b, auc, i_j, _)), color in zip(results.items(), colors):
        ax.plot(eps_b, eps_s, label=f"{key} (AUC = {auc:.3f})", color=color)
        ax.plot(eps_b[i_j], eps_s[i_j], "o", color=color)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate (background efficiency)")
    ax.set_ylabel("True positive rate (signal efficiency)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, f"roc_overlay_{pick}chi2.png"), dpi=150)
    plt.close(fig)