import numpy as np
import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration -------------------------------------------------------
FILE  = "/eos/user/s/sjamoldi/mc_vtx.root"
TREE  = "events"
CHI2, NDF = "tau3_vtx_chi2", "tau3_vtx_ndf"
DIVIDE_BY_NDF = False             # False: cut on chi2; True: cut on chi2/ndf
ELECTRON_MODE = "pdg"             # "pdg" (truth) or "flag" (reconstructed)
ELECTRON_COL  = "pfcand3_mc_pdg"  # or "pfcand3_isEl" if ELECTRON_MODE == "flag"
SIGNAL = "not2"                   # "not2": nel != 2 ; "zero": nel == 0
N_THRESHOLDS = 2000
OUT = "tau3_vtx_roc.png"
# ---------------------------------------------------------------------------

ROOT.gInterpreter.Declare(r'''
#include <cstdlib>
#include "ROOT/RVec.hxx"

template <typename T>
int n_el_pdg(const ROOT::VecOps::RVec<T>& pdg) {
  int n = 0;
  for (auto v : pdg) if (std::abs(static_cast<int>(v)) == 11) ++n;
  return n;
}

template <typename T>
int n_el_flag(const ROOT::VecOps::RVec<T>& flag) {
  int n = 0;
  for (auto v : flag) if (v) ++n;
  return n;
}
''')

df = ROOT.RDataFrame(TREE, FILE)
df = df.Filter(f"{NDF} > 0", "valid_ndf")
df = df.Filter("tau3_vtx_converged == 1", "converged")
expr = f"(double){CHI2} / (double){NDF}" if DIVIDE_BY_NDF else f"(double){CHI2}"
df = df.Define("vtx_var", expr)
fn = "n_el_pdg" if ELECTRON_MODE == "pdg" else "n_el_flag"
df = df.Define("nel", f"{fn}({ELECTRON_COL})")

arr = df.AsNumpy(["vtx_var", "nel"])
x, nel = arr["vtx_var"].astype(float), arr["nel"].astype(int)

sig = x[(nel != 2) if SIGNAL == "not2" else (nel == 0)]
bkg = x[nel == 2]
if len(sig) == 0 or len(bkg) == 0:
    raise RuntimeError(f"Empty class: signal {len(sig)}, background {len(bkg)}.")

# Threshold scan: keep events with variable <= c
thr = np.unique(np.quantile(x, np.linspace(0.0, 1.0, N_THRESHOLDS)))
s_sorted, b_sorted = np.sort(sig), np.sort(bkg)
eps_s = np.searchsorted(s_sorted, thr, side="right") / len(sig)
eps_b = np.searchsorted(b_sorted, thr, side="right") / len(bkg)
rej_b = 1.0 - eps_b

# Figures of merit
youden = eps_s - eps_b                                   # maximises eps_S + rejection_B
S, B = eps_s * len(sig), eps_b * len(bkg)                # yields as present in the sample
with np.errstate(divide="ignore", invalid="ignore"):
    signif = np.where(S + B > 0, S / np.sqrt(S + B), 0.0)

i_j, i_z = np.argmax(youden), np.argmax(signif)

# Area under the ROC curve
order = np.argsort(eps_s)
auc = np.trapz(rej_b[order], eps_s[order])

print(f"N(signal) = {len(sig)}, N(background) = {len(bkg)}, AUC = {auc:.3f}")
print(f"Youden J     : cut = {thr[i_j]:.4g}, eps_S = {eps_s[i_j]:.3f}, rejection_B = {rej_b[i_j]:.3f}")
print(f"S/sqrt(S+B)  : cut = {thr[i_z]:.4g}, eps_S = {eps_s[i_z]:.3f}, rejection_B = {rej_b[i_z]:.3f}")

# ---- plotting ------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(eps_s, rej_b, color="black", label=f"ROC (AUC = {auc:.3f})")
ax1.plot([0, 1], [1, 0], "--", color="grey", label="No discrimination")
ax1.plot(eps_s[i_j], rej_b[i_j], "o", color="tab:red", label=f"Youden: $c$ = {thr[i_j]:.3g}")
ax1.plot(eps_s[i_z], rej_b[i_z], "s", color="tab:blue", label=f"$S/\\sqrt{{S+B}}$: $c$ = {thr[i_z]:.3g}")
ax1.set_xlabel("Signal efficiency")
ax1.set_ylabel("Background rejection")
ax1.set_xlim(0, 1.02); ax1.set_ylim(0, 1.02)
ax1.legend(loc="lower left")

lab = r"$\chi^2/\mathrm{ndf}$" if DIVIDE_BY_NDF else r"$\chi^2$"
ax2.plot(thr, eps_s, label="Signal efficiency", color="tab:green")
ax2.plot(thr, rej_b, label="Background rejection", color="tab:orange")
ax2.set_xlabel(f"Cut value on {lab} (keep below)")
ax2.set_ylabel("Efficiency")
ax2.set_xscale("log")
ax2.axvline(thr[i_j], color="tab:red", ls="--")
ax2.axvline(thr[i_z], color="tab:blue", ls=":")
ax3 = ax2.twinx()
ax3.plot(thr, signif, color="tab:blue", alpha=0.6, label=r"$S/\sqrt{S+B}$")
ax3.set_ylabel(r"$S/\sqrt{S+B}$")
h2, l2 = ax2.get_legend_handles_labels()
h3, l3 = ax3.get_legend_handles_labels()
ax2.legend(h2 + h3, l2 + l3, loc="center right")

fig.tight_layout()
fig.savefig(OUT, dpi=150)