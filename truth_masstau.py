"""
Quantify and visualise how extra neutral constituents (photons/pi0
fragments not vetoed since the jet_nTotal==jet_nCharged cut was dropped)
pull truth_tau3pi_mass below the tau pole.

Base selection (kept fixed throughout): truth_tau3pi_mass < 4,
jet3_same_vertex == 1, and exactly 3 truth-matched pions among the
constituents (n_j3_true_pions == 3) - i.e. the "3 real pions are
present" requirement is always satisfied; what varies is whether extra
neutral constituents also sit in the jet.

Produces:
  1. A printed table: fraction of (pion-complete) events with 0, 1, 2,
     3+ extra non-pion constituents.
  2. An overlay of truth_tau3pi_mass for "no extra neutrals" vs "has
     extra neutrals".
  3. A 2D histogram / profile of truth_tau3pi_mass vs the fraction of
     jet momentum carried by the extra (non-pion) constituents, showing
     the mass deficit scaling with how much momentum/energy is missing
     from the sum (pfcand3_p used as an energy proxy since pfcand3_e
     isn't available; photons are massless anyway, so E~p there).

Run with the ROOT Python interpreter (PyROOT), e.g. on lxplus:

    python3 truth_tau3pi_mass_neutral_study.py
"""

import ROOT
import numpy as np
ROOT.gROOT.SetBatch(True)

INFILE = "/eos/user/s/sjamoldi/stage1_Ztautau/E/MC.root"
TREE_NAME = "events"

df = ROOT.RDataFrame(TREE_NAME, INFILE)

# --- per-event quantities -------------------------------------------------
df = df.Define("n_j3_constituents", "pfcand3_mc_pdg.size()")
df = df.Define("is_true_pion",      "abs(pfcand3_mc_pdg) == 211")
df = df.Define("n_j3_true_pions",   "Sum(is_true_pion)")
df = df.Define("n_extra",           "n_j3_constituents - n_j3_true_pions")

# Fraction of the jet's momentum carried by the extra, non-pion
# constituents - used as a proxy for "missing energy" (pfcand3_e isn't
# available; for photons E~p anyway, and pions are ultra-relativistic
# here, so p is a reasonable stand-in for E).
df = df.Define("p_total",  "Sum(pfcand3_p)")
df = df.Define("p_extra",  "Sum(pfcand3_p[!is_true_pion])")
df = df.Define("frac_extra_p",
                "p_total > 0 ? p_extra / p_total : -1.0")

# Base selection: pion-complete tau candidates, mass window, vertex cut.
# n_extra is deliberately NOT cut on here - that's the thing we're
# studying the effect of.
base = (
    df.Filter("truth_tau3pi_mass < 4", "mass_range")
      .Filter("jet3_same_vertex == 1", "same_vertex")
      .Filter("n_j3_true_pions == 3",  "three_true_pions")
)

df = df.Filter("jet3_same_vertex == 1", "same_vertex").Filter("n_j3_true_pions == 3",  "three_true_pions")

report = df.Report()
report.Print()

# --- 1. quantify: how many events have extra neutrals, and how many ------
n_total = base.Count().GetValue()
counts_by_extra = {}
for n in range(0, 4):
    cond = f"n_extra == {n}" if n < 3 else "n_extra >= 3"
    counts_by_extra[n] = base.Filter(cond).Count().GetValue()

print(f"\nPion-complete events (base selection): {n_total}")
print("Breakdown by number of extra (non-pion) constituents:")
for n, c in counts_by_extra.items():
    label = f"{n}" if n < 3 else f"{n}+"
    frac = 100.0 * c / n_total if n_total else 0.0
    print(f"  n_extra = {label:>2}: {c:8d}  ({frac:5.2f} %)")

n_with_neutrals = n_total - counts_by_extra[0]
print(f"\nFraction of pion-complete events with >=1 extra neutral: "
      f"{100.0 * n_with_neutrals / n_total:.2f} %"
      if n_total else "no events")

# --- 2. overlay: mass shape, no-extra vs has-extra ------------------------
h_pure = base.Filter("n_extra == 0").Histo1D(
    ("h_pure",
     "truth_tau3pi_mass: no extra neutrals vs has extra neutrals;"
     "truth_tau3pi_mass [GeV];Entries",
     100, 0, 2.7),
    "truth_tau3pi_mass",
)
h_extra = base.Filter("n_extra == 1").Histo1D(
    ("h_extra", "", 100, 0, 2.7),
    "truth_tau3pi_mass",
)
h_extra1 = base.Filter("n_extra == 2").Histo1D(
    ("h_extra", "", 100, 0, 2.7),
    "truth_tau3pi_mass",
)
h_extra2 = base.Filter("n_extra >= 3").Histo1D(
    ("h_extra", "", 100, 0, 2.7),
    "truth_tau3pi_mass",
)

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora = ROOT.TColor.GetColor(211, 41, 104)
green_layla = ROOT.TColor.GetColor(80, 173, 73)
red_musa = ROOT.TColor.GetColor(148, 17, 59)
blue_bloom = ROOT.TColor.GetColor(3, 171, 197)
orange_stella = ROOT.TColor.GetColor(215, 83, 25)

t_pink = ROOT.TColor.GetColorTransparent(pink_flora, 0.65)
t_purple = ROOT.TColor.GetColorTransparent(purple_tecna, 0.65)
t_red = ROOT.TColor.GetColorTransparent(red_musa, 0.80)
t_blue = ROOT.TColor.GetColorTransparent(blue_bloom, 0.80)
t_orange = ROOT.TColor.GetColorTransparent(orange_stella, 0.80)
t_green= ROOT.TColor.GetColorTransparent(green_layla,0.80)

h_pure_v = h_pure.GetValue()
h_extra_v = h_extra.GetValue()
h_extra_v1 = h_extra1.GetValue()
h_extra_v2 = h_extra2.GetValue()

h_pure_v.SetLineColor(t_pink)
h_pure_v.SetLineWidth(2)
h_extra_v.SetLineColor(t_purple)
h_extra_v.SetLineWidth(2)
h_extra_v1.SetLineColor(t_red)
h_extra_v1.SetLineWidth(2)
h_extra_v2.SetLineColor(t_orange)
h_extra_v2.SetLineWidth(2)


c1 = ROOT.TCanvas("c1", "", 900, 700)
c1.SetLeftMargin(0.15) 
h_pure_v.Draw("HIST")
h_extra_v.Draw("HIST SAME")
h_extra_v1.Draw("HIST SAME")
h_extra_v2.Draw("HIST SAME")

h_pure_v.SetMaximum(1.2 * max(h_pure_v.GetMaximum(), h_extra_v.GetMaximum()))

leg = ROOT.TLegend(0.25, 0.75, 0.5, 0.88)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(h_pure_v, "n_extra = 0 (pure 3#pi)", "L")
leg.AddEntry(h_extra_v, "n_extra = 1", "L")
leg.AddEntry(h_extra_v1, "n_extra = 2", "L")
leg.AddEntry(h_extra_v2, "n_extra = +3", "L")
leg.Draw()

c1.SaveAs("truth_tau3pi_mass_neutral_overlay.png")

# --- 3. correlation: mass vs fraction of momentum carried by the extra ---
h2 = base.Filter("n_extra >= 1").Histo2D(
    ("h2",
     "truth_tau3pi_mass vs missing-momentum fraction (n_extra #geq 1);"
     "fraction of jet momentum in extra constituents;truth_tau3pi_mass [GeV]",
     50, 0.0, 1.0, 100, -1.5, 2.7),
    "frac_extra_p", "truth_tau3pi_mass",
)

c2 = ROOT.TCanvas("c2", "", 900, 700)
c2.SetRightMargin(0.13)
h2.Draw("COLZ")
c2.SaveAs("truth_tau3pi_mass_vs_neutral_momentum_fraction.png")

print("\nPlots saved:")
print("  truth_tau3pi_mass_neutral_overlay.png")
print("  truth_tau3pi_mass_vs_neutral_momentum_fraction.png")
# ---------------------------------------------------------------------
# 4. What ARE the extra constituents, broken down separately by HOW
#    MANY extra constituents the event has? (n_extra == 1, == 2, >= 3)
#    This checks whether n_extra==2 really is pi0->gamma gamma pairs
#    (should be ~100% photons), vs n_extra==1 (asymmetric/split showers,
#    or something else entirely), vs n_extra>=3 (rarer decays or noise).
# ---------------------------------------------------------------------
df_extra = base.Define("extra_pdg", "pfcand3_mc_pdg[!is_true_pion]")
df = df.Define("n_gamma3",      "Sum(pfcand3_isGamma)")
df = df.Define("n_neutralHad3", "Sum(pfcand3_isNeutralHad)")
df = df.Define("n_extra3",      "n_gamma3 + n_neutralHad3")
import numpy as np
import matplotlib.pyplot as plt
import ROOT

# ------------------------------------------------------------------
# Pull the needed columns out as numpy arrays
# ------------------------------------------------------------------
data = df.AsNumpy(["n_gamma3", "n_neutralHad3", "n_extra3"])

n_gamma = np.asarray(data["n_gamma3"])
n_nhad  = np.asarray(data["n_neutralHad3"])
n_extra = np.asarray(data["n_extra3"])

print(f"Total events: {len(n_extra)}")

# ------------------------------------------------------------------
# Text summary per category
# ------------------------------------------------------------------
def summarize(label, mask):
    tot = int(mask.sum())
    print(f"\n--- {label}: {tot} events ---")
    if tot == 0:
        print("  (none)")
        return
    g = n_gamma[mask]
    h = n_nhad[mask]
    print(f"  photons:         mean={g.mean():.3f}, total={int(g.sum())}")
    print(f"  neutral hadrons: mean={h.mean():.3f}, total={int(h.sum())}")
    frac_gamma_only = float(np.mean((g > 0) & (h == 0))) * 100
    frac_nhad_only  = float(np.mean((h > 0) & (g == 0))) * 100
    frac_both       = float(np.mean((h > 0) & (g > 0))) * 100
    print(f"  photon-only events:  {frac_gamma_only:5.2f} %")
    print(f"  neutral-had-only:    {frac_nhad_only:5.2f} %")
    print(f"  both present:        {frac_both:5.2f} %")

categories = {
    "n_extra == 1": (n_extra == 1),
    "n_extra == 2": (n_extra == 2),
    "n_extra >= 3": (n_extra >= 3),
}

for label, mask in categories.items():
    summarize(label, mask)

# ------------------------------------------------------------------
# Bar plot: total photon vs neutral-hadron counts, per category
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
colors = ["gold", "gray"]

for ax, (label, mask) in zip(axes, categories.items()):
    counts = [int(n_gamma[mask].sum()), int(n_nhad[mask].sum())]
    ax.bar(["gamma", "neutral had"], counts, color=colors)
    ax.set_yscale("log")
    ax.set_title(label)
    ax.set_ylabel("Total constituent count")

fig.tight_layout()
fig.savefig("extra_constituents_by_type.png")
print("\nPlot saved: extra_constituents_by_type.png")

# ------------------------------------------------------------------
# Optional: ROOT-style histograms of n_gamma3 / n_neutralHad3
# per category, using RDataFrame's own Histo1D (avoids numpy entirely)
# ------------------------------------------------------------------
hists_gamma = {}
hists_nhad = {}

for label, cond in {
    "n_extra == 1": "n_extra3 == 1",
    "n_extra == 2": "n_extra3 == 2",
    "n_extra >= 3": "n_extra3 >= 3",
}.items():
    safe = label.replace(" ", "").replace("==", "eq").replace(">=", "geq")
    hg = df.Filter(cond).Histo1D(
        (f"h_gamma_{safe}", f"n_gamma3, {label};n_gamma;Entries", 10, -0.5, 9.5),
        "n_gamma3",
    )
    hn = df.Filter(cond).Histo1D(
        (f"h_nhad_{safe}", f"n_neutralHad3, {label};n_neutralHad;Entries", 10, -0.5, 9.5),
        "n_neutralHad3",
    )
    hists_gamma[label] = hg.GetValue()
    hists_nhad[label] = hn.GetValue()

c3 = ROOT.TCanvas("c3", "", 1200, 800)
c3.Divide(3, 2)
root_colors = [ROOT.kBlue + 2, ROOT.kRed + 1, ROOT.kGreen + 2]

for i, (label, h) in enumerate(hists_gamma.items(), start=1):
    c3.cd(i)
    ROOT.gPad.SetLogy()
    h.SetLineColor(root_colors[i - 1])
    h.Draw("HIST")

for i, (label, h) in enumerate(hists_nhad.items(), start=4):
    c3.cd(i)
    ROOT.gPad.SetLogy()
    h.SetLineColor(root_colors[i - 4])
    h.Draw("HIST")

c3.SaveAs("extra_constituents_gamma_vs_nhad.png")
print("Plot saved: extra_constituents_gamma_vs_nhad.png")