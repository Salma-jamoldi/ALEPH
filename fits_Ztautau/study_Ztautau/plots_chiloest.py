import os
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration -------------------------------------------------------
FILE = "/eos/user/s/sjamoldi/new/mc_try1.root"
TREE = "events"
OUTDIR = "plots"          # folder for the PNGs, created if missing
NORMALISE = False
LOGY = False
PICKS = ["lowest", "highest"]   # tau3_pair_chi2 choice among the selected pairs

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora = ROOT.TColor.GetColor(211, 41, 104)
green_layla = ROOT.TColor.GetColor(80, 173, 73)
red_musa = ROOT.TColor.GetColor(148, 17, 59)
blue_bloom = ROOT.TColor.GetColor(3, 171, 197)
t_pink = ROOT.TColor.GetColorTransparent(pink_flora, 0.65)
t_purple = ROOT.TColor.GetColorTransparent(purple_tecna, 0.65)
t_red = ROOT.TColor.GetColorTransparent(red_musa, 0.80)
t_blue = ROOT.TColor.GetColorTransparent(blue_bloom, 0.80)

# name: (expression, axis title, nbins, xmin, xmax)
VARIABLES = {
    "pair_mee":    ("tau3_pair_mee", "m_{ee} [GeV]",  60, 0.0, 0.9),
    "pair_qt":     ("tau3_pair_qt",  "q_{T} [GeV]",         60, 0.0, 0.7),
    "pair_radius": ("pair_radius",   "Pair radius [cm]",    60, 0.0, 40.0),
}
YLIMS = {}   # optional, e.g. {"pair_mee": (0.5, 1e4)}
# ---------------------------------------------------------------------------

ROOT.gInterpreter.Declare(r'''
#include "ROOT/RVec.hxx"

// Index (into the full vector) of the selected pair with the lowest or highest chi2.
// Returns -1 if no pair is selected.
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

# Per-pair masks (one entry per pair)
df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")
df = df.Define("m_ee",
               "m_charge && ROOT::VecOps::abs(tau3_pair_mc_pdg_a) == 11 "
               "&& ROOT::VecOps::abs(tau3_pair_mc_pdg_b) == 11")

# Same selection as the fits: exactly two opposite-sign converged pairs
df = df.Filter("ROOT::VecOps::Sum(m_charge) == 2", "two_selected_pairs")

categories = [
    ("Electron pair (truth)", "sel_is_ee",  "ee",    pink_flora),
    ("Not an electron pair",  "!sel_is_ee", "notee", green_layla),
]

# ---- book everything first, so the file is only read once ----------------
booked = {}
for pick in PICKS:
    # One pair per jet. Each pick is its own branch of the dataframe,
    # so the same column names can be reused.
    lowest = "true" if pick == "lowest" else "false"
    df_pick = df.Define("best", f"best_pair(m_charge, tau3_pair_chi2, {lowest})")
    df_pick = df_pick.Filter("best >= 0", "has_selected_pair")
    df_pick = df_pick.Define("sel_is_ee", "(bool)m_ee[best]")

    # Scalar per-jet columns, read at the selected index
    for key, (expr, *_rest) in VARIABLES.items():
        df_pick = df_pick.Define(f"{key}_sel", f"({expr})[best]")

    filtered = {tag: df_pick.Filter(cut) for _, cut, tag, _ in categories}

    for key, (expr, title, nb, lo, hi) in VARIABLES.items():
        booked[pick, key] = []
        for label, cut, tag, colour in categories:
            model = (f"h_{key}_{tag}_{pick}",
                     f";{title};{'Normalised entries' if NORMALISE else 'Pairs'}", nb, lo, hi)
            booked[pick, key].append((label, colour, filtered[tag].Histo1D(model, f"{key}_sel")))

# ---- draw ----------------------------------------------------------------
os.makedirs(OUTDIR, exist_ok=True)
keep = []
for pick in PICKS:
    for key in VARIABLES:
        canvas = ROOT.TCanvas(f"c_{key}_{pick}", "", 800, 600)
        canvas.SetLogy(1 if LOGY else 0)
        canvas.SetLeftMargin(0.14)
        leg = ROOT.TLegend(0.18, 0.79, 0.45, 0.89)
        leg.SetBorderSize(0)

        hs = []
        for label, colour, rptr in booked[pick, key]:
            h = rptr.GetValue()
            n = int(h.GetEntries())
            if NORMALISE and h.Integral() > 0:
                h.Scale(1.0 / h.Integral())
            h.SetLineColor(colour)
            h.SetLineWidth(2)
            h.SetStats(False)
            hs.append((label, n, h))

        first = hs[0][2]
        if key in YLIMS:
            first.SetMinimum(YLIMS[key][0])
            first.SetMaximum(YLIMS[key][1])
        else:
            ymax = max(h.GetMaximum() for _, _, h in hs)
            if LOGY:
                ymin = min((h.GetMinimum(0.0) for _, _, h in hs if h.Integral() > 0), default=0.5)
                first.SetMinimum(max(ymin * 0.5, 1e-6))
                first.SetMaximum(ymax * 5.0)
            else:
                first.SetMinimum(0.0)
                first.SetMaximum(ymax * 1.2)

        for i, (label, n, h) in enumerate(hs):
            h.Draw("HIST" if i == 0 else "HIST SAME")
            leg.AddEntry(h, f"{label} ({n})", "l")
        leg.Draw()
        canvas.SaveAs(os.path.join(OUTDIR, f"{key}_{pick}chi2.png"))
        keep.append((canvas, leg, hs))