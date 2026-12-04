import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration -------------------------------------------------------
FILE = "/eos/user/s/sjamoldi/new/mc_try.root"
TREE = "events"

# Track-level branches of the three-prong jet (CHECK these names with GetColumnNames)
TRK_PX, TRK_PY, TRK_PZ = "pfcand3_px", "pfcand3_py", "pfcand3_pz"
TRK_PDG = "pfcand3_mc_pdg"

CUT_HIGH_CHI2 = 0.139      # approach 1: m_ll cut on the pair with the highest chi2
CUT_LOW_CHI2  = 0.142      # approach 1: m_ll cut on the pair with the lowest chi2
CUT_OVERALL   = 0.139      # approach 2: m_ll cut on every selected pair

NBINS, PMIN, PMAX = 50, 0.0, 30.0       # momentum range [GeV]
LOGY = False
YMAX = None                             # e.g. 5000 to fix the y axis, None for automatic
# ---------------------------------------------------------------------------

ROOT.gInterpreter.Declare(r'''
#include "ROOT/RVec.hxx"

// Approach 1: split the selected pairs into lowest and highest chi2, cut each separately.
template <typename TM, typename TV, typename TC>
bool pass_split(const ROOT::VecOps::RVec<TM>& mask,
                const ROOT::VecOps::RVec<TV>& mll,
                const ROOT::VecOps::RVec<TC>& chi2,
                double cut_high, double cut_low) {
  int lo = -1, hi = -1;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (!mask[i]) continue;
    if (lo < 0 || chi2[i] < chi2[lo]) lo = (int)i;
    if (hi < 0 || chi2[i] > chi2[hi]) hi = (int)i;
  }
  if (lo < 0) return false;
  if (!(mll[lo] > cut_low)) return false;
  if (hi != lo && !(mll[hi] > cut_high)) return false;
  return true;
}

// Approach 2: every selected pair must pass one common cut.
template <typename TM, typename TV>
bool pass_overall(const ROOT::VecOps::RVec<TM>& mask,
                  const ROOT::VecOps::RVec<TV>& mll,
                  double cut) {
  bool any = false;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (!mask[i]) continue;
    any = true;
    if (!(mll[i] > cut)) return false;
  }
  return any;
}
''')

df = ROOT.RDataFrame(TREE, FILE)

# Common baseline: opposite-sign, converged pairs; at least one per jet
df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")
df = df.Filter("Sum(m_charge) > 0", "has_selected_pair")

df = df.Define("pass1",
               f"pass_split(m_charge, tau3_pair_mee, tau3_pair_chi2, {CUT_HIGH_CHI2}, {CUT_LOW_CHI2})")
df = df.Define("pass2", f"pass_overall(m_charge, tau3_pair_mee, {CUT_OVERALL})")

# Track momentum and truth species (one entry per track)
df = df.Define("trk_p", f"ROOT::VecOps::sqrt({TRK_PX}*{TRK_PX} + {TRK_PY}*{TRK_PY} + {TRK_PZ}*{TRK_PZ})")
df = df.Define("trk_is_el", f"ROOT::VecOps::abs({TRK_PDG}) == 11")
df = df.Define("trk_is_pi", f"ROOT::VecOps::abs({TRK_PDG}) == 211")
df = df.Define("p_el", "trk_p[trk_is_el]")
df = df.Define("p_pi", "trk_p[trk_is_pi]")

approaches = [
    (f"Approach 1: split by #chi^{{2}} (high > {CUT_HIGH_CHI2}, low > {CUT_LOW_CHI2})", "pass1"),
    (f"Approach 2: overall m_{{#ell#ell}} > {CUT_OVERALL}", "pass2"),
]
species = [
    ("Electrons", "p_el", ROOT.kRed + 1),
    ("Pions",     "p_pi", ROOT.kBlue + 1),
]

# Book everything before reading, so there is a single event loop
booked = {}
njets = {}
for ia, (_, flag) in enumerate(approaches):
    sub = df.Filter(flag)
    njets[ia] = sub.Count()
    for label, col, _ in species:
        model = (f"h_{ia}_{col}", ";Track momentum p [GeV];Tracks", NBINS, PMIN, PMAX)
        booked[(ia, col)] = sub.Histo1D(model, col)
njets_base = df.Count()

canvas = ROOT.TCanvas("c", "", 1500, 600)
canvas.Divide(2, 1)
keep = []

# Common y range for both panels
hists = {k: v.GetValue() for k, v in booked.items()}
ymax = YMAX if YMAX is not None else 1.25 * max(h.GetMaximum() for h in hists.values())

for ia, (title, _) in enumerate(approaches):
    pad = canvas.cd(ia + 1)
    pad.SetLogy(1 if LOGY else 0)
    leg = ROOT.TLegend(0.45, 0.68, 0.89, 0.88)
    leg.SetBorderSize(0)
    leg.SetHeader(f"{title}  [{int(njets[ia].GetValue())} jets]", "C")

    for i, (label, col, colour) in enumerate(species):
        h = hists[(ia, col)]
        h.SetLineColor(colour)
        h.SetLineWidth(2)
        h.SetStats(False)
        h.SetTitle("")
        if i == 0:
            h.SetMinimum(0.5 if LOGY else 0.0)
            h.SetMaximum(ymax * (5.0 if LOGY else 1.0))
        n = int(h.Integral(0, h.GetNbinsX() + 1))      # whole range, including under/overflow
        leg.AddEntry(h, f"{label} ({n})", "l")
        h.Draw("HIST" if i == 0 else "HIST SAME")
    leg.Draw()
    keep.append((leg,))

canvas.SaveAs("momentum_comparison.png")

print(f"Baseline jets: {int(njets_base.GetValue())}")
for ia, (title, _) in enumerate(approaches):
    ne = int(hists[(ia, 'p_el')].Integral(0, NBINS + 1))
    npi = int(hists[(ia, 'p_pi')].Integral(0, NBINS + 1))
    print(f"Approach {ia + 1}: jets = {int(njets[ia].GetValue())}, electrons = {ne}, pions = {npi}")