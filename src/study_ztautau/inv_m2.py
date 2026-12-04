import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration (adjust to your ntuple) -------------------------------
FILE  = "/eos/user/s/sjamoldi/mc_nohadron.root"
TREE  = "events"
E, PX, PY, PZ = "pfcand3_e", "pfcand3_px", "pfcand3_py", "pfcand3_pz"
ELECTRON_MODE = "pdg"             # "pdg" (truth) or "flag" (reconstructed)
ELECTRON_COL  = "pfcand3_mc_pdg"  # or "pfcand3_isEl" if ELECTRON_MODE == "flag"
# ---------------------------------------------------------------------------

ROOT.gInterpreter.Declare(r'''
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include "ROOT/RVec.hxx"

// Invariant mass from the stored constituent energies and momenta.
float three_body_mass_e(const ROOT::VecOps::RVec<float>& e,
                        const ROOT::VecOps::RVec<float>& px,
                        const ROOT::VecOps::RVec<float>& py,
                        const ROOT::VecOps::RVec<float>& pz) {
  if (e.size() != 3) return -1.f;
  float E  = ROOT::VecOps::Sum(e);
  float sx = ROOT::VecOps::Sum(px);
  float sy = ROOT::VecOps::Sum(py);
  float sz = ROOT::VecOps::Sum(pz);
  return std::sqrt(std::max(E*E - sx*sx - sy*sy - sz*sz, 0.f));
}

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
df = df.Define("j3_mass", f"three_body_mass_e({E}, {PX}, {PY}, {PZ})")
df = df.Filter("j3_mass > 0", "three_constituents")
fn = "n_el_pdg" if ELECTRON_MODE == "pdg" else "n_el_flag"
df = df.Define("j3_nel", f"{fn}({ELECTRON_COL})")

categories = [
    ("No electrons",    "j3_nel == 0", ROOT.kBlue + 1),
    ("One electron", "j3_nel == 1", ROOT.kRed + 1),
    ("Two electrons",   "j3_nel == 2", ROOT.kGreen + 2),
]

model = ("", ";m(3 tracks) from stored E [GeV];Normalised entries", 60, 0.0, 2.0)
hists = [(l, c, df.Filter(cut).Histo1D(model, "j3_mass")) for l, cut, c in categories]

canvas = ROOT.TCanvas("c", "", 800, 600)
leg = ROOT.TLegend(0.60, 0.70, 0.88, 0.88)
leg.SetBorderSize(0)

keep = []
for i, (label, colour, h) in enumerate(hists):
    hist = h.GetValue()
    n = hist.GetEntries()
    hist.SetLineColor(colour)
    hist.SetLineWidth(2)
    hist.SetStats(False)
    hist.Draw("HIST" if i == 0 else "HIST SAME")
    leg.AddEntry(hist, f"{label} ({int(n)})", "l")
    keep.append(hist)

leg.Draw()
canvas.SaveAs("j3_mass_stored_energy_by_electron_multiplicity.png")