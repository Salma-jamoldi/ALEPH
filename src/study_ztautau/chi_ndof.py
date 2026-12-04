import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration (adjust to your ntuple) -------------------------------
FILE  = "/eos/user/s/sjamoldi/mc_vtx.root"
TREE  = "events"
CHI2, NDF = "tau3_vtx_chi2", "tau3_vtx_ndf"
ELECTRON_MODE = "pdg"             # "pdg" (truth) or "flag" (reconstructed)
ELECTRON_COL  = "pfcand3_mc_pdg"  # or "pfcand3_isEl" if ELECTRON_MODE == "flag"
XMAX  = 20.0
NBINS = 50
NORMALISE = True                  # unit area, so shapes compare despite different yields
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
df = df.Filter("tau3_vtx_converged==1")
df = df.Define("vtx_chi2_ndf", f"(double){CHI2}")
#df = df.Filter("vtx_chi2_ndf<2")
fn = "n_el_pdg" if ELECTRON_MODE == "pdg" else "n_el_flag"
df = df.Define("nel", f"{fn}({ELECTRON_COL})")

categories = [
    ("Two electrons", "nel == 2", ROOT.kRed + 1),
    ("Not two electrons", "nel != 2", ROOT.kBlue + 1),
]

model = ("", ";#chi^{2}/ndf of 3-track vertex;" + ("Normalised entries" if NORMALISE else "Entries"),
         NBINS, 0.0, XMAX)
hists = [(l, c, df.Filter(cut).Histo1D(model, "vtx_chi2_ndf")) for l, cut, c in categories]

# Materialise once, so both figures use identical histograms.
resolved = []
for label, colour, h in hists:
    hist = h.GetValue()
    n = int(hist.GetEntries())
    """
    if NORMALISE and hist.Integral() > 0:
        hist.Scale(1.0 / hist.Integral())
    """
    hist.SetLineColor(colour)
    hist.SetLineWidth(2)
    hist.SetStats(False)
    resolved.append((label, n, hist))

def draw(logy, outname):
    canvas = ROOT.TCanvas("c_log" if logy else "c_lin", "", 800, 600)
    canvas.SetLogy(1 if logy else 0)
    leg = ROOT.TLegend(0.58, 0.72, 0.88, 0.88)
    leg.SetBorderSize(0)

    nonempty = [h for _, _, h in resolved if h.Integral() > 0]
    if not nonempty:
        raise RuntimeError("All histograms are empty: check the electron column and selection.")
    ymax = max(h.GetMaximum() for h in nonempty)

    first = resolved[0][2]
    if logy:
        ymin = min(h.GetMinimum(0.0) for h in nonempty)   # smallest strictly positive content
        first.SetMinimum(1)
        first.SetMaximum(ymax * 5.0)
    else:
        first.SetMinimum(0.0)
        first.SetMaximum(ymax * 1.2)

    for i, (label, n, hist) in enumerate(resolved):
        hist.Draw("HIST" if i == 0 else "HIST SAME")
        leg.AddEntry(hist, f"{label} ({n})", "l")
    leg.Draw()
    canvas.SaveAs(outname)

draw(False, "tau3_vtx_chi2ndf_cut_no.png")
draw(True,  "tau3_vtx_chi2ndf_log.png")