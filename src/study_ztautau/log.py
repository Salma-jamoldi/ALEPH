import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration -------------------------------------------------------
FILE  = "/eos/user/s/sjamoldi/mc_vtx.root"
TREE  = "events"
CHI2, NDF = "tau3_vtx_chi2", "tau3_vtx_ndf"
DIVIDE_BY_NDF = False             # your script used chi2 alone; set True for chi2/ndf
ELECTRON_MODE = "pdg"             # "pdg" (truth) or "flag" (reconstructed)
ELECTRON_COL  = "pfcand3_mc_pdg"  # or "pfcand3_isEl" if ELECTRON_MODE == "flag"

# x axis, in log10 of the plotted variable (bin edges)
XMIN, XMAX, NBINS = -3.0, 5.0, 100
# y axis limits (counts); the logarithmic minimum must be > 0
YMIN_LIN, YMAX_LIN = 0.0, 10000.0
YMIN_LOG, YMAX_LOG = 0.5, 1e5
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
df = df.Filter(f"{CHI2} > 0", "positive_chi2")   # log10 is undefined otherwise

expr = f"(double){CHI2} / (double){NDF}" if DIVIDE_BY_NDF else f"(double){CHI2}"
df = df.Define("vtx_var", expr)
df = df.Define("log10_vtx_var", "std::log10(vtx_var)")

fn = "n_el_pdg" if ELECTRON_MODE == "pdg" else "n_el_flag"
df = df.Define("nel", f"{fn}({ELECTRON_COL})")

categories = [
    ("Two electrons",     "nel == 2", ROOT.kRed + 1),
    ("Not two electrons", "nel != 2", ROOT.kBlue + 1),
]

xlabel = "log_{10}(#chi^{2}/ndf)" if DIVIDE_BY_NDF else "log_{10}(#chi^{2})"
model = ("", f";{xlabel} of 3-track vertex;Entries", NBINS, XMIN, XMAX)
hists = [(l, c, df.Filter(cut).Histo1D(model, "log10_vtx_var")) for l, cut, c in categories]

# Materialise once, so both figures use identical histograms.
resolved = []
for label, colour, h in hists:
    hist = h.GetValue()
    n = int(hist.GetEntries())
    hist.SetLineColor(colour)
    hist.SetLineWidth(2)
    hist.SetStats(False)
    resolved.append((label, n, hist))

def draw(logy, outname):
    canvas = ROOT.TCanvas("c_log" if logy else "c_lin", "", 800, 600)
    canvas.SetLogy(1 if logy else 0)
    leg = ROOT.TLegend(0.58, 0.72, 0.88, 0.88)
    leg.SetBorderSize(0)

    first = resolved[0][2]
    first.SetMinimum(YMIN_LOG if logy else YMIN_LIN)
    first.SetMaximum(YMAX_LOG if logy else YMAX_LIN)

    for i, (label, n, hist) in enumerate(resolved):
        hist.Draw("HIST" if i == 0 else "HIST SAME")
        leg.AddEntry(hist, f"{label} ({n})", "l")
    leg.Draw()
    canvas.SaveAs(outname)

draw(False, "tau3_vtx_log10_linear.png")
draw(True,  "tau3_vtx_log10_log.png")