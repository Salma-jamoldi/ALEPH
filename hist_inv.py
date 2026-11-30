#!/usr/bin/env python
"""
Overlay data and MC tau_charged_mass distributions from stage1_Ztautau ntuples.
"""

import ROOT

ROOT.gROOT.SetBatch(True)

DATA_PATH = "/eos/user/s/sjamoldi/stage1_Ztautau/data2/1994.root"
MC_PATH = "/eos/user/s/sjamoldi/stage1_Ztautau/E/MC.root"
TREE_NAME = "events"
"""
DATA_PATH = "/eos/user/s/sjamoldi/k_short/data/data.root"
MC_PATH = "/eos/user/s/sjamoldi/k_short/mc/combined.root"
TREE_NAME = "events"
"""
BRANCH = "tau_charged_mass"

NBINS, MASS_LO, MASS_HI = 100, 0.2, 2.2  # GeV, adjust range as needed


def make_histo(path, label):
    df = ROOT.RDataFrame(TREE_NAME, path)
    h = df.Histo1D((f"h_{label}", label, NBINS, MASS_LO, MASS_HI), BRANCH)
    return h.GetValue()


def main():
    h_data = make_histo(DATA_PATH, "Data")
    h_mc = make_histo(MC_PATH, "MC")
    pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
    h_data.SetMarkerStyle(20)
    h_data.SetMarkerColor(ROOT.kBlack)
    h_data.SetLineColor(ROOT.kBlack)

    h_mc.SetLineColor(pink_flora)
    h_mc.SetFillColorAlpha(pink_flora, 0.3)
    h_mc.SetStats(0)

    # Normalise MC to the data yield for shape comparison
    if h_mc.Integral() > 0:
        h_mc.Scale(h_data.Integral() / h_mc.Integral())

    canvas = ROOT.TCanvas("c", "c", 800, 600)
    h_mc.SetTitle(";m(#pi#pi#pi) [GeV/c^{2}];Candidates")
    h_mc.Draw("HIST")
    h_data.SetStats(0)
    h_data.Draw("E1 SAME")

    legend = ROOT.TLegend(0.65, 0.75, 0.88, 0.88)
    legend.AddEntry(h_data, "Data", "lep")
    legend.AddEntry(h_mc, "MC (scaled)", "f")
    legend.SetBorderSize(0)
    legend.Draw()

    canvas.SaveAs("tau_charged_mass_overlay.png")

if __name__ == "__main__":
    main()

