import ROOT
import math

MASS_GEV = 0.13957
OUTPUT_DIR = "bethe_bloch_dir"

#Define colors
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

def aleph_bethe_bloch(x, par):
    p = x[0]
    m = MASS_GEV
    beta = p / math.sqrt(p*p + m*m)
    betagamma = p/m
    P1, P2, P3, P4, P5 = par[0], par[1], par[2], par[3], par[4]
    return (P1 / beta ** P4) * (P2 - beta ** P4 - math.log(P3 + (1.0 / betagamma) ** P5))

p_min, p_max = 1.0, 24.0
f_truth = ROOT.TF1("f_truth", aleph_bethe_bloch, p_min, p_max, 5)
f_truth.SetParameters(1.00823, 1.82685, 0.38363, 2.89398, 0.38203)
f_truth.SetLineColor(t_pink)
f_truth.SetLineWidth(3)

f_nottruth = ROOT.TF1("f_nottruth", aleph_bethe_bloch, p_min, p_max, 5)
#f_nottruth.SetParameters(0.95715, 1.83580, 0.36040, 2.98137, 0.39686)
f_nottruth.SetParameters(1.03880, 1.54512, 0.34814, 4.86902, 0.54138)
f_nottruth.SetLineColor(t_orange)
f_nottruth.SetLineWidth(3)

canvas = ROOT.TCanvas("c1", " " , 900, 700)
canvas.SetLogx()
canvas.SetLeftMargin(0.12)
frame = canvas.DrawFrame(p_min, 0.8, p_max, 1.6)
frame.SetTitle(" ")
f_truth.Draw("SAME")
f_nottruth.Draw("SAME")
leg = ROOT.TLegend(0.25, 0.65, 0.50, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(f_truth, "MC Truth-matched fit", "L")
#leg.AddEntry(f_nottruth, "Not truth-matched fit", "L")
leg.AddEntry(f_nottruth, "Data fit", "L")
leg.Draw()

canvas.SaveAs("data_vs_mc_bethe.png")
canvas.Close()



