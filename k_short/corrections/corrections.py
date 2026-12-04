import os
import numpy as np
import uproot
import awkward as ak
import ROOT

ROOT.gROOT.SetBatch(True)

MASS_GEV = 0.13957
OUTPUT_DIR = "dedx_dist_ks_data_vs_mc"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
DATA_PATH = "/eos/user/s/sjamoldi/k_short/data/data.root"
MC_PATH   = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"   # as in the K_S dynamic fit
TREE_NAME = "events"

# K_S selection (same as the K_S dynamic fit)
KS_LXY_MAX, KS_VZ_MAX, KS_QT_MIN = 30.0, 100.0, 0.11

p_range_fine = np.arange(1.0, 2.0, 0.5)
p_range_coarse = np.arange(2.0, 24.0 + 1.0 / 2.0, 1.0)
p_edges = np.round(np.concatenate([p_range_fine, p_range_coarse]), 2)

N_HIST_BINS = 40
DEDX_LO, DEDX_HI = 0.8, 2.0

pink_flora    = ROOT.TColor.GetColor(211, 41, 104)
purple_tecna  = ROOT.TColor.GetColor(109, 92, 160)
green_layla   = ROOT.TColor.GetColor(80, 173, 73)
orange_stella = ROOT.TColor.GetColor(3, 171, 197)

# --------------------------------------------------------------------------
# Bethe-Bloch parameters (P2..P5), central values
# --------------------------------------------------------------------------
mc_params   = np.array([1.85497, 0.36440, 1.96573, 0.35489])  # K_S pions, truth-matched MC
data_params = np.array([1.86416, 0.36027, 1.76784, 0.35364])  # K_S pions, data


def bethe_bloch_np(p, P2, P3, P4, P5):
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    return (1 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def bb_weight(p):
    """Per-candidate weight: BB(data) / BB(MC) at the candidate's own momentum."""
    return bethe_bloch_np(p, *data_params) / bethe_bloch_np(p, *mc_params)


# --------------------------------------------------------------------------
# K_S pion loader: both daughters pooled
# --------------------------------------------------------------------------
def load_ks_pions(path, is_mc):
    branches = ["ks_trk1_p", "ks_trk2_p",
                "ks_trk1_dEdx_wires_value", "ks_trk2_dEdx_wires_value",
                "ks_vx", "ks_vy", "ks_vz", "ks_qt"]
    if is_mc:
        branches += ["ks_trk1_truePdg", "ks_trk2_truePdg"]
    a = uproot.concatenate(f"{path}:{TREE_NAME}", branches, library="ak")

    radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
    cand = (radius < KS_LXY_MAX) & (abs(a["ks_vz"]) < KS_VZ_MAX) & (a["ks_qt"] > KS_QT_MIN)

    p_all, d_all = [], []
    for k in (1, 2):
        sel = cand & (a[f"ks_trk{k}_dEdx_wires_value"] > 0)
        if is_mc:
            sel = sel & (abs(a[f"ks_trk{k}_truePdg"]) == 211)
        p_all.append(ak.to_numpy(ak.flatten(a[f"ks_trk{k}_p"][sel], axis=None)).astype(np.float64))
        d_all.append(ak.to_numpy(ak.flatten(a[f"ks_trk{k}_dEdx_wires_value"][sel], axis=None)).astype(np.float64))
    return np.concatenate(p_all), np.concatenate(d_all)


p_data, dedx_data = load_ks_pions(DATA_PATH, is_mc=False)
p_mc, dedx_mc_raw = load_ks_pions(MC_PATH, is_mc=True)
dedx_mc_corr = dedx_mc_raw * bb_weight(p_mc)

print(f"K_S pions: {len(p_data)} in data, {len(p_mc)} in MC")


def make_hist(name, values, lo, hi, nbins, color):
    h = ROOT.TH1F(name, "", nbins, lo, hi)
    h.Sumw2()  # keep proper errors after the unit-area scaling
    if len(values) > 0:
        h.FillN(len(values), np.ascontiguousarray(values), np.ones(len(values)))
    if h.Integral() > 0:
        h.Scale(1.0 / h.Integral())
    h.SetLineColor(color)
    h.SetLineWidth(2)
    h.SetMarkerColor(color)
    return h


# --------------------------------------------------------------------------
# Loop over momentum bins
# --------------------------------------------------------------------------
for i in range(len(p_edges) - 1):
    p_low, p_high = p_edges[i], p_edges[i + 1]
    bin_str = f"{p_low:.1f}_{p_high:.1f}"
    print(f"--> momentum bin [{p_low:.1f}, {p_high:.1f})")

    m_data = (p_data >= p_low) & (p_data < p_high)
    m_mc = (p_mc >= p_low) & (p_mc < p_high)
    vals_data = dedx_data[m_data]
    vals_mc_raw = dedx_mc_raw[m_mc]
    vals_mc_corr = dedx_mc_corr[m_mc]

    if len(vals_data) == 0 or len(vals_mc_corr) == 0:
        print(f"    skipping bin {bin_str}: empty data or corrected-MC selection")
        continue

    h_data    = make_hist(f"h_data_{i}", vals_data, DEDX_LO, DEDX_HI, N_HIST_BINS, ROOT.kBlack)
    h_mc_raw  = make_hist(f"h_mc_raw_{i}", vals_mc_raw, DEDX_LO, DEDX_HI, N_HIST_BINS, green_layla)
    h_mc_corr = make_hist(f"h_mc_corr_{i}", vals_mc_corr, DEDX_LO, DEDX_HI, N_HIST_BINS, pink_flora)

    h_ratio = h_mc_corr.Clone(f"h_ratio_{i}")
    h_ratio.Divide(h_data)
    h_ratio.SetLineColor(purple_tecna)
    h_ratio.SetMarkerColor(purple_tecna)
    h_ratio.SetMarkerStyle(20)
    h_ratio.SetStats(0)

    h_wrong = h_mc_raw.Clone(f"h_wrong_{i}")
    h_wrong.Divide(h_data)
    h_wrong.SetLineColor(orange_stella)
    h_wrong.SetMarkerColor(orange_stella)
    h_wrong.SetMarkerStyle(20)
    h_wrong.SetStats(0)

    canvas = ROOT.TCanvas(f"c_{i}", " ", 900, 800)
    pad1 = ROOT.TPad(f"pad1_{i}", "pad1", 0, 0.3, 1, 1.0)
    pad2 = ROOT.TPad(f"pad2_{i}", "pad2", 0, 0.0, 1, 0.3)
    pad1.SetBottomMargin(0.02)
    pad1.SetLeftMargin(0.12)
    pad2.SetTopMargin(0.02)
    pad2.SetBottomMargin(0.35)
    pad2.SetLeftMargin(0.12)
    pad1.Draw()
    pad2.Draw()

    pad1.cd()
    h_max = max(h_data.GetMaximum(), h_mc_raw.GetMaximum(), h_mc_corr.GetMaximum())
    h_data.SetMaximum(1.3 * h_max)
    h_data.SetTitle(f" ;;Normalised entries   [p = {p_low:.1f}-{p_high:.1f} GeV, K_{{S}} #rightarrow #pi^{{+}}#pi^{{-}}]")
    h_data.GetXaxis().SetLabelSize(0)
    h_data.SetMarkerStyle(20)
    h_data.SetStats(0)
    h_mc_raw.SetStats(0)
    h_mc_corr.SetStats(0)
    h_data.Draw("PE")
    h_mc_raw.Draw("HIST SAME")
    h_mc_corr.Draw("HIST SAME")

    leg = ROOT.TLegend(0.60, 0.65, 0.88, 0.85)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.AddEntry(h_data, "Data", "PE")
    leg.AddEntry(h_mc_raw, "MC (truth-matched)", "L")
    leg.AddEntry(h_mc_corr, "MC (corrected)", "L")
    leg.Draw()

    pad2.cd()
    h_ratio.SetTitle(";dE/dx (wires); MC/Data")
    h_ratio.GetYaxis().SetRangeUser(0.5, 1.5)
    h_ratio.GetYaxis().SetNdivisions(5)
    h_ratio.GetYaxis().SetTitleSize(0.09)
    h_ratio.GetXaxis().SetLabelSize(0.09)
    h_ratio.GetXaxis().SetTitleSize(0.09)
    h_ratio.GetYaxis().SetLabelSize(0.09)
    h_ratio.GetYaxis().SetTitleOffset(0.55)
    h_ratio.GetXaxis().SetTitleOffset(1.2)
    h_ratio.Draw("PE")
    h_wrong.Draw("PE SAME")

    leg_ratio = ROOT.TLegend(0.70, 0.78, 0.88, 0.95)
    leg_ratio.SetBorderSize(0)
    leg_ratio.SetFillStyle(0)
    leg_ratio.SetTextSize(0.07)
    leg_ratio.AddEntry(h_ratio, "MC (corrected)/Data", "PE")
    leg_ratio.AddEntry(h_wrong, "MC (raw)/Data", "PE")
    leg_ratio.Draw()

    one_line = ROOT.TLine(DEDX_LO, 1.0, DEDX_HI, 1.0)
    one_line.SetLineColor(ROOT.kBlack)
    one_line.SetLineStyle(2)
    one_line.Draw("SAME")

    canvas.SaveAs(os.path.join(OUTPUT_DIR, f"dedx_dist_{bin_str}.pdf"))
    canvas.Close()

print(f"\nDone. Plots saved in: '{OUTPUT_DIR}/'")