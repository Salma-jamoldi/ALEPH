import os
import math
import numpy as np
import ROOT

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)


MASS_GEV = 0.13957
OUTPUT_DIR = "dedx_dist_data_vs_mc_new"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# CONFIG -- adjust to match the actual ntuples
# --------------------------------------------------------------------------
DATA_PATH = "/eos/user/s/sjamoldi/new/data.root"
MC_PATH   = "/eos/user/s/sjamoldi/new/mc.root"
TREE_NAME = "events"

# Candidates pooled into the same distributions. Each one needs the branches
# <prefix>_p and <prefix>_dEdx_wires_value.
PFCAND_PREFIXES = ["pfcand1", "pfcand3"]

def p_branch(pf):
    return f"{pf}_p"

def dedx_branch(pf):
    return f"{pf}_dEdx_wires_value"

def ischad_branch(pf):
    return f"{pf}_isChargedHad"

# Keep only candidates labelled as charged hadrons (isChargedHad == 1).
# 0 = another type (e, mu, V0 track), -1 = no linked particle: both dropped.
REQUIRE_CHARGED_HAD = True

# Same variable-width binning as the Gaussian-core fit script: fine 0.5 GeV
# bins from 1-2 GeV, then coarse 1 GeV bins from 2-24 GeV.
p_range_fine = np.arange(1.0, 2.0, 0.5)
p_range_coarse = np.arange(2.0, 24.0 + 1.0 / 2.0, 1.0)
p_edges = np.round(np.concatenate([p_range_fine, p_range_coarse]), 2)

N_HIST_BINS = 40  # bins along the dE/dx axis, within each momentum bin's plot

# --- Colors ---
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla  = ROOT.TColor.GetColor(80, 173, 73)
orange_stella = ROOT.TColor.GetColor(3, 171, 197)

# --------------------------------------------------------------------------
# Bethe-Bloch curves (central values -- define the per-candidate correction)
# --------------------------------------------------------------------------
mc_params   = np.array([1.84471, 0.37942, 2.66460, 0.37426])  # P2,P3,P4,P5, truth-matched fit
data_params = np.array([1.50389, 0.29273, 5.21865, 0.52863])# P2,P3,P4,P5, data fit

ROOT.gInterpreter.Declare(f"""
double bethe_bloch_eval(double p, double P2, double P3, double P4, double P5) {{
    double m = {MASS_GEV};
    double beta = p / std::sqrt(p*p + m*m);
    double betagamma = p / m;
    return (1.0/std::pow(beta, P4)) * (P2 - std::pow(beta, P4)
           - std::log(P3 + std::pow(1.0/betagamma, P5)));
}}

// One weight per candidate: ratio of the two Bethe-Bloch curves evaluated at
// that candidate's own momentum. Applied multiplicatively to its raw dE/dx.
ROOT::VecOps::RVec<float> bb_correction_weight_vec(
        const ROOT::VecOps::RVec<float>& p,
        double dP2, double dP3, double dP4, double dP5,
        double mP2, double mP3, double mP4, double mP5) {{
    ROOT::VecOps::RVec<float> out(p.size());
    for (size_t i = 0; i < p.size(); ++i) {{
        double bb_data = bethe_bloch_eval(p[i], dP2, dP3, dP4, dP5);
        double bb_mc   = bethe_bloch_eval(p[i], mP2, mP3, mP4, mP5);
        out[i] = static_cast<float>(bb_data / bb_mc);
    }}
    return out;
}}
""")

d2, d3, d4, d5 = [float(v) for v in data_params]
m2, m3, m4, m5 = [float(v) for v in mc_params]

# --------------------------------------------------------------------------
# Load data / MC; build the corrected dE/dx column for each candidate prefix
# --------------------------------------------------------------------------
df_data = ROOT.RDataFrame(TREE_NAME, DATA_PATH)
df_mc   = ROOT.RDataFrame(TREE_NAME, MC_PATH)

if REQUIRE_CHARGED_HAD:
    both_had = " && ".join(
        f"({ischad_branch(pf)}.size() > 0 && ROOT::VecOps::All({ischad_branch(pf)} == 1))"
        for pf in PFCAND_PREFIXES
    )
    df_data = df_data.Filter(both_had)
    df_mc   = df_mc.Filter(both_had)

for pf in PFCAND_PREFIXES:
    df_mc = df_mc.Define(
        f"bb_weight_{pf}",
        f"bb_correction_weight_vec({p_branch(pf)}, {d2},{d3},{d4},{d5}, {m2},{m3},{m4},{m5})"
    ).Define(
        f"dEdx_corrected_{pf}",
        f"{dedx_branch(pf)} * bb_weight_{pf}"   # elementwise RVec*RVec, one factor per candidate
    )


def flatten_branch(df_bin, colname):
    """AsNumpy returns one RVec<float> per event; concatenate into a single
    flat 1-D array of per-candidate values, as in the Gaussian-core script.
    Values <= 0 are unphysical for dE/dx and are dropped."""
    arr = df_bin.AsNumpy([colname])[colname]
    if len(arr) == 0:
        return np.array([], dtype=np.float64)
    flat = np.concatenate([np.asarray(v, dtype=np.float64) for v in arr])
    return flat[flat > 0]


def collect(df, i, p_low, p_high, kind):
    """Pool the per-candidate values of every prefix in PFCAND_PREFIXES for
    momentum bin i. kind = 'raw' uses the raw dE/dx, 'corr' the corrected one."""
    pieces = []
    for pf in PFCAND_PREFIXES:
        src = dedx_branch(pf) if kind == "raw" else f"dEdx_corrected_{pf}"
        col = f"dedx_{kind}_{pf}_bin_{i}"
        sel = f"{p_branch(pf)} >= {p_low} && {p_branch(pf)} < {p_high}"
        if REQUIRE_CHARGED_HAD:
            sel = f"{p_branch(pf)} >= {p_low} && {p_branch(pf)} < {p_high}"
            d = df.Define(col, f"{src}[{sel}]")
        pieces.append(flatten_branch(d, col))
    if not pieces:
        return np.array([], dtype=np.float64)
    return np.concatenate(pieces)


def make_hist(name, values, lo, hi, nbins, color):
    h = ROOT.TH1F(name, "", nbins, lo, hi)
    if len(values) > 0:
        h.FillN(len(values), values, np.ones(len(values)))
    if h.Integral() > 0:
        h.Scale(1.0 / h.Integral())  # shape comparison: normalize to unit area
    h.SetLineColor(color)
    h.SetLineWidth(2)
    h.SetMarkerColor(color)
    return h


pf_label = " + ".join(PFCAND_PREFIXES)

# --------------------------------------------------------------------------
# Loop over momentum bins: build the three histograms + ratio, one canvas each
# --------------------------------------------------------------------------
for i in range(len(p_edges) - 1):
    p_low, p_high = p_edges[i], p_edges[i + 1]
    bin_str = f"{p_low:.1f}_{p_high:.1f}"
    print(f"--> momentum bin [{p_low:.1f}, {p_high:.1f})")

    vals_data    = collect(df_data, i, p_low, p_high, "raw")
    vals_mc_raw  = collect(df_mc,   i, p_low, p_high, "raw")
    vals_mc_corr = collect(df_mc,   i, p_low, p_high, "corr")

    if len(vals_data) == 0 or len(vals_mc_corr) == 0:
        print(f"    skipping bin {bin_str}: empty data or corrected-MC selection")
        continue

    # Fixed dE/dx axis window (same for every momentum bin).
    lo, hi = 0.8, 2

    h_data    = make_hist(f"h_data_{i}", vals_data, lo, hi, N_HIST_BINS, ROOT.kBlack)
    h_mc_raw  = make_hist(f"h_mc_raw_{i}", vals_mc_raw, lo, hi, N_HIST_BINS, green_layla)
    h_mc_corr = make_hist(f"h_mc_corr_{i}", vals_mc_corr, lo, hi, N_HIST_BINS, pink_flora)

    h_ratio = h_mc_corr.Clone(f"h_ratio_{i}")
    h_ratio.Divide(h_data)  # independent-sample error propagation (default, non-binomial)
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
    h_data.SetTitle(f" ;;Normalized entries   [p = {p_low:.1f}-{p_high:.1f} GeV, {pf_label}]")
    h_data.GetXaxis().SetLabelSize(0)
    h_data.SetMarkerStyle(20)
    h_data.Draw("PE")
    h_mc_raw.Draw("HIST SAME")
    h_mc_corr.Draw("HIST SAME")
    h_data.SetStats(0)
    h_mc_corr.SetStats(0)
    h_mc_raw.SetStats(0)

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

    one_line = ROOT.TLine(lo, 1.0, hi, 1.0)
    one_line.SetLineColor(ROOT.kBlack)
    one_line.SetLineStyle(2)
    one_line.Draw("SAME")

    canvas.SaveAs(os.path.join(OUTPUT_DIR, f"dedx_dist_{bin_str}.pdf"))
    canvas.Close()

print(f"\nDone. Plots saved in: '{OUTPUT_DIR}/'")