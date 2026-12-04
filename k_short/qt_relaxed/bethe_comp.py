import ROOT
ROOT.gROOT.SetBatch(True)
import os
import math
import ast
import numpy as np
import uproot
import awkward as ak

MASS_GEV = 0.13957

# --- Colours ---
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
blue_bloom   = ROOT.TColor.GetColor(3, 171, 197)

# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
LABEL_TRUTH = "K_{S} #pi^{#pm}, truth-matched (MC)"
LABEL_NOPDG = "K_{S} #pi^{#pm}, no truth matching (MC)"
RATIO_TITLE = "data / MC"
OUTPUT_PDF = "ks_truth_vs_notruth_data_ratio.pdf"

Y_RANGE = (0.94, 1.6)          # main pad
RATIO_Y_RANGE = (0.95, 1.05)   # ratio pad


def bethe_bloch_np(p, P2, P3, P4, P5):
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    return (1 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def corr_to_cov(corr, errs):
    corr = np.asarray(corr)
    errs = np.asarray(errs)
    return corr * np.outer(errs, errs)


# --------------------------------------------------------------------------
# Fitted parameters (the four parameters are called P1..P4 in the fit printout)
# --------------------------------------------------------------------------
# K_S pions, truth-matched (MC)
truth_vals = np.array([1.85838, 0.36340, 1.95190, 0.35119])
truth_errs = np.array([0.00162, 0.00417, 0.01799, 0.00438])
truth_corr = np.array([
    [ 1.0000, -0.1895, -0.6905, -0.4350],
    [-0.1895,  1.0000,  0.8232,  0.9662],
    [-0.6905,  0.8232,  1.0000,  0.9322],
    [-0.4350,  0.9662,  0.9322,  1.0000],
])

# K_S pions, no truth matching (MC)
nopdg_vals = np.array([1.86337, 0.36154, 1.91919, 0.34570])
nopdg_errs = np.array([0.00153, 0.00456, 0.01779, 0.00449])
nopdg_corr = np.array([
    [ 1.0000, -0.0426, -0.5661, -0.2799],
    [-0.0426,  1.0000,  0.8305,  0.9705],
    [-0.5661,  0.8305,  1.0000,  0.9310],
    [-0.2799,  0.9705,  0.9310,  1.0000],
])

truth_cov = corr_to_cov(truth_corr, truth_errs)
nopdg_cov = corr_to_cov(nopdg_corr, nopdg_errs)

p_min, p_max = 0.1, 20
n_grid = 200
p_grid = np.geomspace(p_min, p_max, n_grid)

N_MC = 50000
rng = np.random.default_rng(42)


def mc_band_correlated(vals, cov, p_grid, n_mc=N_MC, rng=rng, label=""):
    samples = rng.multivariate_normal(mean=vals, cov=cov, size=n_mc,
                                      check_valid="warn", tol=1e-6)
    with np.errstate(invalid="ignore"):
        curves = np.array([bethe_bloch_np(p_grid, *s) for s in samples])
    central = bethe_bloch_np(p_grid, *vals)
    n_bad = np.isnan(curves).any(axis=1).sum()
    if n_bad > 0:
        print(f"Warning [{label}]: {n_bad}/{n_mc} sampled parameter sets produced NaN curves "
              f"and were excluded from the percentile calculation.")
    lo = np.nanpercentile(curves, 16, axis=0)
    hi = np.nanpercentile(curves, 84, axis=0)
    return central, lo, hi, curves


truth_central, truth_lo, truth_hi, truth_curves = mc_band_correlated(truth_vals, truth_cov, p_grid, label="truth")
nopdg_central, nopdg_lo, nopdg_hi, nopdg_curves = mc_band_correlated(nopdg_vals, nopdg_cov, p_grid, label="no truth")

# --- MC reference ratio (no truth / truth), band from the toy curves ---
# The two sets of toys are independent, so their correlation is neglected.
ratio_curves = nopdg_curves / truth_curves
ratio_central = nopdg_central / truth_central
ratio_lo = np.nanpercentile(ratio_curves, 16, axis=0)
ratio_hi = np.nanpercentile(ratio_curves, 84, axis=0)


def make_band_graph(p_grid, lo, hi, fill_color):
    n = len(p_grid)
    g = ROOT.TGraph(2 * n)
    for i in range(n):
        g.SetPoint(i, p_grid[i], hi[i])
    for i in range(n):
        g.SetPoint(n + i, p_grid[n - 1 - i], lo[n - 1 - i])
    g.SetFillColor(fill_color)
    g.SetLineColor(fill_color)
    g.SetLineWidth(3)
    return g


def make_curve_graph(p_grid, y, color, width=2, style=1):
    g = ROOT.TGraph(len(p_grid))
    for i, (p, v) in enumerate(zip(p_grid, y)):
        g.SetPoint(i, p, v)
    g.SetLineColor(color)
    g.SetLineWidth(width)
    g.SetLineStyle(style)
    return g


# ##########################################################################
# Points: fitted dE/dx per momentum bin, placed at the mean momentum of the
# candidates of the bin.
#   - Main pad : dynamic-bin MC fits (truth-matched and no truth matching).
#   - Ratio pad: fixed-bin fits (data and truth-matched MC), so that the two
#                samples share exactly the same bins.
# ##########################################################################
TREE_NAME = "events"
EPS = 1e-9
P_MIN, P_MAX = p_min, p_max

BASE = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/qt_relaxed"

# Dynamic-bin fits (main pad)
KS_TRUTH_DYN_DIR = f"{BASE}/MC_range_truth_dynamic"
KS_NOPDG_DYN_DIR = f"{BASE}/MC_range_nontruth_dynamic"

# Fixed-bin fits (ratio pad)
KS_TRUTH_FIX_DIR = f"{BASE}/MC_range_fixed"
KS_DATA_FIX_DIR  = f"{BASE}/MC_range_fixed_nopdg"

NTUPLE_KS_MC   = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
NTUPLE_KS_DATA = "/eos/user/s/sjamoldi/k_short/data/data.root"
KS_LXY_MAX, KS_VZ_MAX, KS_QT_MIN = 30.0, 100.0, 0.05


def parse_fit_parameters(filepath):
    means = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val_str = line.split(":", 1)
            val_list = ast.literal_eval(val_str.strip())
            val_part, err_part = val_list[0].split("pm")
            means[round(float(key_str.strip()), 6)] = (float(val_part.strip()), float(err_part.strip()))
    return means


def read_bin_edges(filepath):
    edges = {}
    with open(filepath) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                edges[round(float(parts[0]), 6)] = float(parts[1])
    return edges


def mean_in_bins(p_all, bins):
    out = {}
    for p_low, p_high in bins.items():
        in_bin = p_all[(p_all >= p_low) & (p_all < p_high)]
        if in_bin.size > 0:
            out[p_low] = float(in_bin.mean())
        else:
            print(f"Warning: no constituents in bin [{p_low}, {p_high}); falling back to bin centre.")
            out[p_low] = 0.5 * (p_low + p_high)
    return out


def make_bin_means_ks(ntuple, require_truth):
    """Mean momentum of the K_S pions per bin, both daughters pooled, with
    Lxy < 30, |vz| < 100, qT > 0.11 and dE/dx > 0. If require_truth, |truePdg| == 211 as well
    (MC only; the data ntuple has no truth branches)."""
    def bin_means(bins):
        branches = ["ks_trk1_p", "ks_trk2_p",
                    "ks_trk1_dEdx_wires_value", "ks_trk2_dEdx_wires_value",
                    "ks_vx", "ks_vy", "ks_vz", "ks_qt"]
        if require_truth:
            branches += ["ks_trk1_truePdg", "ks_trk2_truePdg"]
        a = uproot.concatenate(f"{ntuple}:{TREE_NAME}", branches, library="ak")

        radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
        cand_sel = (radius < KS_LXY_MAX) & (abs(a["ks_vz"]) < KS_VZ_MAX) & (a["ks_qt"] > KS_QT_MIN)

        sel1 = cand_sel & (a["ks_trk1_dEdx_wires_value"] > 0)
        sel2 = cand_sel & (a["ks_trk2_dEdx_wires_value"] > 0)
        if require_truth:
            sel1 = sel1 & (abs(a["ks_trk1_truePdg"]) == 211)
            sel2 = sel2 & (abs(a["ks_trk2_truePdg"]) == 211)
        p1 = ak.to_numpy(ak.flatten(a["ks_trk1_p"][sel1], axis=None)).astype(np.float64)
        p2 = ak.to_numpy(ak.flatten(a["ks_trk2_p"][sel2], axis=None)).astype(np.float64)
        print(f"K_S candidates ({ntuple}, truth matching = {require_truth}): {len(p1) + len(p2)}")
        return mean_in_bins(np.concatenate([p1, p2]), bins)
    return bin_means


def build_dedx_graph(fit_dir, bin_means_fn):
    means = parse_fit_parameters(os.path.join(fit_dir, "fit_parameters.txt"))
    edges = read_bin_edges(os.path.join(fit_dir, "bin_edges.txt"))
    p_lows = [p for p in sorted(means) if p in edges and P_MIN - EPS <= p < P_MAX - EPS]
    bins = {p: edges[p] for p in p_lows}
    bin_mean_p = bin_means_fn(bins)

    g = ROOT.TGraphErrors(len(p_lows))
    for i, p_low in enumerate(p_lows):
        g.SetPoint(i, bin_mean_p[p_low], means[p_low][0])
        g.SetPointError(i, 0.0, means[p_low][1])
    print(f"{fit_dir}: {len(p_lows)} bins from {p_lows[0]:.4f} to {bins[p_lows[-1]]:.4f} GeV")
    return g, p_lows


def build_ratio_points(g_num, lows_num, g_den, lows_den):
    """Point-by-point ratio numerator / denominator for the bins present in both fits
    (a bin skipped in either fit is dropped). Data and MC are independent samples, so
    the errors are combined in quadrature. The point is placed at the mean of the two
    bin-mean momenta."""
    common = sorted(set(lows_num) & set(lows_den))
    missing = sorted(set(lows_num) ^ set(lows_den))
    if missing:
        print(f"Ratio points: bins present in only one fit are dropped: {missing}")
    idx_n = {p: i for i, p in enumerate(lows_num)}
    idx_d = {p: i for i, p in enumerate(lows_den)}
    pts = []
    for p_low in common:
        i, j = idx_n[p_low], idx_d[p_low]
        xn, n, en = g_num.GetPointX(i), g_num.GetPointY(i), g_num.GetErrorY(i)
        xd, d, ed = g_den.GetPointX(j), g_den.GetPointY(j), g_den.GetErrorY(j)
        if d == 0 or n == 0:
            continue
        r = n / d
        pts.append((0.5 * (xn + xd), r, abs(r) * math.sqrt((en / n) ** 2 + (ed / d) ** 2)))

    g = ROOT.TGraphErrors(len(pts))
    for k, (x, r, er) in enumerate(pts):
        g.SetPoint(k, x, r)
        g.SetPointError(k, 0.0, er)
    return g


# --------------------------------------------------------------------------
# Build graphs
# --------------------------------------------------------------------------
t_pink = ROOT.TColor.GetColorTransparent(pink_flora, 0.25)
t_purple = ROOT.TColor.GetColorTransparent(purple_tecna, 0.40)
t_blue = ROOT.TColor.GetColorTransparent(blue_bloom, 0.50)

band_truth_g = make_band_graph(p_grid, truth_lo, truth_hi, t_pink)
band_nopdg_g = make_band_graph(p_grid, nopdg_lo, nopdg_hi, t_blue)
curve_truth_g = make_curve_graph(p_grid, truth_central, pink_flora)
curve_nopdg_g = make_curve_graph(p_grid, nopdg_central, blue_bloom)
band_ratio_g = make_band_graph(p_grid, ratio_lo, ratio_hi, t_purple)
curve_ratio_g = make_curve_graph(p_grid, ratio_central, purple_tecna)

# Main pad: dynamic-bin MC points
graph_truth, _ = build_dedx_graph(KS_TRUTH_DYN_DIR, make_bin_means_ks(NTUPLE_KS_MC, True))
graph_nopdg, _ = build_dedx_graph(KS_NOPDG_DYN_DIR, make_bin_means_ks(NTUPLE_KS_MC, False))

graph_truth.SetMarkerStyle(20)
graph_truth.SetMarkerColor(pink_flora)
graph_truth.SetLineColor(pink_flora)

graph_nopdg.SetMarkerStyle(21)
graph_nopdg.SetMarkerColor(blue_bloom)
graph_nopdg.SetLineColor(blue_bloom)

# Ratio pad: fixed-bin data and truth-matched MC points
graph_truth_fix, lows_truth_fix = build_dedx_graph(KS_TRUTH_FIX_DIR, make_bin_means_ks(NTUPLE_KS_MC, True))
graph_data_fix, lows_data_fix = build_dedx_graph(KS_DATA_FIX_DIR, make_bin_means_ks(NTUPLE_KS_DATA, False))

graph_ratio = build_ratio_points(graph_data_fix, lows_data_fix, graph_truth_fix, lows_truth_fix)
graph_ratio.SetMarkerStyle(20)
graph_ratio.SetMarkerColor(purple_tecna)
graph_ratio.SetLineColor(purple_tecna)

# --------------------------------------------------------------------------
# Canvas with main pad + ratio pad
# --------------------------------------------------------------------------
canvas = ROOT.TCanvas("c1", " ", 900, 800)
pad1 = ROOT.TPad("pad1", "pad1", 0, 0.3, 1, 1.0)
pad2 = ROOT.TPad("pad2", "pad2", 0, 0.0, 1, 0.3)
pad1.SetBottomMargin(0.02)
pad1.SetLeftMargin(0.12)
pad1.SetLogx()
pad2.SetTopMargin(0.02)
pad2.SetBottomMargin(0.35)
pad2.SetLeftMargin(0.12)
pad2.SetLogx()
pad1.Draw()
pad2.Draw()

pad1.cd()
frame1 = pad1.DrawFrame(p_min, Y_RANGE[0], p_max, Y_RANGE[1])
frame1.SetTitle(" ;;#LT dE/dx #GT")
frame1.GetXaxis().SetLabelSize(0)

band_nopdg_g.Draw("F SAME")
band_truth_g.Draw("F SAME")
curve_truth_g.Draw("L SAME")
curve_nopdg_g.Draw("L SAME")
graph_truth.Draw("P SAME")
graph_nopdg.Draw("P SAME")

leg = ROOT.TLegend(0.35, 0.58, 0.88, 0.88)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(band_truth_g, LABEL_TRUTH + " 1#sigma band", "F")
leg.AddEntry(band_nopdg_g, LABEL_NOPDG + " 1#sigma band", "F")
leg.AddEntry(curve_truth_g, LABEL_TRUTH, "L")
leg.AddEntry(curve_nopdg_g, LABEL_NOPDG, "L")
leg.Draw()

pad2.cd()
frame2 = pad2.DrawFrame(p_min, RATIO_Y_RANGE[0], p_max, RATIO_Y_RANGE[1])
frame2.SetTitle(f";p [GeV];{RATIO_TITLE}")
frame2.GetYaxis().SetNdivisions(5)
frame2.GetYaxis().SetTitleSize(0.09)
frame2.GetXaxis().SetLabelSize(0.09)
frame2.GetXaxis().SetTitleSize(0.09)
frame2.GetYaxis().SetLabelSize(0.09)
frame2.GetYaxis().SetTitleOffset(0.55)
frame2.GetXaxis().SetTitleOffset(1.2)

# MC no-truth / truth is kept as a reference band
band_ratio_g.Draw("F SAME")
curve_ratio_g.Draw("L SAME")
graph_ratio.Draw("P SAME")

one_line = ROOT.TLine(p_min, 1.0, p_max, 1.0)
one_line.SetLineColor(ROOT.kBlack)
one_line.SetLineStyle(2)
one_line.Draw("SAME")

canvas.SaveAs(OUTPUT_PDF)
print(f"Saved {OUTPUT_PDF}", flush=True)

# --------------------------------------------------------------------------
# Diagnostic: relative difference of the two MC curves against their combined band
# --------------------------------------------------------------------------
print("\nCurve comparison (no truth - truth):")
for p_test in [0.5, 1.0, 3.0, 10.0, 20.0]:
    idx = np.argmin(np.abs(p_grid - p_test))
    diff = nopdg_central[idx] - truth_central[idx]
    sig = math.hypot(0.5 * (nopdg_hi[idx] - nopdg_lo[idx]), 0.5 * (truth_hi[idx] - truth_lo[idx]))
    print(f"p = {p_test:5.1f}: difference = {diff:+.5f}, combined 1 sigma = {sig:.5f}, "
          f"ratio to 1 sigma = {diff / sig:+.2f}")

os._exit(0)   # avoids the TPad teardown crash seen earlier; everything is saved by now