import ROOT
ROOT.gROOT.SetBatch(True)
import os
import math
import ast
import numpy as np
import uproot
import awkward as ak

MASS_GEV = 0.13957

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
blue_bloom   = ROOT.TColor.GetColor(80, 173, 73)

LABEL_FLAG = "3-prong #pi, isChargedHad flag (MC)"
LABEL_VETO = "3-prong #pi, m_{ee} veto, no flag (MC)"
RATIO_TITLE = "veto / flag"
OUTPUT_PDF = "3prong_flag_vs_veto.pdf"

Y_RANGE = (0.94, 1.6)
RATIO_Y_RANGE = (0.95, 1.05)


def bethe_bloch_np(p, P2, P3, P4, P5):
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    return (1 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def corr_to_cov(corr, errs):
    return np.asarray(corr) * np.outer(np.asarray(errs), np.asarray(errs))


# --------------------------------------------------------------------------
# Fitted parameters
# --------------------------------------------------------------------------
# isChargedHad flag
flag_vals = np.array([1.84813, 0.38061, 2.58973, 0.37393])
flag_errs = np.array([0.02938, 0.00362, 0.53582, 0.02083])
flag_corr = np.array([
    [ 1.0000, -0.1320, -0.9699, -0.9807],
    [-0.1320,  1.0000,  0.0010,  0.3228],
    [-0.9699,  0.0010,  1.0000,  0.9249],
    [-0.9807,  0.3228,  0.9249,  1.0000],
])

# m_ll veto, no flag
veto_vals = np.array([1.86829, 0.37838, 2.21474, 0.35810])
veto_errs = np.array([0.02389, 0.00493, 0.43943, 0.01895])
veto_corr = np.array([
    [ 1.0000, -0.5661, -0.9692, -0.9738],
    [-0.5661,  1.0000,  0.4603,  0.7383],
    [-0.9692,  0.4603,  1.0000,  0.9181],
    [-0.9738,  0.7383,  0.9181,  1.0000],
])


flag_cov = corr_to_cov(flag_corr, flag_errs)
veto_cov = corr_to_cov(veto_corr, veto_errs)

p_min, p_max = 0.1, 20
p_grid = np.geomspace(p_min, p_max, 200)

N_MC = 50000
rng = np.random.default_rng(42)


def mc_band_correlated(vals, cov, p_grid, n_mc=N_MC, rng=rng, label=""):
    samples = rng.multivariate_normal(mean=vals, cov=cov, size=n_mc, check_valid="warn", tol=1e-6)
    with np.errstate(invalid="ignore"):
        curves = np.array([bethe_bloch_np(p_grid, *s) for s in samples])
    central = bethe_bloch_np(p_grid, *vals)
    n_bad = np.isnan(curves).any(axis=1).sum()
    if n_bad > 0:
        print(f"Warning [{label}]: {n_bad}/{n_mc} toys gave NaN curves and were excluded.")
    return central, np.nanpercentile(curves, 16, axis=0), np.nanpercentile(curves, 84, axis=0), curves


flag_central, flag_lo, flag_hi, flag_curves = mc_band_correlated(flag_vals, flag_cov, p_grid, label="flag")
veto_central, veto_lo, veto_hi, veto_curves = mc_band_correlated(veto_vals, veto_cov, p_grid, label="veto")

# Ratio veto / flag. The two sets of toys are independent, so the correlation between
# the fits (same simulated events) is neglected and the band is overestimated.
ratio_curves = veto_curves / flag_curves
ratio_central = veto_central / flag_central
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
# Points: fitted dE/dx per momentum bin at the mean momentum of the bin
# ##########################################################################
TREE_NAME = "events"
EPS = 1e-9
P_MIN, P_MAX = p_min, p_max

FLAG_FIT_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fits_Ztautau/3prong/MC_range_dynamic_ischarged"
VETO_FIT_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fits_Ztautau/3prong_mee/MC_dynamic_new"
NTUPLE_FLAG = "/eos/user/s/sjamoldi/new/mc.root"
NTUPLE_VETO = "/eos/user/s/sjamoldi/new/mc_try1.root"

# True if the flag fit used Filter(All(isChargedHad == 1)), False for the track-level mask
FLAG_EVENT_LEVEL = False

CUT_HIGH_CHI2, CUT_LOW_CHI2 = 0.139, 0.142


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


def veto_mask(a):
    """Exactly two opposite-sign converged pairs; m_ll(lower chi2) > CUT_LOW_CHI2
    and m_ll(higher chi2) > CUT_HIGH_CHI2 (as pass_split in the fit script)."""
    m = (a["tau3_pair_charge"] == 0) & (a["tau3_pair_converged"] == 1)
    n_sel = ak.to_numpy(ak.sum(m, axis=1))
    mee = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_mee"][m], np.float64), 2, axis=1, clip=True), np.nan))
    chi = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_chi2"][m], np.float64), 2, axis=1, clip=True), np.nan))
    first_low = chi[:, 0] <= chi[:, 1]
    mll_low = np.where(first_low, mee[:, 0], mee[:, 1])
    mll_high = np.where(first_low, mee[:, 1], mee[:, 0])
    return (n_sel == 2) & (mll_low > CUT_LOW_CHI2) & (mll_high > CUT_HIGH_CHI2)


def bin_means_flag(bins):
    """Flag selection. Event level: at least one track (and all tracks flagged if
    FLAG_EVENT_LEVEL). Track level: dE/dx > 0, |pdg| == 211, jet3_same_vertex == 1
    (and isChargedHad == 1 if not FLAG_EVENT_LEVEL)."""
    branches = ["pfcand3_p", "pfcand3_dEdx_wires_value", "pfcand3_mc_pdg",
                "pfcand3_isChargedHad", "jet3_same_vertex"]
    a = uproot.concatenate(f"{NTUPLE_FLAG}:{TREE_NAME}", branches, library="ak")

    ev_sel = ak.num(a["pfcand3_p"], axis=1) > 0
    trk_sel = (ev_sel
               & (a["pfcand3_dEdx_wires_value"] > 0)
               & (abs(a["pfcand3_mc_pdg"]) == 211)
               & (a["jet3_same_vertex"] == 1))
    if FLAG_EVENT_LEVEL:
        trk_sel = trk_sel & ak.all(a["pfcand3_isChargedHad"] == 1, axis=1)
    else:
        trk_sel = trk_sel & (a["pfcand3_isChargedHad"] == 1)
    p = ak.to_numpy(ak.flatten(a["pfcand3_p"][trk_sel], axis=None)).astype(np.float64)
    print(f"flag: selected candidates: {len(p)}")
    return mean_in_bins(p, bins)


def bin_means_veto(bins):
    """Veto selection: at least one track, exactly two opposite-sign converged pairs and the
    m_ll veto; dE/dx > 0, |pdg| == 211, jet3_same_vertex == 1. No isChargedHad requirement."""
    branches = ["pfcand3_p", "pfcand3_dEdx_wires_value", "pfcand3_mc_pdg", "jet3_same_vertex",
                "tau3_pair_charge", "tau3_pair_converged", "tau3_pair_mee", "tau3_pair_chi2"]
    a = uproot.concatenate(f"{NTUPLE_VETO}:{TREE_NAME}", branches, library="ak")

    ev_sel = ak.to_numpy(ak.num(a["pfcand3_p"], axis=1) > 0) & veto_mask(a)
    print(f"veto: events passing the selection: {int(ev_sel.sum())}/{len(ev_sel)}")
    trk_sel = (ev_sel
               & (a["pfcand3_dEdx_wires_value"] > 0)
               & (abs(a["pfcand3_mc_pdg"]) == 211)
               & (a["jet3_same_vertex"] == 1))
    p = ak.to_numpy(ak.flatten(a["pfcand3_p"][trk_sel], axis=None)).astype(np.float64)
    print(f"veto: selected candidates: {len(p)}")
    return mean_in_bins(p, bins)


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


def build_ratio_points(g_num, lows_num, g_den, lows_den, den_vals):
    """Ratio numerator / denominator. Same bins: point-by-point, errors in quadrature.
    Different bins: each numerator point is divided by the denominator curve at its
    momentum, with the numerator point error only (the curve uncertainty is the band)."""
    if set(lows_num) == set(lows_den):
        print("Ratio points: same bins, point-by-point ratio")
        idx_n = {p: i for i, p in enumerate(lows_num)}
        idx_d = {p: i for i, p in enumerate(lows_den)}
        pts = []
        for p_low in sorted(idx_n):
            i, j = idx_n[p_low], idx_d[p_low]
            xn, n, en = g_num.GetPointX(i), g_num.GetPointY(i), g_num.GetErrorY(i)
            xd, d, ed = g_den.GetPointX(j), g_den.GetPointY(j), g_den.GetErrorY(j)
            if d == 0 or n == 0:
                continue
            r = n / d
            pts.append((0.5 * (xn + xd), r, abs(r) * math.sqrt((en / n) ** 2 + (ed / d) ** 2)))
    else:
        print("Ratio points: different bins, using veto points / flag curve")
        pts = []
        for i in range(g_num.GetN()):
            x, y, ey = g_num.GetPointX(i), g_num.GetPointY(i), g_num.GetErrorY(i)
            ref = float(bethe_bloch_np(x, *den_vals))
            if ref == 0 or y == 0:
                continue
            pts.append((x, y / ref, abs(y / ref) * ey / y))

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

band_flag_g = make_band_graph(p_grid, flag_lo, flag_hi, t_blue)
band_veto_g = make_band_graph(p_grid, veto_lo, veto_hi, t_pink)
curve_flag_g = make_curve_graph(p_grid, flag_central, blue_bloom)
curve_veto_g = make_curve_graph(p_grid, veto_central, pink_flora)
band_ratio_g = make_band_graph(p_grid, ratio_lo, ratio_hi, t_purple)
curve_ratio_g = make_curve_graph(p_grid, ratio_central, purple_tecna)

graph_flag, lows_flag = build_dedx_graph(FLAG_FIT_DIR, bin_means_flag)
graph_veto, lows_veto = build_dedx_graph(VETO_FIT_DIR, bin_means_veto)

graph_flag.SetMarkerStyle(20)
graph_flag.SetMarkerColor(blue_bloom)
graph_flag.SetLineColor(blue_bloom)

graph_veto.SetMarkerStyle(21)
graph_veto.SetMarkerColor(pink_flora)
graph_veto.SetLineColor(pink_flora)

graph_ratio = build_ratio_points(graph_veto, lows_veto, graph_flag, lows_flag, flag_vals)
graph_ratio.SetMarkerStyle(20)
graph_ratio.SetMarkerColor(purple_tecna)
graph_ratio.SetLineColor(purple_tecna)

# --------------------------------------------------------------------------
# Canvas with main pad and ratio pad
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

band_veto_g.Draw("F SAME")
band_flag_g.Draw("F SAME")
curve_flag_g.Draw("L SAME")
curve_veto_g.Draw("L SAME")
graph_flag.Draw("P SAME")
graph_veto.Draw("P SAME")

leg = ROOT.TLegend(0.30, 0.58, 0.88, 0.88)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(band_flag_g, LABEL_FLAG + " 1#sigma band", "F")
leg.AddEntry(band_veto_g, LABEL_VETO + " 1#sigma band", "F")
leg.AddEntry(curve_flag_g, LABEL_FLAG, "L")
leg.AddEntry(curve_veto_g, LABEL_VETO, "L")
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
# Diagnostic: difference of the two curves against their combined band
# --------------------------------------------------------------------------
print("\nCurve comparison (veto - flag):")
for p_test in [0.5, 1.0, 3.0, 10.0, 20.0]:
    idx = np.argmin(np.abs(p_grid - p_test))
    diff = veto_central[idx] - flag_central[idx]
    sig = math.hypot(0.5 * (veto_hi[idx] - veto_lo[idx]), 0.5 * (flag_hi[idx] - flag_lo[idx]))
    print(f"p = {p_test:5.1f}: difference = {diff:+.5f}, combined 1 sigma = {sig:.5f}, "
          f"ratio to 1 sigma = {diff / sig:+.2f}")

os._exit(0)   # avoids the TPad teardown crash; everything is saved by now