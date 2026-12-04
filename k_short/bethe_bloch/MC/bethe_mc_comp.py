import ROOT
import math
import numpy as np
import ast
import uproot

MASS_GEV = 0.13957
OUTPUT_DIR = "bethe_bloch_dir_new"

# --- Colors ---
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
green_layla  = ROOT.TColor.GetColor(80, 173, 73)
blue_bloom = ROOT.TColor.GetColor(3, 171, 197)

def bethe_bloch_np(p, P2, P3, P4, P5):
    """Vectorized (numpy) version, used for the MC band computation."""
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    return (1 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def aleph_bethe_bloch(x, par):
    """ROOT TF1-compatible scalar version, for drawing the central curve."""
    p = x[0]
    m = MASS_GEV
    beta = p / math.sqrt(p * p + m * m)
    betagamma = p / m
    P2, P3, P4, P5 = par[0], par[1], par[2], par[3]
    return (1 / beta ** P4) * (P2 - beta ** P4 - math.log(P3 + (1.0 / betagamma) ** P5))


def corr_to_cov(corr, errs):
    """Build a full covariance matrix from a correlation matrix and the
    per-parameter 1-sigma errors: cov[i,j] = corr[i,j] * err[i] * err[j]."""
    corr = np.asarray(corr)
    errs = np.asarray(errs)
    return corr * np.outer(errs, errs)


# --- Fitted parameters and their uncertainties ---
# Truth-matched (MC) fit results, P1..P5 (P5 fixed inactive, 4x4 corr given)
truth_vals = np.array([1.84471, 0.37942, 2.66460, 0.37426])
truth_errs = np.array([0.02041, 0.00257, 0.40595, 0.01251])

truth_corr = np.array([
    [ 1.0000,  0.5397, -0.9597, -0.9793],
    [ 0.5397,  1.0000, -0.6636, -0.3588],
    [-0.9597, -0.6336,  1.0000,  0.9068],
    [-0.9793, -0.3588,  0.9068,  1.0000],
])


# Data fit results, P2..P5 (4 free parameters)
data_vals = np.array([1.83121, 0.37140, 2.18520, 0.37718])
data_errs = np.array([0.01665, 0.00510, 0.24993, 0.01577])

data_corr = np.array([
    [ 1.0000, -0.7282, -0.9913, -0.9719],
    [-0.7282,  1.0000,  0.6921,  0.8689],
    [-0.9913,  0.6921,  1.0000,  0.9522],
    [-0.9719,  0.8689,  0.9522,  1.0000],
])



truth_cov = corr_to_cov(truth_corr, truth_errs)
data_cov = corr_to_cov(data_corr, data_errs)
truth_cov = corr_to_cov(truth_corr, truth_errs)
data_cov = corr_to_cov(data_corr, data_errs)

p_min, p_max = 1.0, 24
n_grid = 200
p_grid = np.geomspace(p_min, p_max, n_grid)  # log-spaced, matches SetLogx()

N_MC = 50000
rng = np.random.default_rng(42)

def mc_band_correlated(vals, cov, p_grid, n_mc=N_MC, rng=rng, label=""):
    samples = rng.multivariate_normal(mean=vals, cov=cov, size=n_mc,
                                       check_valid="warn", tol=1e-6)

    with np.errstate(invalid="ignore"):  # suppress the expected log-of-negative warnings
        curves = np.array([bethe_bloch_np(p_grid, *s) for s in samples])

    central = bethe_bloch_np(p_grid, *vals)

    n_bad = np.isnan(curves).any(axis=1).sum()
    if n_bad > 0:
        print(f"Warning [{label}]: {n_bad}/{n_mc} sampled parameter sets produced "
              f"unphysical (NaN) curves at some p and were excluded from the percentile calc.")

    lo = np.nanpercentile(curves, 16, axis=0)   # <-- nanpercentile, not percentile
    hi = np.nanpercentile(curves, 84, axis=0)
    return central, lo, hi, curves


truth_central, truth_lo, truth_hi, truth_curves = mc_band_correlated(truth_vals, truth_cov, p_grid, label="truth")
data_central, data_lo, data_hi, data_curves = mc_band_correlated(data_vals, data_cov, p_grid, label="data")

# --- Ratio (truth / data), with MC-propagated band ---
ratio_curves = truth_curves / data_curves
ratio_central = truth_central / data_central
ratio_lo = np.nanpercentile(ratio_curves, 16, axis=0)
ratio_hi = np.nanpercentile(ratio_curves, 84, axis=0)


def make_band_graph(p_grid, lo, hi, fill_color):
    """Filled TGraph for a confidence band: x forward+reversed, y hi then lo reversed."""
    n = len(p_grid)
    g = ROOT.TGraph(2 * n)
    for i in range(n):
        g.SetPoint(i, p_grid[i], hi[i])
    for i in range(n):
        g.SetPoint(n + i, p_grid[n - 1 - i], lo[n - 1 - i])
    g.SetFillColor(fill_color)
    #g.SetFillStyle(1001)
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

##########################################################################################################
NTUPLE_PATH_TRUTH = "/eos/user/s/sjamoldi/stage1_Ztautau/E_1p3p/MC.root"
NTUPLE_PATH_DATA = "/eos/user/s/sjamoldi/stage1_Ztautau/data2_try/1994.root"
TREE_NAME = "events"
MOMENTUM_BRANCH = "pfcand3_p"  # the x_axis branch used when the dE/dx bins were made

# Momentum binning is not uniform: 0.1 GeV steps below 2 GeV,
# 1 GeV steps from 2 GeV up. Bin width is a function of p_low.
P_BIN_WIDTH_FINE = 0.5
P_BIN_WIDTH_COARSE = 1.0
P_BIN_SWITCH = 2.0  # boundary between fine and coarse binning

PARAM_ORDER = ["mean1", "width1", "width2", "alpha", "n", "alpha_1", "n1", "n_sig1"]
MEAN_IDX = PARAM_ORDER.index("mean1")


def bin_width_for(p_low):
    """Return the bin width used for a given bin's lower edge."""
    return P_BIN_WIDTH_FINE if p_low < P_BIN_SWITCH else P_BIN_WIDTH_COARSE

def parse_fit_parameters(filepath):
    """
    Parse a fit_parameters.txt file of the form:
        <p_low>: ['v pm e', 'v pm e', ...]   (PARAM_ORDER order)
    Returns {p_low (float): (mean_val, mean_err)}.
    """
    means = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val_str = line.split(":", 1)
            val_list = ast.literal_eval(val_str.strip())
            mean_str = val_list[MEAN_IDX]
            val_part, err_part = mean_str.split("pm")
            means[float(key_str.strip())] = (float(val_part.strip()), float(err_part.strip()))
    return means

def compute_bin_mean_momentum(ntuple_path, tree_name, branch, p_lows, bin_width_fn):
    """
    Returns {p_low: mean momentum of constituents with p in [p_low, p_high)},
    using the same bin_width_for()-derived edges as the dE/dx fit.
    Falls back to the bin centre if a bin happens to contain zero entries.
    """
    with uproot.open(f"{ntuple_path}:{tree_name}") as tree:
        momentum = tree[branch].array(library="np")  # one flat array per event

    momentum_flat = np.concatenate(momentum) if len(momentum) else np.array([])

    bin_means = {}
    for p_low in p_lows:
        p_high = p_low + bin_width_fn(p_low)
        mask = (momentum_flat >= p_low) & (momentum_flat < p_high)
        if mask.sum() > 0:
            bin_means[p_low] = float(momentum_flat[mask].mean())
        else:
            print(f"Warning: no constituents in bin [{p_low}, {p_high}); "
                  f"falling back to bin centre.")
            bin_means[p_low] = p_low + bin_width_fn(p_low) / 2.0
    return bin_means

def build_dedx_graph(fit_params_path, ntuple_path, tree_name, momentum_branch, bin_width_fn):
    means = parse_fit_parameters(fit_params_path)
    p_lows = sorted(means.keys())
    bin_mean_p = compute_bin_mean_momentum(ntuple_path, tree_name, momentum_branch,
                                            p_lows, bin_width_fn)
    p_vals = [bin_mean_p[p] for p in p_lows]
    mean_vals = [means[p][0] for p in p_lows]
    mean_errs = [means[p][1] for p in p_lows]

    g = ROOT.TGraphErrors(len(p_vals))
    for i, (p, m, e) in enumerate(zip(p_vals, mean_vals, mean_errs)):
        g.SetPoint(i, p, m)
        g.SetPointError(i, 0.0, e)
    return g, p_lows


def build_ratio_graph(g_num, lows_num, g_den, lows_den):
    """
    Point-by-point ratio g_num / g_den, matched by p_low bin (not by index).
    y error: standard propagation for a ratio of two independent measurements,
        sigma_R = R * sqrt((s_n/n)^2 + (s_d/d)^2)
    x position: average of the two bin-mean momenta (they differ slightly
    because the two samples populate each bin differently).
    """
    idx_num = {p: i for i, p in enumerate(lows_num)}
    idx_den = {p: i for i, p in enumerate(lows_den)}
    common = sorted(set(idx_num) & set(idx_den))

    pts = []
    for p_low in common:
        i, j = idx_num[p_low], idx_den[p_low]
        xn, n, en = g_num.GetPointX(i), g_num.GetPointY(i), g_num.GetErrorY(i)
        xd, d, ed = g_den.GetPointX(j), g_den.GetPointY(j), g_den.GetErrorY(j)
        if d == 0 or n == 0:
            continue
        r = n / d
        er = abs(r) * math.sqrt((en / n) ** 2 + (ed / d) ** 2)
        pts.append((0.5 * (xn + xd), r, er))

    g = ROOT.TGraphErrors(len(pts))
    for k, (x, r, er) in enumerate(pts):
        g.SetPoint(k, x, r)
        g.SetPointError(k, 0.0, er)
    return g


##################################################################################################################
# --- Build graphs ---
t_pink   = ROOT.TColor.GetColorTransparent(pink_flora, 0.25)
t_purple = ROOT.TColor.GetColorTransparent(purple_tecna, 0.40)
t_green  = ROOT.TColor.GetColorTransparent(green_layla, 0.50)
t_blue = ROOT.TColor.GetColorTransparent(blue_bloom, 0.50)

band_truth_g = make_band_graph(p_grid, truth_lo, truth_hi, t_pink)
band_data_g  = make_band_graph(p_grid, data_lo, data_hi, t_blue)

curve_truth_g = make_curve_graph(p_grid, truth_central, pink_flora)
curve_data_g  = make_curve_graph(p_grid, data_central, blue_bloom)

band_ratio_g  = make_band_graph(p_grid, ratio_lo, ratio_hi, t_purple)
curve_ratio_g = make_curve_graph(p_grid, ratio_central, purple_tecna)



graph_truth, lows_truth = build_dedx_graph("/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fits_Ztautau/1prong/new/MC_truth_new/fit_parameters.txt", NTUPLE_PATH_TRUTH, TREE_NAME, MOMENTUM_BRANCH, bin_width_for)
graph_data, lows_data = build_dedx_graph("/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/MC/gaussian_core_truth_unbinned/fit_parameters.txt", NTUPLE_PATH_DATA, TREE_NAME, MOMENTUM_BRANCH, bin_width_for)

graph_truth.SetMarkerStyle(20)
graph_truth.SetMarkerColor(pink_flora)
graph_truth.SetLineColor(pink_flora)

graph_data.SetMarkerStyle(20)
graph_data.SetMarkerColor(blue_bloom)
graph_data.SetLineColor(blue_bloom)

# Ratio of the fitted-mean points (truth / data), errors propagated
graph_ratio = build_ratio_graph(graph_truth, lows_truth, graph_data, lows_data)
graph_ratio.SetMarkerStyle(20)
graph_ratio.SetMarkerColor(purple_tecna)
graph_ratio.SetLineColor(purple_tecna)

# --- Canvas with main pad + ratio pad ---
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
frame1 = pad1.DrawFrame(p_min, 1.0, p_max, 1.5)
frame1.SetTitle(" ;;#LT dE/dx #GT")
frame1.GetXaxis().SetLabelSize(0)

band_data_g.Draw("F SAME")
band_truth_g.Draw("F SAME")
curve_truth_g.Draw("L SAME")
curve_data_g.Draw("L SAME")

############################
band_data_g.Draw("F SAME")
band_truth_g.Draw("F SAME")
curve_truth_g.Draw("L SAME")
curve_data_g.Draw("L SAME")
graph_truth.Draw("P SAME")
graph_data.Draw("P SAME")
###########################

leg = ROOT.TLegend(0.20, 0.65, 0.50, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)

leg.AddEntry(band_truth_g, "  1#sigma band (correlated)", "F")
leg.AddEntry(band_data_g, "  1#sigma band (correlated)", "F")
leg.AddEntry(curve_truth_g, "Z #rightarrow #tau#tau (MC truth) ", "L")
leg.AddEntry(curve_data_g, "K_{S} #rightarrow #pi#pi (MC truth)", "L")
leg.Draw()

pad2.cd()
frame2 = pad2.DrawFrame(p_min, 0.95, p_max, 1.05)
frame2.SetTitle(";p [GeV];Truth / New fit")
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

canvas.SaveAs("bb_new.pdf")
canvas.Close()

# --------------------------------------------------------------------------
# Diagnostic: compare band widths with vs. without correlations, at a few
# momenta, to see how much the correlations actually mattered.
# --------------------------------------------------------------------------
def mc_band_diagonal(vals, errs, p_grid, n_mc=N_MC, rng=rng):
    samples = rng.normal(loc=vals, scale=errs, size=(n_mc, len(vals)))
    curves = np.array([bethe_bloch_np(p_grid, *s) for s in samples])
    lo = np.nanpercentile(curves, 16, axis=0)
    hi = np.nanpercentile(curves, 84, axis=0)
    return lo, hi

truth_lo_diag, truth_hi_diag = mc_band_diagonal(truth_vals, truth_errs, p_grid)
data_lo_diag, data_hi_diag = mc_band_diagonal(data_vals, data_errs, p_grid)

print("\nBand-width comparison (correlated vs. diagonal-only):")
for p_test in [1.0, 3.0, 10.0, 24.0]:
    idx = np.argmin(np.abs(p_grid - p_test))
    w_truth_corr = truth_hi[idx] - truth_lo[idx]
    w_truth_diag = truth_hi_diag[idx] - truth_lo_diag[idx]
    w_data_corr = data_hi[idx] - data_lo[idx]
    w_data_diag = data_hi_diag[idx] - data_lo_diag[idx]
    print(f"p={p_test:5.1f}: truth corr/diag = {w_truth_corr:.4f}/{w_truth_diag:.4f} "
          f"({w_truth_corr/w_truth_diag:.2f}x)   "
          f"data corr/diag = {w_data_corr:.4f}/{w_data_diag:.4f} "
          f"({w_data_corr/w_data_diag:.2f}x)")

print("\nBand asymmetry check (truth-matched):")
for p_test in [1.0, 3.0, 10.0, 24.0]:
    idx = np.argmin(np.abs(p_grid - p_test))
    upper_half = truth_hi[idx] - truth_central[idx]
    lower_half = truth_central[idx] - truth_lo[idx]
    print(f"  p={p_test:5.1f}: upper={upper_half:.5f}  lower={lower_half:.5f}  "
          f"ratio(upper/lower)={upper_half/lower_half:.2f}")
    print("\nBand asymmetry check (truth-matched):")

for p_test in [1.0, 3.0, 10.0, 24.0]:
    idx = np.argmin(np.abs(p_grid - p_test))
    upper_half = data_hi[idx] - data_central[idx]
    lower_half = data_central[idx] - data_lo[idx]
    print(f"  p={p_test:5.1f}: upper={upper_half:.5f}  lower={lower_half:.5f}  "
          f"ratio(upper/lower)={upper_half/lower_half:.2f}")