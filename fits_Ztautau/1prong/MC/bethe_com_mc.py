import ROOT
import math
import numpy as np

MASS_GEV = 0.13957
OUTPUT_DIR = "bethe_bloch_dir"

# --- Colors ---
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
green_layla  = ROOT.TColor.GetColor(80, 173, 73)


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
truth_vals = np.array([1.81454, 0.37725, 3.26832, 0.39040])
truth_errs = np.array([0.02889, 0.00381, 0.51742, 0.01735])

nottruth_vals = np.array([1.81733, 0.38317, 3.27943, 0.39491])
nottruth_errs = np.array([0.02950, 0.00417, 0.51741, 0.01755])

# --- Correlation matrices (P1..P5 order) ---
truth_corr = np.array([
    [ 1.0000,  0.7158, -0.9602, -0.9818],
    [ 0.7158,  1.0000, -0.7853, -0.5707],
    [-0.9602, -0.7853,  1.0000,  0.9144],
    [-0.9818, -0.5707,  0.9144,  1.0000],
])

nottruth_corr= np.array([
    [ 1.0000,  0.7776, -0.9595, -0.9822],
    [ 0.7776,  1.0000, -0.8373, -0.6461],
    [-0.9595, -0.8373,  1.0000,  0.9134],
    [-0.9822, -0.6461,  0.9134,  1.0000],
])

truth_cov = corr_to_cov(truth_corr, truth_errs)
nottruth_cov = corr_to_cov(nottruth_corr, nottruth_errs)

p_min, p_max = 1.0, 24.0
n_grid = 200
p_grid = np.geomspace(p_min, p_max, n_grid)  # log-spaced, matches SetLogx()

N_MC = 50000
rng = np.random.default_rng(42)

def mc_band_correlated(vals, cov, p_grid, n_mc=N_MC, rng=rng):
    samples = rng.multivariate_normal(mean=vals, cov=cov, size=n_mc,
                                       check_valid="warn", tol=1e-6)

    with np.errstate(invalid="ignore"):  # suppress the expected log-of-negative warnings
        curves = np.array([bethe_bloch_np(p_grid, *s) for s in samples])

    central = bethe_bloch_np(p_grid, *vals)

    n_bad = np.isnan(curves).any(axis=1).sum()
    if n_bad > 0:
        print(f"Warning: {n_bad}/{n_mc} sampled parameter sets produced "
              f"unphysical (NaN) curves at some p and were excluded from the percentile calc.")

    lo = np.nanpercentile(curves, 16, axis=0)   # <-- nanpercentile, not percentile
    hi = np.nanpercentile(curves, 84, axis=0)
    return central, lo, hi, curves


truth_central, truth_lo, truth_hi, truth_curves = mc_band_correlated(truth_vals, truth_cov, p_grid)
nottruth_central, nottruth_lo, nottruth_hi, nottruth_curves = mc_band_correlated(nottruth_vals, nottruth_cov, p_grid)

# --- Ratio (truth / not-truth), with MC-propagated band ---
ratio_curves = truth_curves / nottruth_curves
ratio_central = truth_central / nottruth_central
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


# --- Build graphs ---
t_pink   = ROOT.TColor.GetColorTransparent(pink_flora, 0.25)
t_purple = ROOT.TColor.GetColorTransparent(purple_tecna, 0.40)
t_green  = ROOT.TColor.GetColorTransparent(green_layla, 0.50)

band_truth_g    = make_band_graph(p_grid, truth_lo, truth_hi, t_pink)
band_nottruth_g = make_band_graph(p_grid, nottruth_lo, nottruth_hi, t_green)

curve_truth_g    = make_curve_graph(p_grid, truth_central, pink_flora)
curve_nottruth_g = make_curve_graph(p_grid, nottruth_central, green_layla)

band_ratio_g  = make_band_graph(p_grid, ratio_lo, ratio_hi, t_purple)
curve_ratio_g = make_curve_graph(p_grid, ratio_central, purple_tecna)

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

band_nottruth_g.Draw("F SAME")
band_truth_g.Draw("F SAME")
curve_truth_g.Draw("L SAME")
curve_nottruth_g.Draw("L SAME")

leg = ROOT.TLegend(0.20, 0.65, 0.50, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)

leg.AddEntry(band_truth_g, "  1#sigma band (correlated)", "F")
leg.AddEntry(band_nottruth_g, "  1#sigma band (correlated)", "F")
leg.AddEntry(curve_truth_g, "Truth-matched fit", "L")
leg.AddEntry(curve_nottruth_g, "Not truth-matched fit", "L")
leg.Draw()

pad2.cd()
frame2 = pad2.DrawFrame(p_min, 0.85, p_max, 1.15)
frame2.SetTitle(";p [GeV];Truth / Not-truth")
frame2.GetYaxis().SetNdivisions(5)
frame2.GetYaxis().SetTitleSize(0.09)
frame2.GetXaxis().SetLabelSize(0.09)
frame2.GetXaxis().SetTitleSize(0.09)
frame2.GetYaxis().SetLabelSize(0.09)
frame2.GetYaxis().SetTitleOffset(0.55)
frame2.GetXaxis().SetTitleOffset(1.2)

band_ratio_g.Draw("F SAME")
curve_ratio_g.Draw("L SAME")

one_line = ROOT.TLine(p_min, 1.0, p_max, 1.0)
one_line.SetLineColor(ROOT.kBlack)
one_line.SetLineStyle(2)
one_line.Draw("SAME")

canvas.SaveAs("bethe_bloch_truth_vs_nottruth_with_bands_ratio_correlated_both.pdf")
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
nottruth_lo_diag, nottruth_hi_diag = mc_band_diagonal(nottruth_vals, nottruth_errs, p_grid)

print("\nBand-width comparison (correlated vs. diagonal-only):")
for p_test in [1.0, 3.0, 10.0, 24.0]:
    idx = np.argmin(np.abs(p_grid - p_test))
    w_truth_corr = truth_hi[idx] - truth_lo[idx]
    w_truth_diag = truth_hi_diag[idx] - truth_lo_diag[idx]
    w_not_corr = nottruth_hi[idx] - nottruth_lo[idx]
    w_not_diag = nottruth_hi_diag[idx] - nottruth_lo_diag[idx]
    print(f"p={p_test:5.1f}: truth corr/diag = {w_truth_corr:.4f}/{w_truth_diag:.4f} "
          f"({w_truth_corr/w_truth_diag:.2f}x)   "
          f"not-truth corr/diag = {w_not_corr:.4f}/{w_not_diag:.4f} "
          f"({w_not_corr/w_not_diag:.2f}x)")

print("\nBand asymmetry check (truth-matched):")
for p_test in [1.0, 3.0, 10.0, 24.0]:
    idx = np.argmin(np.abs(p_grid - p_test))
    upper_half = truth_hi[idx] - truth_central[idx]
    lower_half = truth_central[idx] - truth_lo[idx]
    print(f"  p={p_test:5.1f}: upper={upper_half:.5f}  lower={lower_half:.5f}  "
          f"ratio(upper/lower)={upper_half/lower_half:.2f}")