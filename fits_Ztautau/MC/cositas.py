import ROOT
import math
import numpy as np

MASS_GEV = 0.13957
OUTPUT_DIR = "bethe_bloch_dir"

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
green_layla  = ROOT.TColor.GetColor(80, 173, 73)

band_pink  = ROOT.TColor.GetColorTransparent(pink_flora, 0.25)
band_green = ROOT.TColor.GetColorTransparent(green_layla, 0.25)


def bethe_bloch_np(p, P1, P2, P3, P4, P5):
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    return (P1 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def corr_to_cov(corr, errs):
    corr = np.asarray(corr)
    errs = np.asarray(errs)
    return corr * np.outer(errs, errs)


def jacobian_numeric(p_grid, vals, rel_step=1e-5):
    """Numerical (central-difference) Jacobian of bethe_bloch_np w.r.t. each
    parameter, evaluated at `vals`, over the full p_grid at once.
    Returns array of shape (len(p_grid), len(vals))."""
    n_par = len(vals)
    J = np.zeros((len(p_grid), n_par))
    for i in range(n_par):
        step = max(abs(vals[i]) * rel_step, 1e-8)
        vals_up = vals.copy(); vals_up[i] += step
        vals_dn = vals.copy(); vals_dn[i] -= step
        f_up = bethe_bloch_np(p_grid, *vals_up)
        f_dn = bethe_bloch_np(p_grid, *vals_dn)
        J[:, i] = (f_up - f_dn) / (2 * step)
    return J


def linear_band(p_grid, vals, cov):
    """1-sigma band via first-order error propagation: sigma_f^2 = J^T C J
    at each point, computed independently per p_grid point."""
    central = bethe_bloch_np(p_grid, *vals)
    J = jacobian_numeric(p_grid, vals)          # (n_grid, n_par)
    # sigma_f^2(p) = J(p) . C . J(p)  -> do it row-by-row
    var_f = np.einsum('gi,ij,gj->g', J, cov, J)
    sigma_f = np.sqrt(np.clip(var_f, 0, None))  # guard tiny negative numerical noise
    return central, central - sigma_f, central + sigma_f


# --- Fitted parameters, errors, correlation matrices (as before) ---
truth_vals = np.array([1.00823, 1.82685, 0.38363, 2.89398, 0.38203])
truth_errs = np.array([0.04662, 0.03421, 0.02790, 0.55948, 0.02097])
nottruth_vals = np.array([0.95715, 1.83580, 0.36040, 2.98137, 0.39686])
nottruth_errs = np.array([0.06996, 0.03865, 0.04076, 0.58930, 0.02596])

truth_corr = np.array([
    [ 1.0000, -0.3734,  0.9893,  0.0034, -0.0953],
    [-0.3734,  1.0000, -0.3221, -0.9077, -0.8665],
    [ 0.9893, -0.3221,  1.0000, -0.0607, -0.1147],
    [ 0.0034, -0.9077, -0.0607,  1.0000,  0.9267],
    [-0.0953, -0.8665, -0.1147,  0.9267,  1.0000],
])
nottruth_corr = np.array([
    [ 1.0000, -0.3553,  0.9965, -0.0809, -0.4497],
    [-0.3553,  1.0000, -0.3130, -0.8717, -0.6642],
    [ 0.9965, -0.3130,  1.0000, -0.1331, -0.4765],
    [-0.0809, -0.8717, -0.1331,  1.0000,  0.8638],
    [-0.4497, -0.6642, -0.4765,  0.8638,  1.0000],
])

truth_cov = corr_to_cov(truth_corr, truth_errs)
nottruth_cov = corr_to_cov(nottruth_corr, nottruth_errs)

p_min, p_max = 1.0, 24.0
n_grid = 200
p_grid = np.geomspace(p_min, p_max, n_grid)

truth_central, truth_lo, truth_hi = linear_band(p_grid, truth_vals, truth_cov)
nottruth_central, nottruth_lo, nottruth_hi = linear_band(p_grid, nottruth_vals, nottruth_cov)

# --- Ratio band, also via linear propagation of the ratio function ---
def ratio_band(p_grid, vals_a, cov_a, vals_b, cov_b):
    """Treat truth and not-truth as independent fits; propagate the ratio
    f_a/f_b using the combined (block-diagonal) covariance."""
    def ratio_fn(p, params):
        na = len(vals_a)
        pa, pb = params[:na], params[na:]
        return bethe_bloch_np(p, *pa) / bethe_bloch_np(p, *pb)

    vals_combined = np.concatenate([vals_a, vals_b])
    n_a, n_b = len(vals_a), len(vals_b)
    cov_combined = np.zeros((n_a + n_b, n_a + n_b))
    cov_combined[:n_a, :n_a] = cov_a
    cov_combined[n_a:, n_a:] = cov_b  # off-block stays 0: independent samples

    central = ratio_fn(p_grid, vals_combined)
    n_par = len(vals_combined)
    J = np.zeros((len(p_grid), n_par))
    for i in range(n_par):
        step = max(abs(vals_combined[i]) * 1e-5, 1e-8)
        v_up = vals_combined.copy(); v_up[i] += step
        v_dn = vals_combined.copy(); v_dn[i] -= step
        J[:, i] = (ratio_fn(p_grid, v_up) - ratio_fn(p_grid, v_dn)) / (2 * step)
    var_f = np.einsum('gi,ij,gj->g', J, cov_combined, J)
    sigma_f = np.sqrt(np.clip(var_f, 0, None))
    return central, central - sigma_f, central + sigma_f


ratio_central, ratio_lo, ratio_hi = ratio_band(p_grid, truth_vals, truth_cov, nottruth_vals, nottruth_cov)


def make_band_graph(p_grid, lo, hi, fill_color):
    n = len(p_grid)
    g = ROOT.TGraph(2 * n)
    for i in range(n):
        g.SetPoint(i, p_grid[i], hi[i])
    for i in range(n):
        g.SetPoint(n + i, p_grid[n - 1 - i], lo[n - 1 - i])
    g.SetFillColor(fill_color)
    g.SetLineColor(fill_color)
    return g


def make_curve_graph(p_grid, y, color, width=2, style=1):
    g = ROOT.TGraph(len(p_grid))
    for i, (p, v) in enumerate(zip(p_grid, y)):
        g.SetPoint(i, p, v)
    g.SetLineColor(color)
    g.SetLineWidth(width)
    g.SetLineStyle(style)
    return g


band_truth_g    = make_band_graph(p_grid, truth_lo, truth_hi, band_pink)
band_nottruth_g = make_band_graph(p_grid, nottruth_lo, nottruth_hi, band_green)
curve_truth_g    = make_curve_graph(p_grid, truth_central, pink_flora)
curve_nottruth_g = make_curve_graph(p_grid, nottruth_central, green_layla)
band_ratio_g  = make_band_graph(p_grid, ratio_lo, ratio_hi, ROOT.TColor.GetColorTransparent(purple_tecna, 0.3))
curve_ratio_g = make_curve_graph(p_grid, ratio_central, purple_tecna)

canvas = ROOT.TCanvas("c1", " ", 900, 800)
pad1 = ROOT.TPad("pad1", "pad1", 0, 0.3, 1, 1.0)
pad2 = ROOT.TPad("pad2", "pad2", 0, 0.0, 1, 0.3)
pad1.SetBottomMargin(0.02); pad1.SetLeftMargin(0.12); pad1.SetLogx()
pad2.SetTopMargin(0.02); pad2.SetBottomMargin(0.35); pad2.SetLeftMargin(0.12); pad2.SetLogx()
pad1.Draw(); pad2.Draw()

pad1.cd()
frame1 = pad1.DrawFrame(p_min, 0.8, p_max, 1.6)
frame1.SetTitle(" ;;#LT dE/dx #GT")
frame1.GetXaxis().SetLabelSize(0)
band_truth_g.Draw("F SAME")
band_nottruth_g.Draw("F SAME")
curve_truth_g.Draw("L SAME")
curve_nottruth_g.Draw("L SAME")

leg = ROOT.TLegend(0.25, 0.65, 0.55, 0.85)
leg.SetBorderSize(0); leg.SetFillStyle(0)
leg.AddEntry(curve_truth_g, "Truth-matched fit", "L")
leg.AddEntry(band_truth_g, "  1#sigma (linear propagation)", "F")
leg.AddEntry(curve_nottruth_g, "Not truth-matched fit", "L")
leg.AddEntry(band_nottruth_g, "  1#sigma (linear propagation)", "F")
leg.Draw()

pad2.cd()
frame2 = pad2.DrawFrame(p_min, 0.85, p_max, 1.15)
frame2.SetTitle(";p [GeV];Truth / Not-truth")
frame2.GetYaxis().SetNdivisions(5)
frame2.GetYaxis().SetTitleSize(0.09); frame2.GetXaxis().SetLabelSize(0.09)
frame2.GetXaxis().SetTitleSize(0.09); frame2.GetYaxis().SetLabelSize(0.09)
frame2.GetYaxis().SetTitleOffset(0.55); frame2.GetXaxis().SetTitleOffset(1.2)
band_ratio_g.Draw("F SAME")
curve_ratio_g.Draw("L SAME")

one_line = ROOT.TLine(p_min, 1.0, p_max, 1.0)
one_line.SetLineColor(ROOT.kBlack); one_line.SetLineStyle(2)
one_line.Draw("SAME")

canvas.SaveAs("bethe_bloch_truth_vs_nottruth_linear_propagation.png")
canvas.Close()