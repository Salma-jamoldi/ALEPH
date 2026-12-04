import ROOT
ROOT.gROOT.SetBatch(True)
import os
import math
import ast
import numpy as np
import uproot
import awkward as ak

MASS_GEV = 0.13957

# --- Colors ---
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
blue_bloom   = ROOT.TColor.GetColor(3, 171, 197)

# --------------------------------------------------------------------------
# Labels. "truth" = pions from K_S (data), "data" = pions from 3-prong (data)
# --------------------------------------------------------------------------
LABEL_TRUTH = "K_{S} #rightarrow #pi^{+}#pi^{-} (data)"
LABEL_DATA = "Z #rightarrow #tau #tau, 3-prong (data)"
RATIO_TITLE = "K_{S} / 3-prong"
OUTPUT_PDF = "b_ks_vs_3prong_noflag_data_full.pdf"

# Axis ranges
Y_RANGE = (0.94, 1.6)          # main pad
RATIO_Y_RANGE = (0.95, 1.05)  # ratio pad


def bethe_bloch_np(p, P2, P3, P4, P5):
    """Vectorized (numpy) version, used for the band computation."""
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    return (1 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def corr_to_cov(corr, errs):
    """cov[i,j] = corr[i,j] * err[i] * err[j]."""
    corr = np.asarray(corr)
    errs = np.asarray(errs)
    return corr * np.outer(errs, errs)


# --------------------------------------------------------------------------
# Fitted parameters (P2..P5) and their uncertainties
# --------------------------------------------------------------------------
# Pions from K_S (data)
truth_vals = np.array([1.86421, 0.36043, 1.76795, 0.35376])
truth_errs = np.array([0.00185, 0.00482, 0.02081, 0.00510])
truth_corr = np.array([
    [ 1.0000, -0.1967, -0.7083, -0.4377],
    [-0.1967,  1.0000,  0.8093,  0.9673],
    [-0.7083,  0.8093,  1.0000,  0.9220],
    [-0.4377,  0.9673,  0.9220,  1.0000]
])

# Pions from 3-prong (data)
data_vals = np.array([1.57687, 0.33216, 4.73187, 0.52571])
data_errs = np.array([0.08888, 0.02010, 1.08785, 0.04255])
data_corr = np.array([
    [ 1.0000,  0.9898, -0.9711, -0.9905],
    [ 0.9898,  1.0000, -0.9839, -0.9609],
    [-0.9711, -0.9839,  1.0000,  0.9383],
    [-0.9905, -0.9609,  0.9383,  1.0000],
])

truth_cov = corr_to_cov(truth_corr, truth_errs)
data_cov = corr_to_cov(data_corr, data_errs)

p_min, p_max = 0.1, 20
n_grid = 200
p_grid = np.geomspace(p_min, p_max, n_grid)  # log-spaced, matches SetLogx()

N_MC = 50000
rng = np.random.default_rng(42)


def sample_curves(vals, cov, p_grid, n_mc=N_MC, rng=rng):
    """Toy Bethe-Bloch curves from the correlated Gaussian; also returns a mask of
    toys that are finite at every momentum."""
    samples = rng.multivariate_normal(mean=vals, cov=cov, size=n_mc,
                                      check_valid="warn", tol=1e-6)
    with np.errstate(invalid="ignore"):  # log of a negative argument
        curves = np.array([bethe_bloch_np(p_grid, *s) for s in samples])
    return curves, ~np.isnan(curves).any(axis=1)


def band(curves, valid, label=""):
    """16th/84th percentiles over the toys that are finite at all momenta."""
    n_bad = int((~valid).sum())
    if n_bad > 0:
        print(f"Warning [{label}]: {n_bad}/{len(valid)} toys with NaN removed.")
    good = curves[valid]
    return np.percentile(good, 16, axis=0), np.percentile(good, 84, axis=0)


truth_curves, truth_ok = sample_curves(truth_vals, truth_cov, p_grid)
data_curves, data_ok = sample_curves(data_vals, data_cov, p_grid)

truth_central = bethe_bloch_np(p_grid, *truth_vals)
data_central = bethe_bloch_np(p_grid, *data_vals)
truth_lo, truth_hi = band(truth_curves, truth_ok, "K_S")
data_lo, data_hi = band(data_curves, data_ok, "3-prong")

# --- Ratio (K_S / 3-prong): joint mask keeps the toy-by-toy pairing ---
both_ok = truth_ok & data_ok
ratio_curves = truth_curves[both_ok] / data_curves[both_ok]
ratio_central = truth_central / data_central
ratio_lo = np.percentile(ratio_curves, 16, axis=0)
ratio_hi = np.percentile(ratio_curves, 84, axis=0)


def make_band_graph(p_grid, lo, hi, fill_color):
    """Filled TGraph for a confidence band."""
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
# candidates of the bin. Each sample has its own dynamic bins.
# ##########################################################################
TREE_NAME = "events"
EPS = 1e-9
P_MIN, P_MAX = p_min, p_max

# Output folders of the two dynamic fits (each holds fit_parameters.txt and bin_edges.txt).
KS_FIT_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/data_range_dynamic"
TAU_FIT_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fits_Ztautau/3prong_mee/data_dynamic_new"

# --- K_S sample and its selection (same as the K_S dynamic fit) ---
NTUPLE_KS = "/eos/user/s/sjamoldi/k_short/data/data.root"
KS_LXY_MAX, KS_VZ_MAX, KS_QT_MIN = 30.0, 100.0, 0.11

# --- 3-prong sample and its selection (same as the 3-prong dynamic fit) ---
NTUPLE_3PRONG = "/eos/user/s/sjamoldi/new/data_try1.root"

# m_ll cuts on the higher- and lower-chi2 pair
CUT_HIGH_CHI2, CUT_LOW_CHI2 = 0.139, 0.142


def parse_fit_parameters(filepath):
    """fit_parameters.txt lines '<p_low>: ['v pm e', ...]' -> {round(p_low, 6): (value, error)}
    from the first entry (the Gaussian mean)."""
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
    """bin_edges.txt lines 'p_low p_high n_candidates n_in_window' -> {round(p_low, 6): p_high}."""
    edges = {}
    with open(filepath) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                edges[round(float(parts[0]), 6)] = float(parts[1])
    return edges


def mean_in_bins(p_all, bins):
    """{p_low: mean of p_all in [p_low, p_high)}; bin centre if the bin is empty."""
    out = {}
    for p_low, p_high in bins.items():
        in_bin = p_all[(p_all >= p_low) & (p_all < p_high)]
        if in_bin.size > 0:
            out[p_low] = float(in_bin.mean())
        else:
            print(f"Warning: no constituents in bin [{p_low}, {p_high}); falling back to bin centre.")
            out[p_low] = 0.5 * (p_low + p_high)
    return out


def bin_means_ks(bins):
    """Mean momentum of the K_S pions per bin (data): dE/dx > 0, both daughters pooled,
    Lxy < 30, |vz| < 100, qT > 0.11."""
    branches = ["ks_trk1_p", "ks_trk2_p",
                "ks_trk1_dEdx_wires_value", "ks_trk2_dEdx_wires_value",
                "ks_vx", "ks_vy", "ks_vz", "ks_qt"]
    a = uproot.concatenate(f"{NTUPLE_KS}:{TREE_NAME}", branches, library="ak")

    radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
    cand_sel = (radius < KS_LXY_MAX) & (abs(a["ks_vz"]) < KS_VZ_MAX) & (a["ks_qt"] > KS_QT_MIN)

    sel1 = cand_sel & (a["ks_trk1_dEdx_wires_value"] > 0)
    sel2 = cand_sel & (a["ks_trk2_dEdx_wires_value"] > 0)
    p1 = ak.to_numpy(ak.flatten(a["ks_trk1_p"][sel1], axis=None)).astype(np.float64)
    p2 = ak.to_numpy(ak.flatten(a["ks_trk2_p"][sel2], axis=None)).astype(np.float64)
    return mean_in_bins(np.concatenate([p1, p2]), bins)


def veto_mask(a):
    """Per-event mask of approach 1: exactly two opposite-sign converged pairs;
    m_ll(lower chi2) > CUT_LOW_CHI2 and m_ll(higher chi2) > CUT_HIGH_CHI2."""
    m = (a["tau3_pair_charge"] == 0) & (a["tau3_pair_converged"] == 1)
    n_sel = ak.to_numpy(ak.sum(m, axis=1))
    mee = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_mee"][m], np.float64), 2, axis=1, clip=True), np.nan))
    chi = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_chi2"][m], np.float64), 2, axis=1, clip=True), np.nan))
    first_low = chi[:, 0] <= chi[:, 1]          # ties: first pair is the lower one, as in C++
    mll_low = np.where(first_low, mee[:, 0], mee[:, 1])
    mll_high = np.where(first_low, mee[:, 1], mee[:, 0])
    return (n_sel == 2) & (mll_low > CUT_LOW_CHI2) & (mll_high > CUT_HIGH_CHI2)


def bin_means_3prong(bins):
    """Mean momentum of the 3-prong pions per bin (data). Event level: at least one track,
    exactly two opposite-sign converged pairs, and the m_ll veto of approach 1 (no
    isChargedHad requirement). Track level: dE/dx > 0."""
    branches = ["pfcand3_p", "pfcand3_dEdx_wires_value",
                "tau3_pair_charge", "tau3_pair_converged", "tau3_pair_mee", "tau3_pair_chi2"]
    a = uproot.concatenate(f"{NTUPLE_3PRONG}:{TREE_NAME}", branches, library="ak")

    ev_sel = ak.to_numpy(ak.num(a["pfcand3_p"], axis=1) > 0) & veto_mask(a)
    print(f"3-prong events: {len(ev_sel)}, passing the selection: {int(ev_sel.sum())}")

    trk_sel = ev_sel & (a["pfcand3_dEdx_wires_value"] > 0)
    p = ak.to_numpy(ak.flatten(a["pfcand3_p"][trk_sel], axis=None)).astype(np.float64)
    print(f"3-prong selected candidates: {len(p)}")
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


def build_ratio_points(g_truth, lows_truth, g_data, lows_data):
    """Ratio K_S / 3-prong for the fitted points.
    - Same bins in both samples: point-by-point ratio, errors of the two independent points combined.
    - Different bins (each sample has its own dynamic bins): each K_S point is divided by the
      3-prong Bethe-Bloch curve at the K_S point's momentum, with the K_S point error only
      (the curve uncertainty is the band)."""
    if set(lows_truth) == set(lows_data):
        print("Ratio points: same bins in both samples, point-by-point ratio")
        idx_t = {p: i for i, p in enumerate(lows_truth)}
        idx_d = {p: i for i, p in enumerate(lows_data)}
        pts = []
        for p_low in sorted(idx_t):
            i, j = idx_t[p_low], idx_d[p_low]
            xt, t, et = g_truth.GetPointX(i), g_truth.GetPointY(i), g_truth.GetErrorY(i)
            xd, d, ed = g_data.GetPointX(j), g_data.GetPointY(j), g_data.GetErrorY(j)
            if d == 0 or t == 0:
                continue
            r = t / d
            pts.append((0.5 * (xt + xd), r, abs(r) * math.sqrt((et / t) ** 2 + (ed / d) ** 2)))
    else:
        print("Ratio points: the samples have different bins, using K_S points / 3-prong curve")
        pts = []
        for i in range(g_truth.GetN()):
            x, y, ey = g_truth.GetPointX(i), g_truth.GetPointY(i), g_truth.GetErrorY(i)
            ref = float(bethe_bloch_np(x, *data_vals))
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
t_blue = ROOT.TColor.GetColorTransparent(blue_bloom, 0.5)

band_truth_g = make_band_graph(p_grid, truth_lo, truth_hi, t_blue)
band_data_g = make_band_graph(p_grid, data_lo, data_hi, t_pink)
curve_truth_g = make_curve_graph(p_grid, truth_central, blue_bloom)
curve_data_g = make_curve_graph(p_grid, data_central, pink_flora)
band_ratio_g = make_band_graph(p_grid, ratio_lo, ratio_hi, t_purple)
curve_ratio_g = make_curve_graph(p_grid, ratio_central, purple_tecna)

graph_truth, lows_truth = build_dedx_graph(KS_FIT_DIR, bin_means_ks)
graph_data, lows_data = build_dedx_graph(TAU_FIT_DIR, bin_means_3prong)

graph_truth.SetMarkerStyle(20)
graph_truth.SetMarkerColor(blue_bloom)
graph_truth.SetLineColor(blue_bloom)

graph_data.SetMarkerStyle(20)
graph_data.SetMarkerColor(pink_flora)
graph_data.SetLineColor(pink_flora)

graph_ratio = build_ratio_points(graph_truth, lows_truth, graph_data, lows_data)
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

band_data_g.Draw("F SAME")
band_truth_g.Draw("F SAME")
curve_truth_g.Draw("L SAME")
curve_data_g.Draw("L SAME")
graph_truth.Draw("P SAME")
graph_data.Draw("P SAME")

leg = ROOT.TLegend(0.325, 0.58, 0.70, 0.88)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(band_truth_g, LABEL_TRUTH + " 1#sigma band", "F")
leg.AddEntry(band_data_g, LABEL_DATA + " 1#sigma band", "F")
leg.AddEntry(curve_truth_g, LABEL_TRUTH, "L")
leg.AddEntry(curve_data_g, LABEL_DATA, "L")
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
canvas.Close()
print(f"Saved {OUTPUT_PDF}")


# --------------------------------------------------------------------------
# Diagnostics: effect of the correlations on the band width, and band asymmetry
# --------------------------------------------------------------------------
def mc_band_diagonal(vals, errs, p_grid, n_mc=N_MC, rng=rng):
    samples = rng.normal(loc=vals, scale=errs, size=(n_mc, len(vals)))
    with np.errstate(invalid="ignore"):
        curves = np.array([bethe_bloch_np(p_grid, *s) for s in samples])
    return band(curves, ~np.isnan(curves).any(axis=1))


truth_lo_diag, truth_hi_diag = mc_band_diagonal(truth_vals, truth_errs, p_grid)
data_lo_diag, data_hi_diag = mc_band_diagonal(data_vals, data_errs, p_grid)

test_ps = [0.2, 1.0, 3.0, 10.0, 20.0]

print("\nBand-width comparison (correlated vs. diagonal-only):")
for p_test in test_ps:
    idx = np.argmin(np.abs(p_grid - p_test))
    w_t_c = truth_hi[idx] - truth_lo[idx]
    w_t_d = truth_hi_diag[idx] - truth_lo_diag[idx]
    w_d_c = data_hi[idx] - data_lo[idx]
    w_d_d = data_hi_diag[idx] - data_lo_diag[idx]
    print(f"p={p_test:5.1f}: K_S corr/diag = {w_t_c:.4f}/{w_t_d:.4f} ({w_t_c/w_t_d:.2f}x)   "
          f"3-prong corr/diag = {w_d_c:.4f}/{w_d_d:.4f} ({w_d_c/w_d_d:.2f}x)")


def asymmetry_report(name, central, lo, hi):
    print(f"\nBand asymmetry check ({name}):")
    for p_test in test_ps:
        idx = np.argmin(np.abs(p_grid - p_test))
        up = hi[idx] - central[idx]
        down = central[idx] - lo[idx]
        print(f"  p={p_test:5.1f}: upper={up:.5f}  lower={down:.5f}  ratio(upper/lower)={up/down:.2f}")


asymmetry_report("K_S pions (data)", truth_central, truth_lo, truth_hi)
asymmetry_report("3-prong pions (data)", data_central, data_lo, data_hi)