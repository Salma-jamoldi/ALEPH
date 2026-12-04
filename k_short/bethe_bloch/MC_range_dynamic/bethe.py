import ROOT
ROOT.gROOT.SetBatch(True)
import os
import ast
import math
import uproot
import numpy as np
import awkward as ak

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# Folder written by fit_dynamic_bins.py: it holds fit_parameters.txt
# (p_low -> fit parameters) and bin_edges.txt (p_low, p_high, counts).
FIT_DIR = "MC_range_dynamic"
FIT_PARAMS_PATH = os.path.join("fit_parameters.txt")
BIN_EDGES_PATH = os.path.join("bin_edges.txt")

PARTICLE_NAME = "pion"                   # used in plot titles / output names
MASS_GEV = 0.13957                      # charged-particle mass, GeV (K+/-: 0.493677, pi: 0.13957, p: 0.93827)
OUTPUT_DIR = "bethe_bloch_fit"

NTUPLE_PATH = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
TREE_NAME = "events"
MOMENTUM_BRANCH = "ks_trk1_p"      # momentum of the first K_S daughter
MOMENTUM_BRANCH1 = "ks_trk2_p"     # momentum of the second K_S daughter
DEDX_BRANCH = "ks_trk1_dEdx_wires_value"
DEDX_BRANCH1 = "ks_trk2_dEdx_wires_value"
PDG_BRANCH = "ks_trk1_truePdg"
PDG_BRANCH1 = "ks_trk2_truePdg"

# Momentum range of the fit and of the plot. The binning itself (0.1-5 GeV with
# 10000 candidates per bin, then 1 GeV steps up to 20 GeV) is defined in
# fit_dynamic_bins.py and read from bin_edges.txt.
P_MIN = 0.1
P_MAX = 20.0

# Candidate selection. These must match the cuts of the dE/dx fits, otherwise
# the bin-mean momenta do not describe the same candidates as the fitted values.
# Units: cm (check with a histogram of ks_vx / ks_vz; use mm values if needed).
LXY_MAX = 30.0    # transverse decay radius upper bound
VZ_MAX = 100.0    # |z| of the decay vertex
QT_MIN = 0.11     # Armenteros qT cut (removes Lambda and gamma conversions)

VX_BRANCH = "ks_vx"
VY_BRANCH = "ks_vy"
VZ_BRANCH = "ks_vz"
QT_BRANCH = "ks_qt"

EPS = 1e-9

PARAM_ORDER = ["mean1", "width1", "width2", "alpha", "n", "alpha_1", "n1", "n_sig1"]
MEAN_IDX = 0   # the first entry of each line of fit_parameters.txt is the value plotted

os.makedirs(OUTPUT_DIR, exist_ok=True)


def parse_fit_parameters(filepath):
    """
    Parse fit_parameters.txt, lines of the form
        <p_low>: ['v pm e', 'v pm e', ...]
    Returns {round(p_low, 6): (value, error)} from the first entry of each line.
    """
    means = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val_str = line.split(":", 1)
            val_list = ast.literal_eval(val_str.strip())
            val_part, err_part = val_list[MEAN_IDX].split("pm")
            means[round(float(key_str.strip()), 6)] = (float(val_part.strip()), float(err_part.strip()))
    return means


def read_bin_edges(filepath):
    """Read bin_edges.txt (p_low p_high n_candidates n_in_window) into
    {round(p_low, 6): p_high}."""
    edges = {}
    with open(filepath) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            edges[round(float(parts[0]), 6)] = float(parts[1])
    return edges


def compute_bin_mean_momentum(ntuple_path, tree_name, bins):
    """
    Returns {p_low: mean momentum of the pions used in the dE/dx fit with
    p in [p_low, p_high)} for bins = {p_low: p_high}. The candidates are the
    same as in the fits, for every bin:

        trk1: momentum  in bin && |mc_pdg|  == 211 && dE/dx  > 0
        trk2: momentum1 in bin && |mc_pdg1| == 211 && dE/dx1 > 0

    with, for both tracks, Lxy < LXY_MAX, |vz| < VZ_MAX and qT > QT_MIN.
    Both candidate sets are pooled before averaging. Falls back to the bin
    centre if a bin has zero entries.
    """
    # uproot.concatenate expands the '*' wildcard (uproot.open does not)
    arrays = uproot.concatenate(
        f"{ntuple_path}:{tree_name}",
        [MOMENTUM_BRANCH, MOMENTUM_BRANCH1, PDG_BRANCH, PDG_BRANCH1,
         DEDX_BRANCH, DEDX_BRANCH1, VX_BRANCH, VY_BRANCH, VZ_BRANCH, QT_BRANCH],
        library="ak",
    )

    radius = np.sqrt(arrays[VX_BRANCH] ** 2 + arrays[VY_BRANCH] ** 2)

    # Per-candidate selection (same shape as the track branches)
    cand_sel = ((radius < LXY_MAX) & (abs(arrays[VZ_BRANCH]) < VZ_MAX)
                & (arrays[QT_BRANCH] > QT_MIN))

    sel1 = cand_sel & (abs(arrays[PDG_BRANCH]) == 211) & (arrays[DEDX_BRANCH] > 0)
    sel2 = cand_sel & (abs(arrays[PDG_BRANCH1]) == 211) & (arrays[DEDX_BRANCH1] > 0)

    # Flatten (works whether the branches are jagged or scalar per event);
    # float64 so the comparison with the exact bin edges matches the fit
    p1 = ak.to_numpy(ak.flatten(arrays[MOMENTUM_BRANCH][sel1], axis=None)).astype(np.float64)
    p2 = ak.to_numpy(ak.flatten(arrays[MOMENTUM_BRANCH1][sel2], axis=None)).astype(np.float64)
    p_all = np.concatenate([p1, p2])

    bin_means = {}
    for p_low, p_high in bins.items():
        in_bin = p_all[(p_all >= p_low) & (p_all < p_high)]
        if in_bin.size > 0:
            bin_means[p_low] = float(in_bin.mean())
        else:
            print(f"Warning: no constituents in bin [{p_low}, {p_high}); "
                  f"falling back to bin centre.")
            bin_means[p_low] = 0.5 * (p_low + p_high)
    return bin_means


means = parse_fit_parameters(FIT_PARAMS_PATH)
edges = read_bin_edges(BIN_EDGES_PATH)

p_lows = [p for p in sorted(means.keys())
          if P_MIN - EPS <= p < P_MAX - EPS and p in edges]
missing = [p for p in means if p not in edges]
if missing:
    print(f"Warning: {len(missing)} bins in fit_parameters.txt have no entry in bin_edges.txt and are skipped")
bins = {p: edges[p] for p in p_lows}

# Momentum at bin mean (from the ntuple, not the geometric bin centre),
# fitted value and its fit uncertainty
bin_mean_p = compute_bin_mean_momentum(NTUPLE_PATH, TREE_NAME, bins)
p_vals = [bin_mean_p[p_low] for p_low in p_lows]
mean_vals = [means[p_low][0] for p_low in p_lows]
mean_errs = [means[p_low][1] for p_low in p_lows]

n_points = len(p_vals)
print(f"Using {n_points} momentum bins from {p_lows[0]:.4f} to {bins[p_lows[-1]]:.4f} GeV")

graph = ROOT.TGraphErrors(n_points)
for idx, (p, m, e) in enumerate(zip(p_vals, mean_vals, mean_errs)):
    graph.SetPoint(idx, p, m)
    graph.SetPointError(idx, 0.0, e)  # no x-uncertainty; only the fitted value's error on y

graph.SetTitle(f"{PARTICLE_NAME} dE/dx vs momentum;p [GeV];#LT dE/dx #GT")
graph.SetMarkerStyle(20)
graph.SetMarkerColor(ROOT.kBlack)
graph.SetLineColor(ROOT.kBlack)


# --------------------------------------------------------------------------
# ALEPH-style semi-empirical Bethe-Bloch parametrization, 5 free parameters:
#
#   <dE/dx>(betagamma) = P1/beta^P4 * (P2 - beta^P4 - ln(P3 + (1/betagamma)^P5))
#
# beta and betagamma are computed from momentum p and the fixed particle
# mass (MASS_GEV), not fitted — only P1..P5 float (par[0..4]).
# --------------------------------------------------------------------------
"""
def aleph_bethe_bloch(x, par):
    p = x[0]
    m = MASS_GEV
    beta = p / math.sqrt(p * p + m * m)
    betagamma = p / m
    P1, P2, P3, P4, P5 = par[0], par[1], par[2], par[3], par[4]
    return (P1 / beta ** P4) * (P2 - beta ** P4 - math.log(P3 + (1.0 / betagamma) ** P5))

PAR_NAMES = ["P1", "P2", "P3", "P4", "P5"]

f_bb = ROOT.TF1("aleph_bb", aleph_bethe_bloch, P_MIN, P_MAX, 5)
"""

def aleph_bethe_bloch(x, par):
    p = x[0]
    m = MASS_GEV
    beta = p / math.sqrt(p * p + m * m)
    betagamma = p / m
    P2, P3, P4, P5 = par[0], par[1], par[2], par[3]
    return ( 1.0 / beta ** P4) * (P2 - beta ** P4 - math.log(P3 + (1.0 / betagamma) ** P5))

PAR_NAMES = ["P1", "P2", "P3", "P4"]

f_bb = ROOT.TF1("aleph_bb", aleph_bethe_bloch, P_MIN, P_MAX, 5)

# Reasonable generic starting values/bounds — adjust if the fit doesn't
# converge, these are not species-specific tuned values.
f_bb.SetParameters(1.0, 1.0, 1.0, 1.0, 1.0)
f_bb.SetParLimits(0, 0, 10)     # P1
f_bb.SetParLimits(1, 0, 10)     # P2
f_bb.SetParLimits(2, 0, 50.0)   # P3
f_bb.SetParLimits(3, 0, 10.0)   # P4
f_bb.SetParNames(*PAR_NAMES)
f_bb.SetLineWidth(3)
pink_flora = ROOT.TColor.GetColor(211, 41, 104)
f_bb.SetLineColor(pink_flora)

fit_result = graph.Fit(f_bb, "S R")  # S: save result, R: use function's own range
print(f"\nFit status: {int(fit_result.Status())}, covariance quality: {fit_result.CovMatrixStatus()}")
print(f"points in graph: {graph.GetN()}, points used in fit: {f_bb.GetNumberFitPoints()}")
print("Fitted parameters:")
for i, name in enumerate(PAR_NAMES):
    print(f"  {name} = {f_bb.GetParameter(i):.5f} +- {f_bb.GetParError(i):.5f}")
print(f"chi2/ndf = {f_bb.GetChisquare():.2f} / {f_bb.GetNDF()} = {f_bb.GetChisquare()/f_bb.GetNDF():.3f}")


# --------------------------------------------------------------------------
# Plot: data points + fitted curve, with a pull panel underneath.
# --------------------------------------------------------------------------
canvas = ROOT.TCanvas("canvas_bb", " ", 900, 800)
pad1 = ROOT.TPad("pad1", "pad1", 0, 0.3, 1, 1.0)
pad2 = ROOT.TPad("pad2", "pad2", 0, 0.0, 1, 0.3)
pad1.SetBottomMargin(0.02)
pad1.SetLeftMargin(0.12)
pad1.SetLogx()
pad2.SetTopMargin(0.02)
pad2.SetLogx()
pad2.SetBottomMargin(0.35)
pad2.SetLeftMargin(0.12)
pad1.Draw()
pad2.Draw()

pad1.cd()
graph.GetXaxis().SetLimits(P_MIN, P_MAX)
graph.GetXaxis().SetLabelSize(0)
graph.Draw("AP")
f_bb.Draw("SAME")

leg = ROOT.TLegend(0.20, 0.65, 0.45, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(graph, "Fitted dE/dx (per bin)", "P")
leg.AddEntry(f_bb, "ALEPH modified Bethe-Bloch", "L")
leg.Draw()


def make_pull_graph(graph, func):
    """TGraphErrors of (y_data - y_fit) / sigma_y per point, with unit y-error bars."""
    pull_graph = ROOT.TGraphErrors(graph.GetN())
    for i in range(graph.GetN()):
        x = graph.GetPointX(i)
        y = graph.GetPointY(i)
        ey = graph.GetErrorY(i)

        y_fit = func.Eval(x)
        pull = (y - y_fit) / ey if ey > 0 else 0.0

        pull_graph.SetPoint(i, x, pull)
        pull_graph.SetPointError(i, 0.0, 1.0 if ey > 0 else 0.0)
    return pull_graph


pad2.cd()
resid_graph = make_pull_graph(graph, f_bb)
resid_graph.SetTitle(";p [GeV];Pull")
resid_graph.SetMarkerStyle(20)
resid_graph.GetXaxis().SetLimits(P_MIN, P_MAX)
resid_graph.GetYaxis().SetRangeUser(-5, 5)
resid_graph.GetYaxis().SetNdivisions(5)
resid_graph.GetYaxis().SetTitleSize(0.07)
resid_graph.GetXaxis().SetLabelSize(0.07)
resid_graph.GetXaxis().SetTitleSize(0.07)
resid_graph.GetYaxis().SetLabelSize(0.07)
resid_graph.GetXaxis().SetTitleOffset(1.2)
resid_graph.Draw("AP")

zero_line = ROOT.TLine(P_MIN, 0, P_MAX, 0)
zero_line.SetLineColor(ROOT.kBlack)
zero_line.SetLineWidth(2)
zero_line.Draw("same")

out_path = os.path.join(OUTPUT_DIR, "bethe_bloch_dynami_4params.pdf")
canvas.SaveAs(out_path)
canvas.Close()

print(f"\nPlot saved to: {out_path}")

# --------------------------------------------------------------------------
# Covariance matrix of the fitted parameters (P1..P5)
# --------------------------------------------------------------------------
n_par = f_bb.GetNpar()
cov_matrix = fit_result.GetCovarianceMatrix()  # TMatrixDSym

param_names = PAR_NAMES

print("\nCovariance matrix:")
header = "        " + "".join(f"{name:>12}" for name in param_names)
print(header)
for i in range(n_par):
    row = f"{param_names[i]:>8}" + "".join(f"{cov_matrix[i][j]:12.5e}" for j in range(n_par))
    print(row)

# Correlation matrix (often easier to read: values in [-1, 1])
print("\nCorrelation matrix:")
print(header)
for i in range(n_par):
    row_vals = []
    for j in range(n_par):
        denom = math.sqrt(cov_matrix[i][i] * cov_matrix[j][j])
        corr = cov_matrix[i][j] / denom if denom > 0 else 0.0
    row = f"{param_names[i]:>8}" + "".join(f"{v:12.4f}" for v in row_vals)
    print(row)