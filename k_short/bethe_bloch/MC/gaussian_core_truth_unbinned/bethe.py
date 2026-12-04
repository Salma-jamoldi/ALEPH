import ROOT
ROOT.gROOT.SetBatch(True)
import os
import ast
import math
import uproot
import numpy as np
import awkward as ak

# --------------------------------------------------------------------------
# Configuration — set these for the species/file you're fitting.
# --------------------------------------------------------------------------
FIT_PARAMS_PATH = "fit_parameters.txt"   # path to the file to read
PARTICLE_NAME = "pion"                   # used in plot titles / output names
MASS_GEV = 0.13957                      # charged-particle mass, GeV (K+/-: 0.493677, pi: 0.13957, p: 0.93827)
OUTPUT_DIR = "bethe_bloch_fit"

NTUPLE_PATH = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
TREE_NAME = "events"
MOMENTUM_BRANCH = "ks_trk1_p"  # the x_axis branch used when the dE/dx bins were made
MOMENTUM_BRANCH1 = "ks_trk2_p" #x_axis for the 1 prong

# Decay-vertex selection. These must match the cuts used when the dE/dx
# distributions were fitted, otherwise the bin-mean momenta do not describe
# the same candidates as the fitted means.
# Units: cm (check with a histogram of ks_Lxy / ks_vz; use mm values if needed).
LXY_MIN = 0.0     # transverse decay radius lower bound (also rejects TAG_UNDEF <= 0 and fake V0s)
LXY_MAX = 30.0    # transverse decay radius upper bound (TPC inner radius)
VZ_MAX = 100.0    # |z| of the decay vertex (ITC half-length ~1 m)

VX_BRANCH = "ks_vx"
VY_BRANCH = "ks_vy"
VZ_BRANCH = "ks_vz"

# Momentum binning is not uniform: 0.5 GeV steps below 2 GeV,
# 1 GeV steps from 2 GeV up. Bin width is a function of p_low.
P_BIN_WIDTH_FINE = 0.5
P_BIN_WIDTH_COARSE = 1.0
P_BIN_SWITCH = 2.0  # boundary between fine and coarse binning

PARAM_ORDER = ["mean1", "width1", "width2", "alpha", "n", "alpha_1", "n1", "n_sig1"]
MEAN_IDX = PARAM_ORDER.index("mean1")

os.makedirs(OUTPUT_DIR, exist_ok=True)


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


def compute_bin_mean_momentum(ntuple_path, tree_name, p_lows, bin_width_fn, p_switch=2.0,
                              p3_branch="ks_trk1_p", p1_branch="ks_trk2_p",
                              pdg3_branch="ks_trk1_truePdg", pdg1_branch="ks_trk2_truePdg",
                              vx_branch=VX_BRANCH, vy_branch = VY_BRANCH, vz_branch=VZ_BRANCH):
    """
    Returns {p_low: mean momentum of the pions used in the dE/dx fit
    with p in [p_low, p_high)}, using the same bin edges and the same
    selections as the dE/dx fits:

        trk1: momentum  in bin && |mc_pdg|  == 211
        trk2: momentum1 in bin && |mc_pdg1| == 211   (only for p_low >= p_switch)

    Both tracks additionally require a decay vertex with
    LXY_MIN < Lxy < LXY_MAX and |vz| < VZ_MAX.

    Both candidate sets are pooled before averaging.
    Falls back to the bin centre if a bin contains zero entries.
    """
    # uproot.concatenate expands the '*' wildcard (uproot.open does not)
    arrays = uproot.concatenate(
        f"{ntuple_path}:{tree_name}",
        [p3_branch, p1_branch, pdg3_branch, pdg1_branch, vx_branch, vy_branch, vz_branch],
        library="ak",
    )

    radius = np.sqrt(arrays[vx_branch]**2 + arrays[vy_branch]**2)

    # Per-candidate decay-vertex selection (same shape as the track branches)
    vtx_sel = ((radius> LXY_MIN) & (radius < LXY_MAX)
               & (abs(arrays[vz_branch]) < VZ_MAX))

    sel3 = vtx_sel & (abs(arrays[pdg3_branch]) == 211)
    sel1 = vtx_sel & (abs(arrays[pdg1_branch]) == 211)

    # Flatten (works whether the branches are jagged or scalar per event)
    p3 = ak.to_numpy(ak.flatten(arrays[p3_branch][sel3], axis=None))
    p1 = ak.to_numpy(ak.flatten(arrays[p1_branch][sel1], axis=None))

    bin_means = {}
    for p_low in p_lows:
        p_high = p_low + bin_width_fn(p_low)

        in_bin3 = p3[(p3 >= p_low) & (p3 < p_high)]
        if p_low >= p_switch:
            in_bin1 = p1[(p1 >= p_low) & (p1 < p_high)]
            in_bin = np.concatenate([in_bin3, in_bin1])
        else:
            in_bin = in_bin3

        if in_bin.size > 0:
            bin_means[p_low] = float(in_bin.mean())
        else:
            print(f"Warning: no constituents in bin [{p_low}, {p_high}); "
                  f"falling back to bin centre.")
            bin_means[p_low] = p_low + (p_high - p_low) / 2.0
    return bin_means


means = parse_fit_parameters(FIT_PARAMS_PATH)
p_lows = [p for p in sorted(means.keys())]
# Momentum at bin mean (from the ntuple, not the geometric bin centre),
# mean dE/dx and its fit uncertainty
bin_mean_p = compute_bin_mean_momentum(NTUPLE_PATH, TREE_NAME,
                                        p_lows, bin_width_for)
p_vals = [bin_mean_p[p_low] for p_low in p_lows]
mean_vals = [means[p_low][0] for p_low in p_lows]
mean_errs = [means[p_low][1] for p_low in p_lows]

n_points = len(p_vals)
graph = ROOT.TGraphErrors(n_points)
for idx, (p, m, e) in enumerate(zip(p_vals, mean_vals, mean_errs)):
    graph.SetPoint(idx, p, m)
    graph.SetPointError(idx, 0.0, e)  # no x-uncertainty; only the fitted mean's error on y

graph.SetTitle(f"{PARTICLE_NAME} mean dE/dx vs momentum;p [GeV];#LT dE/dx #GT")
graph.SetMarkerStyle(20)
graph.SetMarkerColor(ROOT.kBlack)
graph.SetLineColor(ROOT.kBlack)


# --------------------------------------------------------------------------
# ALEPH-style semi-empirical Bethe-Bloch parametrization, 4 free parameters:
#
#   <dE/dx>(betagamma) = 1/beta^P4 * (P2 - beta^P4 - ln(P3 + (1/betagamma)^P5))
#
# beta and betagamma are computed from momentum p and the fixed particle
# mass (MASS_GEV), not fitted — only P2..P5 float (par[0..3]).
# --------------------------------------------------------------------------


def aleph_bethe_bloch(x, par):
    p = x[0]
    m = MASS_GEV
    beta = p / math.sqrt(p * p + m * m)
    betagamma = p / m
    P2, P3, P4, P5, = par[0], par[1], par[2], par[3]
    return  (1/ beta ** P4)*(P2 - beta ** P4 - math.log( P3 +(1.0 / betagamma) ** P5))

PAR_NAMES = ["P2", "P3", "P4", "P5"]


# Pad the fit/plot range using each edge bin's own width, then clamp the
# lower edge above zero: this axis is drawn log-x (SetLogx below), and the
# 0.5 GeV binning can otherwise push p_min to <= 0.
p_min = min(p_vals) - bin_width_for(p_lows[0])
p_max = max(p_vals) + bin_width_for(p_lows[-1])
p_min = max(p_min, 0.01)

f_bb = ROOT.TF1("aleph_bb", aleph_bethe_bloch, p_min, p_max, 4)

# Reasonable generic starting values/bounds — adjust if the fit doesn't
# converge, these are not species-specific tuned values.

f_bb.SetParameters(1.0, 1.0, 1.0, 1.0)
f_bb.SetParLimits(0, 0, 10)     # P2
f_bb.SetParLimits(1, 0, 50.0)   # P3
f_bb.SetParLimits(2, 0, 10.0)   # P4
f_bb.SetParNames(*PAR_NAMES)
f_bb.SetLineWidth(3)
pink_flora   = ROOT.TColor.GetColor(211, 41, 104)
f_bb.SetLineColor(pink_flora)

fit_result = graph.Fit(f_bb, "S R")  # S: save result, R: use function's own range
print(f"\nFit status: {int(fit_result.Status())}, covariance quality: {fit_result.CovMatrixStatus()}")
print("Fitted parameters:")
for i, name in enumerate(PAR_NAMES):
    print(f"  {name} = {f_bb.GetParameter(i):.5f} +- {f_bb.GetParError(i):.5f}")
print(f"chi2/ndf = {f_bb.GetChisquare():.2f} / {f_bb.GetNDF()} = {f_bb.GetChisquare()/f_bb.GetNDF():.3f}")


# --------------------------------------------------------------------------
# Plot: data points + fitted curve, with a residual/pull panel underneath.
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
graph.GetXaxis().SetLabelSize(0)
graph.Draw("AP")
f_bb.Draw("SAME")

leg = ROOT.TLegend(0.20, 0.65, 0.45, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(graph, "Fitted mean dE/dx (per bin)", "P")
leg.AddEntry(f_bb, "ALEPH modified Bethe-Bloch", "L")
leg.Draw()


def make_pull_graph(graph, func):
    """Build a TGraphErrors of (y_data - y_fit) / sigma_y for each point,
    with a unit y-error bar (the natural scale for a pull)."""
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


# Usage in pad2:
pad2.cd()
resid_graph = make_pull_graph(graph, f_bb)
resid_graph.SetTitle(";p [GeV];Pull")
resid_graph.SetMarkerStyle(20)
resid_graph.GetYaxis().SetRangeUser(-5, 5)
resid_graph.GetYaxis().SetNdivisions(5)
resid_graph.GetYaxis().SetTitleSize(0.07)
resid_graph.GetXaxis().SetLabelSize(0.07)
resid_graph.GetXaxis().SetTitleSize(0.07)
resid_graph.GetYaxis().SetLabelSize(0.07)
resid_graph.GetXaxis().SetTitleOffset(1.2)
resid_graph.Draw("AP")

zero_line = ROOT.TLine(0.0, 0, 32.5, 0)
zero_line.SetLineColor(ROOT.kBlack)
zero_line.SetLineWidth(2)
zero_line.Draw("same")

out_path = os.path.join(OUTPUT_DIR, "try_correct_p.pdf")
canvas.SaveAs(out_path)
canvas.Close()

print(f"\nPlot saved to: {out_path}")
# --------------------------------------------------------------------------
# Covariance matrix of the fitted parameters (P2..P5)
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
        row_vals.append(corr)
    row = f"{param_names[i]:>8}" + "".join(f"{v:12.4f}" for v in row_vals)
    print(row)