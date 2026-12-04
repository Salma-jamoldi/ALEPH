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
# Folder written by the dynamic fit script: it holds fit_parameters.txt
# (p_low -> fit parameters) and bin_edges.txt (p_low, p_high, counts).
FIT_DIR = "MC_dynamic_new"
FIT_PARAMS_PATH = os.path.join("fit_parameters.txt")
BIN_EDGES_PATH = os.path.join( "bin_edges.txt")

PARTICLE_NAME = "pion"                   # used in plot titles / output names
MASS_GEV = 0.13957                       # charged-particle mass, GeV (K+/-: 0.493677, pi: 0.13957, p: 0.93827)
OUTPUT_DIR = "bethe_bloch_fit"

NTUPLE_PATH = "/eos/user/s/sjamoldi/new/mc_try1.root"
TREE_NAME = "events"

# Branches used by the dE/dx fit (same names as in the fit script)
MOMENTUM_BRANCH = "pfcand3_p"
DEDX_BRANCH = "pfcand3_dEdx_wires_value"
PDG_BRANCH = "pfcand3_mc_pdg"
SAME_VERTEX_BRANCH = "jet3_same_vertex"

# Conversion veto branches (one entry per pair)
PAIR_CHARGE_BRANCH = "tau3_pair_charge"
PAIR_CONVERGED_BRANCH = "tau3_pair_converged"
PAIR_MEE_BRANCH = "tau3_pair_mee"
PAIR_CHI2_BRANCH = "tau3_pair_chi2"

# Approach 1: m_ll cuts on the two selected pairs, split by chi2 (as in the fit script)
CUT_HIGH_CHI2 = 0.139    # cut on the pair with the higher chi2
CUT_LOW_CHI2  = 0.144    # cut on the pair with the lower chi2

# Momentum range of the fit and of the plot. The binning is read from bin_edges.txt.
P_MIN = 1
P_MAX = 20.0

EPS = 1e-9
MEAN_IDX = 0   # the first entry of each line of fit_parameters.txt (mean1) is the value plotted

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


def conversion_veto_mask(arrays):
    """Per-event boolean mask of approach 1.

    Opposite-sign, converged pairs only. The jet must have exactly two such pairs;
    the pair with the lower chi2 must have m_ll > CUT_LOW_CHI2 and the pair with the
    higher chi2 must have m_ll > CUT_HIGH_CHI2. This mirrors pass_split in the fit script.
    """
    m_charge = ((arrays[PAIR_CHARGE_BRANCH] == 0) & (arrays[PAIR_CONVERGED_BRANCH] == 1))
    n_sel = ak.sum(m_charge, axis=1)

    # float64 so the comparison with the cuts matches the double comparison in C++
    mee = ak.values_astype(arrays[PAIR_MEE_BRANCH][m_charge], np.float64)
    chi2 = ak.values_astype(arrays[PAIR_CHI2_BRANCH][m_charge], np.float64)

    # Pad to exactly two entries per event; events without two pairs are rejected by n_sel
    mee2 = ak.to_numpy(ak.fill_none(ak.pad_none(mee, 2, axis=1, clip=True), np.nan))
    chi22 = ak.to_numpy(ak.fill_none(ak.pad_none(chi2, 2, axis=1, clip=True), np.nan))

    first_is_low = chi22[:, 0] <= chi22[:, 1]       # ties: first pair is the "low" one, as in C++
    mll_low = np.where(first_is_low, mee2[:, 0], mee2[:, 1])
    mll_high = np.where(first_is_low, mee2[:, 1], mee2[:, 0])

    passed = (ak.to_numpy(n_sel) == 2) & (mll_low > CUT_LOW_CHI2) & (mll_high > CUT_HIGH_CHI2)
    return passed, ak.to_numpy(n_sel)


def compute_bin_mean_momentum(ntuple_path, tree_name, bins):
    """
    Returns {p_low: mean momentum of the candidates used in the dE/dx fit with
    p in [p_low, p_high)} for bins = {p_low: p_high}. The selection is the one
    of the fit script:

      event level : pfcand3_p.size() > 0
                    && exactly two opposite-sign converged pairs
                    && m_ll(lower chi2) > CUT_LOW_CHI2 && m_ll(higher chi2) > CUT_HIGH_CHI2
      track level : |pfcand3_mc_pdg| == 211 && jet3_same_vertex == 1
                    && pfcand3_dEdx_wires_value > 0   (non-positive dE/dx is dropped in the fit)

    Falls back to the bin centre if a bin has zero entries.
    """
    branches = [MOMENTUM_BRANCH, DEDX_BRANCH, PDG_BRANCH, SAME_VERTEX_BRANCH,
                PAIR_CHARGE_BRANCH, PAIR_CONVERGED_BRANCH, PAIR_MEE_BRANCH, PAIR_CHI2_BRANCH]
    # uproot.concatenate also accepts '*' wildcards in the path
    arrays = uproot.concatenate(f"{ntuple_path}:{tree_name}", branches, library="ak")

    has_tracks = ak.to_numpy(ak.num(arrays[MOMENTUM_BRANCH], axis=1) > 0)
    veto_pass, n_sel = conversion_veto_mask(arrays)
    ev_sel = has_tracks & veto_pass

    print(f"events: {len(has_tracks)}")
    print(f"  with tracks:                 {int(has_tracks.sum())}")
    print(f"  with two selected pairs:     {int((has_tracks & (n_sel == 2)).sum())}")
    print(f"  passing the m_ll veto:       {int((has_tracks & veto_pass).sum())}")
    print(f"  final event selection:       {int(ev_sel.sum())}")

    # Track-level selection (the mask in the fit expression). The event-level (flat)
    # conditions are broadcast over the tracks of the event.
    trk_sel = (ev_sel
               & (abs(arrays[PDG_BRANCH]) == 211)
               & (arrays[SAME_VERTEX_BRANCH] == 1)
               & (arrays[DEDX_BRANCH] > 0))

    # float64 so the comparison with the bin edges matches the fit
    p_all = ak.to_numpy(ak.flatten(arrays[MOMENTUM_BRANCH][trk_sel], axis=None)).astype(np.float64)
    print(f"selected candidates: {len(p_all)}")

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
# mass (MASS_GEV), not fitted; only P2..P5 float (par[0..3]).
# --------------------------------------------------------------------------
def aleph_bethe_bloch(x, par):
    p = x[0]
    m = MASS_GEV
    beta = p / math.sqrt(p * p + m * m)
    betagamma = p / m
    P2, P3, P4, P5 = par[0], par[1], par[2], par[3]
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - math.log(P3 + (1.0 / betagamma) ** P5))


PAR_NAMES = ["P2", "P3", "P4", "P5"]
N_PAR = len(PAR_NAMES)

f_bb = ROOT.TF1("aleph_bb", aleph_bethe_bloch, P_MIN, P_MAX, N_PAR)

# Starting values close to the earlier truth-matched MC fit (P2..P5); P5 is left unbounded.
f_bb.SetParameters(1.8, 0.37, 2.5, 0.38)
f_bb.SetParLimits(0, 0, 10)     # P2
f_bb.SetParLimits(1, 0, 50.0)   # P3
f_bb.SetParLimits(2, 0, 10.0)   # P4
f_bb.SetParNames(*PAR_NAMES)
f_bb.SetLineWidth(3)
pink_flora = ROOT.TColor.GetColor(211, 41, 104)
f_bb.SetLineColor(pink_flora)

ROOT.Math.MinimizerOptions.SetDefaultMaxFunctionCalls(100000)
ROOT.Math.MinimizerOptions.SetDefaultMaxIterations(100000)

fit_result = graph.Fit(f_bb, "S R M")  # S: save result, R: use function's own range, M: refine the minimum
status = int(fit_result.Status())
cov_status = fit_result.CovMatrixStatus()
print(f"\nFit status: {status}, covariance quality: {cov_status}")
if status != 0 or cov_status != 3:
    print("WARNING: the minimisation did not converge cleanly (want status 0 and covariance quality 3); "
          "the errors and correlations below are not reliable.")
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
graph.GetYaxis().SetRangeUser(0.94, 1.53)
graph.Draw("AP")
f_bb.Draw("SAME")

leg = ROOT.TLegend(0.20, 0.65, 0.45, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.AddEntry(graph, "Fitted mean dE/dx (per bin)", "P")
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

out_path = os.path.join(OUTPUT_DIR, "bethe_bloch_dynamic_3prong_mc_veto.pdf")
canvas.SaveAs(out_path)
canvas.Close()

print(f"\nPlot saved to: {out_path}")

# --------------------------------------------------------------------------
# Covariance and correlation matrices of the fitted parameters (P2..P5)
# --------------------------------------------------------------------------
cov_matrix = fit_result.GetCovarianceMatrix()  # TMatrixDSym
cov = np.array([[cov_matrix[i][j] for j in range(N_PAR)] for i in range(N_PAR)])
sig = np.sqrt(np.diag(cov))

print("\nCovariance matrix:")
print("        " + "".join(f"{n:>14}" for n in PAR_NAMES))
for i in range(N_PAR):
    print(f"{PAR_NAMES[i]:>8}" + "".join(f"{cov[i, j]:14.5e}" for j in range(N_PAR)))

if np.any(sig <= 0):
    print("\nCovariance matrix is not available (the fit did not produce one), so there is no correlation matrix.")
else:
    corr = cov / np.outer(sig, sig)
    print("\nCorrelation matrix:")
    print("        " + "".join(f"{n:>10}" for n in PAR_NAMES))
    for i in range(N_PAR):
        print(f"{PAR_NAMES[i]:>8}" + "".join(f"{corr[i, j]:10.4f}" for j in range(N_PAR)))

    # Ready to paste into the comparison script (vals / errs / corr)
    vals = [f_bb.GetParameter(i) for i in range(N_PAR)]
    errs = [f_bb.GetParError(i) for i in range(N_PAR)]
    print("\n# paste into the comparison script")
    print("vals = np.array([" + ", ".join(f"{v:.5f}" for v in vals) + "])")
    print("errs = np.array([" + ", ".join(f"{e:.5f}" for e in errs) + "])")
    print("corr = np.array([")
    for i in range(N_PAR):
        print("    [" + ", ".join(f"{corr[i, j]:7.4f}" for j in range(N_PAR)) + "],")
    print("])")