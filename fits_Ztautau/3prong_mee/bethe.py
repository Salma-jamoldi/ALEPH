"""Bethe-Bloch parametrisation of the fitted dE/dx peak positions, three-prong sample.

Takes the output of dedx_fit.py (fit_parameters.txt and bin_edges.txt) for any of
three configurations and fits the ALEPH-style semi-empirical Bethe-Bloch curve to
the fitted mean dE/dx versus the bin-mean momentum:

  data      : data, no truth requirement
  mc        : MC, no truth requirement
  mc_truth  : MC, |pdg| == 211 and jet3_same_vertex == 1 (the --pdg run)

For each configuration it writes bethe_bloch_<name>.json (parameters,
uncertainties, covariance and correlation matrices, fit quality and the points
that were fitted) and a plot with a pull panel.

Usage
  python bethe.py --outdir BB_DIR --data-dir DATA_DIR --mc-dir MC_DIR --mc-truth-dir MC_PDG_DIR
Any subset of the three input directories can be given.
"""
import argparse
import json
import math
import os
import sys

import ROOT
ROOT.gROOT.SetBatch(True)

import numpy as np
import awkward as ak
import uproot

# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--outdir", required=True, help="output directory (free choice)")
parser.add_argument("--data-dir", default=None, help="fit output directory of the data run")
parser.add_argument("--mc-dir", default=None, help="fit output directory of the MC run")
parser.add_argument("--mc-truth-dir", default=None,
                    help="fit output directory of the MC run with --pdg")
args = parser.parse_args()

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
PARTICLE_NAME = "pion"
MASS_GEV = 0.13957         # K+/-: 0.493677, pi: 0.13957, p: 0.93827

INPUT_PATHS = {
    "data": "/eos/user/s/sjamoldi/new/data_try1.root",
    "mc": "/eos/user/s/sjamoldi/new/mc_try1.root",
}
TREE_NAME = "events"

CONFIGS = {
    "data": dict(label="Data", path=INPUT_PATHS["data"], truth=False, fit_dir=args.data_dir),
    "mc": dict(label="MC", path=INPUT_PATHS["mc"], truth=False, fit_dir=args.mc_dir),
    "mc_truth": dict(label="MC (truth-matched pions)", path=INPUT_PATHS["mc"], truth=True,
                     fit_dir=args.mc_truth_dir),
}

MOMENTUM_BRANCH = "pfcand3_p"
DEDX_BRANCH = "pfcand3_dEdx_wires_value"
TRUTH_BRANCH = "pfcand3_mc_pdg"
SAMEVERTEX_BRANCH = "jet3_same_vertex"
PAIR_CHARGE_BRANCH = "tau3_pair_charge"
PAIR_CONVERGED_BRANCH = "tau3_pair_converged"
PAIR_MEE_BRANCH = "tau3_pair_mee"
PAIR_CHI2_BRANCH = "tau3_pair_chi2"

# Momentum range of the fit and of the plot: the range of the dE/dx binning
P_MIN = 1.0
P_MAX = 20.0

# Candidate selection. These are the cuts of dedx_fit.py and must stay identical
# to them, otherwise the bin-mean momenta describe different candidates from
# those that were fitted.
CUT_HIGH_CHI2 = 0.139      # m_ee cut on the pair with the higher chi2
CUT_LOW_CHI2 = 0.144       # m_ee cut on the pair with the lower chi2
TRUE_PDG = 211             # |pdg| for mc_truth
REQUIRE_SAME_VERTEX = True # for mc_truth, also require jet3_same_vertex == 1

EPS = 1e-9
MEAN_IDX = 0       # the first entry of each line of fit_parameters.txt is the value plotted

# Four-parameter Bethe-Bloch: the ALEPH form with P1 = 1,
#   <dE/dx>(betagamma) = 1/beta^P4 * (P2 - beta^P4 - ln(P3 + (1/betagamma)^P5))
# The parameters keep their ALEPH labels, so they are called P2..P5.
PAR_NAMES = ["P2", "P3", "P4", "P5"]
START_VALUES = [1.0, 1.0, 1.0, 1.0]
PAR_LIMITS = [(0.0, 10.0), (0.0, 50.0), (0.0, 10.0), (0.0, 10.0)]

os.makedirs(args.outdir, exist_ok=True)


# --------------------------------------------------------------------------
# Reading the fit output
# --------------------------------------------------------------------------
def parse_fit_parameters(filepath):
    """Parse fit_parameters.txt, lines of the form
        <p_low>: ['v pm e', 'v pm e', ...]
    Returns {round(p_low, 6): (value, error)} from the first entry of each line."""
    import ast
    means = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val_str = line.split(":", 1)
            val_list = ast.literal_eval(val_str.strip())
            val_part, err_part = val_list[MEAN_IDX].split("pm")
            means[round(float(key_str.strip()), 6)] = (float(val_part.strip()),
                                                       float(err_part.strip()))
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


# --------------------------------------------------------------------------
# Selection and bin-mean momentum from the ntuple
# --------------------------------------------------------------------------
_ARRAY_CACHE = {}


def load_arrays(path):
    """Load the needed branches once per ntuple path (MC is shared by the mc and
    mc_truth configurations) and apply the conversion veto."""
    if path not in _ARRAY_CACHE:
        branches = [MOMENTUM_BRANCH, DEDX_BRANCH, PAIR_CHARGE_BRANCH,
                    PAIR_CONVERGED_BRANCH, PAIR_MEE_BRANCH, PAIR_CHI2_BRANCH]
        if path == INPUT_PATHS["mc"]:
            branches += [TRUTH_BRANCH]
            if REQUIRE_SAME_VERTEX:
                branches += [SAMEVERTEX_BRANCH]
        arrays = uproot.concatenate(f"{path}:{TREE_NAME}", branches, library="ak")
        _ARRAY_CACHE[path] = apply_conversion_veto(arrays)
    return _ARRAY_CACHE[path]


def apply_conversion_veto(arrays):
    """Same logic as pass_split in dedx_fit.py: exactly two opposite-sign,
    converged pairs; the lower-chi2 pair must have mee > CUT_LOW_CHI2 and the
    higher-chi2 pair mee > CUT_HIGH_CHI2."""
    mask = (arrays[PAIR_CHARGE_BRANCH] == 0) & (arrays[PAIR_CONVERGED_BRANCH] == 1)
    two_pairs = ak.sum(mask, axis=1) == 2
    n_all = len(arrays)
    arrays, mask = arrays[two_pairs], mask[two_pairs]

    # exactly two entries per event, so these become (n_events, 2) arrays
    mee = ak.to_numpy(ak.to_regular(arrays[PAIR_MEE_BRANCH][mask], axis=1)).astype(np.float64)
    chi2 = ak.to_numpy(ak.to_regular(arrays[PAIR_CHI2_BRANCH][mask], axis=1)).astype(np.float64)

    first_is_low = chi2[:, 0] <= chi2[:, 1]
    mee_low = np.where(first_is_low, mee[:, 0], mee[:, 1])
    mee_high = np.where(first_is_low, mee[:, 1], mee[:, 0])
    passed = (mee_low > CUT_LOW_CHI2) & (mee_high > CUT_HIGH_CHI2)

    print(f"Cutflow: all = {n_all}, two selected pairs = {len(arrays)}, "
          f"after mee veto = {int(passed.sum())}")
    return arrays[passed]


def compute_bin_mean_momentum(path, bins, use_truth):
    """Returns {p_low: mean momentum of the candidates entering the dE/dx fit of
    the bin [p_low, p_high)}, for bins = {p_low: p_high}. After the conversion
    veto: dE/dx > 0 (and, if use_truth, |pdg| == 211 and same vertex).
    A bin with no entries falls back to its centre."""
    arrays = load_arrays(path)
    sel = arrays[DEDX_BRANCH] > 0
    if use_truth:
        sel = sel & (np.abs(arrays[TRUTH_BRANCH]) == TRUE_PDG)
        if REQUIRE_SAME_VERTEX:
            sel = sel & (arrays[SAMEVERTEX_BRANCH] == 1)

    # float64 so that the comparison with the bin edges matches the fit
    p_all = ak.to_numpy(ak.flatten(arrays[MOMENTUM_BRANCH][sel], axis=None)).astype(np.float64)

    bin_means = {}
    for p_low, p_high in bins.items():
        in_bin = p_all[(p_all >= p_low) & (p_all < p_high)]
        if in_bin.size > 0:
            bin_means[p_low] = float(in_bin.mean())
        else:
            print(f"Warning: no candidates in bin [{p_low}, {p_high}); using the bin centre.")
            bin_means[p_low] = 0.5 * (p_low + p_high)
    return bin_means


# --------------------------------------------------------------------------
# ALEPH-style semi-empirical Bethe-Bloch parametrisation with P1 = 1, so four
# parameters. beta and betagamma are computed from the momentum and the fixed
# particle mass (MASS_GEV); only P2..P5 are parameters.
# --------------------------------------------------------------------------
def aleph_bethe_bloch(x, par):
    p = x[0]
    m = MASS_GEV
    beta = p / math.sqrt(p * p + m * m)
    betagamma = p / m
    P2, P3, P4, P5 = par[0], par[1], par[2], par[3]
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - math.log(P3 + (1.0 / betagamma) ** P5))


def make_pull_graph(graph, func):
    """TGraphErrors of (y_data - y_fit) / sigma_y per point, with unit y-error bars."""
    pull_graph = ROOT.TGraphErrors(graph.GetN())
    for i in range(graph.GetN()):
        x = graph.GetPointX(i)
        y = graph.GetPointY(i)
        ey = graph.GetErrorY(i)
        pull = (y - func.Eval(x)) / ey if ey > 0 else 0.0
        pull_graph.SetPoint(i, x, pull)
        pull_graph.SetPointError(i, 0.0, 1.0 if ey > 0 else 0.0)
    return pull_graph


def fit_configuration(name, cfg):
    """Fit one configuration, write its plot and JSON file, return the set of
    bin lower edges that were used."""
    fit_dir = cfg["fit_dir"]
    means = parse_fit_parameters(os.path.join(fit_dir, "fit_parameters.txt"))
    edges = read_bin_edges(os.path.join(fit_dir, "bin_edges.txt"))

    p_lows = [p for p in sorted(means)
              if P_MIN - EPS <= p < P_MAX - EPS and p in edges and means[p][1] > 0]
    missing = [p for p in means if p not in edges]
    if missing:
        print(f"[{name}] Warning: {len(missing)} fitted bins have no entry in bin_edges.txt "
              f"and are skipped")
    if not p_lows:
        sys.exit(f"[{name}] no usable bins in {fit_dir}")
    bins = {p: edges[p] for p in p_lows}

    # Momentum at the bin mean (from the ntuple, not the geometric bin centre)
    bin_mean_p = compute_bin_mean_momentum(cfg["path"], bins, cfg["truth"])
    p_vals = [bin_mean_p[p] for p in p_lows]
    mean_vals = [means[p][0] for p in p_lows]
    mean_errs = [means[p][1] for p in p_lows]
    n_points = len(p_vals)
    print(f"[{name}] {n_points} momentum bins from {p_lows[0]:.4f} to {bins[p_lows[-1]]:.4f} GeV")

    graph = ROOT.TGraphErrors(n_points)
    for idx, (p, m, e) in enumerate(zip(p_vals, mean_vals, mean_errs)):
        graph.SetPoint(idx, p, m)
        graph.SetPointError(idx, 0.0, e)    # only the error of the fitted value, on y
    graph.SetTitle(f"{cfg['label']}: {PARTICLE_NAME} dE/dx vs momentum;p [GeV];#LT dE/dx #GT")
    graph.SetMarkerStyle(20)
    graph.SetMarkerColor(ROOT.kBlack)
    graph.SetLineColor(ROOT.kBlack)

    f_bb = ROOT.TF1(f"aleph_bb_{name}", aleph_bethe_bloch, P_MIN, P_MAX, len(PAR_NAMES))
    f_bb.SetParameters(*START_VALUES)
    for i, (lo, hi) in enumerate(PAR_LIMITS):
        f_bb.SetParLimits(i, lo, hi)
    f_bb.SetParNames(*PAR_NAMES)
    f_bb.SetLineWidth(3)
    f_bb.SetLineColor(ROOT.TColor.GetColor(211, 41, 104))

    n_par = len(PAR_NAMES)

    fit_result = graph.Fit(f_bb, "S R 0")   # S: save result, R: use the function's range, 0: no draw
    status = int(fit_result.Status())
    cov_status = int(fit_result.CovMatrixStatus())
    chi2, ndf = f_bb.GetChisquare(), f_bb.GetNDF()
    print(f"[{name}] fit status = {status}, covariance quality = {cov_status}, "
          f"chi2/ndf = {chi2:.2f} / {ndf}")

    # Covariance and correlation matrices
    cov = [[float(fit_result.CovMatrix(i, j)) for j in range(n_par)] for i in range(n_par)]
    corr = []
    for i in range(n_par):
        row = []
        for j in range(n_par):
            denom = math.sqrt(cov[i][i] * cov[j][j])
            row.append(1.0 if i == j and denom > 0 else (cov[i][j] / denom if denom > 0 else 0.0))
        corr.append(row)

    parameters = {
        PAR_NAMES[i]: {"value": float(f_bb.GetParameter(i)),
                       "error": float(f_bb.GetParError(i))}
        for i in range(n_par)
    }
    for pname, d in parameters.items():
        print(f"[{name}]   {pname} = {d['value']:.5f} +- {d['error']:.5f}")

    # ---- Plot: points and curve, with a pull panel underneath
    canvas = ROOT.TCanvas(f"canvas_bb_{name}", " ", 900, 800)
    pad1 = ROOT.TPad(f"pad1_{name}", "pad1", 0, 0.3, 1, 1.0)
    pad2 = ROOT.TPad(f"pad2_{name}", "pad2", 0, 0.0, 1, 0.3)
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

    pad2.cd()
    pull_graph = make_pull_graph(graph, f_bb)
    pull_graph.SetTitle(";p [GeV];Pull")
    pull_graph.SetMarkerStyle(20)
    pull_graph.GetXaxis().SetLimits(P_MIN, P_MAX)
    pull_graph.GetYaxis().SetRangeUser(-5, 5)
    pull_graph.GetYaxis().SetNdivisions(5)
    pull_graph.GetYaxis().SetTitleSize(0.07)
    pull_graph.GetYaxis().SetLabelSize(0.07)
    pull_graph.GetXaxis().SetLabelSize(0.07)
    pull_graph.GetXaxis().SetTitleSize(0.07)
    pull_graph.GetXaxis().SetTitleOffset(1.2)
    pull_graph.Draw("AP")
    zero_line = ROOT.TLine(P_MIN, 0, P_MAX, 0)
    zero_line.SetLineColor(ROOT.kBlack)
    zero_line.SetLineWidth(2)
    zero_line.Draw("same")

    plot_path = os.path.join(args.outdir, f"bethe_bloch_{name}.pdf")
    canvas.SaveAs(plot_path)
    canvas.Close()

    # ---- Results file
    result = {
        "configuration": name,
        "label": cfg["label"],
        "settings": {
            "particle": PARTICLE_NAME, "mass_GeV": MASS_GEV,
            "p_min": P_MIN, "p_max": P_MAX,
            "selection": {"cut_high_chi2": CUT_HIGH_CHI2, "cut_low_chi2": CUT_LOW_CHI2,
                          "truth_pion_required": cfg["truth"],
                          "same_vertex_required": cfg["truth"] and REQUIRE_SAME_VERTEX},
            "ntuple": cfg["path"], "fit_dir": fit_dir,
            "formula": "1/beta^P4 * (P2 - beta^P4 - ln(P3 + (1/betagamma)^P5))",
        },
        "fit": {"status": status, "cov_status": cov_status, "chi2": float(chi2),
                "ndf": int(ndf), "chi2_ndf": float(chi2 / ndf) if ndf > 0 else None,
                "n_points": n_points},
        "parameters": parameters,
        "parameter_order": list(PAR_NAMES),
        "covariance": cov,        # rows and columns follow parameter_order
        "correlation": corr,      # rows and columns follow parameter_order
        "points": [{"p_low": p_lows[k], "p_high": bins[p_lows[k]], "p_mean": p_vals[k],
                    "dedx": mean_vals[k], "dedx_err": mean_errs[k]} for k in range(n_points)],
    }
    json_path = os.path.join(args.outdir, f"bethe_bloch_{name}.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{name}] plot: {plot_path}\n[{name}] results: {json_path}")
    return set(p_lows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
requested = [n for n, c in CONFIGS.items() if c["fit_dir"]]
if not requested:
    sys.exit("give at least one of --data-dir, --mc-dir, --mc-truth-dir")

used_bins = {}
for name in requested:
    used_bins[name] = fit_configuration(name, CONFIGS[name])

# The configurations are meant to share the data binning; warn if they do not.
reference = used_bins[requested[0]]
for name in requested[1:]:
    if used_bins[name] != reference:
        print(f"Warning: {name} uses a different set of bins from {requested[0]}; "
              f"a point-by-point comparison needs the common bins only.")