"""Gaussian-core fits of the dE/dx (wires) of pfcand3 candidates after the
conversion veto, in momentum bins.

One script for the three configurations:
  data                : defines the momentum bins from the data and writes them
                        to <outdir>/bin_edges.txt
  mc                  : reads the data bin edges (--edges), no truth selection
  mc --pdg            : reads the data bin edges (--edges), requires
                        |pdg| == 211 and, if REQUIRE_SAME_VERTEX, jet3_same_vertex == 1

Usage
  python dedx_fit.py --sample data --outdir DATA_DIR
  python dedx_fit.py --sample mc   --outdir MC_DIR      --edges DATA_DIR/bin_edges.txt
  python dedx_fit.py --sample mc   --outdir MC_PDG_DIR  --edges DATA_DIR/bin_edges.txt --pdg
"""
import argparse
import os
import sys

import numpy as np
import ROOT

# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--sample", choices=["data", "mc"], required=True)
parser.add_argument("--outdir", required=True, help="output directory (free choice)")
parser.add_argument("--edges", default=None,
                    help="bin_edges.txt from the data run; required for --sample mc")
parser.add_argument("--pdg", action="store_true",
                    help="MC only: keep truth-matched pions, |pdg| == 211 (and the same-vertex "
                         "requirement)")
args = parser.parse_args()

if args.sample == "data" and args.pdg:
    sys.exit("--pdg is only meaningful for --sample mc")
if args.sample == "mc" and not (args.edges and os.path.exists(args.edges)):
    sys.exit("--sample mc requires --edges pointing to an existing data bin_edges.txt")

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)

output_dir = args.outdir
os.makedirs(output_dir, exist_ok=True)

INPUT_PATHS = {
    "data": "/eos/user/s/sjamoldi/new/data_try1.root",
    "mc": "/eos/user/s/sjamoldi/new/mc_try1.root",
}
tree_name = "events"
df = ROOT.RDataFrame(tree_name, INPUT_PATHS[args.sample])

# MC is identified from the presence of the truth branch, and checked against
# the requested sample.
columns = {str(c) for c in df.GetColumnNames()}
is_mc = "pfcand3_mc_pdg" in columns
if is_mc != (args.sample == "mc"):
    sys.exit(f"--sample {args.sample} does not match the input file "
             f"(truth branch present: {is_mc})")
USE_PDG = is_mc and args.pdg
TRUE_PDG = 211             # |pdg| of the fitted particle
REQUIRE_SAME_VERTEX = True # with --pdg, also require jet3_same_vertex == 1
print(f"sample = {args.sample}, truth branch = {is_mc}, |pdg| == {TRUE_PDG} required = {USE_PDG}")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# Conversion veto: m_ll cuts on the pairs split by chi2
CUT_HIGH_CHI2 = 0.139    # cut on the pair with the higher chi2
CUT_LOW_CHI2 = 0.144     # cut on the pair with the lower chi2

# Dynamic binning (data only; MC always reuses the data edges): from P_START up
# to P_SWITCH every bin holds N_PER_BIN candidates (the last dynamic bin also
# takes the remainder, so it holds between N_PER_BIN and 2*N_PER_BIN - 1). From
# P_SWITCH to P_END the bins are fixed at FIXED_STEP. With P_SWITCH == P_END the
# binning is purely dynamic and the last bin ends at P_END.
P_START = 1.0
P_SWITCH = 20.0
P_END = 20.0
N_PER_BIN = 250
FIXED_STEP = 1.0

# Fit window = [median - WINDOW_BELOW, median + WINDOW_ABOVE], centred on the
# median dE/dx of the candidates in the bin.
WINDOW_BELOW = 0.15
WINDOW_ABOVE = 0.15
MIN_ENTRIES = 30           # skip bins with fewer entries in the window
N_BINS_DISPLAY = 25        # display binning only

# --------------------------------------------------------------------------
# Conversion veto (approach 1)
# --------------------------------------------------------------------------
ROOT.gInterpreter.Declare(r'''
#include "ROOT/RVec.hxx"

// Requires exactly two selected pairs; the pair with the lower chi2 must pass
// cut_low and the pair with the higher chi2 must pass cut_high.
template <typename TM, typename TV, typename TC>
bool pass_split(const ROOT::VecOps::RVec<TM>& mask,
                const ROOT::VecOps::RVec<TV>& mll,
                const ROOT::VecOps::RVec<TC>& chi2,
                double cut_high, double cut_low) {
  int idx[2];
  int n = 0;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (!mask[i]) continue;
    if (n == 2) return false;
    idx[n++] = (int)i;
  }
  if (n != 2) return false;
  int lo = (chi2[idx[0]] <= chi2[idx[1]]) ? idx[0] : idx[1];
  int hi = (lo == idx[0]) ? idx[1] : idx[0];
  return mll[lo] > cut_low && mll[hi] > cut_high;
}
''')

df = df.Filter("pfcand3_p.size() > 0")

# Opposite-sign, converged pairs only; jets with fewer or more than two such
# pairs are discarded.
df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")
df = df.Filter("ROOT::VecOps::Sum(m_charge) == 2", "two_selected_pairs")
df = df.Define("pass_veto",
               f"pass_split(m_charge, tau3_pair_mee, tau3_pair_chi2, {CUT_HIGH_CHI2}, {CUT_LOW_CHI2})")
df = df.Filter("pass_veto", "mll_veto")

df = df.Define("momentum", "pfcand3_p")
df = df.Define("dedx", "pfcand3_dEdx_wires_value")
if USE_PDG:
    df = df.Define("mc_pdg", "pfcand3_mc_pdg")
    if REQUIRE_SAME_VERTEX:
        df = df.Define("samevertex", "jet3_same_vertex")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def flatten_values(df_bin, colname):
    """Flatten the per-event RVec<float> column into a flat array of
    per-candidate values. Values <= 0 are unphysical and dropped."""
    arr = df_bin.AsNumpy([colname])[colname]
    if len(arr) == 0:
        return np.array([], dtype=np.float64)
    flat = np.concatenate([np.asarray(v, dtype=np.float64) for v in arr])
    return flat[flat > 0]


def build_dataset(name, flat_vals, dedx_var):
    ds = ROOT.RooDataSet(name, "data", ROOT.RooArgSet(dedx_var))
    for v in flat_vals:
        dedx_var.setVal(float(v))
        ds.add(ROOT.RooArgSet(dedx_var))
    return ds


def compute_edges():
    """Data only. Edges with N_PER_BIN candidates per bin below P_SWITCH, fixed
    bins above. The candidates counted are those that enter the fits: dE/dx > 0,
    after the conversion veto."""
    df_p = df.Define("p_sel", "momentum[dedx>0]")
    arr = df_p.AsNumpy(["p_sel"])["p_sel"]
    p_all = (np.concatenate([np.asarray(v, dtype=np.float64) for v in arr])
             if len(arr) else np.array([], dtype=np.float64))
    p_dyn = np.sort(p_all[(p_all >= P_START) & (p_all < P_SWITCH)])
    print(f"candidates in [{P_START}, {P_SWITCH}) GeV: {len(p_dyn)}")

    n_dyn = max(len(p_dyn) // N_PER_BIN, 1)
    inner = [float(p_dyn[k * N_PER_BIN]) for k in range(1, n_dyn)]
    dyn_edges = [P_START] + inner                       # lower edges of the dynamic bins
    fixed_edges = np.arange(P_SWITCH, P_END + FIXED_STEP / 2.0, FIXED_STEP)
    return np.unique(np.concatenate([dyn_edges, fixed_edges]))


def read_edges(path):
    arr = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    return np.unique(np.concatenate([arr[:, 0], arr[:, 1]]))


def bin_expression(lo, hi):
    """Per-event dE/dx values inside [lo, hi), with the truth requirement added
    when it is switched on."""
    sel = f"momentum >= {lo} && momentum < {hi}"
    if USE_PDG:
        sel += f" && abs(mc_pdg)=={TRUE_PDG}"
        if REQUIRE_SAME_VERTEX:
            sel += " && samevertex==1"
    return f"dedx[{sel}]"


if args.sample == "mc":
    p_range = read_edges(args.edges)
    print(f"Read {len(p_range) - 1} bins from {args.edges}")
else:
    p_range = compute_edges()
    print(f"Computed {len(p_range) - 1} bins")
print("edges:", np.round(p_range, 4))

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla = ROOT.TColor.GetColor(80, 173, 73)

results_dict = {}    # p_low -> list of 'value pm error' strings
edges_rows = []      # (p_low, p_high, n_candidates, n_in_window), one per bin

# --------------------------------------------------------------------------
# Fit loop
# --------------------------------------------------------------------------
for i in range(len(p_range) - 1):
    p_low = float(p_range[i])
    p_high = float(p_range[i + 1])
    bin_str = f"{p_low:.4f}_{p_high:.4f}"
    print(f"--> Processing momentum bin: [{p_low:.4f}, {p_high:.4f})")

    # repr() gives the exact double, so the edges select the same candidates
    # that were used to build them
    lo, hi = repr(p_low), repr(p_high)
    colname = f"dedx_correct_{i}"
    df_bin = df.Define(colname, bin_expression(lo, hi))

    flat_all = flatten_values(df_bin, colname)
    if len(flat_all) < MIN_ENTRIES:
        print(f"    skipping: only {len(flat_all)} candidates in the bin")
        edges_rows.append((p_low, p_high, len(flat_all), 0))
        continue

    window_centre = float(np.median(flat_all))
    fit_range_low = window_centre - WINDOW_BELOW
    fit_range_high = window_centre + WINDOW_ABOVE

    flat_vals = flat_all[(flat_all >= fit_range_low) & (flat_all < fit_range_high)]
    n_entries = len(flat_vals)
    print(f"    candidates = {len(flat_all)}, window centre = {window_centre:.4f}, "
          f"entries in window: {n_entries}")
    if n_entries < MIN_ENTRIES:
        print("    skipping: too few entries in the fit window")
        edges_rows.append((p_low, p_high, len(flat_all), n_entries))
        continue

    dedx_var = ROOT.RooRealVar(colname, "dedx_correct", fit_range_low, fit_range_high)
    dedx_var.setBins(N_BINS_DISPLAY)
    data = build_dataset(f"data_{i}", flat_vals, dedx_var)

    # start the peak position at the maximum of the histogrammed values
    counts, edges = np.histogram(flat_vals, bins=N_BINS_DISPLAY)
    k = int(np.argmax(counts))
    peak_init = 0.5 * (edges[k] + edges[k + 1])

    mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", peak_init, fit_range_low, fit_range_high)
    n_sig1 = ROOT.RooRealVar(f"n_sig1_{i}", "n_sig1", max(n_entries, 10), 10, 5000000)
    width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.06, 0.01, 0.15)
    pdf = ROOT.RooGaussian(f"pdf_{i}", "gauss", dedx_var, mean1, width1)
    saved = [mean1, width1, n_sig1]
    fit_label = "Gaussian Core"

    model = ROOT.RooExtendPdf(f"model_{i}", f"{fit_label} Model", pdf, n_sig1)

    result = model.fitTo(
        data,
        ROOT.RooFit.Extended(True),
        ROOT.RooFit.Offset(True),
        ROOT.RooFit.Save(True),
    )
    print(f"    fit status = {result.status()}, covQual = {result.covQual()}")

    results_dict[p_low] = [f"{p.getVal():.4f} pm {p.getError():.4f}" for p in saved]
    edges_rows.append((p_low, p_high, len(flat_all), n_entries))

    # Plotting canvas and pulls
    canvas = ROOT.TCanvas(f"canvas_{i}", " ", 900, 800)
    pad1 = ROOT.TPad(f"pad1_{i}", "pad1", 0, 0.3, 1, 1.0)
    pad2 = ROOT.TPad(f"pad2_{i}", "pad2", 0, 0.0, 1, 0.3)
    pad1.SetBottomMargin(0.02)
    pad1.SetLeftMargin(0.12)
    pad2.SetTopMargin(0.02)
    pad2.SetBottomMargin(0.35)
    pad2.SetLeftMargin(0.12)
    pad1.Draw()
    pad2.Draw()

    pad1.cd()
    frame = dedx_var.frame(ROOT.RooFit.Title(
        f"Momentum bin: {p_low:.3f} - {p_high:.3f} GeV ({fit_label}, unbinned)"))
    data.plotOn(frame, ROOT.RooFit.Name("data"))
    model.plotOn(frame, ROOT.RooFit.Name("Total fit"),
                 ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))

    n_free = result.floatParsFinal().getSize()
    chi2_ndf = frame.chiSquare("Total fit", "data", n_free)
    print(f"    chi2/ndf (display binning) = {chi2_ndf:.2f}")

    frame.GetXaxis().SetLabelSize(0)
    frame.GetYaxis().SetTitle("Entries")
    frame.Draw()

    leg = ROOT.TLegend(0.56, 0.66, 0.88, 0.84)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.035)
    leg.AddEntry(frame.findObject("data"), "MC (Core)" if is_mc else "Data (Core)")
    leg.AddEntry(frame.findObject("Total fit"), f"{fit_label} Fit", "L")
    leg.AddEntry(0, f"#chi^{{2}}/ndf = {chi2_ndf:.2f}", "")
    leg.Draw()

    pad2.cd()
    pull_frame = dedx_var.frame(ROOT.RooFit.Title(" "))
    pull_hist = frame.pullHist("data", "Total fit")
    pull_frame.addPlotable(pull_hist, "P")
    pull_frame.GetYaxis().SetRangeUser(-5, 5)
    pull_frame.GetYaxis().SetTitle("Pull")
    pull_frame.GetYaxis().SetNdivisions(5)
    pull_frame.GetXaxis().SetTitle("dE/dx (wires)")
    pull_frame.GetYaxis().SetTitleSize(0.07)
    pull_frame.GetXaxis().SetLabelSize(0.07)
    pull_frame.GetXaxis().SetTitleSize(0.07)
    pull_frame.GetXaxis().SetTitleOffset(1.2)
    pull_frame.Draw()

    zero_line = ROOT.TLine(fit_range_low, 0, fit_range_high, 0)
    zero_line.SetLineColor(green_layla)
    zero_line.SetLineWidth(2)
    zero_line.Draw("same")

    canvas.SaveAs(os.path.join(output_dir, f"dedx_{bin_str}_unbinned.png"))
    canvas.Close()

# --------------------------------------------------------------------------
# Output files
#   fit_parameters.txt : "<p_low>: [mean1, width1, N]"
#   bin_edges.txt      : p_low  p_high  n_candidates  n_in_window
#                        (every bin is listed; n_in_window = 0 for skipped bins)
# --------------------------------------------------------------------------
with open(os.path.join(output_dir, "fit_parameters.txt"), "w") as f:
    for p_low in sorted(results_dict):
        f.write(f"{p_low:.6f}: {results_dict[p_low]}\n")

with open(os.path.join(output_dir, "bin_edges.txt"), "w") as f:
    for p_low, p_high, n_cand, n_win in edges_rows:
        f.write(f"{p_low:.6f} {p_high:.6f} {n_cand} {n_win}\n")

print("\nSaved parameter order: mean1, width1, N")
print(f"Processing finished! Plots and parameters saved in: '{output_dir}/'")

# Cutflow of the veto
df.Report().Print()