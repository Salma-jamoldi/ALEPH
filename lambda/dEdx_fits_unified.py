"""Gaussian-core fits of the proton dE/dx (wires) from Lambda decays in momentum bins.

One script for four configurations:
  data                : defines the momentum bins from the data and writes them
                        to <outdir>/bin_edges.txt
  data --alpha        : data with the additional cut |lam_alpha| < ALPHA_MAX; reads
                        the bin edges of the plain data run (--edges) and stops at
                        ALPHA_P_END
  mc                  : reads the data bin edges (--edges), no truth selection
  mc --pdg            : reads the data bin edges (--edges), requires |pdg| == 2212
With --dedx-corrected, the MC runs use the dE/dx corrected for the sample length.

The alpha cut is applied to data only. Only track 1 (the proton leg) is used:
track 2 is mostly not a proton.

Usage
  python dEdx_fits_unified.py --sample data --outdir DATA_DIR
  python dEdx_fits_unified.py --sample data --outdir DATA_ALPHA_DIR --edges DATA_DIR/bin_edges.txt --alpha
  python dEdx_fits_unified.py --sample mc   --outdir MC_DIR      --edges DATA_DIR/bin_edges.txt
  python dEdx_fits_unified.py --sample mc   --outdir MC_PDG_DIR  --edges DATA_DIR/bin_edges.txt --pdg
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
                    help="bin_edges.txt from the plain data run; required for --sample mc "
                         "and for --alpha")
parser.add_argument("--pdg", action="store_true",
                    help="MC only: keep truth-matched protons and antiprotons, |pdg| == 2212")
parser.add_argument("--alpha", action="store_true",
                    help="data only: also require |lam_alpha| < ALPHA_MAX; the bins are read "
                         "from --edges and the fits stop at ALPHA_P_END")
parser.add_argument("--dedx-corrected", action="store_true",
                    help="MC only: use the dE/dx corrected for the sample length (branches "
                         "*_dEdx_wires_valueCorr, written by the producers with --dedxCorrected)")
args = parser.parse_args()

if args.sample == "data" and args.pdg:
    sys.exit("--pdg is only meaningful for --sample mc")
if args.sample == "data" and args.dedx_corrected:
    sys.exit("--dedx-corrected is only meaningful for --sample mc")
if args.sample == "mc" and args.alpha:
    sys.exit("--alpha is only meaningful for --sample data")
reads_edges = args.sample == "mc" or args.alpha
if reads_edges and not (args.edges and os.path.exists(args.edges)):
    sys.exit("--sample mc and --alpha require --edges pointing to an existing bin_edges.txt "
             "from the plain data run")

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)

output_dir = args.outdir
os.makedirs(output_dir, exist_ok=True)

INPUT_PATHS = {
    "data": "/eos/user/s/sjamoldi/lambda/data/data.root",
    "mc": "/eos/user/s/sjamoldi/lambda/mc/mc.root",
}
tree_name = "events"
df = ROOT.RDataFrame(tree_name, INPUT_PATHS[args.sample])

# MC is identified from the presence of the truth branch, and checked against
# the requested sample.
columns = {str(c) for c in df.GetColumnNames()}
is_mc = "lam_trk1_truePdg" in columns
if is_mc != (args.sample == "mc"):
    sys.exit(f"--sample {args.sample} does not match the input file "
             f"(truth branch present: {is_mc})")
USE_PDG = is_mc and args.pdg
DEDX = "dEdx_wires_valueCorr" if args.dedx_corrected else "dEdx_wires_value"
if args.dedx_corrected and f"lam_trk1_{DEDX}" not in columns:
    sys.exit(f"{INPUT_PATHS['mc']} has no lam_trk1_{DEDX}: run the producer with --dedxCorrected "
             "and set INPUT_PATHS to its output")
USE_ALPHA = args.alpha
TRUE_PDG = 2212            # |pdg| of the fitted particle: proton and antiproton
print(f"sample = {args.sample}, truth branch = {is_mc}, |pdg| == {TRUE_PDG} required = {USE_PDG}, "
      f"alpha cut = {USE_ALPHA}")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# Candidate selection (identical for all samples, except for the alpha cut,
# which is applied to data only and only with --alpha)
LXY_MAX = 30.0             # decay radius upper bound
VZ_MAX = 100.0             # |lam_vz| upper bound
QT_MIN = 0.05              # Armenteros qT lower bound
ALPHA_MAX = 0.65           # |lam_alpha| upper bound (--alpha only)
ALPHA_P_END = 8.0          # with --alpha, only bins ending at or below this momentum are fitted

# Dynamic binning (plain data run only; every other run reuses its edges), in
# two segments, then fixed bins:
#   P_START  .. P_MID     every bin holds N_PER_BIN_LOW candidates
#   P_MID    .. P_SWITCH  every bin holds N_PER_BIN_HIGH candidates
#   P_SWITCH .. P_END     fixed bins of FIXED_STEP
# In each dynamic segment the last bin also takes the remainder, so it holds
# between N and 2*N - 1 candidates. P_MID is always a bin edge.
P_START = 0.65
P_MID = 1.2
P_SWITCH = 2.5
P_END = 15.5
N_PER_BIN_LOW = 300
N_PER_BIN_HIGH = 1000
FIXED_STEP = 0.6

# Fit window = [median - WINDOW_BELOW, median + WINDOW_ABOVE], centred on the
# median dE/dx of the candidates in the bin.
WINDOW_BELOW = 0.15
WINDOW_ABOVE = 0.15
MIN_ENTRIES = 30           # skip bins with fewer entries in the window
N_BINS_DISPLAY = 25        # display binning only

# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------
df = df.Define("radius", "sqrt(lam_vx*lam_vx + lam_vy*lam_vy)")
selection = f"radius < {LXY_MAX} && abs(lam_vz) < {VZ_MAX} && lam_qt > {QT_MIN}"
if USE_ALPHA:
    selection += f" && abs(lam_alpha) < {ALPHA_MAX}"
df = df.Define("radius_sel", selection)

# The same mask is applied to everything that is used. Only track 1 is used.
df = df.Define("momentum", "lam_trk1_p[radius_sel]")
df = df.Define("dedx",     f"lam_trk1_{DEDX}[radius_sel]")
if USE_PDG:
    df = df.Define("mc_pdg", "lam_trk1_truePdg[radius_sel]")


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


def dynamic_edges(p_all, p_lo, p_hi, n_per_bin):
    """Lower edges of the bins of [p_lo, p_hi) with n_per_bin candidates each
    (the last bin takes the remainder)."""
    p_seg = np.sort(p_all[(p_all >= p_lo) & (p_all < p_hi)])
    print(f"candidates in [{p_lo}, {p_hi}) GeV: {len(p_seg)}")
    n_seg = max(len(p_seg) // n_per_bin, 1)
    inner = [float(p_seg[k * n_per_bin]) for k in range(1, n_seg)]
    return [p_lo] + inner


def compute_edges():
    """Plain data run only. Edges with N_PER_BIN_LOW candidates per bin in
    [P_START, P_MID), N_PER_BIN_HIGH in [P_MID, P_SWITCH), fixed bins above. The
    candidates counted are those that enter the fits: track 1 with dE/dx > 0 after
    the selection."""
    df_p = df.Define("p_sel", "momentum[dedx>0]")
    arr = df_p.AsNumpy(["p_sel"])["p_sel"]
    p_all = (np.concatenate([np.asarray(v, dtype=np.float64) for v in arr])
             if len(arr) else np.array([], dtype=np.float64))

    low_edges = dynamic_edges(p_all, P_START, P_MID, N_PER_BIN_LOW)
    high_edges = dynamic_edges(p_all, P_MID, P_SWITCH, N_PER_BIN_HIGH)
    fixed_edges = np.arange(P_SWITCH, P_END + FIXED_STEP / 2.0, FIXED_STEP)
    return np.unique(np.concatenate([low_edges, high_edges, fixed_edges]))


def read_edges(path):
    arr = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    return np.unique(np.concatenate([arr[:, 0], arr[:, 1]]))


def bin_expression(lo, hi):
    """Per-event dE/dx values of track 1 inside [lo, hi), with the truth
    requirement added when it is switched on."""
    sel = f"momentum >= {lo} && momentum < {hi}"
    if USE_PDG:
        sel += f" && abs(mc_pdg)=={TRUE_PDG}"
    return f"dedx[{sel}]"


if reads_edges:
    p_range = read_edges(args.edges)
    print(f"Read {len(p_range) - 1} bins from {args.edges}")
    if USE_ALPHA:
        p_range = p_range[p_range <= ALPHA_P_END + 1e-9]
        print(f"alpha cut: the bins stop at {p_range[-1]:.4f} GeV (ALPHA_P_END = {ALPHA_P_END}), "
              f"{len(p_range) - 1} bins kept")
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
        f"Proton momentum bin: {p_low:.3f} - {p_high:.3f} GeV ({fit_label}, unbinned)"))
    data.plotOn(frame, ROOT.RooFit.Name("data"))
    model.plotOn(frame, ROOT.RooFit.Name("Total fit"),
                 ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))

    n_free = result.floatParsFinal().getSize()
    chi2_ndf = frame.chiSquare("Total fit", "data", n_free)
    print(f"    chi2/ndf (display binning) = {chi2_ndf:.2f}")

    frame.GetXaxis().SetLabelSize(0)
    frame.GetYaxis().SetTitle("Entries")
    frame.Draw()

    sample_label = "MC (Core)" if is_mc else ("Data, |#alpha| cut (Core)" if USE_ALPHA else "Data (Core)")
    leg = ROOT.TLegend(0.56, 0.66, 0.88, 0.84)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.035)
    leg.AddEntry(frame.findObject("data"), sample_label)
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