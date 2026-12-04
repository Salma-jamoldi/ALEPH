import os
import numpy as np
import ROOT

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)

output_dir = "MC_range_truth_dynamic_proton"
os.makedirs(output_dir, exist_ok=True)

file_paths = "/eos/user/s/sjamoldi/lambda/mc/mc.root"
tree_name = "events"
df = ROOT.RDataFrame(tree_name, file_paths)

# --------------------------------------------------------------------------
# Truth selection of the fitted sample
# --------------------------------------------------------------------------
TRUE_PDG = 2212            # |pdg| of the fitted particle: proton and antiproton
# Also require the best-match parent to be a Lambda / anti-Lambda (|pdg| 3122)?
# False = same as the Ks script, which only asks for |pdg| == 211.
REQUIRE_LAMBDA_MOTHER = False

# Same candidate selection as the Ks script: radius, z of the vertex and qT
df = df.Define("radius", "sqrt(lam_vx*lam_vx + lam_vy*lam_vy)")
df = df.Define("radius_sel1", "radius < 30 && lam_vz<100")
df = df.Define("qt_sel", "lam_qt>0.05")
df = df.Define("radius_sel", "radius_sel1 && qt_sel")

# apply the same mask to everything you use
df = df.Define("momentum", "lam_trk1_p[radius_sel]")
df = df.Define("dedx",     "lam_trk1_dEdx_wires_value[radius_sel]")
df = df.Define("mc_pdg",   "lam_trk1_truePdg[radius_sel]")
df = df.Define("mc_mom",   "lam_trk1_trueMotherPdg[radius_sel]")

df = df.Define("momentum1", "lam_trk2_p[radius_sel]")
df = df.Define("dedx1",     "lam_trk2_dEdx_wires_value[radius_sel]")
df = df.Define("mc_pdg1",   "lam_trk2_truePdg[radius_sel]")
df = df.Define("mc_mom1",   "lam_trk2_trueMotherPdg[radius_sel]")

# truth condition of each leg, as a mask over the candidates of the event
if REQUIRE_LAMBDA_MOTHER:
    cond1 = f"abs(mc_pdg)=={TRUE_PDG} && abs(mc_mom)==3122"
    cond2 = f"abs(mc_pdg1)=={TRUE_PDG} && abs(mc_mom1)==3122"
else:
    cond1 = f"abs(mc_pdg)=={TRUE_PDG}"
    cond2 = f"abs(mc_pdg1)=={TRUE_PDG}"

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
FIT_MODEL = "gauss"        # "gauss" (mean, width) or "bifurgauss" (mode, sigmaL, sigmaR)

# Dynamic binning: from P_START up to P_SWITCH every bin holds N_PER_BIN
# candidates (the last dynamic bin also takes the remainder, so it holds
# between N_PER_BIN and 2*N_PER_BIN - 1). From P_SWITCH to P_END the bins are
# fixed at FIXED_STEP.
# N_PER_BIN is lower than in the Ks script because the Lambda sample is smaller;
# tune it to the statistics (the script prints the candidates in the dynamic range).
P_START = 0.65
P_SWITCH = 2.5
P_END = 20.0
N_PER_BIN = 300
FIXED_STEP = 0.6

# If set to an existing bin_edges.txt, the edges are read from it instead of
# being computed (use this to run data with exactly the same bins as the MC).
EDGES_FILE = None

# Fit window = [window centre - WINDOW_BELOW, window centre + WINDOW_ABOVE],
# centred on the median dE/dx of the bin.
WINDOW_BELOW = 0.20
WINDOW_ABOVE = 0.20
MIN_ENTRIES = 30           # skip bins with fewer entries in the window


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
    """Edges with N_PER_BIN candidates per bin below P_SWITCH, fixed bins above.
    The candidates counted are exactly those that enter the fits: truth-matched
    protons and antiprotons with dE/dx > 0, both daughters pooled, after the
    vertex and qt selections."""
    df_p = df.Define(
        "p_sel",
        f"Concatenate(momentum[({cond1}) && dedx>0], "
        f"momentum1[({cond2}) && dedx1>0])",
    )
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


if EDGES_FILE and os.path.exists(EDGES_FILE):
    p_range = read_edges(EDGES_FILE)
    print(f"Read {len(p_range) - 1} bins from {EDGES_FILE}")
else:
    p_range = compute_edges()
    print(f"Computed {len(p_range) - 1} bins")
print("edges:", np.round(p_range, 4))

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla = ROOT.TColor.GetColor(80, 173, 73)

results_dict = {}    # p_low -> list of 'value pm error' strings
edges_rows = []      # (p_low, p_high, n_candidates, n_in_window)

# --------------------------------------------------------------------------
# Fit loop
# --------------------------------------------------------------------------
for i in range(len(p_range) - 1):
    p_low = float(p_range[i])
    p_high = float(p_range[i + 1])
    bin_str = f"{p_low:.4f}_{p_high:.4f}"
    print(f"--> Processing momentum bin: [{p_low:.4f}, {p_high:.4f})")

    # repr() gives the exact double, so the data-driven edges select the same
    # candidates that were used to build them
    lo, hi = repr(p_low), repr(p_high)
    expr = (
        f"Concatenate("
        f"dedx[momentum >= {lo} && momentum < {hi} && ({cond1})], "
        f"dedx1[momentum1 >= {lo} && momentum1 < {hi} && ({cond2})])"
    )
    colname = f"dedx_correct_{i}"
    df_bin = df.Define(colname, expr)

    flat_all = flatten_values(df_bin, colname)
    if len(flat_all) < MIN_ENTRIES:
        print(f"    skipping: only {len(flat_all)} candidates in the bin")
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
        continue

    N_bins = 25  # display binning only

    dedx_var = ROOT.RooRealVar(colname, "dedx_correct", fit_range_low, fit_range_high)
    dedx_var.setBins(N_bins)
    data = build_dataset(f"data_{i}", flat_vals, dedx_var)

    # start the peak position at the maximum of the histogrammed values
    counts, edges = np.histogram(flat_vals, bins=N_bins)
    k = int(np.argmax(counts))
    peak_init = 0.5 * (edges[k] + edges[k + 1])

    mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", peak_init, fit_range_low, fit_range_high)
    n_sig1 = ROOT.RooRealVar(f"n_sig1_{i}", "n_sig1", max(n_entries, 10), 10, 5000000)

    if FIT_MODEL == "bifurgauss":
        sigmaL = ROOT.RooRealVar(f"sigmaL_{i}", "sigmaL", 0.05, 0.005, 0.3)
        sigmaR = ROOT.RooRealVar(f"sigmaR_{i}", "sigmaR", 0.07, 0.005, 0.3)
        pdf = ROOT.RooBifurGauss(f"pdf_{i}", "bifurcated gauss", dedx_var, mean1, sigmaL, sigmaR)
        saved = [mean1, sigmaL, sigmaR, n_sig1]
        fit_label = "Bifurcated Gaussian"
    else:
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

    leg = ROOT.TLegend(0.56, 0.66, 0.88, 0.84)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.035)
    leg.AddEntry(frame.findObject("data"), "Data (Core)")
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
#   fit_parameters.txt : "<p_low>: [fit parameters]"  (first entry = peak position)
#   bin_edges.txt      : p_low  p_high  n_candidates  n_in_window
# --------------------------------------------------------------------------
with open(os.path.join(output_dir, "fit_parameters.txt"), "w") as f:
    for p_low in sorted(results_dict):
        f.write(f"{p_low:.6f}: {results_dict[p_low]}\n")

with open(os.path.join(output_dir, "bin_edges.txt"), "w") as f:
    for p_low, p_high, n_cand, n_win in edges_rows:
        f.write(f"{p_low:.6f} {p_high:.6f} {n_cand} {n_win}\n")

order = "mean1 (peak), sigmaL, sigmaR, N" if FIT_MODEL == "bifurgauss" else "mean1, width1, N"
print(f"\nSaved parameter order: {order}")
print(f"Processing finished! Plots and parameters saved in: '{output_dir}/'")