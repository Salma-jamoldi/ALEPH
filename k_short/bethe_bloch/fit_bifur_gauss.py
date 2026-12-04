import os
import numpy as np
import ROOT

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)

output_dir = "MC_range_bifurgauss"
os.makedirs(output_dir, exist_ok=True)

file_paths = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
tree_name = "events"
df = ROOT.RDataFrame(tree_name, file_paths)

df = df.Define("radius", "sqrt(ks_vx*ks_vx + ks_vy*ks_vy)")
df = df.Define("radius_sel1", "radius < 30 && ks_vz<100")
df = df.Define("qt_sel", "ks_qt>0.11")
df = df.Define("radius_sel", "radius_sel1 && qt_sel")

# apply the same mask to everything you use
df = df.Define("momentum", "ks_trk1_p[radius_sel]")
df = df.Define("dedx",     "ks_trk1_dEdx_wires_value[radius_sel]")
df = df.Define("mc_pdg",   "ks_trk1_truePdg[radius_sel]")

df = df.Define("momentum1", "ks_trk2_p[radius_sel]")
df = df.Define("dedx1",     "ks_trk2_dEdx_wires_value[radius_sel]")
df = df.Define("mc_pdg1",   "ks_trk2_truePdg[radius_sel]")

# --------------------------------------------------------------------------
# Momentum binning
#   0.1 - 0.2 GeV           : one bin
#   0.2 - 1.0 GeV           : 0.2 GeV steps
#   1.0 - 2.0 GeV           : 0.5 GeV steps
#   2.0 - 20  GeV           : 1.0 GeV steps
# --------------------------------------------------------------------------
p_range_first = np.array([0.1])
p_range_vlow = np.arange(0.2, 1.0, 0.2)
p_range_fine = np.arange(1.0, 2.0, 0.5)
p_range_coarse = np.arange(2.0, 20.0 + 1.0 / 2.0, 1.0)
p_range = np.round(np.concatenate([p_range_first, p_range_vlow, p_range_fine, p_range_coarse]), 2)

# Optional hard-coded starting points for the window centre. If
# USE_HARDCODED_GUESS is False (as in your current script), the median of the
# bin's dE/dx is used for every bin.
USE_HARDCODED_GUESS = False
mean1_guesses = {0.2: 1.0531,
    1.0: 1.0675, 1.5: 1.1210, 2.0: 1.1762, 3.0: 1.2329, 4.0: 1.2721,
    5.0: 1.3038, 6.0: 1.3280, 7.0: 1.3521, 8.0: 1.3684, 9.0: 1.3786,
    10.0: 1.3928, 11.0: 1.4077, 12.0: 1.4110, 13.0: 1.4314, 14.0: 1.4366,
    15.0: 1.4388, 16.0: 1.4571, 17.0: 1.4557, 18.0: 1.4688, 19.0: 1.4810,
}

# Fit window = [guess - WINDOW_BELOW, guess + WINDOW_ABOVE]. A bifurcated
# Gaussian has a separate width on each side of the peak, so the window can
# be widened (especially above) to let the right-hand width be constrained
# by more than the very edge of the window.
WINDOW_BELOW = 0.15
WINDOW_ABOVE = 0.15
MIN_ENTRIES = 30         # skip bins with fewer entries in the window


def get_mean1_init(p_low, flat_vals):
    """Window centre: hard-coded guess if enabled and available, else the median."""
    if USE_HARDCODED_GUESS and p_low in mean1_guesses:
        return mean1_guesses[p_low]
    return float(np.median(flat_vals))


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


purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla = ROOT.TColor.GetColor(80, 173, 73)

results_dict = {}

for i in range(len(p_range) - 1):
    p_low = float(p_range[i])
    p_high = float(p_range[i + 1])
    bin_str = f"{p_low:.1f}_{p_high:.1f}"
    print(f"--> Processing momentum bin: [{p_low:.1f}, {p_high:.1f})")

    expr = (
        f"Concatenate("
        f"dedx[momentum >= {p_low:.2f} && momentum < {p_high:.2f} && abs(mc_pdg)==211], "
        f"dedx1[momentum1 >= {p_low:.2f} && momentum1 < {p_high:.2f} && abs(mc_pdg1)==211])"
    )
    colname = f"dedx_correct_{i}"
    df_bin = df.Define(colname, expr)

    flat_all = flatten_values(df_bin, colname)
    if len(flat_all) < MIN_ENTRIES:
        print(f"    skipping: only {len(flat_all)} candidates in the bin")
        continue

    window_centre = get_mean1_init(p_low, flat_all)
    fit_range_low = window_centre - WINDOW_BELOW
    fit_range_high = window_centre + WINDOW_ABOVE

    flat_vals = flat_all[(flat_all >= fit_range_low) & (flat_all < fit_range_high)]
    n_entries = len(flat_vals)
    print(f"    window centre = {window_centre:.4f}, entries in window: {n_entries}")
    if n_entries < MIN_ENTRIES:
        print("    skipping: too few entries in the fit window")
        continue

    N_bins = 25  # display binning only

    dedx_var = ROOT.RooRealVar(colname, "dedx_correct", fit_range_low, fit_range_high)
    dedx_var.setBins(N_bins)
    data = build_dataset(f"data_{i}", flat_vals, dedx_var)

    # Start the peak position at the maximum of the histogrammed values
    # (the median sits above the mode when the peak is skewed to the right).
    counts, edges = np.histogram(flat_vals, bins=N_bins)
    k = int(np.argmax(counts))
    peak_init = 0.5 * (edges[k] + edges[k + 1])

    # Bifurcated Gaussian: one peak position, separate widths left/right.
    #   mean1  = peak position (the mode)
    #   sigmaL = width of the left half
    #   sigmaR = width of the right half
    mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", peak_init, fit_range_low, fit_range_high)
    sigmaL = ROOT.RooRealVar(f"sigmaL_{i}", "sigmaL", 0.05, 0.005, 0.3)
    sigmaR = ROOT.RooRealVar(f"sigmaR_{i}", "sigmaR", 0.07, 0.005, 0.3)
    n_sig1 = ROOT.RooRealVar(f"n_sig1_{i}", "n_sig1", max(n_entries, 10), 10, 5000000)

    bifur = ROOT.RooBifurGauss(f"bifur_{i}", "bifurcated gauss", dedx_var, mean1, sigmaL, sigmaR)
    model = ROOT.RooExtendPdf(f"model_{i}", "Bifurcated Gaussian Model", bifur, n_sig1)

    result = model.fitTo(
        data,
        ROOT.RooFit.Extended(True),
        ROOT.RooFit.Offset(True),
        ROOT.RooFit.Save(True),
    )
    print(f"    fit status = {result.status()}, covQual = {result.covQual()}")

    # Saved order: [mean1 (mode), sigmaL, sigmaR, N]
    fit_params = [f"{param.getVal():.4f} pm {param.getError():.4f}"
                  for param in [mean1, sigmaL, sigmaR, n_sig1]]
    results_dict[f"{p_low:.1f}"] = fit_params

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
    frame = dedx_var.frame(ROOT.RooFit.Title(f"Momentum bin: {p_low:.1f} - {p_high:.1f} GeV (Bifurcated Gaussian, unbinned)"))
    data.plotOn(frame, ROOT.RooFit.Name("data"))
    model.plotOn(frame, ROOT.RooFit.Name("Total fit"), ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))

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
    leg.AddEntry(frame.findObject("Total fit"), "Bifurcated Gaussian Fit", "L")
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

    canvas.SaveAs(os.path.join(output_dir, f"dedx_{bin_str}_bifurgauss_unbinned.png"))
    canvas.Close()

output_txt_path = os.path.join(output_dir, "fit_parameters.txt")
with open(output_txt_path, "w") as f:
    for key, val_list in sorted(results_dict.items(), key=lambda x: float(x[0])):
        f.write(f"{key}: {val_list}\n")

print("\nSaved parameter order: mean1 (mode), sigmaL, sigmaR, N")
print(f"Processing finished! Plots and parameters saved in: '{output_dir}/'")