import os
import numpy as np
import ROOT

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)

output_dir = "new/new_data"
os.makedirs(output_dir, exist_ok=True)

ROOT.gInterpreter.Declare("""
ROOT::VecOps::RVec<float> flatten(const ROOT::VecOps::RVec<ROOT::VecOps::RVec<float>> & input_var){
    ROOT::VecOps::RVec<float> out;
    for (auto &jet_vals : input_var){
        for (auto &vals: jet_vals){
            out.push_back(vals);
        }
    }
    return(out);
}
""")

#file_paths = "/eos/user/s/sjamoldi/stage1_Ztautau/data2_try/1994.root"
file_paths = "/eos/user/s/sjamoldi/new/data.root"
tree_name = "events"
y_axis = "pfcand3_dEdx_wires_value"
x_axis = "pfcand3_p"
df = ROOT.RDataFrame(tree_name, file_paths)

df = df.Define("momentum", "pfcand3_p")
df = df.Define("dedx", "pfcand3_dEdx_wires_value")
df = df.Define("ischargedhad", "pfcand3_isChargedHad")

df = df.Define("momentum1", "pfcand1_p")
df = df.Define("dedx1", "pfcand1_dEdx_wires_value")
df = df.Define("ischargedhad1", "pfcand1_isChargedHad")


p_range_fine = np.arange(1.0, 2.0, 0.5)
p_range_coarse = np.arange(2.0, 30.0 + 1.0 / 2.0, 1.0)
p_range = np.round(np.concatenate([p_range_fine, p_range_coarse]), 2)

"""
mean1_guesses = {
    1.0: 1.0727, 1.5: 1.1305, 2.0: 1.1927, 3.0: 1.2496, 4.0: 1.2875,
    5.0: 1.3184, 6.0: 1.3434, 7.0: 1.3629, 8.0: 1.3888, 9.0: 1.3957,
    10.0: 1.4241, 11.0: 1.4172, 12.0: 1.4387, 13.0: 1.4669, 14.0: 1.4459,
    15.0: 1.4360, 16.0: 1.4762, 17.0: 1.4605, 18.0: 1.4753, 19.0: 1.4973,
    20.0: 1.4885, 21.0: 1.4941, 22.0: 1.5074, 23.0: 1.5136, 24.0: 1.5132,
    25.0: 1.4946, 26.0: 1.5398, 27.0: 1.5063, 28.0: 1.5384, 29.0: 1.5381,
}
"""
mean1_guesses = {
    1.0: 1.0704, 1.5: 1.1310, 2.0: 1.1833, 3.0: 1.2474, 4.0: 1.2870,
    5.0: 1.3238, 6.0: 1.3498, 7.0: 1.3708, 8.0: 1.3888, 9.0: 1.4155,
    10.0: 1.4155, 11.0: 1.4325, 12.0: 1.4432, 13.0: 1.4427, 14.0: 1.4511,
    15.0: 1.44570, 16.0: 1.4765, 17.0: 1.4584, 18.0: 1.4954, 19.0: 1.4835,
    20.0: 1.4922, 21.0: 1.4907, 22.0: 1.5002, 23.0: 1.5235, 24.0: 1.5201,
    25.0: 1.5264, 26.0: 1.5204, 27.0: 1.5381, 28.0: 1.5299, 29.0: 1.5316,
}

def get_mean1_init(p_low):
    try:
        return mean1_guesses[p_low]
    except KeyError:
        raise KeyError(f"No mean1 guess provided for p_low = {p_low}.")


def build_unbinned_dataset(df_bin, colname, dedx_var, fit_range_low, fit_range_high):
    """Flatten the per-event RVec<float> column into a flat numpy array,
    restrict it to the observable's range, and fill a RooDataSet from it."""
    flat_arr = df_bin.AsNumpy([colname])[colname]
    if len(flat_arr) == 0:
        flat_vals = np.array([], dtype=np.float64)
    else:
        flat_vals = np.concatenate([np.asarray(v, dtype=np.float64) for v in flat_arr])

    mask = (flat_vals >= fit_range_low) & (flat_vals < fit_range_high)
    flat_vals = flat_vals[mask]

    ds = ROOT.RooDataSet(f"data_{i}", "data", ROOT.RooArgSet(dedx_var))
    for v in flat_vals:
        dedx_var.setVal(float(v))
        ds.add(ROOT.RooArgSet(dedx_var))
    return ds, len(flat_vals)


results_dict = {}

for i in range(len(p_range) - 1):
    p_low = p_range[i]
    p_high = p_range[i + 1]
    bin_str = f"{p_low:.1f}_{p_high:.1f}"
    print(f"--> Processing momentum bin: [{p_low:.1f}, {p_high:.1f})")

    mean1_init = get_mean1_init(p_low)

    # Dynamically anchor the core range around the initial mean guess (+/- 0.15)
    fit_range_low = mean1_init - 0.15
    fit_range_high = mean1_init + 0.15


    if p_low >= 2.0:
        expr = (
            f"Concatenate("
            f"dedx[momentum >= {p_low} && momentum < {p_high} && ischargedhad==1], "
            f"dedx1[momentum1 >= {p_low} && momentum1 < {p_high} && ischargedhad1==1])"
            )
    else:
        expr = f"dedx[momentum >= {p_low} && momentum < {p_high} && ischargedhad==1]"

    df_bin = df.Define(f"dedx_correct_{i}", expr)
    

    
    N_bins = 25  # used only for display binning of the unbinned dataset/pulls

    # Observable restricted to the core window
    dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", fit_range_low, fit_range_high)
    dedx_var.setBins(N_bins)

    # Build the unbinned dataset directly from the flattened candidate-level values
    data, n_entries = build_unbinned_dataset(df_bin, f"dedx_correct_{i}", dedx_var, fit_range_low, fit_range_high)
    print(f"    entries in core window: {n_entries}")

    # Single Gaussian Model parameters bounded within the core window
    mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, fit_range_low, fit_range_high)
    width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.06, 0.01, 0.15)
    n_sig1 = ROOT.RooRealVar(f"n_sig1_{i}", "n_sig1", 100, 10, 500000)

    gauss = ROOT.RooGaussian(f"gauss_{i}", "gauss", dedx_var, mean1, width1)
    model = ROOT.RooExtendPdf(f"model_{i}", "Gaussian Core Model", gauss, n_sig1)

    # Unbinned extended fit restricted to the core range
    result = model.fitTo(
        data,
        ROOT.RooFit.Extended(True),
        ROOT.RooFit.Offset(True),
        ROOT.RooFit.Save(True)
    )

    fit_params = [f"{param.getVal():.4f} pm {param.getError():.4f}" for param in [mean1, width1, n_sig1]]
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
    frame = dedx_var.frame(ROOT.RooFit.Title(f"Momentum bin: {p_low:.1f} - {p_high:.1f} GeV (Core Fit, unbinned)"))

    purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
    green_layla = ROOT.TColor.GetColor(80, 173, 73)
    data.plotOn(frame, ROOT.RooFit.Name("data"))
    model.plotOn(frame, ROOT.RooFit.Name("Total fit"), ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))

    frame.GetXaxis().SetLabelSize(0)
    frame.GetYaxis().SetTitle("Entries")
    frame.Draw()

    leg = ROOT.TLegend(0.56, 0.70, 0.80, 0.82)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.035)
    leg.AddEntry(frame.findObject("data"), "Data (Core)")
    leg.AddEntry(frame.findObject("Total fit"), "Gaussian Core Fit", "L")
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

    canvas.SaveAs(os.path.join(output_dir, f"dedx_{bin_str}_core_gauss_unbinned.png"))
    canvas.Close()

output_txt_path = os.path.join(output_dir, "fit_parameters.txt")
with open(output_txt_path, "w") as f:
    for key, val_list in sorted(results_dict.items(), key=lambda x: float(x[0])):
        f.write(f"{key}: {val_list}\n")

print(f"\nProcessing finished! Core fit plots and parameters saved in: '{output_dir}/'")