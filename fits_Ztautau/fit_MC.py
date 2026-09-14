import ROOT
ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)
import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

output_dir = "MC/no_truth"
os.makedirs(output_dir, exist_ok=True)
ROOT.gInterpreter.Declare(f""" 
    std::pair<ROOT::VecOps::RVec<float>, ROOT::VecOps::RVec<float>> 
    flattenPaired(const ROOT::VecOps::RVec<ROOT::VecOps::RVec<float>>& dedx,
                const ROOT::VecOps::RVec<ROOT::VecOps::RVec<float>>& p){{
            ROOT::VecOps::RVec<float> out_dedx;
            ROOT::VecOps::RVec<float> out_p;
            for (size_t i = 0; i < dedx.size(); ++i){{
                for (size_t j = 0; j < dedx[i].size(); ++j){{
                    out_dedx.push_back(dedx[i][j]);
                    out_p.push_back(p[i][j]);
                }}
            }}
        return{{out_dedx, out_p}};
    }}
    """)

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

colors = "#650FDE"

file_paths = "/eos/user/s/sjamoldi/stage1_Ztautau/E/MC.root"
tree_name = "events"
y_axis = "pfcand3_dEdx_wires_value"
x_axis = "pfcand3_p"
df = ROOT.RDataFrame(tree_name, file_paths)

df = df.Define("paired", f"flattenPaired({y_axis}, {x_axis})")
df = df.Define("momentum", "pfcand3_p")
df = df.Define("dedx", "pfcand3_dEdx_wires_value")
df = df.Define("mc_pdg", "pfcand3_mc_pdg")
df = df.Define("samevertex", "jet3_same_vertex")

grouped = {}

# Fine binning from 0.1 to 2 GeV (step 0.1), coarse binning from 2 to 24 GeV (step 1)
p_range_fine = np.arange(1.0, 2.0, 0.5)
p_range_coarse = np.arange(2.0, 24.0 + 1.0 / 2.0, 1.0)
p_range = np.round(np.concatenate([p_range_fine, p_range_coarse]), 2)

# ---------------------------------------------------------------------------
# One initial mean (mean1) guess per momentum bin.
#
# Key   = p_low, the lower edge of the momentum bin, exactly as it appears
#         in p_range for this binning (1.0, 1.5, 2.0, 3.0, 4.0, ..., 23.0).
# Value = initial value passed to the mean1 RooRealVar for that bin.
#
# Every bin currently produced by p_range has an entry below, pre-filled
# with the value the original script used for that region. Edit any value
# to whatever you consider correct for that bin. If you change the binning
# (p_range_fine / p_range_coarse) you'll need to update the keys here too —
# get_mean1_init() will raise a clear error if a bin is missing.
# ---------------------------------------------------------------------------
mean1_guesses = {
    1.0: 1.05,
    1.5: 1.11,
    2.0: 1.18,
    3.0: 1.20,
    4.0: 1.23,
    5.0: 1.27,
    6.0: 1.30,
    7.0: 1.33,
    8.0: 1.295,
    9.0: 1.29,
    10.0: 1.30,
    11.0: 1.30,
    12.0: 1.30,
    13.0: 1.40,
    14.0: 1.40,
    15.0: 1.40,
    16.0: 1.40,
    17.0: 1.40,
    18.0: 1.43,
    19.0: 1.43,
    20.0: 1.43,
    21.0: 1.43,
    22.0: 1.43,
    23.0: 1.43,
}


def get_mean1_init(p_low):
    """Look up the user-specified initial mean1 guess for this bin."""
    try:
        return mean1_guesses[p_low]
    except KeyError:
        raise KeyError(
            f"No mean1 guess provided for p_low = {p_low}. "
            "Add an entry to mean1_guesses for every bin in p_range."
        )


# Prepare the dictionary/file string to store parameters
results_dict = {}

# Loop over the momentum bins
for i in range(len(p_range) - 1):
    p_low = p_range[i]
    p_high = p_range[i + 1]

    # Format a safe string identifier for variable names and filenames
    bin_str = f"{p_low:.1f}_{p_high:.1f}"
    print(f"--> Processing momentum bin: [{p_low:.1f}, {p_high:.1f})")

    mean1_init = get_mean1_init(p_low)

    # Filter for this specific bin
    df_bin = df.Define(f"dedx_correct_{i}", f"dedx[momentum >= {p_low} && momentum < {p_high}]")
    # Start Fit Setup
    if p_low < 20:
        N_bins = 100
    else:
        N_bins = 75

    # Peak 1 Definition
    if p_low < 2:
        mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, 0.9, 1.3)
        dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 0.70, 1.47)
        dedx_var.setBins(N_bins)
        h1 = df_bin.Histo1D((f"h1_{i}", "h1", 30, 0.70, 1.47), f"dedx_correct_{i}").GetValue()

        data = ROOT.RooDataHist(f"data_{i}", "data", ROOT.RooArgList(dedx_var), h1)
        width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.09, 0.02, 0.20)
        width2 = ROOT.RooRealVar(f"width2_{i}", "width2", 0.08, 0.05, 0.20)
        alpha1 = ROOT.RooRealVar(f"alpha1_{i}", "alpha1", 4, 0.2, 10)
        n1 = ROOT.RooRealVar(f"n1_{i}", "n1", 10, 0.05, 50000)
        alpha = ROOT.RooRealVar(f"alpha_{i}", "alpha", 2.0, 0.5, 8.0)
        mean2 = ROOT.RooRealVar(f"mean2_{i}", "mean2", 1.65, 1.55, 1.90)
        width3 = ROOT.RooRealVar(f"width3_{i}", "width3", 0.07, 0.02, 0.16)

    elif p_low < 7:
        if p_low < 4:
            if p_low < 2.1:
                mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, 0.9, 1.45)
                dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 0.80, 1.6)
                dedx_var.setBins(N_bins)
                h1 = df_bin.Histo1D((f"h1_{i}", "h1", 30, 0.80, 1.6), f"dedx_correct_{i}").GetValue()
                data = ROOT.RooDataHist(f"data_{i}", "data", ROOT.RooArgList(dedx_var), h1)
            else:
                mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, 1.10, 1.35)
                dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 0.80, 1.6)
                dedx_var.setBins(N_bins)
                h1 = df_bin.Histo1D((f"h1_{i}", "h1", 30, 0.80, 1.6), f"dedx_correct_{i}").GetValue()
                data = ROOT.RooDataHist(f"data_{i}", "data", ROOT.RooArgList(dedx_var), h1)
        else:
            mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, 0.9, 1.45)
            dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 0.80, 1.80)
            dedx_var.setBins(N_bins)
            h1 = df_bin.Histo1D((f"h1_{i}", "h1", 30, 0.80, 1.80), f"dedx_correct_{i}").GetValue()
            data = ROOT.RooDataHist(f"data_{i}", "data", ROOT.RooArgList(dedx_var), h1)

        width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.08, 0.02, 0.20)
        width2 = ROOT.RooRealVar(f"width2_{i}", "width2", 0.09, 0.04, 0.20)
        alpha1 = ROOT.RooRealVar(f"alpha1_{i}", "alpha1", 4, 0.2, 10)
        n1 = ROOT.RooRealVar(f"n1_{i}", "n1", 10, 0.05, 50000)
        alpha = ROOT.RooRealVar(f"alpha_{i}", "alpha", 2.0, 0.5, 8.0)
        mean2 = ROOT.RooRealVar(f"mean2_{i}", "mean2", 1.65, 1.55, 1.90)
        width3 = ROOT.RooRealVar(f"width3_{i}", "width3", 0.07, 0.02, 0.16)

    elif p_low < 13:
        dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 0.8, 1.80)
        dedx_var.setBins(N_bins)
        h1 = df_bin.Histo1D((f"h1_{i}", "h1", 30, 0.8, 1.80), f"dedx_correct_{i}").GetValue()
        data = ROOT.RooDataHist(f"data_{i}", "data", ROOT.RooArgList(dedx_var), h1)
        mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, 1.1, 1.5)
        if p_low == 10:
            width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.08, 0.02, 0.20)
            width2 = ROOT.RooRealVar(f"width2_{i}", "width2", 0.09, 0.05, 0.20)
            alpha1 = ROOT.RooRealVar(f"alpha1_{i}", "alpha1", 4, 0.2, 10)
            n1 = ROOT.RooRealVar(f"n1_{i}", "n1", 10, 0.05, 50000)
            alpha = ROOT.RooRealVar(f"alpha_{i}", "alpha", 2.5, 0.5, 8.0)
            mean2 = ROOT.RooRealVar(f"mean2_{i}", "mean2", 1.65, 1.55, 1.90)
            width3 = ROOT.RooRealVar(f"width3_{i}", "width3", 0.07, 0.02, 0.16)
        else:
            width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.09, 0.02, 0.20)
            width2 = ROOT.RooRealVar(f"width2_{i}", "width2", 0.09, 0.05, 0.20)
            alpha1 = ROOT.RooRealVar(f"alpha1_{i}", "alpha1", 4, 0.2, 10)
            n1 = ROOT.RooRealVar(f"n1_{i}", "n1", 10, 0.05, 50000)
            alpha = ROOT.RooRealVar(f"alpha_{i}", "alpha", 2.5, 0.5, 8.0)
            mean2 = ROOT.RooRealVar(f"mean2_{i}", "mean2", 1.65, 1.55, 1.90)
            width3 = ROOT.RooRealVar(f"width3_{i}", "width3", 0.07, 0.02, 0.16)

    elif p_low < 18:
        dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 1, 1.7)
        dedx_var.setBins(N_bins)
        h1 = df_bin.Histo1D((f"h1_{i}", "h1", N_bins, 0.5, 2.5), f"dedx_correct_{i}").GetValue()
        data = ROOT.RooDataHist(f"data_{i}", "data", ROOT.RooArgList(dedx_var), h1)
        mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, 1.0, 1.5)
        width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.14, 0.03, 0.20)
        width2 = ROOT.RooRealVar(f"width2_{i}", "width2", 0.08, 0.03, 0.20)
        alpha1 = ROOT.RooRealVar(f"alpha1_{i}", "alpha1", 4, 0.5, 10)
        n1 = ROOT.RooRealVar(f"n1_{i}", "n1", 3, 0.5, 500)
        alpha = ROOT.RooRealVar(f"alpha_{i}", "alpha", 1.7, 1.0, 5.0)
    else:
        mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", mean1_init, 1.2, 1.7)
        width1 = ROOT.RooRealVar(f"width1_{i}", "width1", 0.09, 0.03, 0.24)
        width2 = ROOT.RooRealVar(f"width2_{i}", "width2", 0.08, 0.03, 0.25)
        alpha1 = ROOT.RooRealVar(f"alpha1_{i}", "alpha1", 3, 0.5, 10)
        n1 = ROOT.RooRealVar(f"n1_{i}", "n1", 3, 0.05, 500)
        alpha = ROOT.RooRealVar(f"alpha_{i}", "alpha", 1.7, 1.0, 5.0)

    n = ROOT.RooRealVar(f"n_{i}", "n", 10000)
    n.setConstant(True)
    peak2 = ROOT.RooGaussian(f"g2_{i}", "g2", dedx_var, mean2, width3)
    peak1 = ROOT.RooCrystalBall(f"g1_{i}", "g1", dedx_var, mean1, width1, width2, alpha, n, alpha1, n1)
    n_sig1 = ROOT.RooRealVar(f"n_sig1_{i}", "n_sig1", 100, 10, 50000)

    if p_low < 10:
        n_sig2 = ROOT.RooRealVar(f"n_sig2_{i}", "n_sig2", 500, 0, 5000)
        model = ROOT.RooAddPdf(
            f"model_{i}", "model",
            ROOT.RooArgList(peak1, peak2),
            ROOT.RooArgList(n_sig1, n_sig2)
        )
    else:
        model = ROOT.RooAddPdf(f"model_{i}", "g1", peak1, n_sig1)

    # Fit
    result = model.fitTo(data, ROOT.RooFit.Extended(True), ROOT.RooFit.Offset(True), ROOT.RooFit.DataError(ROOT.RooAbsData.Expected), ROOT.RooFit.Save(True))

    # Extract fitted values and uncertainties
    fit_params = []
    for param in [mean1, width1, width2, alpha, n, alpha1, n1, n_sig1]:
        fit_params.append(f"{param.getVal():.4f} pm {param.getError():.4f}")

    # Store in dict with the key format requested (e.g., '2.0: [value pm uncertainty, ...]')
    results_dict[f"{p_low:.1f}"] = fit_params

    # Plot Setup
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
    frame = dedx_var.frame(ROOT.RooFit.Title(f"Momentum bin: {p_low:.1f} - {p_high:.1f} GeV"))

    purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
    green_layla = ROOT.TColor.GetColor(80, 173, 73)
    data.plotOn(frame, ROOT.RooFit.Name("data"))
    model.plotOn(frame, ROOT.RooFit.Name("Total fit"), ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))

    frame.GetXaxis().SetLabelSize(0)
    if p_low < 20:
        frame.GetYaxis().SetTitle("Entries/[20 MeV]")
    else:
        frame.GetYaxis().SetTitle("Entries/[26.67 MeV]")
    frame.Draw()

    leg = ROOT.TLegend(0.56, 0.70, 0.80, 0.82)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.035)
    leg.AddEntry(frame.findObject("data"), "Data")
    leg.AddEntry(frame.findObject("Total fit"), "Total Fit", "L")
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
    pull_frame.GetYaxis().SetLabelSize(0.07)

    zero_line = ROOT.TLine(0.5, 0, 2.5, 0)
    zero_line.SetLineColor(green_layla)
    zero_line.SetLineWidth(2)
    zero_line.Draw("same")

    # Save frame plot inside designated folder
    canvas.SaveAs(os.path.join(output_dir, f"dedx_{bin_str}_dcb.png"))

    # Clean up canvas/pads memory within the loop
    canvas.Close()

# Save the parameters output file
output_txt_path = os.path.join(output_dir, "fit_parameters.txt")
with open(output_txt_path, "w") as f:
    for key, val_list in sorted(results_dict.items(), key=lambda x: float(x[0])):
        # Write format exactly as: 2.0: [mean pm err, width1 pm err, ...]
        f.write(f"{key}: {val_list}\n")

print(f"\nProcessing finished! Plots and parameters text file saved in: '{output_dir}/'")