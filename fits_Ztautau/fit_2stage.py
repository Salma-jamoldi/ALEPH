import ROOT
ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)
import os
import numpy as np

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

file_paths = "/eos/user/s/sjamoldi/stage1_Ztautau/E/MC.root"
tree_name = "events"
y_axis = "pfcand3_dEdx_wires_value"
x_axis = "pfcand3_p"
df = ROOT.RDataFrame(tree_name, file_paths)

df = df.Define("paired", f"flattenPaired({y_axis}, {x_axis})")
df = df.Define("momentum", "pfcand3_p")
df = df.Define("dedx", "pfcand3_dEdx_wires_value")

p_range_fine = np.arange(1.0, 2.0, 0.5)
p_range_coarse = np.arange(2.0, 24.0 + 1.0 / 2.0, 1.0)
p_range = np.round(np.concatenate([p_range_fine, p_range_coarse]), 2)

# Restrained-window half-widths, in units of the fitted core sigma, applied
# around mean1 for the second-stage fit. Asymmetric to follow the CB shape.
K_LEFT = 3.0
K_RIGHT = 4.0

# Regime-default starting values, used only for the first bin of each regime
# or whenever the previous bin's fit did not converge cleanly.
def regime_defaults(p_low):
    if p_low < 2:
        return dict(mean1=1.05, width1=0.09, width2=0.08, alpha=2.0, n=10,
                     alpha1=4, n1=10, mean2=1.65, width3=0.07, two_peak=True)
    elif p_low < 7:
        return dict(mean1=1.29, width1=0.09, width2=0.09, alpha=2.0, n=10,
                     alpha1=4, n1=10, mean2=1.65, width3=0.07, two_peak=True)
    elif p_low < 13:
        m1 = 1.38 if p_low == 10 else 1.30
        a = 2.5 if p_low == 10 else 2.5
        return dict(mean1=m1, width1=0.08 if p_low == 10 else 0.09,
                     width2=0.09, alpha=a, n=10, alpha1=4, n1=10,
                     mean2=1.65, width3=0.07, two_peak=True)
    elif p_low < 18:
        return dict(mean1=1.40, width1=0.14, width2=0.08, alpha=1.7, n=3,
                     alpha1=4, n1=3, two_peak=False)
    else:
        return dict(mean1=1.43, width1=0.09, width2=0.08, alpha=1.7, n=3,
                     alpha1=3, n1=3, two_peak=False)


def n_bins_for(p_low):
    return 100 if p_low < 20 else 75


def build_model(i, dedx_var, seed, two_peak, fix_tails=False):
    """Build the (double-sided CB [+ Gaussian]) model for bin i.
    If fix_tails is True, alpha/alpha1/n1 are set constant at the seed
    values, leaving mean1/width1/width2 (and yields) free to float."""
    mean1 = ROOT.RooRealVar(f"mean1_{i}", "mean1", seed["mean1"],
                             seed["mean1"] - 0.35, seed["mean1"] + 0.35)
    width1 = ROOT.RooRealVar(f"width1_{i}", "width1", seed["width1"], 0.02, 0.25)
    width2 = ROOT.RooRealVar(f"width2_{i}", "width2", seed["width2"], 0.02, 0.25)
    alpha = ROOT.RooRealVar(f"alpha_{i}", "alpha", seed["alpha"], 0.5, 8.0)
    alpha1 = ROOT.RooRealVar(f"alpha1_{i}", "alpha1", seed["alpha1"], 0.2, 10)
    n = ROOT.RooRealVar(f"n_{i}", "n", 10000, 0.2, 1e6)
    n.setConstant(True)
    n1 = ROOT.RooRealVar(f"n1_{i}", "n1", seed["n1"], 0.05, 500)

    if fix_tails:
        alpha.setConstant(True)
        alpha1.setConstant(True)
        n1.setConstant(True)

    peak1 = ROOT.RooCrystalBall(f"g1_{i}", "g1", dedx_var, mean1, width1,
                                 width2, alpha, n, alpha1, n1)
    n_sig1 = ROOT.RooRealVar(f"n_sig1_{i}", "n_sig1", 100, 10, 50000)

    params = dict(mean1=mean1, width1=width1, width2=width2, alpha=alpha,
                  alpha1=alpha1, n=n, n1=n1, n_sig1=n_sig1)

    if two_peak:
        mean2 = ROOT.RooRealVar(f"mean2_{i}", "mean2", seed.get("mean2", 1.65),
                                 1.55, 1.90)
        width3 = ROOT.RooRealVar(f"width3_{i}", "width3", seed.get("width3", 0.07),
                                  0.02, 0.16)
        peak2 = ROOT.RooGaussian(f"g2_{i}", "g2", dedx_var, mean2, width3)
        n_sig2 = ROOT.RooRealVar(f"n_sig2_{i}", "n_sig2", 500, 0, 5000)
        model = ROOT.RooAddPdf(f"model_{i}", "model", ROOT.RooArgList(peak1, peak2),
                                ROOT.RooArgList(n_sig1, n_sig2))
        params.update(mean2=mean2, width3=width3, n_sig2=n_sig2)
    else:
        model = ROOT.RooAddPdf(f"model_{i}", "g1", peak1, n_sig1)

    return model, params


results_dict = {}
prev_converged = None  # carries mean1/width1/width2/alpha/alpha1/n1 forward

for i in range(len(p_range) - 1):
    p_low, p_high = p_range[i], p_range[i + 1]
    bin_str = f"{p_low:.1f}_{p_high:.1f}"
    print(f"--> Processing momentum bin: [{p_low:.1f}, {p_high:.1f})")

    df_bin = df.Define(f"dedx_correct_{i}",
                        f"dedx[momentum >= {p_low} && momentum < {p_high}]")

    N_bins = n_bins_for(p_low)
    dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 0.5, 2.5)
    dedx_var.setBins(N_bins)

    h1 = df_bin.Histo1D((f"h1_{i}", "h1", N_bins, 0.5, 2.5),
                         f"dedx_correct_{i}").GetValue()
    if h1.GetEntries() == 0:
        print(f"Warning: No entries for bin {bin_str}. Skipping.")
        prev_converged = None
        continue

    data = ROOT.RooDataHist(f"data_{i}", "data", ROOT.RooArgList(dedx_var), h1)

    defaults = regime_defaults(p_low)
    seed = prev_converged if prev_converged is not None else defaults

    # --- Stage 1: wide-range fit, all shape parameters float. This is
    # the only stage that can constrain the tail (alpha, alpha1, n1). ---
    model_wide, p_wide = build_model(f"{i}w", dedx_var, seed, defaults["two_peak"],
                                      fix_tails=False)
    result_wide = model_wide.fitTo(data, Extended=True, Offset=True,
                                    Save=True, PrintLevel=-1)

    wide_ok = result_wide.status() == 0
    tail_seed = dict(mean1=p_wide["mean1"].getVal(),
                      width1=p_wide["width1"].getVal(),
                      width2=p_wide["width2"].getVal(),
                      alpha=p_wide["alpha"].getVal(),
                      alpha1=p_wide["alpha1"].getVal(),
                      n1=p_wide["n1"].getVal(),
                      mean2=p_wide.get("mean2").getVal() if "mean2" in p_wide else 1.65,
                      width3=p_wide.get("width3").getVal() if "width3" in p_wide else 0.07)

    if not wide_ok:
        print(f"  wide fit did not converge cleanly for bin {bin_str}; "
              f"falling back to regime defaults for tail seeding")
        tail_seed = {**defaults, **{k: tail_seed[k] for k in ("mean1", "width1", "width2")}}

    # --- Stage 2: restrained range around the peak, tails fixed at the
    # stage-1 values, only mean1/width1/width2 (and yields) float. ---
    lo = tail_seed["mean1"] - K_LEFT * tail_seed["width1"]
    hi = tail_seed["mean1"] + K_RIGHT * tail_seed["width2"]
    lo, hi = max(lo, 0.5), min(hi, 2.5)
    dedx_var.setRange("core", lo, hi)

    model_core, p_core = build_model(i, dedx_var, tail_seed, defaults["two_peak"],
                                      fix_tails=True)
    result_core = model_core.fitTo(data, Range="core", Extended=True, Offset=True,
                                    Save=True, PrintLevel=-1)
    core_ok = result_core.status() == 0

    if core_ok:
        prev_converged = dict(mean1=p_core["mean1"].getVal(),
                               width1=p_core["width1"].getVal(),
                               width2=p_core["width2"].getVal(),
                               alpha=tail_seed["alpha"],
                               alpha1=tail_seed["alpha1"],
                               n1=tail_seed["n1"],
                               mean2=tail_seed["mean2"], width3=tail_seed["width3"])
    else:
        print(f"  core fit did not converge cleanly for bin {bin_str}")
        prev_converged = None

    fit_params = []
    for key in ("mean1", "width1", "width2"):
        v = p_core[key]
        fit_params.append(f"{v.getVal():.4f} pm {v.getError():.4f}")
    for key in ("alpha", "alpha1", "n1"):
        fit_params.append(f"{tail_seed[key]:.4f} (fixed from wide fit)")
    fit_params.append(f"fit_range: [{lo:.3f}, {hi:.3f}]")
    fit_params.append(f"wide_status={result_wide.status()} core_status={result_core.status()}")
    results_dict[f"{p_low:.1f}"] = fit_params

    # --- Plot: full histogram, with the restrained-fit curve drawn only
    # over its fit range, and the excluded region shaded for clarity. ---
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
    model_core.plotOn(frame, ROOT.RooFit.Name("Total fit"), ROOT.RooFit.Range("core"),
                       ROOT.RooFit.NormRange("core"),
                       ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))
    frame.GetXaxis().SetLabelSize(0)
    frame.GetYaxis().SetTitle(
        "Entries/[20 MeV]" if p_low < 20 else "Entries/[26.67 MeV]")
    frame.Draw()

    pave = ROOT.TPaveText(0.55, 0.35, 0.80, 0.65, "NDC")
    pave.SetBorderSize(0)
    pave.SetFillStyle(0)
    pave.SetTextAlign(12)
    pave.SetTextSize(0.032)
    pave.AddText(f"#mu = {p_core['mean1'].getVal():.4f} #pm {p_core['mean1'].getError():.4f}")
    pave.AddText(f"#sigma_{{L}} = {p_core['width1'].getVal():.4f} #pm {p_core['width1'].getError():.4f}")
    pave.AddText(f"#sigma_{{R}} = {p_core['width2'].getVal():.4f} #pm {p_core['width2'].getError():.4f}")
    pave.AddText(f"#alpha_{{L,R}}, n fixed from wide fit")
    pave.AddText(f"range = [{lo:.2f}, {hi:.2f}]")
    pave.Draw()

    leg = ROOT.TLegend(0.56, 0.68, 0.80, 0.80)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.032)
    leg.AddEntry(frame.findObject("data"), "Data")
    leg.AddEntry(frame.findObject("Total fit"), "Core fit (tails fixed)", "L")
    leg.Draw()

    pad2.cd()
    pull_frame = dedx_var.frame(ROOT.RooFit.Range("core"), ROOT.RooFit.Title(" "))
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

    zero_line = ROOT.TLine(lo, 0, hi, 0)
    zero_line.SetLineColor(green_layla)
    zero_line.SetLineWidth(2)
    zero_line.Draw("same")

    canvas.SaveAs(os.path.join(output_dir, f"dedx_{bin_str}_dcb_core.png"))
    canvas.Close()

output_txt_path = os.path.join(output_dir, "fit_parameters_two_stage.txt")
with open(output_txt_path, "w") as f:
    for key, val_list in sorted(results_dict.items(), key=lambda x: float(x[0])):
        f.write(f"{key}: {val_list}\n")

print(f"\nProcessing finished! Plots and parameters text file saved in: '{output_dir}/'")