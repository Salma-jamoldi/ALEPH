import ROOT
ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)
import os
import numpy as np
from collections import defaultdict
import ast

output_dir = "MC/total"
os.makedirs(output_dir, exist_ok=True)

"""
Global helpers
"""
ROOT.gInterpreter.Declare(f"""
    std::pair<ROOT::VecOps::RVec<float>, ROOT::VecOps::RVec<float>>
    flattenPaired(const ROOT::VecOps::RVec<ROOT::VecOps::RVec<float>> & dedx,
                const ROOT::VecOps::RVec<ROOT::VecOps::RVec<float>> & p){{
                ROOT::VecOps::RVec<float> out_dedx;
                ROOT::VecOps::RVec<float> out_p;
                for (size_t i =0; i<dedx.size(); ++i){{
                    for (size_t j = 0; j<dedx[i].size(); ++j){{
                        out_dedx.push_back(dedx[i][j]);
                        out_p.push_back(p[i][j]);
                    }}
                }}
            return{{out_dedx, out_p}};
        }} 

    """)

ROOT.gInterpreter.Declare("""
    ROOT::VecOps::RVec<float>
    flatten(const ROOT::VecOps::RVec<ROOT::VecOps::RVec<float>> & input_var){
        ROOT::VecOps::RVec<float> out;
        for (auto &jet_vals: input_var){
            for (auto &vals: jet_vals){
                out.push_back(vals);
            }
        }
        return(out);
    }       
""")

"""
Main code
"""

flavors = ["Zbb", "Zcc", "Zss", "Zdd", "Zuu"]
file_paths = [f"/eos/user/s/sjamoldi/stage1_output/{flavor}2/{flavor}2.root" for flavor in flavors]
tree_name = "events"
y_axis = "pfcand_dEdx_wires_value"
x_axis = "pfcand_p"
df = ROOT.RDataFrame(tree_name, file_paths)

df = df.Define("mc_pdg", "flatten(pfcand_mc_pdg)")
df = df.Define("paired", f"flattenPaired({y_axis},{x_axis})")
df = df.Define("momentum", "paired.second")
df = df.Define("dedx", "paired.first")
df = df.Define("type", "flatten(pfcand_dEdx_wires_type)")
df = df.Define("ismuon", "flatten(pfcand_isMu)")

"""
we are going to reuse the parameters that we got from the individual fittings for the hadrons
"""

PARAM_ORDER = ["mean1", "width1", "width2", "alpha", "n", "alpha_1", "n1", "n_sig1"]

hadron_files = {
    "K":  "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fit_hadrons/kaons/MC/total_fix/fit_parameters.txt",
    "pi": "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fit_hadrons/pions/MC/total_fix/fit_parameters.txt",
    "p":  "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fit_hadrons/protons/MC/total_fix/fit_parameters.txt",
}

pdg_of = {"K": 321, "pi": 211, "p": 2212}

def parse_fit_parameters(filepath):
    """Return {momentum_bin (float): [central value, ...] in PARAM_ORDER}"""
    params = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val_str = line.split(":", 1)
            val_list = ast.literal_eval(val_str.strip())
            centrals_vals = [float(v.split("pm")[0].strip()) for v in val_list]
            params[float(key_str.strip())] = centrals_vals
        return params

hadron_params = {h: parse_fit_parameters(path) for h, path in hadron_files.items()}


"""
proceed like with a normal fitting, with momentum binning
"""

p_s = 2.0
p_e = 24.0
p_step = 1.0
p_range = np.arange(p_s, p_e + p_step/ 2.0, p_step)

result_dict = {}

def make_var(name, init, lo, hi):
    init = min(max(init, lo), hi) #so that the value is in the given range
    return ROOT.RooRealVar(name, name, init, lo, hi)

for i in range(len(p_range)-1):
    p_low = p_range[i]
    p_high = p_range[i+1]
    bin_key = round(p_low, 1)
    bin_str = f"{p_low:.1f}_{p_high:.1f}"

    print(f"--> Processing momentum bin: [{p_low:.1f}, {p_high:.1f}]")

    df_bin = df.Define(f"dedx_correct_{i}", f"dedx[momentum>={p_low} && momentum<{p_high} && type == 0 && " f"(abs(mc_pdg) == {pdg_of['K']} || abs(mc_pdg) == {pdg_of['p']} || abs(mc_pdg) == {pdg_of['pi']})]",)

    N_bins = 100 if p_low <20 else 75

    dedx_var = ROOT.RooRealVar(f"dedx_correct_{i}", "dedx_correct", 0.5, 2.5)
    dedx_var.setBins(N_bins)
    h1 = df_bin.Histo1D((f"h1_{i}", "h1", N_bins, 0.5, 2.5), f"dedx_correct_{i}").GetValue()

    data = ROOT.RooDataHist(f"data{i}", "data", ROOT.RooArgList(dedx_var), h1)

    #Build double sided crystal ball per species
    peaks = {}
    nsigs = {}
    fit_vars = {}

    for h in ("K", "pi", "p"):
        mean1_0, width1_0, width2_0, alpha_0, n_0, alpha1_0, n1_0, nsig_0 = hadron_params[h][bin_key]

        mean1 = make_var(f"mean1_{h}_{i}", mean1_0, mean1_0*0.9, mean1_0*1.1)
        width1 = make_var(f"width1_{h}_{i}", width1_0, width1_0*0.9, width1_0*1.1)
        width2 = make_var(f"width2_{h}_{i}", width2_0, width2_0*0.9, width2_0*1.1)
        alpha = make_var(f"alpha_{h}_{i}", alpha_0, alpha_0*0.9, alpha_0*1.1)
        n = ROOT.RooRealVar(f"n_{i}", "n", 50000)
        n.setConstant(True)
        alpha1 = make_var(f"alpha1_{h}_{i}", alpha1_0, alpha1_0*0.9, alpha1_0*1.1)
        n1 = make_var(f"n1_{h}_{i}", n1_0, 0.9*n1_0, n1_0*1.1)
        nsig = make_var(f"nsig_{h}_{i}", nsig_0, 100.0, max(3.0 * nsig_0, 100.0))

        peaks[h] = ROOT.RooCrystalBall(f"peak_{h}_{i}", f"peak_{h}_{i}", dedx_var, mean1, width1, width2, alpha, n ,alpha1, n1)
        nsigs[h] = nsig

        fit_vars[h] = [mean1, width1, width2, alpha, n, alpha1, n1, nsig]

    model = ROOT.RooAddPdf(f"model_{i}", 
                            "model",
                            ROOT.RooArgList(peaks["K"], peaks["pi"], peaks["p"]),
                            ROOT.RooArgList(nsigs["K"], nsigs["pi"], nsigs["p"]),
                            )

    result = model.fitTo(data, ROOT.RooFit.Extended(True), ROOT.RooFit.Offset(True), ROOT.RooFit.DataError(ROOT.RooAbsData.Expected), ROOT.RooFit.Save(True))
    #fit_status_ok = (result.status() == 0) and (result.covQual() >= 2)
    bin_result = {}
    for h in ("K", "pi", "p"):
        bin_result[h] = [f"{v.getVal():.4f} pm {v.getError():.4f}" for v in fit_vars[h]]
    bin_result["status"] = result.status()
    bin_result["covQual"] = result.covQual()
    result_dict[f"{p_low:.1f}"] = bin_result

    # -----------------------------------------------------------------
    # Plot: data, total fit, and the three species components
    # -----------------------------------------------------------------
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
    red_K = ROOT.TColor.GetColor(200, 60, 60)
    blue_pi = ROOT.TColor.GetColor(60, 90, 200)
    green_p = ROOT.TColor.GetColor(80, 173, 73)

    data.plotOn(frame, ROOT.RooFit.Name("data"))
    model.plotOn(frame, ROOT.RooFit.Name("Total fit"), ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))
    model.plotOn(
        frame, ROOT.RooFit.Components("peak_K_" + str(i)), ROOT.RooFit.Name("K"),
        ROOT.RooFit.LineColor(red_K), ROOT.RooFit.LineStyle(ROOT.kDashed),
    )
    model.plotOn(
        frame, ROOT.RooFit.Components("peak_pi_" + str(i)), ROOT.RooFit.Name("pi"),
        ROOT.RooFit.LineColor(blue_pi), ROOT.RooFit.LineStyle(ROOT.kDashed),
    )
    model.plotOn(
        frame, ROOT.RooFit.Components("peak_p_" + str(i)), ROOT.RooFit.Name("p"),
        ROOT.RooFit.LineColor(green_p), ROOT.RooFit.LineStyle(ROOT.kDashed),
    )

    frame.GetXaxis().SetLabelSize(0)
    frame.GetYaxis().SetTitle("Entries/[20 MeV]" if p_low < 20 else "Entries/[26.67 MeV]")
    frame.Draw()

    leg = ROOT.TLegend(0.56, 0.60, 0.85, 0.85)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.03)
    leg.AddEntry(frame.findObject("data"), "Data")
    leg.AddEntry(frame.findObject("Total fit"), "Total fit", "L")
    leg.AddEntry(frame.findObject("K"), "Kaon component", "L")
    leg.AddEntry(frame.findObject("pi"), "Pion component", "L")
    leg.AddEntry(frame.findObject("p"), "Proton component", "L")
    leg.Draw()

    pad2.cd()
    pull_frame = dedx_var.frame(ROOT.RooFit.Title(" "))
    pull_hist = frame.pullHist("data", "Total fit")
    pull_frame.addPlotable(pull_hist, "P")
    pull_frame.GetYaxis().SetRangeUser(-7, 7)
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
    zero_line.SetLineColor(green_p)
    zero_line.SetLineWidth(2)
    zero_line.Draw("same")

    canvas.SaveAs(os.path.join(output_dir, f"dedx_{bin_str}_combined.png"))
    canvas.Close()

# ---------------------------------------------------------------------------
# Save the combined fit parameters
# ---------------------------------------------------------------------------
output_txt_path = os.path.join(output_dir, "fit_parameters_combined.txt")
with open(output_txt_path, "w") as f:
    for key, bin_result in sorted(result_dict.items(), key=lambda x: float(x[0])):
        f.write(f"{key}: {bin_result}\n")

print(f"\nProcessing finished! Plots and parameters text file saved in: '{output_dir}/'")