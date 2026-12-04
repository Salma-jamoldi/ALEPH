import ROOT
ROOT.gROOT.SetBatch(True)
import os
import ast
import uproot
import numpy as np
import awkward as ak

# --------------------------------------------------------------------------
# Configuration. No fit is done here: the curves use the Bethe-Bloch
# parameters (P2, P3, P4, P5) and covariance matrices of the earlier fits.
# The points are the peak positions of the individual dE/dx fits, at the mean
# momentum of the candidates of each bin.
# The FIRST sample is the reference of the ratio panel.
#   truth : True  = the sample was selected with |truePdg| == 2212
#           False = the same selection without the truth requirement
# --------------------------------------------------------------------------
SAMPLES = [
    dict(name="truth", label="Truth matched", truth=True,
         fit_dir="MC_range_truth_dynamic_proton1",
         params=np.array([1.73211, 0.52123, 2.21198, 0.73713]),
         cov=np.array([
             [ 2.42606e-04,  1.96350e-05, -5.18740e-04, -3.43299e-04],
             [ 1.96350e-05,  1.38054e-05, -2.66755e-05, -4.24614e-06],
             [-5.18740e-04, -2.66755e-05,  1.13124e-03,  7.62956e-04],
             [-3.43299e-04, -4.24614e-06,  7.62956e-04,  5.31664e-04],
         ]),
         rgb=(0, 0, 0)),
    dict(name="nontruth", label="Not truth matched", truth=False,
         fit_dir="MC_range_notruth_dynamic_proton1",
         params=np.array([1.72963, 0.51324, 2.20235, 0.73160]),
         cov=np.array([
             [ 2.37040e-04,  1.10238e-05, -5.18023e-04, -3.45890e-04],
             [ 1.10238e-05,  1.53466e-05, -5.27088e-06,  1.21935e-05],
             [-5.18023e-04, -5.27088e-06,  1.15893e-03,  7.91172e-04],
             [-3.45890e-04,  1.21935e-05,  7.91172e-04,  5.59198e-04],
         ]),
         rgb=(211, 41, 104)),
]

SHOW_BANDS = True     # uncertainty bands of the curves, from the covariance matrices
MASS_GEV = 0.93827
OUTPUT_DIR = "compare_truth_vs_nontruth1"

NTUPLE_PATH = "/eos/user/s/sjamoldi/lambda/mc/mc.root"
TREE_NAME = "events"
MOMENTUM_BRANCH = "lam_trk1_p"
DEDX_BRANCH = "lam_trk1_dEdx_wires_value"
PDG_BRANCH = "lam_trk1_truePdg"
MOTHER_BRANCH = "lam_trk1_trueMotherPdg"
VX_BRANCH, VY_BRANCH, VZ_BRANCH, QT_BRANCH = "lam_vx", "lam_vy", "lam_vz", "lam_qt"

TRUE_PDG = 2212
REQUIRE_LAMBDA_MOTHER = False   # applies to the truth sample, as in dedx_fit_proton.py

# Same candidate selection as the dE/dx fits (track 1 only)
LXY_MAX = 30.0
VZ_MAX = 100.0      # vz < VZ_MAX, no absolute value, as in dedx_fit_proton.py
QT_MIN = 0.05

P_MIN = 0.65
P_MAX = 20.0
REL_RANGE = 0.05    # y range of the ratio panel: 1 +- REL_RANGE
N_GRID = 300
EPS = 1e-9
MEAN_IDX = 0        # first entry of each line of fit_parameters.txt = peak position

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# Reading the points
# --------------------------------------------------------------------------
def parse_fit_parameters(filepath):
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
    edges = {}
    with open(filepath) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            edges[round(float(parts[0]), 6)] = float(parts[1])
    return edges


def load_arrays():
    branches = [MOMENTUM_BRANCH, DEDX_BRANCH, PDG_BRANCH, MOTHER_BRANCH,
                VX_BRANCH, VY_BRANCH, VZ_BRANCH, QT_BRANCH]
    return uproot.concatenate(f"{NTUPLE_PATH}:{TREE_NAME}", branches, library="ak")


def momenta_of_sample(arrays, truth):
    radius = np.sqrt(arrays[VX_BRANCH] ** 2 + arrays[VY_BRANCH] ** 2)
    sel = ((radius < LXY_MAX) & (arrays[VZ_BRANCH] < VZ_MAX) & (arrays[QT_BRANCH] > QT_MIN)
           & (arrays[DEDX_BRANCH] > 0))
    if truth:
        sel = sel & (abs(arrays[PDG_BRANCH]) == TRUE_PDG)
        if REQUIRE_LAMBDA_MOTHER:
            sel = sel & (abs(arrays[MOTHER_BRANCH]) == 3122)
    return ak.to_numpy(ak.flatten(arrays[MOMENTUM_BRANCH][sel], axis=None)).astype(np.float64)


def build_points(s, arrays):
    means = parse_fit_parameters(os.path.join(s["fit_dir"], "fit_parameters.txt"))
    edges = read_bin_edges(os.path.join(s["fit_dir"], "bin_edges.txt"))
    p_lows = [p for p in sorted(means) if P_MIN - EPS <= p < P_MAX - EPS and p in edges]
    p_all = momenta_of_sample(arrays, s["truth"])

    g = ROOT.TGraphErrors(len(p_lows))
    for i, p_low in enumerate(p_lows):
        p_high = edges[p_low]
        in_bin = p_all[(p_all >= p_low) & (p_all < p_high)]
        if in_bin.size:
            p_mean = float(in_bin.mean())
        else:
            print(f"Warning [{s['name']}]: no candidates in [{p_low}, {p_high}); using the bin centre.")
            p_mean = 0.5 * (p_low + p_high)
        g.SetPoint(i, p_mean, means[p_low][0])
        g.SetPointError(i, 0.0, means[p_low][1])

    color = ROOT.TColor.GetColor(*s["rgb"])
    g.SetMarkerStyle(20)
    g.SetMarkerColor(color)
    g.SetLineColor(color)
    s.update(graph=g, color=color)
    print(f"[{s['label']}] {len(p_lows)} points")


# --------------------------------------------------------------------------
# 4-parameter ALEPH Bethe-Bloch as a function of the momentum, and its uncertainty
# --------------------------------------------------------------------------
def bethe_bloch(p, par):
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    P2, P3, P4, P5 = par
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def bethe_bloch_sigma(p, par, cov):
    """Uncertainty of the curve: sqrt(J C J^T), J the derivatives with respect to the parameters."""
    J = np.empty((len(p), len(par)))
    for i in range(len(par)):
        h = 1e-6 * max(abs(par[i]), 1e-3)
        up, dn = par.copy(), par.copy()
        up[i] += h
        dn[i] -= h
        J[:, i] = (bethe_bloch(p, up) - bethe_bloch(p, dn)) / (2.0 * h)
    return np.sqrt(np.einsum("ni,ij,nj->n", J, cov, J))


def make_band(x, y, sig, color):
    n = len(x)
    poly = ROOT.TGraph(2 * n)
    for k in range(n):
        poly.SetPoint(k, x[k], y[k] + sig[k])
        poly.SetPoint(2 * n - 1 - k, x[k], y[k] - sig[k])
    poly.SetFillColorAlpha(color, 0.3)
    poly.SetLineColor(color)
    poly.SetLineWidth(0)
    return poly


def make_line(x, y, color, width=3):
    gr = ROOT.TGraph(len(x))
    for k in range(len(x)):
        gr.SetPoint(k, x[k], y[k])
    gr.SetLineColor(color)
    gr.SetLineWidth(width)
    return gr


arrays = load_arrays()
p_grid = P_MIN * (P_MAX / P_MIN) ** (np.arange(N_GRID) / (N_GRID - 1))
for s in SAMPLES:
    build_points(s, arrays)
    s["f"] = bethe_bloch(p_grid, s["params"])
    s["sig"] = bethe_bloch_sigma(p_grid, s["params"], s["cov"])

ref = SAMPLES[0]

# --------------------------------------------------------------------------
# Plot: points + curves on top, ratio below
# --------------------------------------------------------------------------
canvas = ROOT.TCanvas("canvas_cmp", " ", 900, 800)
pad1 = ROOT.TPad("pad1", "pad1", 0, 0.3, 1, 1.0)
pad2 = ROOT.TPad("pad2", "pad2", 0, 0.0, 1, 0.3)
pad1.SetBottomMargin(0.02)
pad1.SetLeftMargin(0.12)
pad1.SetLogx()
pad2.SetTopMargin(0.02)
pad2.SetBottomMargin(0.35)
pad2.SetLeftMargin(0.12)
pad2.SetLogx()
pad1.Draw()
pad2.Draw()

keep = []   # keep the ROOT objects alive until the canvas is saved

pad1.cd()
mg = ROOT.TMultiGraph()
for s in SAMPLES:
    mg.Add(s["graph"], "P")
mg.SetTitle(";p [GeV];#LT dE/dx #GT")
mg.Draw("A")
mg.GetXaxis().SetLimits(P_MIN, P_MAX)
mg.GetXaxis().SetLabelSize(0)
for s in SAMPLES:
    if SHOW_BANDS:
        band = make_band(p_grid, s["f"], s["sig"], s["color"])
        band.Draw("F SAME")
        keep.append(band)
    curve = make_line(p_grid, s["f"], s["color"])
    curve.Draw("L SAME")
    s["curve"] = curve
    keep.append(curve)
for s in SAMPLES:
    s["graph"].Draw("P SAME")

leg = ROOT.TLegend(0.50, 0.62, 0.88, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
for s in SAMPLES:
    leg.AddEntry(s["graph"], f"{s['label']} (points)", "P")
    leg.AddEntry(s["curve"], f"{s['label']} (Bethe-Bloch)", "L")
leg.Draw()

# Ratio panel: points of the non-reference samples divided by the reference
# curve at the same momentum (the bins of the samples differ), the ratio of the
# curves, and the reference as the line at 1 with its own uncertainty band.
pad2.cd()
mg2 = ROOT.TMultiGraph()
for s in SAMPLES[1:]:
    gr = ROOT.TGraphErrors(s["graph"].GetN())
    for i in range(s["graph"].GetN()):
        x, y, ey = s["graph"].GetPointX(i), s["graph"].GetPointY(i), s["graph"].GetErrorY(i)
        yr = float(bethe_bloch(np.array([x]), ref["params"])[0])
        gr.SetPoint(i, x, y / yr)
        gr.SetPointError(i, 0.0, ey / yr)
    gr.SetMarkerStyle(20)
    gr.SetMarkerColor(s["color"])
    gr.SetLineColor(s["color"])
    mg2.Add(gr, "P")
    keep.append(gr)
mg2.SetTitle(f";p [GeV];ratio to {ref['label']}")
mg2.Draw("A")
mg2.GetXaxis().SetLimits(P_MIN, P_MAX)
mg2.GetYaxis().SetRangeUser(1.0 - REL_RANGE, 1.0 + REL_RANGE)
mg2.GetYaxis().SetNdivisions(5)
mg2.GetYaxis().SetTitleSize(0.06)
mg2.GetYaxis().SetTitleOffset(0.8)
mg2.GetYaxis().SetLabelSize(0.07)
mg2.GetXaxis().SetLabelSize(0.07)
mg2.GetXaxis().SetTitleSize(0.07)
mg2.GetXaxis().SetTitleOffset(1.2)

if SHOW_BANDS:
    ref_band = make_band(p_grid, np.ones(N_GRID), ref["sig"] / ref["f"], ref["color"])
    ref_band.Draw("F SAME")
    keep.append(ref_band)

for s in SAMPLES[1:]:
    ratio = s["f"] / ref["f"]
    if SHOW_BANDS:
        sig_ratio = ratio * np.sqrt((s["sig"] / s["f"]) ** 2 + (ref["sig"] / ref["f"]) ** 2)
        band = make_band(p_grid, ratio, sig_ratio, s["color"])
        band.Draw("F SAME")
        keep.append(band)
    line = make_line(p_grid, ratio, s["color"])
    line.Draw("L SAME")
    keep.append(line)

unit_line = ROOT.TLine(P_MIN, 1.0, P_MAX, 1.0)
unit_line.SetLineColor(ref["color"])
unit_line.SetLineStyle(2)
unit_line.Draw("same")

out_path = os.path.join(OUTPUT_DIR, "comparison_truth_vs_nontruth.pdf")
canvas.SaveAs(out_path)
canvas.Close()
print(f"\nPlot saved to: {out_path}")