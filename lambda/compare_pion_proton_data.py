import ROOT
ROOT.gROOT.SetBatch(True)
import os
import sys
import ast
import uproot
import numpy as np
import awkward as ak

# --------------------------------------------------------------------------
# Configuration. No fit is done here: the curves use the Bethe-Bloch
# parameters (P2, P3, P4, P5) and covariance matrices of the earlier fits.
# The points are the peak positions of the individual dE/dx fits, at the mean
# momentum of the candidates of each bin, plotted against betagamma = p/m.
# The FIRST sample (pions) is the reference of the ratio panel.
#   fit_dir : folder with fit_parameters.txt and bin_edges.txt of the data fits
#   ntuple  : data ntuple the fits were run on (used for the mean momentum of each bin)
#   prefix  : branch prefix (ks -> ks_trk1_p ..., lam -> lam_trk1_p ...)
#   legs    : daughters entering the fit (pions: both pooled; protons: trk1)
#   The cuts must be those of the data dE/dx fits that gave the points.
#   extra_cut / extra_branches: optional extra selection of those fits (e.g. a
#           mass window), as a function of the arrays read from the ntuple
# Everything marked EDIT is a placeholder to fill in.
# --------------------------------------------------------------------------

PION_DATA_PARAMS = np.array([1.86111, 0.35744, 1.77088, 0.35312])
PION_DATA_ERRS = np.array([0.00182, 0.00458, 0.01971, 0.00482])
PION_DATA_CORR = np.array([
    [ 1.0000, -0.1681, -0.6972, -0.4203],
    [-0.1681,  1.0000,  0.8037,  0.9640],
    [-0.6972,  0.8037,  1.0000,  0.9241],
    [-0.4203,  0.9640,  0.9241,  1.0000],
])


PION_DATA_COV = np.outer(PION_DATA_ERRS, PION_DATA_ERRS) * PION_DATA_CORR

PROTON_DATA_PARAMS = np.array([1.97920, 0.66940, 1.83974, 0.61846])
PROTON_DATA_COV = np.array([
    [ 1.21769e-04, -5.95188e-05, -3.20589e-04, -2.99096e-04],
    [-5.95188e-05,  1.70106e-04,  3.18622e-04,  3.73154e-04],
    [-3.20589e-04,  3.18622e-04,  1.03252e-03,  1.04743e-03],
    [-2.99096e-04,  3.73154e-04,  1.04743e-03,  1.10078e-03],
])

SAMPLES = [
    dict(name="pion", label="Data pions", mass=0.13957,
         params=PION_DATA_PARAMS, cov=PION_DATA_COV,
         fit_dir="/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/data_range_dynamic",
         ntuple="/eos/user/s/sjamoldi/k_short/data/data.root",
         prefix="ks", legs=("trk1", "trk2"),
         lxy_max=30.0, vz_max=100.0, vz_abs=True, qt_min=0.11,        # EDIT: the cuts of the data pion fits
         extra_cut=None, extra_branches=[],
         p_min=0.1, p_max=20.0, rgb=(109, 92, 160)),
    dict(name="proton", label="Data protons", mass=0.93827,
         params=PROTON_DATA_PARAMS, cov=PROTON_DATA_COV,
         fit_dir="data_dynamic_proton1",
         ntuple="/eos/user/s/sjamoldi/lambda/data/data.root",
         prefix="lam", legs=("trk1",),
         lxy_max=30.0, vz_max=100.0, vz_abs=False, qt_min=0.05,       # EDIT if the data fits differ
         extra_cut=None, extra_branches=[],
         p_min=0.65, p_max=20.0, rgb=(211, 41, 104)),
]

SHOW_BANDS = True     # uncertainty bands of the curves, from the covariance matrices
OUTPUT_DIR = "compare_pion_proton_data"
REL_RANGE = 0.10      # ratio panel: 1 +- REL_RANGE
N_GRID = 300
EPS = 1e-9
MEAN_IDX = 0          # first entry of each line of fit_parameters.txt = peak position

os.makedirs(OUTPUT_DIR, exist_ok=True)

for s in SAMPLES:
    if s["params"] is None or s["cov"] is None:
        sys.exit(f"ERROR: the Bethe-Bloch parameters/covariance of '{s['name']}' are not set (see PION_DATA_PARAMS).")
    if not os.path.isdir(s["fit_dir"]):
        sys.exit(f"ERROR: the fit_dir of '{s['name']}' does not exist: {s['fit_dir']}\n"
                 "Edit it in SAMPLES at the top of the script.")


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


def sample_momenta(s):
    """Momenta of the candidates that entered the data fits of a sample (legs pooled)."""
    pre = s["prefix"]
    branches = [f"{pre}_vx", f"{pre}_vy", f"{pre}_vz", f"{pre}_qt"] + list(s["extra_branches"])
    for leg in s["legs"]:
        branches += [f"{pre}_{leg}_p", f"{pre}_{leg}_dEdx_wires_value"]
    arrays = uproot.concatenate(f"{s['ntuple']}:events", branches, library="ak")

    radius = np.sqrt(arrays[f"{pre}_vx"] ** 2 + arrays[f"{pre}_vy"] ** 2)
    vz = abs(arrays[f"{pre}_vz"]) if s["vz_abs"] else arrays[f"{pre}_vz"]
    cand_sel = (radius < s["lxy_max"]) & (vz < s["vz_max"]) & (arrays[f"{pre}_qt"] > s["qt_min"])
    if s["extra_cut"] is not None:
        cand_sel = cand_sel & s["extra_cut"](arrays)

    chunks = []
    for leg in s["legs"]:
        sel = cand_sel & (arrays[f"{pre}_{leg}_dEdx_wires_value"] > 0)
        chunks.append(ak.to_numpy(ak.flatten(arrays[f"{pre}_{leg}_p"][sel], axis=None)).astype(np.float64))
    return np.concatenate(chunks)


def build_points(s):
    m = s["mass"]
    means = parse_fit_parameters(os.path.join(s["fit_dir"], "fit_parameters.txt"))
    edges = read_bin_edges(os.path.join(s["fit_dir"], "bin_edges.txt"))
    p_lows = [p for p in sorted(means)
              if s["p_min"] - EPS <= p < s["p_max"] - EPS and p in edges]
    p_all = sample_momenta(s)

    g = ROOT.TGraphErrors(len(p_lows))
    for i, p_low in enumerate(p_lows):
        p_high = edges[p_low]
        in_bin = p_all[(p_all >= p_low) & (p_all < p_high)]
        if in_bin.size:
            p_mean = float(in_bin.mean())
        else:
            print(f"Warning [{s['name']}]: no candidates in [{p_low}, {p_high}); using the bin centre.")
            p_mean = 0.5 * (p_low + p_high)
        g.SetPoint(i, p_mean / m, means[p_low][0])        # x = betagamma = p/m
        g.SetPointError(i, 0.0, means[p_low][1])

    color = ROOT.TColor.GetColor(*s["rgb"])
    g.SetMarkerStyle(20)
    g.SetMarkerColor(color)
    g.SetLineColor(color)
    s.update(graph=g, color=color, lo=s["p_min"] / m, hi=s["p_max"] / m)
    print(f"[{s['label']}] {len(p_lows)} points, betagamma {s['lo']:.3f} to {s['hi']:.2f}")


# --------------------------------------------------------------------------
# 4-parameter ALEPH Bethe-Bloch as a function of betagamma, and its uncertainty
# --------------------------------------------------------------------------
def bethe_bloch(bg, par):
    beta = bg / np.sqrt(1.0 + bg * bg)
    P2, P3, P4, P5 = par
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / bg) ** P5))


def bethe_bloch_sigma(bg, par, cov):
    """Uncertainty of the curve: sqrt(J C J^T), J the derivatives with respect to the parameters."""
    J = np.empty((len(bg), len(par)))
    for i in range(len(par)):
        h = 1e-6 * max(abs(par[i]), 1e-3)
        up, dn = par.copy(), par.copy()
        up[i] += h
        dn[i] -= h
        J[:, i] = (bethe_bloch(bg, up) - bethe_bloch(bg, dn)) / (2.0 * h)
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


for s in SAMPLES:
    build_points(s)
    s["bg"] = s["lo"] * (s["hi"] / s["lo"]) ** (np.arange(N_GRID) / (N_GRID - 1))
    s["f"] = bethe_bloch(s["bg"], s["params"])
    s["sig"] = bethe_bloch_sigma(s["bg"], s["params"], s["cov"])

ref = SAMPLES[0]
x_lo = min(s["lo"] for s in SAMPLES)
x_hi = max(s["hi"] for s in SAMPLES)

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
mg.SetTitle(";#beta#gamma = p/m;#LT dE/dx #GT")
mg.Draw("A")
mg.GetXaxis().SetLimits(x_lo, x_hi)
mg.GetXaxis().SetLabelSize(0)
for s in SAMPLES:
    if SHOW_BANDS:
        band = make_band(s["bg"], s["f"], s["sig"], s["color"])
        band.Draw("F SAME")
        keep.append(band)
    curve = make_line(s["bg"], s["f"], s["color"])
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

# Ratio: points of the non-reference samples divided by the reference curve at
# the same betagamma (only inside the range of the reference), the ratio of the
# curves over the range both cover, and the reference as the line at 1.
pad2.cd()
mg2 = ROOT.TMultiGraph()
for s in SAMPLES[1:]:
    gr = ROOT.TGraphErrors()
    n_out = 0
    for i in range(s["graph"].GetN()):
        x, y, ey = s["graph"].GetPointX(i), s["graph"].GetPointY(i), s["graph"].GetErrorY(i)
        if not (ref["lo"] <= x <= ref["hi"]):
            n_out += 1
            continue
        yr = float(np.interp(x, ref["bg"], ref["f"]))
        k = gr.GetN()
        gr.SetPoint(k, x, y / yr)
        gr.SetPointError(k, 0.0, ey / yr)
    if n_out:
        print(f"Note: {n_out} points of '{s['name']}' are outside the range of '{ref['name']}' and are not in the ratio.")
    gr.SetMarkerStyle(20)
    gr.SetMarkerColor(s["color"])
    gr.SetLineColor(s["color"])
    mg2.Add(gr, "P")
    keep.append(gr)
mg2.SetTitle(f";#beta#gamma = p/m;ratio to {ref['label']}")
mg2.Draw("A")
mg2.GetXaxis().SetLimits(x_lo, x_hi)
mg2.GetYaxis().SetRangeUser(1.0 - REL_RANGE, 1.0 + REL_RANGE)
mg2.GetYaxis().SetNdivisions(5)
mg2.GetYaxis().SetTitleSize(0.06)
mg2.GetYaxis().SetTitleOffset(0.8)
mg2.GetYaxis().SetLabelSize(0.07)
mg2.GetXaxis().SetLabelSize(0.07)
mg2.GetXaxis().SetTitleSize(0.07)
mg2.GetXaxis().SetTitleOffset(1.2)

if SHOW_BANDS:
    ref_band = make_band(ref["bg"], np.ones(N_GRID), ref["sig"] / ref["f"], ref["color"])
    ref_band.Draw("F SAME")
    keep.append(ref_band)

for s in SAMPLES[1:]:
    c_lo, c_hi = max(ref["lo"], s["lo"]), min(ref["hi"], s["hi"])
    bg = c_lo * (c_hi / c_lo) ** (np.arange(N_GRID) / (N_GRID - 1))
    f_s = bethe_bloch(bg, s["params"])
    f_r = bethe_bloch(bg, ref["params"])
    ratio = f_s / f_r
    if SHOW_BANDS:
        sig_s = bethe_bloch_sigma(bg, s["params"], s["cov"])
        sig_r = bethe_bloch_sigma(bg, ref["params"], ref["cov"])
        sig_ratio = ratio * np.sqrt((sig_s / f_s) ** 2 + (sig_r / f_r) ** 2)
        band = make_band(bg, ratio, sig_ratio, s["color"])
        band.Draw("F SAME")
        keep.append(band)
    line = make_line(bg, ratio, s["color"])
    line.Draw("L SAME")
    keep.append(line)

unit_line = ROOT.TLine(x_lo, 1.0, x_hi, 1.0)
unit_line.SetLineColor(ref["color"])
unit_line.SetLineStyle(2)
unit_line.Draw("same")

out_path = os.path.join(OUTPUT_DIR, "comparison_pion_proton_data_betagamma.pdf")
canvas.SaveAs(out_path)
canvas.Close()
print(f"\nPlot saved to: {out_path}")