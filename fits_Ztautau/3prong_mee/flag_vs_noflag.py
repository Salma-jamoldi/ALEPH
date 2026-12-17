"""Comparison of the Bethe-Bloch parametrisation of the isChargedHad selection
(no conversion veto) with that of the m_ee conversion-veto selection (no flag),
for data, MC and truth-matched MC.

Everything is read from the bethe_bloch_<name>.json files written by bethe.py:
the fitted parameters and their covariance matrix (for the curves and the 1 sigma
bands), and the fitted dE/dx points at the bin-mean momentum. No ntuple is read.
The two sets of runs are assumed to share the same momentum bins, so the ratio
points are taken bin by bin.

One PDF is written per configuration found in both directories:
  flag_vs_veto_data.pdf, flag_vs_veto_mc.pdf, flag_vs_veto_mc_truth.pdf

Usage
  python flag_vs_noflag.py --flag-dir BB_FLAG_DIR --veto-dir BB_VETO_DIR --outdir OUT_DIR
where BB_FLAG_DIR is the --outdir of bethe.py run with --ischarged (no veto) and
BB_VETO_DIR that of the bethe.py run on the conversion-veto selection.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--flag-dir", required=True,
                    help="bethe.py output directory of the isChargedHad run (no veto)")
parser.add_argument("--veto-dir", required=True,
                    help="bethe.py output directory of the m_ee conversion-veto run (no flag)")
parser.add_argument("--outdir", required=True, help="output directory (free choice)")
parser.add_argument("--y-range", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"),
                    help="y range of the main pad (default: from the curves and points)")
parser.add_argument("--ratio-range", type=float, nargs=2, default=None, metavar=("RMIN", "RMAX"),
                    help="y range of the ratio pad (default: from the ratio points and band)")
parser.add_argument("--n-toys", type=int, default=50000, help="toys for the 1 sigma bands")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)

CONFIG_NAMES = ["data", "mc", "mc_truth"]
LABEL_FLAG = "3-prong #pi, isChargedHad flag"
LABEL_VETO = "3-prong #pi, m_{ee} veto, no flag"
RATIO_TITLE = "veto / flag"

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora = ROOT.TColor.GetColor(211, 41, 104)
blue_bloom = ROOT.TColor.GetColor(80, 173, 73)


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def load_result(directory, name):
    path = os.path.join(directory, f"bethe_bloch_{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        res = json.load(f)
    order = res["parameter_order"]
    res["vals"] = np.array([res["parameters"][k]["value"] for k in order])
    res["cov"] = np.array(res["covariance"], dtype=np.float64)
    return res


# --------------------------------------------------------------------------
# Curve, band and ratio
# --------------------------------------------------------------------------
def bethe_np(p, mass, P2, P3, P4, P5):
    beta = p / np.sqrt(p * p + mass * mass)
    betagamma = p / mass
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def toy_curves(res, p_grid, mass, rng, label):
    samples = rng.multivariate_normal(mean=res["vals"], cov=res["cov"], size=args.n_toys,
                                      check_valid="warn", tol=1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        curves = bethe_np(p_grid[None, :], mass, *(samples[:, k:k + 1] for k in range(4)))
    n_bad = int((~np.isfinite(curves)).any(axis=1).sum())
    if n_bad > 0:
        print(f"Warning [{label}]: {n_bad}/{args.n_toys} toys gave non-finite curves "
              f"and are excluded.")
    curves[~np.isfinite(curves)] = np.nan
    return curves


def make_band_graph(p_grid, lo, hi, fill_color):
    n = len(p_grid)
    g = ROOT.TGraph(2 * n)
    for i in range(n):
        g.SetPoint(i, p_grid[i], hi[i])
    for i in range(n):
        g.SetPoint(n + i, p_grid[n - 1 - i], lo[n - 1 - i])
    g.SetFillColor(fill_color)
    g.SetLineColor(fill_color)
    g.SetLineWidth(3)
    return g


def make_curve_graph(p_grid, y, color, width=2, style=1):
    g = ROOT.TGraph(len(p_grid))
    for i, (p, v) in enumerate(zip(p_grid, y)):
        g.SetPoint(i, p, v)
    g.SetLineColor(color)
    g.SetLineWidth(width)
    g.SetLineStyle(style)
    return g


def make_points_graph(points, color, marker):
    g = ROOT.TGraphErrors(len(points))
    for i, pt in enumerate(points):
        g.SetPoint(i, pt["p_mean"], pt["dedx"])
        g.SetPointError(i, 0.0, pt["dedx_err"])
    g.SetMarkerStyle(marker)
    g.SetMarkerColor(color)
    g.SetLineColor(color)
    return g


def ratio_points(points_num, points_den):
    """veto / flag, bin by bin (same binning). Errors added in quadrature; the
    correlation between the two fits is neglected. Returns a list of (x, r, err)."""
    den = {round(pt["p_low"], 6): pt for pt in points_den}
    out = []
    n_unmatched = 0
    for pn in points_num:
        pd = den.get(round(pn["p_low"], 6))
        if pd is None:
            n_unmatched += 1
            continue
        n, d = pn["dedx"], pd["dedx"]
        if n == 0 or d == 0:
            continue
        r = n / d
        err = abs(r) * math.sqrt((pn["dedx_err"] / n) ** 2 + (pd["dedx_err"] / d) ** 2)
        out.append((0.5 * (pn["p_mean"] + pd["p_mean"]), r, err))
    if n_unmatched or len(out) != len(points_den):
        print(f"Warning: the binnings differ ({len(out)} common bins out of "
              f"{len(points_num)} and {len(points_den)}); only common bins enter the ratio.")
    return out


def padded_range(lo, hi, below=0.05, above=0.05):
    span = hi - lo
    return lo - below * span, hi + above * span


# --------------------------------------------------------------------------
# One configuration
# --------------------------------------------------------------------------
def compare(name, flag, veto):
    # consistency checks on the selections recorded by bethe.py. Files written by the
    # earlier (veto) version of bethe.py record the m_ee cuts and no 'conversion_veto' key.
    sf, sv = flag["settings"]["selection"], veto["settings"]["selection"]
    if not sf.get("ischargedhad_required", False):
        sys.exit(f"[{name}] the --flag-dir JSON does not record the isChargedHad requirement: "
                 f"are --flag-dir and --veto-dir exchanged?")
    veto_recorded = sv.get("conversion_veto", "cut_high_chi2" in sv)
    if not veto_recorded or sv.get("ischargedhad_required", False):
        sys.exit(f"[{name}] the --veto-dir JSON is not a veto-only selection: "
                 f"are --flag-dir and --veto-dir exchanged?")
    for key in ("truth_pion_required", "same_vertex_required"):
        if sf.get(key) != sv.get(key):
            print(f"Warning [{name}]: selection '{key}' differs between the two runs.")
    mass = flag["settings"]["mass_GeV"]
    if abs(mass - veto["settings"]["mass_GeV"]) > 1e-12:
        sys.exit(f"[{name}] the two runs use different particle masses")

    p_min = min(flag["settings"]["p_min"], veto["settings"]["p_min"])
    p_max = max(flag["settings"]["p_max"], veto["settings"]["p_max"])
    p_grid = np.geomspace(p_min, p_max, 200)

    rng = np.random.default_rng(42)
    curves_flag = toy_curves(flag, p_grid, mass, rng, f"{name} flag")
    curves_veto = toy_curves(veto, p_grid, mass, rng, f"{name} veto")
    central_flag = bethe_np(p_grid, mass, *flag["vals"])
    central_veto = bethe_np(p_grid, mass, *veto["vals"])
    lo_flag, hi_flag = np.nanpercentile(curves_flag, [16, 84], axis=0)
    lo_veto, hi_veto = np.nanpercentile(curves_veto, [16, 84], axis=0)

    # The toys of the two fits are independent. Both fits use the same simulated
    # events, so they are positively correlated and this band is overestimated.
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_toys = curves_veto / curves_flag
        ratio_central = central_veto / central_flag
    ratio_lo, ratio_hi = np.nanpercentile(ratio_toys, [16, 84], axis=0)

    pts_flag, pts_veto = flag["points"], veto["points"]
    ratio_pts = ratio_points(pts_veto, pts_flag)

    # ---- graphs
    t_pink = ROOT.TColor.GetColorTransparent(pink_flora, 0.25)
    t_purple = ROOT.TColor.GetColorTransparent(purple_tecna, 0.40)
    t_blue = ROOT.TColor.GetColorTransparent(blue_bloom, 0.50)

    band_flag_g = make_band_graph(p_grid, lo_flag, hi_flag, t_blue)
    band_veto_g = make_band_graph(p_grid, lo_veto, hi_veto, t_pink)
    curve_flag_g = make_curve_graph(p_grid, central_flag, blue_bloom)
    curve_veto_g = make_curve_graph(p_grid, central_veto, pink_flora)
    band_ratio_g = make_band_graph(p_grid, ratio_lo, ratio_hi, t_purple)
    curve_ratio_g = make_curve_graph(p_grid, ratio_central, purple_tecna)

    graph_flag = make_points_graph(pts_flag, blue_bloom, 20)
    graph_veto = make_points_graph(pts_veto, pink_flora, 21)

    graph_ratio = ROOT.TGraphErrors(len(ratio_pts))
    for k, (x, r, er) in enumerate(ratio_pts):
        graph_ratio.SetPoint(k, x, r)
        graph_ratio.SetPointError(k, 0.0, er)
    graph_ratio.SetMarkerStyle(20)
    graph_ratio.SetMarkerColor(purple_tecna)
    graph_ratio.SetLineColor(purple_tecna)

    # ---- ranges
    if args.y_range:
        y_range = tuple(args.y_range)
    else:
        ys = np.concatenate([lo_flag, hi_flag, lo_veto, hi_veto,
                             [pt["dedx"] - pt["dedx_err"] for pt in pts_flag + pts_veto],
                             [pt["dedx"] + pt["dedx_err"] for pt in pts_flag + pts_veto]])
        ys = ys[np.isfinite(ys)]
        y_range = padded_range(ys.min(), ys.max(), below=0.05, above=0.10)  # headroom for the legend
    if args.ratio_range:
        r_range = tuple(args.ratio_range)
    else:
        rs = np.concatenate([ratio_lo, ratio_hi, [1.0],
                             [r - e for _, r, e in ratio_pts], [r + e for _, r, e in ratio_pts]])
        rs = rs[np.isfinite(rs)]
        r_range = padded_range(rs.min(), rs.max(), below=0.15, above=0.15)

    # ---- canvas
    canvas = ROOT.TCanvas(f"c_{name}", " ", 900, 800)
    pad1 = ROOT.TPad(f"pad1_{name}", "pad1", 0, 0.3, 1, 1.0)
    pad2 = ROOT.TPad(f"pad2_{name}", "pad2", 0, 0.0, 1, 0.3)
    pad1.SetBottomMargin(0.02)
    pad1.SetLeftMargin(0.12)
    pad1.SetLogx()
    pad2.SetTopMargin(0.02)
    pad2.SetBottomMargin(0.35)
    pad2.SetLeftMargin(0.12)
    pad2.SetLogx()
    pad1.Draw()
    pad2.Draw()

    pad1.cd()
    frame1 = pad1.DrawFrame(p_min, y_range[0], p_max, y_range[1])
    frame1.SetTitle(" ;;#LT dE/dx #GT")
    frame1.GetXaxis().SetLabelSize(0)
    band_veto_g.Draw("F SAME")
    band_flag_g.Draw("F SAME")
    curve_flag_g.Draw("L SAME")
    curve_veto_g.Draw("L SAME")
    graph_flag.Draw("P SAME")
    graph_veto.Draw("P SAME")

    leg = ROOT.TLegend(0.15, 0.55, 0.68, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.AddEntry(band_flag_g, LABEL_FLAG + " 1#sigma band", "F")
    leg.AddEntry(band_veto_g, LABEL_VETO + " 1#sigma band", "F")
    leg.AddEntry(curve_flag_g, LABEL_FLAG, "L")
    leg.AddEntry(curve_veto_g, LABEL_VETO, "L")
    leg.Draw()

    pad2.cd()
    frame2 = pad2.DrawFrame(p_min, r_range[0], p_max, r_range[1])
    frame2.SetTitle(f";p [GeV];{RATIO_TITLE}")
    frame2.GetYaxis().SetNdivisions(5)
    frame2.GetYaxis().SetTitleSize(0.09)
    frame2.GetXaxis().SetLabelSize(0.09)
    frame2.GetXaxis().SetTitleSize(0.09)
    frame2.GetYaxis().SetLabelSize(0.09)
    frame2.GetYaxis().SetTitleOffset(0.55)
    frame2.GetXaxis().SetTitleOffset(1.2)
    band_ratio_g.Draw("F SAME")
    curve_ratio_g.Draw("L SAME")
    graph_ratio.Draw("P SAME")
    one_line = ROOT.TLine(p_min, 1.0, p_max, 1.0)
    one_line.SetLineColor(ROOT.kBlack)
    one_line.SetLineStyle(2)
    one_line.Draw("SAME")

    out_pdf = os.path.join(args.outdir, f"flag_vs_veto_{name}.pdf")
    canvas.SaveAs(out_pdf)
    print(f"[{name}] saved {out_pdf}", flush=True)

    # ---- diagnostic: difference of the two curves against their combined band
    print(f"[{name}] curve comparison (veto - flag):")
    for p_test in (1.0, 3.0, 10.0, 20.0):
        if not (p_min <= p_test <= p_max):
            continue
        idx = int(np.argmin(np.abs(p_grid - p_test)))
        diff = central_veto[idx] - central_flag[idx]
        sig = math.hypot(0.5 * (hi_veto[idx] - lo_veto[idx]),
                         0.5 * (hi_flag[idx] - lo_flag[idx]))
        print(f"    p = {p_test:5.1f}: difference = {diff:+.5f}, combined 1 sigma = {sig:.5f}, "
              f"ratio to 1 sigma = {diff / sig:+.2f}")

    # keep the ROOT objects alive until the canvas is saved
    return canvas, (pad1, pad2, frame1, frame2, leg, one_line)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
keep = []
n_done = 0
for name in CONFIG_NAMES:
    flag = load_result(args.flag_dir, name)
    veto = load_result(args.veto_dir, name)
    if flag is None or veto is None:
        print(f"[{name}] skipped: bethe_bloch_{name}.json missing in "
              f"{'the flag' if flag is None else 'the veto'} directory")
        continue
    keep.append(compare(name, flag, veto))
    n_done += 1

if n_done == 0:
    sys.exit("no configuration found in both directories")

os._exit(0)   # avoids the TPad teardown crash; everything is saved by now