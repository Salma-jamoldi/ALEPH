"""Comparison of the K_S and 3-prong Bethe-Bloch results, for data, MC and
truth-matched MC.

Everything is read from the bethe_bloch_<name>.json files: parameters, full
covariance matrix, fitted points (bin-mean momentum, dE/dx, error), mass and
fitted momentum range. No ntuple is opened and no selection is applied here.

  --ks-dir  : output directory of bethe.py            (K_S pions)
  --tau-dir : output directory of bethe_threeprong.py (3-prong)

  --sample data     : bethe_bloch_data.json      K_S vs 3-prong
  --sample mc       : bethe_bloch_mc.json        K_S vs 3-prong (no truth requirement)
  --sample mc_truth : bethe_bloch_mc_truth.json  K_S vs 3-prong (truth-matched pions)
  --sample all      : the three plots (default)

Each curve and its band are drawn only over the fitted range of the sample, and the
ratio over the range common to both. With --no-fitted-range-only, they are drawn over
the whole plotted range, from --xmin (default 0.3 GeV) to the upper end of the fitted
ranges, also where only one of the samples has points: outside its fitted range a
curve is an extrapolation of the parametrisation.

Comparison of the points when the binning differs
  The fitted points of the two samples sit at different momenta, so they cannot be
  divided bin by bin. The ratio band (ratio of the two parametrisations, with the
  correlated parameter uncertainties) is always drawn. For the points, each point
  is divided by the other sample's curve evaluated at its own momentum:
    --ratio-points ks   : K_S points / 3-prong curve                (default)
    --ratio-points tau  : K_S curve / 3-prong points
    --ratio-points both : both sets (filled and open markers)
  The error bar of a point is the error of that point only; the uncertainty of the
  curve it is divided by is the band. If the binning is identical, the points are
  divided bin by bin with both errors combined, and --ratio-points is ignored.

Usage
  python ks_tau_comp.py --ks-dir KS_BB_DIR --tau-dir TAU_BB_DIR --outdir CMP_DIR [--suffix _noflag]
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
parser.add_argument("--ks-dir", required=True, help="directory with the K_S JSON files")
parser.add_argument("--tau-dir", required=True, help="directory with the 3-prong JSON files")
parser.add_argument("--outdir", required=True, help="output directory (free choice)")
parser.add_argument("--sample", choices=["data", "mc", "mc_truth", "all"], default="all")
parser.add_argument("--ratio-points", choices=["ks", "tau", "both"], default="ks",
                    help="which points are shown in the ratio when the binning differs")
parser.add_argument("--suffix", default="",
                    help="appended to the output file names, e.g. _noflag or _flag")
parser.add_argument("--xmin", type=float, default=0.3,
                    help="lower end of the momentum axis, and of the curves with --no-fitted-range-only, "
                         "in GeV (default 0.3)")
parser.add_argument("--fitted-range-only", action=argparse.BooleanOptionalAction, default=True,
                    help="draw each curve only over its own fitted range, and the ratio only "
                         "over the range common to both (default: on)")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# tag: text appended to the legend entries, empty for none
SAMPLES = {
    "data": dict(json="bethe_bloch_data.json", tag="data", legend_x=(0.325, 0.70)),
    "mc": dict(json="bethe_bloch_mc.json", tag="MC", legend_x=(0.40, 0.80)),
    "mc_truth": dict(json="bethe_bloch_mc_truth.json", tag="MC, truth-matched",
                     legend_x=(0.33, 0.85)),
}
RATIO_TITLE = "K_{S} / 3-prong"
Y_RANGE = (0.94, 1.6)         # main pad
RATIO_Y_RANGE = (0.95, 1.05)  # ratio pad
N_GRID = 200
N_TOYS = 50000
SEED = 42
TEST_MOMENTA = [0.3, 1.0, 3.0, 10.0, 20.0]
PARAMETER_ORDER = ["P2", "P3", "P4", "P5"]
EPS = 1e-9

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)   # ratio
blue_bloom = ROOT.TColor.GetColor(3, 171, 197)      # K_S
pink_flora = ROOT.TColor.GetColor(211, 41, 104)     # 3-prong


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def load_result(directory, filename):
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        print(f"Missing {path}")
        return None
    with open(path) as f:
        r = json.load(f)
    if r["parameter_order"] != PARAMETER_ORDER:
        sys.exit(f"{path}: parameter order {r['parameter_order']} is not {PARAMETER_ORDER}")
    s, fit = r["settings"], r["fit"]
    print(f"\nRead {path}")
    print(f"  fitted dE/dx from: {s['fit_dir']}")
    print(f"  selection: {s['selection']}")
    print(f"  range: {s['p_min']}-{s['p_max']} GeV, points: {len(r['points'])}, "
          f"chi2/ndf = {fit['chi2']:.2f}/{fit['ndf']}")
    if fit["status"] != 0 or fit["cov_status"] != 3:
        print(f"  WARNING: fit status = {fit['status']}, covariance quality = {fit['cov_status']}")
    return {
        "vals": np.array([r["parameters"][n]["value"] for n in PARAMETER_ORDER]),
        "errs": np.array([r["parameters"][n]["error"] for n in PARAMETER_ORDER]),
        "cov": np.array(r["covariance"]),
        "points": sorted(r["points"], key=lambda pt: pt["p_low"]),
        "mass": s["mass_GeV"],
        "p_min": s["p_min"],
        "p_max": s["p_max"],
    }


# --------------------------------------------------------------------------
# Curves and bands
# --------------------------------------------------------------------------
def bethe_bloch(p, mass, P2, P3, P4, P5):
    """Four-parameter ALEPH Bethe-Bloch (P1 = 1). Broadcasts over arrays."""
    beta = p / np.sqrt(p * p + mass * mass)
    betagamma = p / mass
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def toy_curves(samples, p_grid, mass):
    """Curves of all toys on p_grid, and the mask of toys finite everywhere on it."""
    P2, P3, P4, P5 = samples.T[:, :, None]     # each (N_TOYS, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        curves = bethe_bloch(p_grid[None, :], mass, P2, P3, P4, P5)
    return curves, ~np.isnan(curves).any(axis=1)


def percentiles(curves, valid, label):
    n_bad = int((~valid).sum())
    if n_bad:
        print(f"Warning [{label}]: {n_bad}/{len(valid)} toys with NaN removed.")
    return np.percentile(curves[valid], [16, 84], axis=0)


def build_band(res, samples, p_grid, label):
    curves, valid = toy_curves(samples, p_grid, res["mass"])
    lo, hi = percentiles(curves, valid, label)
    return {"p": p_grid, "central": bethe_bloch(p_grid, res["mass"], *res["vals"]),
            "lo": lo, "hi": hi}


# --------------------------------------------------------------------------
# ROOT helpers
# --------------------------------------------------------------------------
def make_band_graph(p, lo, hi, fill_color):
    n = len(p)
    g = ROOT.TGraph(2 * n)
    for i in range(n):
        g.SetPoint(i, p[i], hi[i])
    for i in range(n):
        g.SetPoint(n + i, p[n - 1 - i], lo[n - 1 - i])
    g.SetFillColor(fill_color)
    g.SetLineColor(fill_color)
    g.SetLineWidth(3)
    return g


def make_curve_graph(p, y, color):
    g = ROOT.TGraph(len(p))
    for i, (x, v) in enumerate(zip(p, y)):
        g.SetPoint(i, x, v)
    g.SetLineColor(color)
    g.SetLineWidth(2)
    return g


def make_points_graph(points, color, marker=20):
    """points: list of (x, y, error)."""
    g = ROOT.TGraphErrors(len(points))
    for i, (x, y, e) in enumerate(points):
        g.SetPoint(i, x, y)
        g.SetPointError(i, 0.0, e)
    g.SetMarkerStyle(marker)
    g.SetMarkerColor(color)
    g.SetLineColor(color)
    return g


def ratio_points(ks, tau, ratio_min, ratio_max, mode):
    """Points of the K_S / 3-prong ratio, as a list of (points, marker style).

    Same bins in both samples: point-by-point ratio with both errors combined.
    Different bins: every point is divided by the other sample's curve at its own
    momentum, within the ratio range, and carries its own error only
    (the uncertainty of the curve is the band). mode selects the K_S points
    ('ks'), the 3-prong points ('tau') or both."""
    def bins(res):
        return [(round(pt["p_low"], 6), round(pt["p_high"], 6)) for pt in res["points"]]

    if bins(ks) == bins(tau):
        print("Ratio points: same bins in both samples, point-by-point ratio")
        pts = []
        for a, b in zip(ks["points"], tau["points"]):
            if a["dedx"] == 0 or b["dedx"] == 0:
                continue
            r = a["dedx"] / b["dedx"]
            err = abs(r) * math.hypot(a["dedx_err"] / a["dedx"], b["dedx_err"] / b["dedx"])
            pts.append((0.5 * (a["p_mean"] + b["p_mean"]), r, err))
        return [(pts, 20)]

    print(f"Ratio points: different bins, dividing each point by the other curve (mode: {mode})")
    series = []
    if mode in ("ks", "both"):
        pts = []
        for a in ks["points"]:
            x, y = a["p_mean"], a["dedx"]
            if not ratio_min - EPS <= x <= ratio_max + EPS:
                continue
            ref = float(bethe_bloch(x, tau["mass"], *tau["vals"]))
            if ref == 0 or y == 0:
                continue
            pts.append((x, y / ref, abs(y / ref) * a["dedx_err"] / abs(y)))
        series.append((pts, 20))
    if mode in ("tau", "both"):
        pts = []
        for b in tau["points"]:
            x, y = b["p_mean"], b["dedx"]
            if not ratio_min - EPS <= x <= ratio_max + EPS:
                continue
            ref = float(bethe_bloch(x, ks["mass"], *ks["vals"]))
            if ref == 0 or y == 0:
                continue
            r = ref / y
            pts.append((x, r, abs(r) * b["dedx_err"] / abs(y)))
        series.append((pts, 24))
    return series


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
def diagnostics(name, res, band, rng):
    """Effect of the correlations on the band width, and band asymmetry."""
    diag = rng.normal(loc=res["vals"], scale=res["errs"], size=(N_TOYS, len(res["vals"])))
    d = build_band(res, diag, band["p"], f"{name}, diagonal")
    print(f"\nBand check ({name}):")
    for p_test in TEST_MOMENTA:
        if not band["p"][0] - EPS <= p_test <= band["p"][-1] + EPS:
            continue
        i = int(np.argmin(np.abs(band["p"] - p_test)))
        up = band["hi"][i] - band["central"][i]
        down = band["central"][i] - band["lo"][i]
        w_corr, w_diag = up + down, d["hi"][i] - d["lo"][i]
        print(f"  p={p_test:5.1f}: width corr/diag = {w_corr:.4f}/{w_diag:.4f} "
              f"({w_corr / w_diag:.2f}x)   upper/lower = {up / down:.2f}")


# --------------------------------------------------------------------------
# One comparison
# --------------------------------------------------------------------------
def compare(name, cfg):
    ks = load_result(args.ks_dir, cfg["json"])
    tau = load_result(args.tau_dir, cfg["json"])
    if ks is None or tau is None:
        print(f"Skipping {name}")
        return False
    if ks["mass"] != tau["mass"]:
        sys.exit(f"[{name}] the two JSON files use different masses")

    # plot range: from --xmin to the upper end of the fitted ranges
    p_min = args.xmin
    p_max = max(ks["p_max"], tau["p_max"])
    if p_min >= p_max:
        sys.exit(f"[{name}] --xmin = {p_min} is not below the upper end of the range ({p_max})")

    def curve_range(res):
        # fitted range = the bins of the fitted points
        if args.fitted_range_only:
            return res["points"][0]["p_low"], res["points"][-1]["p_high"]
        return p_min, p_max

    ks_range, tau_range = curve_range(ks), curve_range(tau)
    ratio_min = max(ks_range[0], tau_range[0])
    ratio_max = min(ks_range[1], tau_range[1])
    if ratio_min >= ratio_max:
        sys.exit(f"[{name}] the fitted momentum ranges do not overlap")

    rng = np.random.default_rng(SEED)
    ks_samples = rng.multivariate_normal(ks["vals"], ks["cov"], size=N_TOYS,
                                         check_valid="warn", tol=1e-6)
    tau_samples = rng.multivariate_normal(tau["vals"], tau["cov"], size=N_TOYS,
                                          check_valid="warn", tol=1e-6)

    ks_band = build_band(ks, ks_samples, np.geomspace(*ks_range, N_GRID), "K_S")
    tau_band = build_band(tau, tau_samples, np.geomspace(*tau_range, N_GRID), "3-prong")

    # ratio on the common grid, keeping the toy-by-toy pairing
    p_ratio = np.geomspace(ratio_min, ratio_max, N_GRID)
    ks_curves, ks_ok = toy_curves(ks_samples, p_ratio, ks["mass"])
    tau_curves, tau_ok = toy_curves(tau_samples, p_ratio, tau["mass"])
    both = ks_ok & tau_ok
    ratio_lo, ratio_hi = np.percentile(ks_curves[both] / tau_curves[both], [16, 84], axis=0)
    ratio_central = (bethe_bloch(p_ratio, ks["mass"], *ks["vals"])
                     / bethe_bloch(p_ratio, tau["mass"], *tau["vals"]))
    del ks_curves, tau_curves

    suffix = f" ({cfg['tag']})" if cfg["tag"] else ""
    label_ks = f"K_{{S}} #rightarrow #pi^{{+}}#pi^{{-}}{suffix}"
    label_tau = f"Z #rightarrow #tau #tau, 3-prong{suffix}"

    band_ks = make_band_graph(ks_band["p"], ks_band["lo"], ks_band["hi"],
                              ROOT.TColor.GetColorTransparent(blue_bloom, 0.5))
    band_tau = make_band_graph(tau_band["p"], tau_band["lo"], tau_band["hi"],
                               ROOT.TColor.GetColorTransparent(pink_flora, 0.25))
    curve_ks = make_curve_graph(ks_band["p"], ks_band["central"], blue_bloom)
    curve_tau = make_curve_graph(tau_band["p"], tau_band["central"], pink_flora)
    pts_ks = make_points_graph(
        [(pt["p_mean"], pt["dedx"], pt["dedx_err"]) for pt in ks["points"]], blue_bloom)
    pts_tau = make_points_graph(
        [(pt["p_mean"], pt["dedx"], pt["dedx_err"]) for pt in tau["points"]], pink_flora)
    band_ratio = make_band_graph(p_ratio, ratio_lo, ratio_hi,
                                 ROOT.TColor.GetColorTransparent(purple_tecna, 0.40))
    curve_ratio = make_curve_graph(p_ratio, ratio_central, purple_tecna)
    pts_ratio = [make_points_graph(pts, purple_tecna, marker)
                 for pts, marker in ratio_points(ks, tau, ratio_min, ratio_max,
                                                 args.ratio_points)]

    canvas = ROOT.TCanvas(f"c_{name}", " ", 900, 800)
    pad1 = ROOT.TPad(f"pad1_{name}", "pad1", 0, 0.3, 1, 1.0)
    pad2 = ROOT.TPad(f"pad2_{name}", "pad2", 0, 0.0, 1, 0.29)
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
    frame1 = pad1.DrawFrame(p_min, Y_RANGE[0], p_max, Y_RANGE[1])
    frame1.SetTitle(" ;;#LT dE/dx #GT")
    frame1.GetXaxis().SetLabelSize(0)
    band_tau.Draw("F SAME")
    band_ks.Draw("F SAME")
    curve_ks.Draw("L SAME")
    curve_tau.Draw("L SAME")
    pts_ks.Draw("P SAME")
    pts_tau.Draw("P SAME")

    leg = ROOT.TLegend(cfg["legend_x"][0], 0.58, cfg["legend_x"][1], 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.AddEntry(band_ks, label_ks + " 1#sigma band", "F")
    leg.AddEntry(band_tau, label_tau + " 1#sigma band", "F")
    leg.AddEntry(curve_ks, label_ks, "L")
    leg.AddEntry(curve_tau, label_tau, "L")
    leg.Draw()

    pad2.cd()
    frame2 = pad2.DrawFrame(p_min, RATIO_Y_RANGE[0], p_max, RATIO_Y_RANGE[1])
    frame2.SetTitle(f";p [GeV];{RATIO_TITLE}")
    frame2.GetYaxis().SetNdivisions(5)
    frame2.GetYaxis().SetTitleSize(0.09)
    frame2.GetXaxis().SetLabelSize(0.09)
    frame2.GetXaxis().SetTitleSize(0.09)
    frame2.GetYaxis().SetLabelSize(0.09)
    frame2.GetYaxis().SetTitleOffset(0.55)
    frame2.GetXaxis().SetTitleOffset(1.2)
    band_ratio.Draw("F SAME")
    curve_ratio.Draw("L SAME")
    for g in pts_ratio:
        g.Draw("P SAME")
    one_line = ROOT.TLine(p_min, 1.0, p_max, 1.0)
    one_line.SetLineColor(ROOT.kBlack)
    one_line.SetLineStyle(2)
    one_line.Draw("SAME")

    out_path = os.path.join(args.outdir, f"b_ks_vs_3prong_{name}{args.suffix}.pdf")
    canvas.SaveAs(out_path)
    canvas.Close()
    print(f"Saved {out_path}")

    diagnostics(f"K_S, {name}", ks, ks_band, rng)
    diagnostics(f"3-prong, {name}", tau, tau_band, rng)
    return True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
names = list(SAMPLES) if args.sample == "all" else [args.sample]
done = [compare(n, SAMPLES[n]) for n in names]
if not any(done):
    sys.exit("nothing was plotted")