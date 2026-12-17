"""Comparison of the proton Bethe-Bloch results of bethe_proton.py.

Reads bethe_bloch_<name>.json for the configurations data, mc, mc_truth and
data_alpha and produces one plot per comparison, each with the fitted points and
curves (with 1 sigma bands) in the main pad and, beneath, the ratio of the curves
(with its band) and the ratio of the fitted points:

  mc / data            : MC selected like the data (no truth matching) over data
  mc_truth / data      : MC with truth-matched protons over data
  mc / mc_truth        : MC without truth matching over MC with truth matching
  data_alpha / data    : data with the |alpha| cut over data without it

The two samples of a comparison are treated as independent, also where they are
not (the two MC samples, and the alpha-cut data, which are subsets of the other
sample), so the uncertainties on the ratios are overestimated in those cases.
Bands are the 16th to 84th percentiles of toy curves drawn from the fitted
parameters and their full covariance matrix. The curves are drawn only over
the momentum range that was fitted (the alpha-cut fits stop at about 8 GeV), or
over the whole x axis if CURVES_OVER_FULL_RANGE is True. The
y-axis ranges are set automatically from the content of each plot, unless they
are given in Y_RANGE / RATIO_RANGES.

Usage
  python compare_proton.py --bb-dir BB_DIR --outdir CMP_DIR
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
parser.add_argument("--bb-dir", required=True,
                    help="directory with the bethe_bloch_<name>.json files of bethe_proton.py")
parser.add_argument("--outdir", required=True, help="output directory (free choice)")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
PARTICLE = "proton"
LABELS = {
    "data": "p, #bar{p} from #Lambda (Data)",
    "data_alpha": "p, #bar{p} from #Lambda (Data, |#alpha| < 0.65)",
    "mc_truth": "p, #bar{p} from #Lambda (MC, truth-matched)",
    "mc": "p, #bar{p} from #Lambda (MC, no truth matching)",
}

# numerator / denominator of each comparison
COMPARISONS = [
    dict(tag="mc_over_data", num="mc", den="data",
         ratio_title="MC / data"),
    dict(tag="mc_truth_over_data", num="mc_truth", den="data",
         ratio_title="MC (truth) / data"),
    dict(tag="mc_over_mc_truth", num="mc", den="mc_truth",
         ratio_title="no truth / truth"),
    dict(tag="data_alpha_over_data", num="data_alpha", den="data",
         ratio_title="#alpha cut / no cut"),
]

CURVES_OVER_FULL_RANGE = False  # True: curves and bands span the whole x axis (they extend
                                # beyond the fitted points); False: only the fitted range
Y_RANGE = (0.9, 4.5)             # (low, high) for the main pad, or None for automatic
RATIO_RANGES = {}          # {tag: (low, high)} to override the automatic ratio range
MIN_RATIO_HALF_RANGE = 0.01

N_GRID = 200               # points of the curve grid (log-spaced)
N_TOYS = 50000
SEED = 42
SAMPLE_ORDER = ["data", "mc", "mc_truth", "data_alpha"]   # fixes the seed of each sample
TEST_MOMENTA = [0.8, 1.0, 2.0, 5.0, 10.0]
PARAMETER_ORDER = ["P2", "P3", "P4", "P5"]

purple_tecna = ROOT.TColor.GetColor(109, 92, 160)   # ratios
pink_flora = ROOT.TColor.GetColor(211, 41, 104)     # MC, truth-matched
blue_bloom = ROOT.TColor.GetColor(3, 171, 197)      # data
green_layla = ROOT.TColor.GetColor(80, 173, 73)     # MC, no truth matching
orange_dusk = ROOT.TColor.GetColor(240, 150, 40)    # data with the alpha cut
COLOURS = {"data": blue_bloom, "mc_truth": pink_flora, "mc": green_layla,
           "data_alpha": orange_dusk}
MARKERS = {"data": 20, "mc_truth": 21, "mc": 22, "data_alpha": 23}


# --------------------------------------------------------------------------
# Reading the bethe_proton.py results
# --------------------------------------------------------------------------
def load_result(name):
    path = os.path.join(args.bb_dir, f"bethe_bloch_{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        r = json.load(f)
    if r["settings"]["particle"] != PARTICLE:
        sys.exit(f"{path}: particle is {r['settings']['particle']!r}, expected {PARTICLE!r}")
    if r["parameter_order"] != PARAMETER_ORDER:
        sys.exit(f"{path}: parameter order {r['parameter_order']} is not {PARAMETER_ORDER}")
    return {
        "vals": np.array([r["parameters"][n]["value"] for n in PARAMETER_ORDER]),
        "cov": np.array(r["covariance"]),
        "points": r["points"],
        "mass": r["settings"]["mass_GeV"],
        "p_min": r["settings"]["p_min"],
        "p_max": r["settings"]["p_max"],
    }


def bethe_bloch(p, mass, P2, P3, P4, P5):
    """Four-parameter ALEPH Bethe-Bloch (P1 = 1). Broadcasts over arrays."""
    beta = p / np.sqrt(p * p + mass * mass)
    betagamma = p / mass
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def draw_toys(res, p_grid, seed, label):
    """Central curve, 16th/84th percentile band and the toy curves of one sample."""
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(mean=res["vals"], cov=res["cov"], size=N_TOYS,
                                      check_valid="warn", tol=1e-6)
    P2, P3, P4, P5 = (samples.T[:, :, None])           # each (N_TOYS, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        curves = bethe_bloch(p_grid[None, :], res["mass"], P2, P3, P4, P5)
    central = bethe_bloch(p_grid, res["mass"], *res["vals"])
    n_bad = int(np.isnan(curves).any(axis=1).sum())
    if n_bad:
        print(f"Warning [{label}]: {n_bad}/{N_TOYS} toys gave NaN curves and are excluded "
              f"from the percentiles.")
    lo = np.nanpercentile(curves, 16, axis=0)
    hi = np.nanpercentile(curves, 84, axis=0)
    return {"central": central, "lo": lo, "hi": hi, "curves": curves}


def fit_mask(res, p_grid):
    """Grid points over which the curves of this sample are drawn: the whole grid,
    or only the momentum range that was fitted if CURVES_OVER_FULL_RANGE is False."""
    if CURVES_OVER_FULL_RANGE:
        return np.ones_like(p_grid, dtype=bool)
    lo = min(pt["p_low"] for pt in res["points"])
    hi = max(pt["p_high"] for pt in res["points"])
    return (p_grid >= lo - 1e-9) & (p_grid <= hi + 1e-9)


# --------------------------------------------------------------------------
# Axis ranges
# --------------------------------------------------------------------------
def main_range(samples):
    """Range covering the curves, bands and points of the given samples
    [(res, toys, mask), ...], with extra room at the top for the legend."""
    values = []
    for res, t, mask in samples:
        values += [np.nanmin(t["lo"][mask]), np.nanmax(t["hi"][mask])]
        for pt in res["points"]:
            values += [pt["dedx"] - pt["dedx_err"], pt["dedx"] + pt["dedx_err"]]
    lo, hi = min(values), max(values)
    span = hi - lo
    return lo - 0.05 * span, hi + 0.45 * span


def ratio_range(ratio_lo, ratio_hi, pts):
    """Symmetric range around 1 covering the ratio band and the ratio points."""
    dev = [np.nanmax(np.abs(ratio_lo - 1.0)), np.nanmax(np.abs(ratio_hi - 1.0))]
    dev += [abs(r - 1.0) + e for (_, r, e) in pts]
    half = max(max(dev) * 1.15, MIN_RATIO_HALF_RANGE)
    return 1.0 - half, 1.0 + half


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


def make_curve_graph(p, y, color, width=2):
    g = ROOT.TGraph(len(p))
    for i, (x, v) in enumerate(zip(p, y)):
        g.SetPoint(i, x, v)
    g.SetLineColor(color)
    g.SetLineWidth(width)
    return g


def make_points_graph(points, name):
    g = ROOT.TGraphErrors(len(points))
    for i, pt in enumerate(points):
        g.SetPoint(i, pt["p_mean"], pt["dedx"])
        g.SetPointError(i, 0.0, pt["dedx_err"])
    g.SetMarkerStyle(MARKERS[name])
    g.SetMarkerColor(COLOURS[name])
    g.SetLineColor(COLOURS[name])
    return g


def ratio_of_points(num, den):
    """Point-by-point ratio over the bins common to both samples. The abscissa is
    the mean of the two bin-mean momenta, the error combines the two point errors
    in quadrature (independent samples). Returns the graph and the list of
    (x, ratio, error)."""
    pn = {round(pt["p_low"], 6): pt for pt in num["points"]}
    pd = {round(pt["p_low"], 6): pt for pt in den["points"]}
    common = sorted(set(pn) & set(pd))
    n_only = len(set(pn) ^ set(pd))
    print(f"Ratio of points: {len(common)} common bins ({n_only} bins belong to one sample only)")
    pts = []
    for k in common:
        n, d = pn[k], pd[k]
        if n["dedx"] == 0 or d["dedx"] == 0:
            continue
        r = n["dedx"] / d["dedx"]
        err = abs(r) * math.hypot(n["dedx_err"] / n["dedx"], d["dedx_err"] / d["dedx"])
        pts.append((0.5 * (n["p_mean"] + d["p_mean"]), r, err))
    g = ROOT.TGraphErrors(len(pts))
    for i, (x, r, e) in enumerate(pts):
        g.SetPoint(i, x, r)
        g.SetPointError(i, 0.0, e)
    return g, pts


# --------------------------------------------------------------------------
# One comparison
# --------------------------------------------------------------------------
def compare(cfg, results, toys, p_grid, p_min, p_max):
    num_name, den_name = cfg["num"], cfg["den"]
    num, den = results[num_name], results[den_name]
    tn, td = toys[num_name], toys[den_name]

    # Curve ranges (see CURVES_OVER_FULL_RANGE); the ratio uses the common one
    m_num, m_den = fit_mask(num, p_grid), fit_mask(den, p_grid)
    m_both = m_num & m_den
    if not m_both.any():
        print(f"Skipping {cfg['tag']}: the fitted momentum ranges do not overlap")
        return

    # Ratio of curves: the toys of the two samples are independent
    ratio_curves = tn["curves"][:, m_both] / td["curves"][:, m_both]
    ratio_central = tn["central"][m_both] / td["central"][m_both]
    ratio_lo = np.nanpercentile(ratio_curves, 16, axis=0)
    ratio_hi = np.nanpercentile(ratio_curves, 84, axis=0)
    del ratio_curves

    t_num = ROOT.TColor.GetColorTransparent(COLOURS[num_name], 0.35)
    t_den = ROOT.TColor.GetColorTransparent(COLOURS[den_name], 0.35)
    t_ratio = ROOT.TColor.GetColorTransparent(purple_tecna, 0.40)

    band_num = make_band_graph(p_grid[m_num], tn["lo"][m_num], tn["hi"][m_num], t_num)
    band_den = make_band_graph(p_grid[m_den], td["lo"][m_den], td["hi"][m_den], t_den)
    curve_num = make_curve_graph(p_grid[m_num], tn["central"][m_num], COLOURS[num_name])
    curve_den = make_curve_graph(p_grid[m_den], td["central"][m_den], COLOURS[den_name])
    pts_num = make_points_graph(num["points"], num_name)
    pts_den = make_points_graph(den["points"], den_name)
    band_ratio = make_band_graph(p_grid[m_both], ratio_lo, ratio_hi, t_ratio)
    curve_ratio = make_curve_graph(p_grid[m_both], ratio_central, purple_tecna)
    pts_ratio, pts_ratio_list = ratio_of_points(num, den)
    pts_ratio.SetMarkerStyle(20)
    pts_ratio.SetMarkerColor(purple_tecna)
    pts_ratio.SetLineColor(purple_tecna)

    y_range = Y_RANGE or main_range([(num, tn, m_num), (den, td, m_den)])
    r_range = RATIO_RANGES.get(cfg["tag"]) or ratio_range(ratio_lo, ratio_hi, pts_ratio_list)

    canvas = ROOT.TCanvas(f"c_{cfg['tag']}", " ", 900, 800)
    pad1 = ROOT.TPad(f"pad1_{cfg['tag']}", "pad1", 0, 0.3, 1, 1.0)
    pad2 = ROOT.TPad(f"pad2_{cfg['tag']}", "pad2", 0, 0.0, 1, 0.3)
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
    band_den.Draw("F SAME")
    band_num.Draw("F SAME")
    curve_num.Draw("L SAME")
    curve_den.Draw("L SAME")
    pts_num.Draw("P SAME")
    pts_den.Draw("P SAME")

    leg = ROOT.TLegend(0.35, 0.58, 0.88, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.AddEntry(band_num, LABELS[num_name] + " 1#sigma band", "F")
    leg.AddEntry(band_den, LABELS[den_name] + " 1#sigma band", "F")
    leg.AddEntry(curve_num, LABELS[num_name], "L")
    leg.AddEntry(curve_den, LABELS[den_name], "L")
    leg.Draw()

    pad2.cd()
    frame2 = pad2.DrawFrame(p_min, r_range[0], p_max, r_range[1])
    frame2.SetTitle(f";p [GeV];{cfg['ratio_title']}")
    frame2.GetYaxis().SetNdivisions(5)
    frame2.GetYaxis().SetTitleSize(0.09)
    frame2.GetXaxis().SetLabelSize(0.09)
    frame2.GetXaxis().SetTitleSize(0.09)
    frame2.GetYaxis().SetLabelSize(0.09)
    frame2.GetYaxis().SetTitleOffset(0.55)
    frame2.GetXaxis().SetTitleOffset(1.2)
    band_ratio.Draw("F SAME")
    curve_ratio.Draw("L SAME")
    pts_ratio.Draw("P SAME")
    one_line = ROOT.TLine(p_min, 1.0, p_max, 1.0)
    one_line.SetLineColor(ROOT.kBlack)
    one_line.SetLineStyle(2)
    one_line.Draw("SAME")

    out_path = os.path.join(args.outdir, f"compare_proton_{cfg['tag']}.pdf")
    canvas.SaveAs(out_path)
    canvas.Close()
    print(f"Saved {out_path} (main range {y_range[0]:.3f} to {y_range[1]:.3f}, "
          f"ratio range {r_range[0]:.3f} to {r_range[1]:.3f})")

    # Difference of the curves against the combined 1 sigma of the two bands,
    # at the test momenta inside the common fitted range
    print(f"\nCurve comparison ({num_name} - {den_name}):")
    for p_test in TEST_MOMENTA:
        idx = int(np.argmin(np.abs(p_grid - p_test)))
        if not m_both[idx]:
            print(f"  p = {p_test:6.2f}: outside the range drawn")
            continue
        diff = tn["central"][idx] - td["central"][idx]
        sig = math.hypot(0.5 * (tn["hi"][idx] - tn["lo"][idx]),
                         0.5 * (td["hi"][idx] - td["lo"][idx]))
        print(f"  p = {p_grid[idx]:6.2f}: difference = {diff:+.5f}, combined 1 sigma = {sig:.5f}, "
              f"ratio to 1 sigma = {diff / sig:+.2f}")
    print()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
needed = sorted({n for c in COMPARISONS for n in (c["num"], c["den"])})
results = {n: load_result(n) for n in needed}
available = [r for r in results.values() if r]
if not available:
    sys.exit(f"no bethe_bloch_<name>.json found in {args.bb_dir}")

mass_values = {r["mass"] for r in available}
range_values = {(r["p_min"], r["p_max"]) for r in available}
if len(mass_values) > 1 or len(range_values) > 1:
    sys.exit("the JSON files use different masses or momentum ranges")

p_min, p_max = next(iter(range_values))
p_grid = np.geomspace(p_min, p_max, N_GRID)      # log-spaced, matches SetLogx()

toys = {}
for i, name in enumerate(SAMPLE_ORDER):
    if results.get(name):
        toys[name] = draw_toys(results[name], p_grid, SEED + i, name)

for cfg in COMPARISONS:
    missing = [n for n in (cfg["num"], cfg["den"]) if not results.get(n)]
    if missing:
        print(f"Skipping {cfg['tag']}: no bethe_bloch_<name>.json for {missing} in {args.bb_dir}")
        continue
    compare(cfg, results, toys, p_grid, p_min, p_max)