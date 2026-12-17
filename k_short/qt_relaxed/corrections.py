"""Data / MC comparison of the K_S pion dE/dx (wires) distributions in momentum
bins, before and after the K_S Bethe-Bloch correction. This is the K_S analogue of
correction.py: the correction is applied to the pions of the same K_S sample it
was derived on, which tests how well it describes the dE/dx distributions, and not
only the fitted peak positions.

Every MC pion has its dE/dx multiplied by

    w(p) = BB_data(p) / BB_MC(p),

evaluated at the pion's own momentum, where BB_data and BB_MC are the Bethe-Bloch
parametrisations of the K_S pions in data and in MC selected like the data. Both are read
(central values) from the JSON files written by bethe.py:

    <ks-dir>/bethe_bloch_data.json        K_S, data
    <ks-dir>/bethe_bloch_mc.json          K_S, MC without truth matching

K_S selection (the one of the K_S dE/dx fits)
  Lxy = sqrt(vx^2 + vy^2) < KS_LXY_MAX, |vz| < KS_VZ_MAX, qT > KS_QT_MIN;
  both daughters pooled, dE/dx > 0. The same in MC; with MC_REQUIRE_TRUTH_PION,
  |pdg| == 211 as well.

In every momentum bin the normalised dE/dx distributions of data, raw MC and
corrected MC are drawn, with the MC/data ratios underneath. For raw and corrected
MC against data, two numbers are computed on the candidates with dE/dx inside
[DEDX_LO, DEDX_HI), the window of the plot:
  chi2/ndf : two-sample chi^2 of the histograms of unweighted counts, with the
             totals of the two samples taken into account, divided by the ndf
             (non-empty bins - 1); shown as a single number, chi2 and ndf are
             also written separately to summary.txt
  D        : the Kolmogorov-Smirnov distance, the maximum difference between the
             empirical cumulative distributions, computed unbinned
Both are shown in the legend and written to summary.txt.

Three momentum binnings are run in one go, each in its own subdirectory:
  1_20GeV_fine   : 1-2 GeV in 0.5 GeV bins, then 2-20 GeV in 1 GeV bins
  10_15_20GeV    : [10, 15) and [15, 20) GeV
  8_20GeV_step3  : 8-20 GeV in 3 GeV bins

Usage
  python corrections.py --ks-dir KS_BB_DIR --outdir OUT_DIR
"""
import argparse
import json
import os
import sys

import numpy as np
import uproot
import awkward as ak
import ROOT

ROOT.gROOT.SetBatch(True)

# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ks-dir", required=True,
                    help="bethe.py output directory of the K_S pions (data and MC)")
parser.add_argument("--outdir", required=True, help="output directory (free choice)")
parser.add_argument("--data-path", default="/eos/user/s/sjamoldi/k_short/data/data.root")
parser.add_argument("--mc-path", default="/eos/user/s/sjamoldi/k_short/mc/*/mc.root")
parser.add_argument("--dedx-corrected", action="store_true",
                    help="MC: use the dE/dx corrected for the sample length; --ks-dir must come from "
                         "fits made with --dedx-corrected")
args = parser.parse_args()

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
TREE_NAME = "events"
KS_DATA_JSON = "bethe_bloch_data.json"
# The data cannot be truth-matched, so the MC is not either
MC_REQUIRE_TRUTH_PION = False
KS_MC_JSON = "bethe_bloch_mc_truth.json" if MC_REQUIRE_TRUTH_PION else "bethe_bloch_mc.json"
PARAMETER_ORDER = ["P2", "P3", "P4", "P5"]

# K_S selection (keep identical to the K_S dynamic fit)
KS_LXY_MAX, KS_VZ_MAX, KS_QT_MIN = 30.0, 100.0, 0.05

P_CORR_MIN, P_CORR_MAX = 1.0, 20.0     # momentum range of the correction

SCHEMES = {
    "1_20GeV_fine": np.round(np.concatenate([np.arange(1.0, 2.0, 0.5),
                                             np.arange(2.0, 20.0 + 0.5, 1.0)]), 2),
    "10_15_20GeV": np.array([10.0, 15.0, 20.0]),
    "8_20GeV_step3": np.arange(8.0, 20.0 + 1.5, 3.0),
}

N_HIST_BINS = 40
DEDX_LO, DEDX_HI = 0.8, 2.0

pink_flora = ROOT.TColor.GetColor(211, 41, 104)
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla = ROOT.TColor.GetColor(80, 173, 73)
orange_stella = ROOT.TColor.GetColor(3, 171, 197)

os.makedirs(args.outdir, exist_ok=True)


# --------------------------------------------------------------------------
# K_S Bethe-Bloch parametrisations
# --------------------------------------------------------------------------
def load_bethe(path):
    if not os.path.exists(path):
        sys.exit(f"missing {path}")
    with open(path) as f:
        r = json.load(f)
    if r["parameter_order"] != PARAMETER_ORDER:
        sys.exit(f"{path}: parameter order {r['parameter_order']} is not {PARAMETER_ORDER}")
    s = r["settings"]
    print(f"Read {path}: P = {[round(r['parameters'][n]['value'], 5) for n in PARAMETER_ORDER]}, "
          f"fitted range {s['p_min']}-{s['p_max']} GeV")
    if s["p_min"] > P_CORR_MIN or s["p_max"] < P_CORR_MAX:
        print(f"  WARNING: the fitted range does not cover {P_CORR_MIN}-{P_CORR_MAX} GeV; "
              f"the correction is extrapolated there")
    return {"vals": np.array([r["parameters"][n]["value"] for n in PARAMETER_ORDER]),
            "mass": s["mass_GeV"], "dedx_corrected": s.get("dedx_corrected", False)}


def bethe_bloch_np(p, mass, P2, P3, P4, P5):
    beta = p / np.sqrt(p * p + mass * mass)
    betagamma = p / mass
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


ks_data = load_bethe(os.path.join(args.ks_dir, KS_DATA_JSON))
ks_mc = load_bethe(os.path.join(args.ks_dir, KS_MC_JSON))
if ks_mc["dedx_corrected"] != args.dedx_corrected:
    sys.exit("--dedx-corrected does not match the MC fits in --ks-dir")
if abs(ks_data["mass"] - ks_mc["mass"]) > 1e-12:
    sys.exit("the K_S data and MC parametrisations use different masses")


def bb_weight(p):
    """Per-candidate factor: BB(K_S data) / BB(K_S MC) at the candidate's momentum."""
    return (bethe_bloch_np(p, ks_data["mass"], *ks_data["vals"])
            / bethe_bloch_np(p, ks_mc["mass"], *ks_mc["vals"]))


# --------------------------------------------------------------------------
# K_S selection
# --------------------------------------------------------------------------
def load_ks_pions(path, is_mc):
    """Momentum and dE/dx of the selected K_S daughters, both pooled: Lxy, |vz| and qT
    cuts on the K_S candidate, dE/dx > 0 (and |pdg| == 211 in MC if
    MC_REQUIRE_TRUTH_PION)."""
    dedx = "dEdx_wires_valueCorr" if is_mc and args.dedx_corrected else "dEdx_wires_value"
    branches = ["ks_trk1_p", "ks_trk2_p", f"ks_trk1_{dedx}", f"ks_trk2_{dedx}",
                "ks_vx", "ks_vy", "ks_vz", "ks_qt"]
    use_truth = is_mc and MC_REQUIRE_TRUTH_PION
    if use_truth:
        branches += ["ks_trk1_truePdg", "ks_trk2_truePdg"]
    a = uproot.concatenate(f"{path}:{TREE_NAME}", branches, library="ak")

    radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
    cand_sel = (radius < KS_LXY_MAX) & (abs(a["ks_vz"]) < KS_VZ_MAX) & (a["ks_qt"] > KS_QT_MIN)

    p_all, d_all = [], []
    for k in (1, 2):
        sel = cand_sel & (a[f"ks_trk{k}_{dedx}"] > 0)
        if use_truth:
            sel = sel & (abs(a[f"ks_trk{k}_truePdg"]) == 211)
        p_all.append(ak.to_numpy(ak.flatten(a[f"ks_trk{k}_p"][sel], axis=None)).astype(np.float64))
        d_all.append(ak.to_numpy(ak.flatten(a[f"ks_trk{k}_{dedx}"][sel],
                                            axis=None)).astype(np.float64))
    p = np.concatenate(p_all)
    d = np.concatenate(d_all)
    print(f"{path}: {len(p)} selected K_S pions")
    return p, d


p_data, dedx_data = load_ks_pions(args.data_path, is_mc=False)
p_mc, dedx_mc_raw = load_ks_pions(args.mc_path, is_mc=True)
dedx_mc_corr = dedx_mc_raw * bb_weight(p_mc)


# --------------------------------------------------------------------------
# Figures of merit
# --------------------------------------------------------------------------
def chi2_two_sample(n, m):
    """Chi^2 of two histograms of unweighted counts with different totals:
    sum_i (sqrt(M/N) n_i - sqrt(N/M) m_i)^2 / (n_i + m_i) over the bins with
    n_i + m_i > 0, ndf = (number of such bins) - 1."""
    n = np.asarray(n, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    N, M = n.sum(), m.sum()
    used = (n + m) > 0
    chi2 = np.sum((np.sqrt(M / N) * n[used] - np.sqrt(N / M) * m[used]) ** 2 / (n[used] + m[used]))
    return float(chi2), int(used.sum() - 1)


def ks_distance(a, b):
    """Maximum difference between the empirical cumulative distributions of a and b."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def in_window(v):
    return v[(v >= DEDX_LO) & (v < DEDX_HI)]


def make_hist(name, values, lo, hi, nbins, color):
    h = ROOT.TH1F(name, "", nbins, lo, hi)
    h.Sumw2()  # keep proper errors after the unit-area scaling
    if len(values) > 0:
        h.FillN(len(values), np.ascontiguousarray(values), np.ones(len(values)))
    if h.Integral() > 0:
        h.Scale(1.0 / h.Integral())
    h.SetLineColor(color)
    h.SetLineWidth(2)
    h.SetMarkerColor(color)
    return h


# --------------------------------------------------------------------------
# One binning scheme
# --------------------------------------------------------------------------
def run_scheme(scheme_name, p_edges):
    outdir = os.path.join(args.outdir, scheme_name)
    os.makedirs(outdir, exist_ok=True)
    rows = []
    print(f"\n=== {scheme_name}: edges {p_edges.tolist()} ===")

    for i in range(len(p_edges) - 1):
        p_low, p_high = p_edges[i], p_edges[i + 1]
        bin_str = f"{p_low:.1f}_{p_high:.1f}"
        print(f"--> momentum bin [{p_low:.1f}, {p_high:.1f})")

        m_data = (p_data >= p_low) & (p_data < p_high)
        m_mc = (p_mc >= p_low) & (p_mc < p_high)
        vals_data = in_window(dedx_data[m_data])
        vals_mc_raw = in_window(dedx_mc_raw[m_mc])
        vals_mc_corr = in_window(dedx_mc_corr[m_mc])

        if len(vals_data) == 0 or len(vals_mc_raw) == 0 or len(vals_mc_corr) == 0:
            print(f"    skipping bin {bin_str}: empty data or MC selection in the dE/dx window")
            continue

        # chi^2 on the unweighted counts of the plotted histograms, KS on the unbinned values
        rng_h = (DEDX_LO, DEDX_HI)
        n_data, _ = np.histogram(vals_data, bins=N_HIST_BINS, range=rng_h)
        n_raw, _ = np.histogram(vals_mc_raw, bins=N_HIST_BINS, range=rng_h)
        n_corr, _ = np.histogram(vals_mc_corr, bins=N_HIST_BINS, range=rng_h)
        chi2_raw, ndf_raw = chi2_two_sample(n_data, n_raw)
        chi2_corr, ndf_corr = chi2_two_sample(n_data, n_corr)
        ks_raw = ks_distance(vals_data, vals_mc_raw)
        ks_corr = ks_distance(vals_data, vals_mc_corr)
        print(f"    data = {len(vals_data)}, MC = {len(vals_mc_raw)}")
        print(f"    raw       : chi2/ndf = {chi2_raw / ndf_raw:.2f} (chi2 = {chi2_raw:.1f}, "
              f"ndf = {ndf_raw}), KS D = {ks_raw:.4f}")
        print(f"    corrected : chi2/ndf = {chi2_corr / ndf_corr:.2f} (chi2 = {chi2_corr:.1f}, "
              f"ndf = {ndf_corr}), KS D = {ks_corr:.4f}")
        rows.append((p_low, p_high, len(vals_data), len(vals_mc_raw),
                     chi2_raw, ndf_raw, chi2_corr, ndf_corr, ks_raw, ks_corr))

        h_data = make_hist(f"h_data_{scheme_name}_{i}", vals_data, DEDX_LO, DEDX_HI,
                           N_HIST_BINS, ROOT.kBlack)
        h_mc_raw = make_hist(f"h_mc_raw_{scheme_name}_{i}", vals_mc_raw, DEDX_LO, DEDX_HI,
                             N_HIST_BINS, green_layla)
        h_mc_corr = make_hist(f"h_mc_corr_{scheme_name}_{i}", vals_mc_corr, DEDX_LO, DEDX_HI,
                              N_HIST_BINS, pink_flora)

        h_ratio = h_mc_corr.Clone(f"h_ratio_{scheme_name}_{i}")
        h_ratio.Divide(h_data)
        h_ratio.SetLineColor(purple_tecna)
        h_ratio.SetMarkerColor(purple_tecna)
        h_ratio.SetMarkerStyle(20)
        h_ratio.SetStats(0)

        h_wrong = h_mc_raw.Clone(f"h_wrong_{scheme_name}_{i}")
        h_wrong.Divide(h_data)
        h_wrong.SetLineColor(orange_stella)
        h_wrong.SetMarkerColor(orange_stella)
        h_wrong.SetMarkerStyle(20)
        h_wrong.SetStats(0)

        canvas = ROOT.TCanvas(f"c_{scheme_name}_{i}", " ", 900, 800)
        pad1 = ROOT.TPad(f"pad1_{scheme_name}_{i}", "pad1", 0, 0.3, 1, 1.0)
        pad2 = ROOT.TPad(f"pad2_{scheme_name}_{i}", "pad2", 0, 0.0, 1, 0.3)
        pad1.SetBottomMargin(0.02)
        pad1.SetLeftMargin(0.12)
        pad2.SetTopMargin(0.02)
        pad2.SetBottomMargin(0.35)
        pad2.SetLeftMargin(0.12)
        pad1.Draw()
        pad2.Draw()

        pad1.cd()
        h_max = max(h_data.GetMaximum(), h_mc_raw.GetMaximum(), h_mc_corr.GetMaximum())
        h_data.SetMaximum(1.4 * h_max)
        h_data.SetTitle(f" ;;Normalised entries   [p = {p_low:.1f}-{p_high:.1f} GeV, "
                        f"K_{{S}} #rightarrow #pi^{{+}}#pi^{{-}}]")
        h_data.GetXaxis().SetLabelSize(0)
        h_data.SetMarkerStyle(20)
        h_data.SetStats(0)
        h_mc_raw.SetStats(0)
        h_mc_corr.SetStats(0)
        h_data.Draw("PE")
        h_mc_raw.Draw("HIST SAME")
        h_mc_corr.Draw("HIST SAME")

        leg = ROOT.TLegend(0.42, 0.62, 0.90, 0.88)
        leg.SetBorderSize(0)
        leg.SetFillStyle(0)
        leg.SetTextSize(0.033)
        leg.AddEntry(h_data, "Data", "PE")
        leg.AddEntry(h_mc_raw, f"MC (raw): #chi^{{2}}/ndf = {chi2_raw / ndf_raw:.2f}, "
                               f"D = {ks_raw:.3f}", "L")
        leg.AddEntry(h_mc_corr, f"MC (K_{{S}} correction): #chi^{{2}}/ndf = "
                                f"{chi2_corr / ndf_corr:.2f}, D = {ks_corr:.3f}", "L")
        leg.Draw()

        pad2.cd()
        h_ratio.SetTitle(";dE/dx (wires); MC/Data")
        h_ratio.GetYaxis().SetRangeUser(0.5, 1.5)
        h_ratio.GetYaxis().SetNdivisions(5)
        h_ratio.GetYaxis().SetTitleSize(0.09)
        h_ratio.GetXaxis().SetLabelSize(0.09)
        h_ratio.GetXaxis().SetTitleSize(0.09)
        h_ratio.GetYaxis().SetLabelSize(0.09)
        h_ratio.GetYaxis().SetTitleOffset(0.55)
        h_ratio.GetXaxis().SetTitleOffset(1.2)
        h_ratio.Draw("PE")
        h_wrong.Draw("PE SAME")

        leg_ratio = ROOT.TLegend(0.60, 0.78, 0.75, 0.95)
        leg_ratio.SetBorderSize(0)
        leg_ratio.SetFillStyle(0)
        leg_ratio.SetTextSize(0.07)
        leg_ratio.AddEntry(h_ratio, "MC (corrected)/Data", "PE")
        leg_ratio.AddEntry(h_wrong, "MC (raw)/Data", "PE")
        leg_ratio.Draw()

        one_line = ROOT.TLine(DEDX_LO, 1.0, DEDX_HI, 1.0)
        one_line.SetLineColor(ROOT.kBlack)
        one_line.SetLineStyle(2)
        one_line.Draw("SAME")

        canvas.SaveAs(os.path.join(outdir, f"dedx_dist_{bin_str}.pdf"))
        canvas.Close()

    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(f"# K_S selection: Lxy < {KS_LXY_MAX}, |vz| < {KS_VZ_MAX}, qT > {KS_QT_MIN}; "
                f"candidates with dE/dx in [{DEDX_LO}, {DEDX_HI}); {N_HIST_BINS} histogram bins\n")
        f.write("# p_low p_high n_data n_mc chi2_raw ndf_raw chi2_corr ndf_corr "
                "ks_raw ks_corr\n")
        for r in rows:
            f.write(f"{r[0]:.2f} {r[1]:.2f} {r[2]} {r[3]} {r[4]:.3f} {r[5]} "
                    f"{r[6]:.3f} {r[7]} {r[8]:.5f} {r[9]:.5f}\n")
    print(f"Plots and summary.txt saved in '{outdir}/'")


for scheme_name, edges in SCHEMES.items():
    run_scheme(scheme_name, edges)

print(f"\nDone. Output in '{args.outdir}/'")