"""dE/dx of the K_S pions in data and MC, split by the opening angle of the two
daughters, before and after the K_S Bethe-Bloch correction.

The correction multiplies the dE/dx of each MC pion by

    w(p) = BB_data(p) / BB_MC(p),

evaluated at the pion's own momentum. BB_data and BB_MC are the central Bethe-Bloch
parametrisations of the K_S pions in data and in MC selected like the data, read from

    <ks-dir>/bethe_bloch_data.json
    <ks-dir>/bethe_bloch_mc.json

For raw and corrected MC against data, in every panel, the legend shows
  chi2/ndf : two-sample chi^2 of the histograms of unweighted counts (totals of the
             two samples taken into account), divided by ndf = non-empty bins - 1
  D        : Kolmogorov-Smirnov distance, the maximum difference between the empirical
             cumulative distributions, computed unbinned
both on the candidates with dE/dx inside [DEDX_LO, DEDX_HI). All numbers are also
written to summary.txt.

Usage
  python corrections_byangle.py --ks-dir KS_BB_DIR [--outdir OUT_DIR]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import uproot
import awkward as ak
import ROOT

ROOT.gROOT.SetBatch(True)

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ks-dir", required=True,
                    help="bethe.py output directory of the K_S pions (data and MC)")
parser.add_argument("--outdir", default="dedx_ks_by_pair_angle", help="output directory")
parser.add_argument("--dedx-corrected", action="store_true",
                    help="MC: use the dE/dx corrected for the sample length; --ks-dir must come from "
                         "fits made with --dedx-corrected")
args = parser.parse_args()

OUTPUT_DIR = args.outdir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
DATA_PATH = "/eos/user/s/sjamoldi/k_short/data/data.root"
MC_PATH = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
TREE_NAME = "events"

KS_DATA_JSON = "bethe_bloch_data.json"
# The data cannot be truth-matched, so the MC is not either
MC_REQUIRE_TRUTH_PION = False
KS_MC_JSON = "bethe_bloch_mc_truth.json" if MC_REQUIRE_TRUTH_PION else "bethe_bloch_mc.json"
PARAMETER_ORDER = ["P2", "P3", "P4", "P5"]

# K_S selection (keep identical to the K_S dynamic fit)
KS_LXY_MAX, KS_VZ_MAX, KS_QT_MIN = 30.0, 100.0, 0.11

# Momentum bins of the track whose dE/dx is drawn; 1 GeV steps from 5 to 10 GeV
P_EDGES = np.arange(5.0, 10.0 + 0.5, 1.0)

# Pairs are split at this cos(theta) between the two daughters of the K_S
COS_SPLIT = 0.996

# Direction branches of the two daughters. None = auto-detect
# (ks_trk{k}_px/py/pz, else ks_trk{k}_theta/phi). Otherwise e.g.
# {1: ("ks_trk1_px", "ks_trk1_py", "ks_trk1_pz"), 2: (...)}
DIRECTION_BRANCHES = None

N_HIST_BINS = 40
DEDX_LO, DEDX_HI = 0.8, 2.0

pink_flora = ROOT.TColor.GetColor(211, 41, 104)
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla = ROOT.TColor.GetColor(80, 173, 73)
orange_stella = ROOT.TColor.GetColor(3, 171, 197)


# --------------------------------------------------------------------------
# K_S Bethe-Bloch parametrisations, read from the JSON files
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
    if s["p_min"] > P_EDGES[0] or s["p_max"] < P_EDGES[-1]:
        print(f"  WARNING: the fitted range does not cover {P_EDGES[0]}-{P_EDGES[-1]} GeV; "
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
    """Per-candidate factor BB(data) / BB(MC) at the track's own momentum."""
    return (bethe_bloch_np(p, ks_data["mass"], *ks_data["vals"])
            / bethe_bloch_np(p, ks_mc["mass"], *ks_mc["vals"]))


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


# --------------------------------------------------------------------------
# Direction branches
# --------------------------------------------------------------------------
def find_direction_branches():
    if DIRECTION_BRANCHES is not None:
        return DIRECTION_BRANCHES
    first_file = sorted(glob.glob(MC_PATH))[0]
    with uproot.open(f"{first_file}:{TREE_NAME}") as t:
        keys = set(t.keys())
    out = {}
    for k in (1, 2):
        xyz = tuple(f"ks_trk{k}_{s}" for s in ("px", "py", "pz"))
        cth = tuple(f"ks_trk{k}_{s}" for s in ("costheta", "phi"))
        ang = tuple(f"ks_trk{k}_{s}" for s in ("theta", "phi"))
        if all(b in keys for b in xyz):
            out[k] = xyz
        elif all(b in keys for b in cth):
            out[k] = cth
        elif all(b in keys for b in ang):
            out[k] = ang
        else:
            avail = sorted(b for b in keys if b.startswith("ks_trk"))
            raise SystemExit("No direction branches found for the K_S daughters. "
                             "Set DIRECTION_BRANCHES. Available ks_trk branches:\n  " + "\n  ".join(avail))
    return out


def unit_vector(a, br):
    if len(br) == 3:
        x, y, z = a[br[0]], a[br[1]], a[br[2]]
    elif br[0].endswith("costheta"):
        cth, ph = a[br[0]], a[br[1]]
        sth = np.sqrt(np.maximum(0.0, 1.0 - cth * cth))
        x, y, z = sth * np.cos(ph), sth * np.sin(ph), cth
    else:
        th, ph = a[br[0]], a[br[1]]
        x, y, z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    n = np.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


# --------------------------------------------------------------------------
# Loader: both daughters pooled, each track keeps the pair cos(theta) of its K_S
# --------------------------------------------------------------------------
def load_ks_pions(path, is_mc, dirs):
    dedx = "dEdx_wires_valueCorr" if is_mc and args.dedx_corrected else "dEdx_wires_value"
    branches = ["ks_trk1_p", "ks_trk2_p", f"ks_trk1_{dedx}", f"ks_trk2_{dedx}",
                "ks_vx", "ks_vy", "ks_vz", "ks_qt"]
    branches += list(dirs[1]) + list(dirs[2])
    use_truth = is_mc and MC_REQUIRE_TRUTH_PION
    if use_truth:
        branches += ["ks_trk1_truePdg", "ks_trk2_truePdg"]
    a = uproot.concatenate(f"{path}:{TREE_NAME}", branches, library="ak")

    u1 = unit_vector(a, dirs[1])
    u2 = unit_vector(a, dirs[2])
    cos_pair = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2]

    radius = np.sqrt(a["ks_vx"] ** 2 + a["ks_vy"] ** 2)
    cand = ((radius < KS_LXY_MAX) & (abs(a["ks_vz"]) < KS_VZ_MAX)
            & (a["ks_qt"] > KS_QT_MIN) & np.isfinite(cos_pair))

    p_all, d_all, c_all = [], [], []
    for k in (1, 2):
        # selection on the track that is drawn; the partner is only used for the angle
        sel = cand & (a[f"ks_trk{k}_{dedx}"] > 0)
        if use_truth:
            sel = sel & (abs(a[f"ks_trk{k}_truePdg"]) == 211)
        p_all.append(ak.to_numpy(ak.flatten(a[f"ks_trk{k}_p"][sel], axis=None)).astype(np.float64))
        d_all.append(ak.to_numpy(ak.flatten(a[f"ks_trk{k}_{dedx}"][sel], axis=None)).astype(np.float64))
        c_all.append(ak.to_numpy(ak.flatten(cos_pair[sel], axis=None)).astype(np.float64))
    return np.concatenate(p_all), np.concatenate(d_all), np.concatenate(c_all)


dirs = find_direction_branches()
print(f"Daughter directions from {dirs}")

p_data, dedx_data, cos_data = load_ks_pions(DATA_PATH, False, dirs)
p_mc, dedx_mc_raw, cos_mc = load_ks_pions(MC_PATH, True, dirs)
dedx_mc_corr = dedx_mc_raw * bb_weight(p_mc)
print(f"K_S pions: {len(p_data)} in data, {len(p_mc)} in MC")

CLASSES = {
    "below": (lambda c: c < COS_SPLIT, f"cos#theta < {COS_SPLIT}  (larger opening angle)"),
    "above": (lambda c: c >= COS_SPLIT, f"cos#theta #geq {COS_SPLIT}  (smaller opening angle)"),
}


def make_hist(name, values, color):
    h = ROOT.TH1F(name, "", N_HIST_BINS, DEDX_LO, DEDX_HI)
    h.Sumw2()
    if len(values) > 0:
        h.FillN(len(values), np.ascontiguousarray(values), np.ones(len(values)))
    if h.Integral() > 0:
        h.Scale(1.0 / h.Integral())
    h.SetLineColor(color)
    h.SetLineWidth(2)
    h.SetMarkerColor(color)
    h.SetStats(0)
    return h


def compute_stats(vals_data, vals_raw, vals_corr):
    """chi2, ndf and KS distance of raw and corrected MC against data, on the
    candidates inside the dE/dx window."""
    d, r, c = in_window(vals_data), in_window(vals_raw), in_window(vals_corr)
    rng_h = (DEDX_LO, DEDX_HI)
    n_d, _ = np.histogram(d, bins=N_HIST_BINS, range=rng_h)
    n_r, _ = np.histogram(r, bins=N_HIST_BINS, range=rng_h)
    n_c, _ = np.histogram(c, bins=N_HIST_BINS, range=rng_h)
    chi2_raw, ndf_raw = chi2_two_sample(n_d, n_r)
    chi2_corr, ndf_corr = chi2_two_sample(n_d, n_c)
    return {"chi2_raw": chi2_raw, "ndf_raw": ndf_raw, "chi2_corr": chi2_corr, "ndf_corr": ndf_corr,
            "ks_raw": ks_distance(d, r), "ks_corr": ks_distance(d, c)}


def draw_panel(top, bot, tag, vals_data, vals_raw, vals_corr, p_low, p_high, class_label, keep):
    st = compute_stats(vals_data, vals_raw, vals_corr)
    print(f"        raw       : chi2/ndf = {st['chi2_raw'] / st['ndf_raw']:.2f} "
          f"(chi2 = {st['chi2_raw']:.1f}, ndf = {st['ndf_raw']}), KS D = {st['ks_raw']:.4f}")
    print(f"        corrected : chi2/ndf = {st['chi2_corr'] / st['ndf_corr']:.2f} "
          f"(chi2 = {st['chi2_corr']:.1f}, ndf = {st['ndf_corr']}), KS D = {st['ks_corr']:.4f}")

    h_data = make_hist(f"h_data_{tag}", vals_data, ROOT.kBlack)
    h_raw = make_hist(f"h_raw_{tag}", vals_raw, green_layla)
    h_corr = make_hist(f"h_corr_{tag}", vals_corr, pink_flora)

    h_ratio = h_corr.Clone(f"h_ratio_{tag}")
    h_ratio.Divide(h_data)
    h_ratio.SetLineColor(purple_tecna)
    h_ratio.SetMarkerColor(purple_tecna)
    h_ratio.SetMarkerStyle(20)
    h_wrong = h_raw.Clone(f"h_wrong_{tag}")
    h_wrong.Divide(h_data)
    h_wrong.SetLineColor(orange_stella)
    h_wrong.SetMarkerColor(orange_stella)
    h_wrong.SetMarkerStyle(20)
    for h in (h_ratio, h_wrong):
        h.SetStats(0)

    top.cd()
    h_max = max(h_data.GetMaximum(), h_raw.GetMaximum(), h_corr.GetMaximum())
    h_data.SetMaximum(1.5 * h_max)
    h_data.SetTitle(f"{class_label}, p = {p_low:.0f}-{p_high:.0f} GeV;;Normalised entries")
    h_data.GetXaxis().SetLabelSize(0)
    h_data.SetMarkerStyle(20)
    h_data.Draw("PE")
    h_raw.Draw("HIST SAME")
    h_corr.Draw("HIST SAME")

    leg = ROOT.TLegend(0.14, 0.68, 0.90, 0.90)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.035)
    leg.AddEntry(h_data, f"Data (N = {len(vals_data)})", "PE")
    leg.AddEntry(h_raw, f"MC: #chi^{{2}}/ndf = "
                        f"{st['chi2_raw'] / st['ndf_raw']:.2f}, D = {st['ks_raw']:.3f}", "L")
    leg.AddEntry(h_corr, f"MC, corrected: #chi^{{2}}/ndf = "
                         f"{st['chi2_corr'] / st['ndf_corr']:.2f}, D = {st['ks_corr']:.3f}", "L")
    leg.Draw()

    bot.cd()
    h_ratio.SetTitle(";dE/dx (wires);MC / Data")
    h_ratio.GetYaxis().SetRangeUser(0.5, 1.5)
    h_ratio.GetYaxis().SetNdivisions(5)
    h_ratio.GetYaxis().SetTitleSize(0.09)
    h_ratio.GetYaxis().SetLabelSize(0.09)
    h_ratio.GetYaxis().SetTitleOffset(0.55)
    h_ratio.GetXaxis().SetTitleSize(0.09)
    h_ratio.GetXaxis().SetLabelSize(0.09)
    h_ratio.GetXaxis().SetTitleOffset(1.2)
    h_ratio.Draw("PE")
    h_wrong.Draw("PE SAME")
    one = ROOT.TLine(DEDX_LO, 1.0, DEDX_HI, 1.0)
    one.SetLineStyle(2)
    one.Draw("SAME")
    keep += [h_data, h_raw, h_corr, h_ratio, h_wrong, leg, one]
    return st


# --------------------------------------------------------------------------
# Loop over the momentum bins: one canvas per bin, the two angle classes side by side
# --------------------------------------------------------------------------
summary_rows = []
for i in range(len(P_EDGES) - 1):
    p_low, p_high = P_EDGES[i], P_EDGES[i + 1]
    m_data = (p_data >= p_low) & (p_data < p_high)
    m_mc = (p_mc >= p_low) & (p_mc < p_high)

    canvas = ROOT.TCanvas(f"c_{i}", " ", 1500, 800)
    pads = {}
    for col, name in enumerate(CLASSES):
        x0, x1 = 0.5 * col, 0.5 * (col + 1)
        top = ROOT.TPad(f"top_{i}_{name}", "", x0, 0.3, x1, 1.0)
        bot = ROOT.TPad(f"bot_{i}_{name}", "", x0, 0.0, x1, 0.3)
        top.SetBottomMargin(0.02)
        top.SetLeftMargin(0.12)
        bot.SetTopMargin(0.02)
        bot.SetBottomMargin(0.35)
        bot.SetLeftMargin(0.12)
        top.Draw()
        bot.Draw()
        pads[name] = (top, bot)

    keep = []
    print(f"--> momentum bin [{p_low:.0f}, {p_high:.0f}) GeV")
    for name, (select, label) in CLASSES.items():
        sd = m_data & select(cos_data)
        sm = m_mc & select(cos_mc)
        n_d, n_m = int(sd.sum()), int(sm.sum())
        print(f"    {name:5s}: data N = {n_d}, MC N = {n_m}, "
              f"mean dE/dx data = {dedx_data[sd].mean() if n_d else float('nan'):.4f}, "
              f"MC raw = {dedx_mc_raw[sm].mean() if n_m else float('nan'):.4f}")
        if n_d == 0 or n_m == 0:
            print("    skipping panel: empty sample")
            continue
        st = draw_panel(*pads[name], f"{i}_{name}", dedx_data[sd], dedx_mc_raw[sm], dedx_mc_corr[sm],
                        p_low, p_high, label, keep)
        summary_rows.append((name, p_low, p_high, n_d, n_m, st))

    canvas.SaveAs(os.path.join(OUTPUT_DIR, f"dedx_pair_angle_{p_low:.0f}_{p_high:.0f}.pdf"))
    canvas.Close()

with open(os.path.join(OUTPUT_DIR, "summary.txt"), "w") as f:
    f.write(f"# cos(theta) split = {COS_SPLIT}; candidates with dE/dx in "
            f"[{DEDX_LO}, {DEDX_HI}); {N_HIST_BINS} histogram bins\n")
    f.write("# class p_low p_high n_data n_mc chi2_raw ndf_raw chi2_corr ndf_corr ks_raw ks_corr\n")
    for name, p_low, p_high, n_d, n_m, st in summary_rows:
        f.write(f"{name} {p_low:.1f} {p_high:.1f} {n_d} {n_m} {st['chi2_raw']:.3f} {st['ndf_raw']} "
                f"{st['chi2_corr']:.3f} {st['ndf_corr']} {st['ks_raw']:.5f} {st['ks_corr']:.5f}\n")

print(f"\nDone. Plots and summary.txt saved in: '{OUTPUT_DIR}/'")