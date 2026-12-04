import os
import numpy as np
import uproot
import awkward as ak
from scipy import stats
import ROOT

ROOT.gROOT.SetBatch(True)

MASS_GEV = 0.13957
OUTPUT_DIR = "dedx_dist_3prong_ks_correction"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
DATA_PATH = "/eos/user/s/sjamoldi/new/data_try1.root"
MC_PATH = "/eos/user/s/sjamoldi/new/mc_try1.root"
TREE_NAME = "events"

# m_ll cuts on the higher- and lower-chi2 pair (same as the 3-prong dynamic fit)
CUT_HIGH_CHI2, CUT_LOW_CHI2 = 0.139, 0.142

# Truth matching exists in MC only. Set to False to apply the same selection as data.
MC_REQUIRE_TRUTH_PION = True

# Momentum bins (GeV). Several bins are useful to show that the improvement is not
# specific to one of them; a single bin is obtained with e.g. [16.0, 18.0].
P_EDGES = np.array([17.0, 18.0])

N_HIST_BINS = 40
DEDX_LO, DEDX_HI = 0.8, 2.0

# Bootstrap replicas for the uncertainty on the improvement in the KS statistic
N_BOOT = 200

pink_flora = ROOT.TColor.GetColor(211, 41, 104)
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla = ROOT.TColor.GetColor(80, 173, 73)
orange_stella = ROOT.TColor.GetColor(3, 171, 197)

# --------------------------------------------------------------------------
# Bethe-Bloch parameters (P2..P5) from the K_S fits: the correction is derived
# on K_S pions and applied unchanged to the 3-prong pions
# --------------------------------------------------------------------------
mc_params = np.array([1.85497, 0.36440, 1.96573, 0.35489])    # K_S pions, truth-matched MC
data_params = np.array([1.86416, 0.36027, 1.76784, 0.35364])  # K_S pions, data


def bethe_bloch_np(p, P2, P3, P4, P5):
    m = MASS_GEV
    beta = p / np.sqrt(p * p + m * m)
    betagamma = p / m
    return (1 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / betagamma) ** P5))


def bb_weight(p):
    """Per-candidate weight: BB(data) / BB(MC) at the candidate's own momentum."""
    return bethe_bloch_np(p, *data_params) / bethe_bloch_np(p, *mc_params)


# --------------------------------------------------------------------------
# 3-prong selection
# --------------------------------------------------------------------------
def veto_mask(a):
    """Per-event mask: exactly two opposite-sign converged pairs;
    m_ll(lower chi2) > CUT_LOW_CHI2 and m_ll(higher chi2) > CUT_HIGH_CHI2."""
    m = (a["tau3_pair_charge"] == 0) & (a["tau3_pair_converged"] == 1)
    n_sel = ak.to_numpy(ak.sum(m, axis=1))
    mee = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_mee"][m], np.float64), 2, axis=1, clip=True), np.nan))
    chi = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_chi2"][m], np.float64), 2, axis=1, clip=True), np.nan))
    first_low = chi[:, 0] <= chi[:, 1]          # ties: first pair is the lower one, as in C++
    mll_low = np.where(first_low, mee[:, 0], mee[:, 1])
    mll_high = np.where(first_low, mee[:, 1], mee[:, 0])
    return (n_sel == 2) & (mll_low > CUT_LOW_CHI2) & (mll_high > CUT_HIGH_CHI2)


def load_3prong_pions(path, is_mc):
    """Momentum and dE/dx of the selected 3-prong tracks. Event level: at least one track,
    two opposite-sign converged pairs, m_ll veto. Track level: dE/dx > 0 (and
    |pdg| == 211 in MC if MC_REQUIRE_TRUTH_PION)."""
    branches = ["pfcand3_p", "pfcand3_dEdx_wires_value",
                "tau3_pair_charge", "tau3_pair_converged", "tau3_pair_mee", "tau3_pair_chi2"]
    use_truth = is_mc and MC_REQUIRE_TRUTH_PION
    if use_truth:
        branches.append("pfcand3_mc_pdg")
    a = uproot.concatenate(f"{path}:{TREE_NAME}", branches, library="ak")

    ev_sel = ak.to_numpy(ak.num(a["pfcand3_p"], axis=1) > 0) & veto_mask(a)
    trk_sel = ev_sel & (a["pfcand3_dEdx_wires_value"] > 0)
    if use_truth:
        trk_sel = trk_sel & (abs(a["pfcand3_mc_pdg"]) == 211)

    p = ak.to_numpy(ak.flatten(a["pfcand3_p"][trk_sel], axis=None)).astype(np.float64)
    d = ak.to_numpy(ak.flatten(a["pfcand3_dEdx_wires_value"][trk_sel], axis=None)).astype(np.float64)
    print(f"{path}: {int(ev_sel.sum())}/{len(ev_sel)} events, {len(p)} selected tracks")
    return p, d


# --------------------------------------------------------------------------
# Fit-free comparison metrics (computed on the unbinned values inside the dE/dx window)
# --------------------------------------------------------------------------
def compare(a, b, lo=DEDX_LO, hi=DEDX_HI, nbins=N_HIST_BINS):
    """a = data, b = MC (raw or corrected). Returns the KS statistic and p-value, the
    Wasserstein distance (in dE/dx units) and the binned two-sample chi2 with its ndf.
    The chi2 accounts for the fluctuations of both samples:
    chi2 = sum (sqrt(Nb/Na) na - sqrt(Na/Nb) nb)^2 / (na + nb), ndf = (non-empty bins) - 1."""
    a = a[(a >= lo) & (a < hi)]
    b = b[(b >= lo) & (b < hi)]
    ks = stats.ks_2samp(a, b)
    wd = stats.wasserstein_distance(a, b)
    na, _ = np.histogram(a, bins=nbins, range=(lo, hi))
    nb, _ = np.histogram(b, bins=nbins, range=(lo, hi))
    Na, Nb = na.sum(), nb.sum()
    ok = (na + nb) > 0
    chi2 = np.sum((np.sqrt(Nb / Na) * na[ok] - np.sqrt(Na / Nb) * nb[ok]) ** 2 / (na[ok] + nb[ok]))
    return ks.statistic, ks.pvalue, wd, chi2, int(ok.sum()) - 1


def bootstrap_improvement(d_data, d_raw, d_corr, n_boot=N_BOOT, seed=1):
    """Mean and spread of D(data, raw) - D(data, corrected). The same data and MC
    resamples are used for both, so that their correlation is kept."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i_d = rng.integers(0, len(d_data), len(d_data))
        i_m = rng.integers(0, len(d_raw), len(d_raw))
        diffs.append(stats.ks_2samp(d_data[i_d], d_raw[i_m]).statistic
                     - stats.ks_2samp(d_data[i_d], d_corr[i_m]).statistic)
    return float(np.mean(diffs)), float(np.std(diffs))


def in_window(x):
    return x[(x >= DEDX_LO) & (x < DEDX_HI)]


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
# Load the samples
# --------------------------------------------------------------------------
p_data, dedx_data = load_3prong_pions(DATA_PATH, is_mc=False)
p_mc, dedx_mc_raw = load_3prong_pions(MC_PATH, is_mc=True)
dedx_mc_corr = dedx_mc_raw * bb_weight(p_mc)

summary_lines = []
header = (f"{'bin':>12s} {'N_data':>8s} {'N_MC':>8s} | {'D raw':>7s} {'D corr':>7s} | "
          f"{'W raw':>8s} {'W corr':>8s} | {'chi2/ndf raw':>13s} {'chi2/ndf corr':>14s} | "
          f"{'D_raw - D_corr (bootstrap)':>28s}")

# --------------------------------------------------------------------------
# Loop over momentum bins
# --------------------------------------------------------------------------
for i in range(len(P_EDGES) - 1):
    p_low, p_high = P_EDGES[i], P_EDGES[i + 1]
    bin_str = f"{p_low:.1f}_{p_high:.1f}"
    print(f"--> momentum bin [{p_low:.1f}, {p_high:.1f})")

    m_data = (p_data >= p_low) & (p_data < p_high)
    m_mc = (p_mc >= p_low) & (p_mc < p_high)
    vals_data = dedx_data[m_data]
    vals_mc_raw = dedx_mc_raw[m_mc]
    vals_mc_corr = dedx_mc_corr[m_mc]

    if len(vals_data) == 0 or len(vals_mc_corr) == 0:
        print(f"    skipping bin {bin_str}: empty data or corrected-MC selection")
        continue

    # ---- numerical comparison, no fits ----
    d_win = in_window(vals_data)
    r_win = in_window(vals_mc_raw)
    # the correction can move a track across the window edge, so the corrected sample
    # is restricted independently; the bootstrap pairs raw and corrected tracks by index,
    # hence it uses the tracks that are inside the window both before and after the shift
    both = (vals_mc_raw >= DEDX_LO) & (vals_mc_raw < DEDX_HI) & \
           (vals_mc_corr >= DEDX_LO) & (vals_mc_corr < DEDX_HI)
    ks_r, pv_r, wd_r, chi_r, ndf_r = compare(vals_data, vals_mc_raw)
    ks_c, pv_c, wd_c, chi_c, ndf_c = compare(vals_data, vals_mc_corr)
    imp, imp_err = bootstrap_improvement(d_win, vals_mc_raw[both], vals_mc_corr[both])

    line = (f"{bin_str:>12s} {len(d_win):8d} {len(r_win):8d} | {ks_r:7.4f} {ks_c:7.4f} | "
            f"{wd_r:8.4f} {wd_c:8.4f} | {chi_r / ndf_r:13.2f} {chi_c / ndf_c:14.2f} | "
            f"{imp:12.4f} +- {imp_err:.4f}")
    summary_lines.append(line)
    print(f"    KS:          raw D = {ks_r:.4f} (p = {pv_r:.2g}), corrected D = {ks_c:.4f} (p = {pv_c:.2g})")
    print(f"    Wasserstein: raw = {wd_r:.4f}, corrected = {wd_c:.4f}  (dE/dx units)")
    print(f"    chi2/ndf:    raw = {chi_r:.1f}/{ndf_r}, corrected = {chi_c:.1f}/{ndf_c}")
    print(f"    D_raw - D_corr = {imp:.4f} +- {imp_err:.4f} (bootstrap, {N_BOOT} replicas)")

    # ---- plots ----
    h_data = make_hist(f"h_data_{i}", vals_data, DEDX_LO, DEDX_HI, N_HIST_BINS, ROOT.kBlack)
    h_mc_raw = make_hist(f"h_mc_raw_{i}", vals_mc_raw, DEDX_LO, DEDX_HI, N_HIST_BINS, green_layla)
    h_mc_corr = make_hist(f"h_mc_corr_{i}", vals_mc_corr, DEDX_LO, DEDX_HI, N_HIST_BINS, pink_flora)

    h_ratio = h_mc_corr.Clone(f"h_ratio_{i}")
    h_ratio.Divide(h_data)
    h_ratio.SetLineColor(purple_tecna)
    h_ratio.SetMarkerColor(purple_tecna)
    h_ratio.SetMarkerStyle(20)
    h_ratio.SetStats(0)

    h_wrong = h_mc_raw.Clone(f"h_wrong_{i}")
    h_wrong.Divide(h_data)
    h_wrong.SetLineColor(orange_stella)
    h_wrong.SetMarkerColor(orange_stella)
    h_wrong.SetMarkerStyle(20)
    h_wrong.SetStats(0)

    canvas = ROOT.TCanvas(f"c_{i}", " ", 900, 800)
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
    h_max = max(h_data.GetMaximum(), h_mc_raw.GetMaximum(), h_mc_corr.GetMaximum())
    h_data.SetMaximum(1.3 * h_max)
    h_data.SetTitle(f" ;;Normalised entries   [p = {p_low:.1f}-{p_high:.1f} GeV, Z #rightarrow #tau #tau, 3-prong]")
    h_data.GetXaxis().SetLabelSize(0)
    h_data.SetMarkerStyle(20)
    h_data.SetStats(0)
    h_mc_raw.SetStats(0)
    h_mc_corr.SetStats(0)
    h_data.Draw("PE")
    h_mc_raw.Draw("HIST SAME")
    h_mc_corr.Draw("HIST SAME")

    leg = ROOT.TLegend(0.50, 0.55, 0.89, 0.86)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.034)
    leg.AddEntry(h_data, "Data", "PE")
    leg.AddEntry(h_mc_raw, f"MC (raw): D = {ks_r:.3f}, #chi^{{2}}/ndf = {chi_r / ndf_r:.1f}", "L")
    leg.AddEntry(h_mc_corr, f"MC (K_{{S}} correction): D = {ks_c:.3f}, #chi^{{2}}/ndf = {chi_c / ndf_c:.1f}", "L")
    leg.AddEntry(0, f"#Delta D = {imp:.3f} #pm {imp_err:.3f}", "")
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

    canvas.SaveAs(os.path.join(OUTPUT_DIR, f"dedx_dist_{bin_str}.pdf"))
    canvas.Close()

# --------------------------------------------------------------------------
# Summary table
# --------------------------------------------------------------------------
if summary_lines:
    with open(os.path.join(OUTPUT_DIR, "comparison_metrics.txt"), "w") as f:
        f.write(header + "\n")
        f.write("\n".join(summary_lines) + "\n")
    print("\n" + header)
    print("\n".join(summary_lines))

print(f"\nDone. Plots and metrics saved in: '{OUTPUT_DIR}/'")