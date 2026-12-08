import os, sys, ast
import numpy as np
import uproot
import awkward as ak
import ROOT
ROOT.gROOT.SetBatch(True)

# --------------------------------------------------------------------------
# Composition (contamination) of the MC samples as a function of momentum.
# The selection is that of the fits WITHOUT the truth requirement; the truth
# PDG of each track is then used to count what the selected candidates are.
#   - top panel   : fraction of each true species in every momentum bin
#   - bottom panel: contamination = 1 - fraction of the expected species
#                   (and, if INCLUDE_MOTHER, also requiring the expected mother)
# The momentum bins are those of the dE/dx fits (bin_edges.txt of fit_dir) and
# the momentum range is the one used in the fits.
# --------------------------------------------------------------------------
TREE_NAME = "events"
OUTPUT_DIR = "contamination"
EPS = 1e-9
USE_FIT_BINS = True      # True: bins of bin_edges.txt; False: N_LOG_BINS log-spaced bins in [p_min, p_max]
N_LOG_BINS = 30
INCLUDE_MOTHER = False   # also look at the truth mother (needs the *_trueMotherPdg branches)
MIN_ENTRIES = 1          # bins with fewer candidates are skipped

LXY_MAX = 30.0
VZ_MAX = 100.0

# true species counted separately (by |PDG|); everything else goes to "other"
CATEGORIES = [("proton", 2212), ("pion", 211), ("kaon", 321), ("electron", 11), ("muon", 13)]
COLOURS = {"proton": ROOT.kBlue + 1, "pion": ROOT.kRed + 1, "kaon": ROOT.kGreen + 2,
           "electron": ROOT.kOrange + 1, "muon": ROOT.kMagenta + 1, "other": ROOT.kGray + 1}


def sample(name, label, fit_dir, ntuple, pfxs, vtx, qt_min, vz_abs,
           exp_pdg, exp_mother, p_min, p_max=20.0):
    return dict(name=name, label=label, fit_dir=fit_dir, ntuple=ntuple, pfxs=pfxs,
                vx=f"{vtx}_vx", vy=f"{vtx}_vy", vz=f"{vtx}_vz", qt=f"{vtx}_qt",
                qt_min=qt_min, vz_abs=vz_abs, exp_pdg=exp_pdg, exp_mother=exp_mother,
                p_min=p_min, p_max=p_max)


SAMPLES = [
    sample("proton", "Protons from #Lambda (MC)",
           "MC_range_notruth_dynamic_proton1",
           "/eos/user/s/sjamoldi/lambda/mc/mc.root", ["lam_trk1"], "lam", 0.05, False,
           exp_pdg=2212, exp_mother=3122, p_min=0.65),
    sample("pion", "Pions from K^{0}_{S} (MC, no truth requirement)",
           "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/MC_range_dynamic_nopdg",
           "/eos/user/s/sjamoldi/k_short/mc/combined.root", ["ks_trk1", "ks_trk2"], "ks", 0.11, True,
           exp_pdg=211, exp_mother=310, p_min=0.1),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# Candidates after the selection of the fits (no truth requirement)
# --------------------------------------------------------------------------
def flat(x):
    return ak.to_numpy(ak.flatten(x, axis=None)).astype(np.float64)


def load(s):
    P, PDG, MOM = [], [], []
    for pfx in s["pfxs"]:
        p_br, d_br = f"{pfx}_p", f"{pfx}_dEdx_wires_value"
        pdg_br, mom_br = f"{pfx}_truePdg", f"{pfx}_trueMotherPdg"
        br = [p_br, d_br, s["vx"], s["vy"], s["vz"], s["qt"], pdg_br]
        if INCLUDE_MOTHER:
            br.append(mom_br)
        a = uproot.concatenate(f"{s['ntuple']}:{TREE_NAME}", br, library="ak")
        vz = abs(a[s["vz"]]) if s["vz_abs"] else a[s["vz"]]
        sel = ((np.sqrt(a[s["vx"]] ** 2 + a[s["vy"]] ** 2) < LXY_MAX) & (vz < VZ_MAX)
               & (a[s["qt"]] > s["qt_min"]) & (a[d_br] > 0))
        P.append(flat(a[p_br][sel]))
        PDG.append(flat(a[pdg_br][sel]))
        if INCLUDE_MOTHER:
            MOM.append(flat(a[mom_br][sel]))
    p = np.concatenate(P)
    pdg = np.abs(np.concatenate(PDG)).astype(np.int64)
    mom = np.abs(np.concatenate(MOM)).astype(np.int64) if INCLUDE_MOTHER else None
    return p, pdg, mom


def read_bin_edges(path):
    out = {}
    with open(path) as f:
        for line in f:
            t = line.split()
            if len(t) >= 2:
                out[round(float(t[0]), 6)] = float(t[1])
    return out


def get_bins(s):
    if USE_FIT_BINS:
        edges = read_bin_edges(os.path.join(s["fit_dir"], "bin_edges.txt"))
        lows = [p for p in sorted(edges) if s["p_min"] - EPS <= p < s["p_max"] - EPS]
        return np.array(lows), np.array([edges[p] for p in lows])
    e = s["p_min"] * (s["p_max"] / s["p_min"]) ** (np.arange(N_LOG_BINS + 1) / N_LOG_BINS)
    return e[:-1], e[1:]


# --------------------------------------------------------------------------
# Composition per bin
# --------------------------------------------------------------------------
def analyse(s):
    p, pdg, mom = load(s)
    lo, hi = get_bins(s)
    names = [c[0] for c in CATEGORIES] + ["other"]
    rows = []
    for l, h in zip(lo, hi):
        m = (p >= l) & (p < h)
        n = int(m.sum())
        if n < MIN_ENTRIES:
            continue
        counts = {name: int((m & (pdg == code)).sum()) for name, code in CATEGORIES}
        counts["other"] = n - sum(counts.values())
        good = int((m & (pdg == s["exp_pdg"])).sum())
        good_m = int((m & (pdg == s["exp_pdg"]) & (mom == s["exp_mother"])).sum()) if INCLUDE_MOTHER else None
        rows.append(dict(lo=l, hi=h, n=n, pmean=float(p[m].mean()), counts=counts, good=good, good_m=good_m))
    s.update(rows=rows, names=names, n_total=p.size)
    print(f"\n[{s['name']}] {p.size} candidates after the selection, {len(rows)} momentum bins")
    return rows


# --------------------------------------------------------------------------
# Plot: composition (top), contamination with binomial uncertainties (bottom)
# --------------------------------------------------------------------------
def plot(s):
    rows, names = s["rows"], s["names"]
    exp_name = next(n for n, c in CATEGORIES if c == s["exp_pdg"])
    order = [exp_name] + [n for n in names if n != exp_name]     # expected species at the bottom
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    if not np.allclose(hi[:-1], lo[1:]):
        print("  Warning: the bins are not contiguous; the stacked histogram assumes they are.")
    edges = np.append(lo, hi[-1]).astype(np.float64)

    canvas = ROOT.TCanvas(f"c_{s['name']}", " ", 900, 800)
    pad1 = ROOT.TPad("pad1", "pad1", 0, 0.38, 1, 1.0)
    pad2 = ROOT.TPad("pad2", "pad2", 0, 0.0, 1, 0.38)
    pad1.SetBottomMargin(0.02); pad1.SetLeftMargin(0.12); pad1.SetLogx()
    pad2.SetTopMargin(0.02); pad2.SetBottomMargin(0.30); pad2.SetLeftMargin(0.12); pad2.SetLogx()
    pad1.Draw(); pad2.Draw()
    keep = []

    pad1.cd()
    stack = ROOT.THStack(f"stack_{s['name']}", f";p [GeV];fraction of candidates")
    leg = ROOT.TLegend(0.72, 0.12, 0.89, 0.35)
    leg.SetBorderSize(0); leg.SetFillStyle(0)
    for name in order:
        h = ROOT.TH1D(f"h_{s['name']}_{name}", "", len(lo), edges)
        for i, r in enumerate(rows):
            h.SetBinContent(i + 1, r["counts"][name] / r["n"])
        h.SetLineColor(COLOURS[name])
        stack.Add(h)
        leg.AddEntry(h, name, "F")
        keep.append(h)
    stack.Draw("hist")
    stack.SetMinimum(0.0); stack.SetMaximum(1.0)
    stack.GetXaxis().SetLimits(edges[0], edges[-1])
    stack.GetXaxis().SetLabelSize(0)
    stack.GetYaxis().SetTitleSize(0.05); stack.GetYaxis().SetLabelSize(0.045)
    stack.GetYaxis().SetTitleOffset(1.0)
    leg.Draw()
    lat = ROOT.TLatex()
    lat.SetNDC(); lat.SetTextSize(0.04)
    lat.DrawLatex(0.14, 0.92, s["label"])
    keep.append(stack); keep.append(leg)

    pad2.cd()
    mg = ROOT.TMultiGraph()
    graphs = [(" ", lambda r: r["good"], ROOT.kBlack, 20)]
    if INCLUDE_MOTHER:
        graphs.append(("wrong species or mother", lambda r: r["good_m"], ROOT.kRed + 1, 24))
    ymax = 0.0
    gl = ROOT.TLegend(0.14, 0.42, 0.60, 0.55)
    gl.SetBorderSize(0); gl.SetFillStyle(0)
    for label, getter, col, mk in graphs:
        g = ROOT.TGraphErrors(len(rows))
        for i, r in enumerate(rows):
            f = getter(r) / r["n"]
            c = 100.0 * (1.0 - f)
            e = 100.0 * np.sqrt(max(f * (1.0 - f), 0.0) / r["n"])
            g.SetPoint(i, r["pmean"], c)
            g.SetPointError(i, 0.0, e)
            ymax = max(ymax, c + e)
        g.SetMarkerStyle(mk); g.SetMarkerColor(col); g.SetLineColor(col)
        mg.Add(g, "P"); keep.append(g)
        gl.AddEntry(g, label, "P")
    mg.SetTitle(";p [GeV];contamination [%]")
    mg.Draw("A")
    mg.GetXaxis().SetLimits(edges[0], edges[-1])
    mg.GetYaxis().SetRangeUser(0.0, max(1.0, 1.1 * ymax))
    mg.GetYaxis().SetNdivisions(505)
    for ax in (mg.GetXaxis(), mg.GetYaxis()):
        ax.SetLabelSize(0.06); ax.SetTitleSize(0.065)
    mg.GetYaxis().SetTitleOffset(0.75); mg.GetXaxis().SetTitleOffset(1.0)
    gl.Draw()
    keep.append(mg); keep.append(gl)

    out = os.path.join(OUTPUT_DIR, f"contamination_{s['name']}.pdf")
    canvas.SaveAs(out)
    canvas.Close()
    print(f"  plot written to {out}")


for s in SAMPLES:
    if USE_FIT_BINS and not os.path.isdir(s["fit_dir"]):
        sys.exit(f"ERROR: fit_dir of '{s['name']}' not found: {s['fit_dir']}")
    if analyse(s):
        plot(s)