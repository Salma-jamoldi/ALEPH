import argparse, os, sys, ast
import numpy as np
import uproot
import awkward as ak
import ROOT
ROOT.gROOT.SetBatch(True)

# --------------------------------------------------------------------------
# Configuration. One joint Bethe-Bloch fit per sample type (MC truth, MC no truth,
# data), with parameters shared by the species; the mass enters only through
# beta*gamma = p/m. Species: protons from Lambda, pions from 3-prong taus.
# --------------------------------------------------------------------------
TREE_NAME = "events"
OUTPUT_DIR = "megafit_tau"
FREE_PION_SCALE = False     # True: free scale k on the second species (universality test)
SHOW_BANDS = True
MEAN_IDX = 0                # first entry of each line of fit_parameters.txt = peak position
EPS = 1e-9
N_GRID = 300
REL_RANGE = 0.08

M_P, M_PI = 0.93827, 0.13957

# Conversion veto of the tau sample: m_ll cuts on the two selected pairs
# (cut on the pair with the higher chi2, cut on the pair with the lower chi2).
TAU_CUT_HIGH_CHI2 = 0.139
TAU_CUT_LOW_CHI2 = 0.144


# --------------------------------------------------------------------------
# Region of beta*gamma entering the chi2, set with --bg-min and --bg-max (default:
# no limit). Points outside it do not contribute to the fit, and are drawn only if
# SHOW_ONLY_FIT_REGION is False. The name of the output files contains the range.
# --------------------------------------------------------------------------
def _limit(text):
    return None if text.lower() == "none" else float(text)


parser = argparse.ArgumentParser(description="Joint Bethe-Bloch fit of the fitted peak positions "
                                             "of the protons and the tau pions, in beta*gamma.")
parser.add_argument("--bg-min", type=_limit, default=None,
                    help="lower limit of beta*gamma in the fit (default: no limit)")
parser.add_argument("--bg-max", type=_limit, default=None,
                    help="upper limit of beta*gamma in the fit (default: no limit)")
args = parser.parse_args()

BG_FIT_MIN = args.bg_min
BG_FIT_MAX = args.bg_max
if BG_FIT_MIN is not None and BG_FIT_MAX is not None and BG_FIT_MIN >= BG_FIT_MAX:
    sys.exit(f"--bg-min ({BG_FIT_MIN}) must be below --bg-max ({BG_FIT_MAX})")
RANGE_TAG = "bg_{}_{}".format("min" if BG_FIT_MIN is None else f"{BG_FIT_MIN:g}",
                              "max" if BG_FIT_MAX is None else f"{BG_FIT_MAX:g}")
print(f"beta*gamma fit range: {BG_FIT_MIN} to {BG_FIT_MAX}")
SHOW_ONLY_FIT_REGION = True   # True: draw only the points, curve and axis range inside the fit region


# --------------------------------------------------------------------------
# Candidate selections. Each returns a function giving the momenta of the
# candidates that entered the dE/dx fits of the sample.
# --------------------------------------------------------------------------
def proton_momenta(ntuple, truth, pfx="lam_trk1", vtx="lam", qt_min=0.05,
                   lxy_max=30.0, vz_max=100.0, true_pdg=2212):
    """Protons from Lambda: radius < lxy_max, |vz| < vz_max, qt > qt_min, dE/dx > 0."""
    def fn():
        p_br, d_br, pdg_br = f"{pfx}_p", f"{pfx}_dEdx_wires_value", f"{pfx}_truePdg"
        vx, vy, vz, qt = f"{vtx}_vx", f"{vtx}_vy", f"{vtx}_vz", f"{vtx}_qt"
        br = [p_br, d_br, vx, vy, vz, qt] + ([pdg_br] if truth else [])
        a = uproot.concatenate(f"{ntuple}:{TREE_NAME}", br, library="ak")
        sel = ((np.sqrt(a[vx] ** 2 + a[vy] ** 2) < lxy_max) & (abs(a[vz]) < vz_max)
               & (a[qt] > qt_min) & (a[d_br] > 0))
        if truth:
            sel = sel & (abs(a[pdg_br]) == true_pdg)
        return ak.to_numpy(ak.flatten(a[p_br][sel], axis=None)).astype(np.float64)
    return fn


def tau_pion_momenta(ntuple, cut_high=TAU_CUT_HIGH_CHI2, cut_low=TAU_CUT_LOW_CHI2,
                     truth_br=None, true_pdg=211, same_vertex=False):
    """Pions from 3-prong taus (pfcand3_*), with the conversion veto of the fits:
    exactly two opposite-sign converged pairs per event; the pair with the lower
    chi2 must have m_ee > cut_low and the one with the higher chi2 m_ee > cut_high.
    dE/dx > 0; with same_vertex, jet3_same_vertex == 1 (as in the truth-matched fits)."""
    def fn():
        br = ["pfcand3_p", "tau3_pair_charge", "tau3_pair_converged",
              "tau3_pair_mee", "tau3_pair_chi2", "pfcand3_dEdx_wires_value"]
        if truth_br:
            br.append(truth_br)
        if same_vertex:
            br.append("jet3_same_vertex")
        a = uproot.concatenate(f"{ntuple}:{TREE_NAME}", br, library="ak")

        a = a[ak.num(a["pfcand3_p"]) > 0]
        m = (a["tau3_pair_charge"] == 0) & (a["tau3_pair_converged"] == 1)
        two = ak.sum(m, axis=1) == 2
        a, m = a[two], m[two]

        mee = a["tau3_pair_mee"][m]
        chi2 = a["tau3_pair_chi2"][m]
        order = ak.argsort(chi2, axis=1, stable=True)      # lower chi2 first; ties keep the first pair
        mee_sorted = mee[order]
        passed = (mee_sorted[:, 0] > cut_low) & (mee_sorted[:, 1] > cut_high)
        a = a[passed]

        p = a["pfcand3_p"]
        sel = a["pfcand3_dEdx_wires_value"] > 0
        if truth_br:
            sel = sel & (abs(a[truth_br]) == true_pdg)
        if same_vertex:
            sel = sel & (a["jet3_same_vertex"] == 1)
        return ak.to_numpy(ak.flatten(p[sel], axis=None)).astype(np.float64)
    return fn


def species(name, mass, fit_dir, ntuple, momenta_fn, p_min, p_max=20.0):
    return dict(name=name, mass=mass, fit_dir=fit_dir, ntuple=ntuple,
                momenta_fn=momenta_fn, p_min=p_min, p_max=p_max)


# --------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------
TAU_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fits_Ztautau", "3prong_mee")
PROTON_MC_NTUPLE = "/eos/user/s/sjamoldi/lambda/mc/mc.root"
PROTON_DATA_NTUPLE = "/eos/user/s/sjamoldi/lambda/data/data.root"
TAU_MC_NTUPLE = "/eos/user/s/sjamoldi/new/mc_try1.root"                    # EDIT
TAU_DATA_NTUPLE = "/eos/user/s/sjamoldi/new/data_try1.root"
TAU_MC_TRUTH_BRANCH = "pfcand3_mc_pdg"                      # EDIT: truth PDG branch of the MC tau pions, None if not used

# Fit directories of the MC without truth matching. SET THESE: the names below are
# guesses made by analogy with the truth-matched ones.
PROTON_MC_NONTRUTH_DIR = "mc_nontruth_fits_results"
TAU_MC_NONTRUTH_DIR = os.path.join(TAU_DIR, "mc_nontruth_fit_results")

SAMPLES = [
    dict(name="mc", label="MC truth", rgb=[(0, 0, 0), (120, 120, 120)],
         species=[
             species("proton", M_P, "mc_truth_fits_results", PROTON_MC_NTUPLE,
                     proton_momenta(PROTON_MC_NTUPLE, truth=True), p_min=0.65),
             species("tau pion", M_PI, os.path.join(TAU_DIR, "mc_truth_fit_results"), TAU_MC_NTUPLE,
                     tau_pion_momenta(TAU_MC_NTUPLE, truth_br=TAU_MC_TRUTH_BRANCH,
                                      same_vertex=True), p_min=1.0),
         ]),
    dict(name="mc_nontruth", label="MC no truth", rgb=[(211, 41, 104), (232, 140, 170)],
         species=[
             species("proton", M_P, PROTON_MC_NONTRUTH_DIR, PROTON_MC_NTUPLE,
                     proton_momenta(PROTON_MC_NTUPLE, truth=False), p_min=0.65),
             species("tau pion", M_PI, TAU_MC_NONTRUTH_DIR, TAU_MC_NTUPLE,
                     tau_pion_momenta(TAU_MC_NTUPLE), p_min=1.0),
         ]),
    dict(name="data", label="Data", rgb=[(41, 98, 211), (120, 160, 230)],
         species=[
             species("proton", M_P, "data_fits_results", PROTON_DATA_NTUPLE,
                     proton_momenta(PROTON_DATA_NTUPLE, truth=False), p_min=0.65),
             species("tau pion", M_PI, os.path.join(TAU_DIR, "data_fit_results"), TAU_DATA_NTUPLE,
                     tau_pion_momenta(TAU_DATA_NTUPLE), p_min=1.0),
         ]),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
for smp in SAMPLES:
    for sp in smp["species"]:
        if not os.path.isdir(sp["fit_dir"]):
            sys.exit(f"ERROR: fit_dir of {smp['name']}/{sp['name']} not found: {sp['fit_dir']}")
        if "EDIT" in sp["ntuple"]:
            sys.exit(f"ERROR: set the ntuple of {smp['name']}/{sp['name']} at the top of the script.")


# --------------------------------------------------------------------------
# Reading the points
# --------------------------------------------------------------------------
def parse_fit_parameters(path):
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            k, v = line.split(":", 1)
            val, err = ast.literal_eval(v.strip())[MEAN_IDX].split("pm")
            out[round(float(k.strip()), 6)] = (float(val), float(err))
    return out


def read_bin_edges(path):
    out = {}
    with open(path) as f:
        for line in f:
            t = line.split()
            if len(t) >= 2:
                out[round(float(t[0]), 6)] = float(t[1])
    return out


def points(sp):
    means = parse_fit_parameters(os.path.join(sp["fit_dir"], "fit_parameters.txt"))
    edges = read_bin_edges(os.path.join(sp["fit_dir"], "bin_edges.txt"))
    p_lows = [p for p in sorted(means)
              if sp["p_min"] - EPS <= p < sp["p_max"] - EPS and p in edges]
    p_all = sp["momenta_fn"]()
    print(f"  [{sp['name']}] {p_all.size} candidates after the selection")
    p, y, ey = [], [], []
    for lo in p_lows:
        hi = edges[lo]
        sel = p_all[(p_all >= lo) & (p_all < hi)]
        if sel.size == 0:
            print(f"Warning [{sp['name']}]: no candidates in [{lo}, {hi}); using the bin centre.")
        p.append(sel.mean() if sel.size else 0.5 * (lo + hi))
        y.append(means[lo][0])
        ey.append(means[lo][1])
    sp["bg"] = np.array(p) / sp["mass"]
    sp["y"], sp["ey"] = np.array(y), np.array(ey)
    lo_cut = -np.inf if BG_FIT_MIN is None else BG_FIT_MIN
    hi_cut = np.inf if BG_FIT_MAX is None else BG_FIT_MAX
    sp["use"] = (sp["bg"] >= lo_cut) & (sp["bg"] <= hi_cut)


# --------------------------------------------------------------------------
# Bethe-Bloch in beta*gamma and the joint fit
# --------------------------------------------------------------------------
def bb(bg, par):
    P2, P3, P4, P5 = par
    beta = bg / np.sqrt(1.0 + bg * bg)
    return (1.0 / beta ** P4) * (P2 - beta ** P4 - np.log(P3 + (1.0 / bg) ** P5))


def sigma(bg, par, cov):
    par = np.asarray(par, float)
    J = np.empty((len(bg), 4))
    for i in range(4):
        h = 1e-6 * max(abs(par[i]), 1e-3)
        up, dn = par.copy(), par.copy()
        up[i] += h
        dn[i] -= h
        J[:, i] = (bb(bg, up) - bb(bg, dn)) / (2.0 * h)
    return np.sqrt(np.einsum("ni,ij,nj->n", J, cov, J))


def joint_fit(smp):
    """Joint chi2 minimisation with ROOT's Minuit2, on the points inside the
    beta*gamma fit range."""
    sps = smp["species"]

    data = [(sp["bg"][sp["use"]], sp["y"][sp["use"]], sp["ey"][sp["use"]]) for sp in sps]
    n_used = sum(len(d[0]) for d in data)
    if n_used <= 5:
        sys.exit(f"ERROR: only {n_used} points inside the beta*gamma fit range for {smp['name']}.")

    def fcn(x):
        par = (x[0], x[1], x[2], x[3])
        k = x[4]
        tot = 0.0
        for i, (bg_, y_, ey_) in enumerate(data):
            scale = k if i == 1 else 1.0
            tot += float(np.sum(((y_ - scale * bb(bg_, par)) / ey_) ** 2))
        return tot

    functor = ROOT.Math.Functor(fcn, 5)
    mini = ROOT.Math.Factory.CreateMinimizer("Minuit2", "Migrad")
    mini.SetErrorDef(1.0)           # chi2: 1 sigma at delta(chi2) = 1
    mini.SetStrategy(2)
    mini.SetMaxFunctionCalls(200000)
    mini.SetMaxIterations(200000)
    mini.SetTolerance(1e-4)
    mini.SetFunction(functor)
    mini.SetVariable(0, "P2", 1.8, 0.01)
    mini.SetLimitedVariable(1, "P3", 0.6, 0.01, 1e-3, 100.0)
    mini.SetVariable(2, "P4", 2.0, 0.01)
    mini.SetVariable(3, "P5", 0.7, 0.01)
    if FREE_PION_SCALE:
        mini.SetVariable(4, "k", 1.0, 0.01)
    else:
        mini.SetFixedVariable(4, "k", 1.0)
    ok = mini.Minimize()
    mini.Hesse()

    x = mini.X()
    err = mini.Errors()
    smp["par"] = np.array([x[i] for i in range(4)])
    smp["cov"] = np.array([[mini.CovMatrix(i, j) for j in range(4)] for i in range(4)])
    smp["k"] = (x[4], err[4])
    ndf = n_used - (5 if FREE_PION_SCALE else 4)
    chi2 = mini.MinValue()
    smp["chi2"], smp["ndf"] = chi2, ndf
    print(f"\n[{smp['label']}] converged = {ok}, status = {mini.Status()}, "
          f"cov status = {mini.CovMatrixStatus()} (3 = accurate)")
    print(f"  chi2/ndf = {chi2:.1f}/{ndf} = {chi2 / ndf:.2f}")
    if FREE_PION_SCALE:
        print(f"  pion scale k = {x[4]:.4f} +- {err[4]:.4f}")
    for i, sp in enumerate(sps):
        k = smp["k"][0] if i == 1 else 1.0
        u = sp["use"]
        c = np.sum(((sp["y"][u] - k * bb(sp["bg"][u], smp["par"])) / sp["ey"][u]) ** 2)
        print(f"  {sp['name']}: chi2 = {c:.1f} for {int(u.sum())} of {len(sp['y'])} points")
    print("  params = np.array(", np.array2string(smp["par"], separator=", ", precision=5), ")")
    print("  cov =\n", np.array2string(smp["cov"], separator=", ", precision=5))
    smp["_keep"] = (mini, functor)   # keep the ROOT objects alive


# --------------------------------------------------------------------------
# Plot: points and joint curve on top, point/curve ratio below
# --------------------------------------------------------------------------
def band(x, y, s, col):
    n = len(x)
    g = ROOT.TGraph(2 * n)
    for i in range(n):
        g.SetPoint(i, x[i], y[i] + s[i])
        g.SetPoint(2 * n - 1 - i, x[i], y[i] - s[i])
    g.SetFillColorAlpha(col, 0.3)
    g.SetLineWidth(0)
    return g


def line(x, y, col, w=3):
    g = ROOT.TGraph(len(x))
    for i in range(len(x)):
        g.SetPoint(i, x[i], y[i])
    g.SetLineColor(col)
    g.SetLineWidth(w)
    return g


def plot(smp):
    sps = smp["species"]

    def shown(sp):
        return sp["use"] if SHOW_ONLY_FIT_REGION else np.ones(len(sp["bg"]), dtype=bool)

    lo = min(sp["bg"][shown(sp)].min() for sp in sps if shown(sp).any()) * 0.8
    hi = max(sp["bg"][shown(sp)].max() for sp in sps if shown(sp).any()) * 1.2
    if SHOW_ONLY_FIT_REGION:
        if BG_FIT_MIN is not None:
            lo = max(lo, BG_FIT_MIN)
        if BG_FIT_MAX is not None:
            hi = min(hi, BG_FIT_MAX)
    bg = lo * (hi / lo) ** (np.arange(N_GRID) / (N_GRID - 1))
    f, s = bb(bg, smp["par"]), sigma(bg, smp["par"], smp["cov"])
    col0 = ROOT.TColor.GetColor(*smp["rgb"][0])
    keep = []

    c = ROOT.TCanvas(f"c_{smp['name']}", " ", 900, 800)
    p1 = ROOT.TPad("p1", "p1", 0, 0.3, 1, 1)
    p2 = ROOT.TPad("p2", "p2", 0, 0, 1, 0.3)
    p1.SetBottomMargin(0.02); p1.SetLeftMargin(0.12); p1.SetLogx()
    p2.SetTopMargin(0.02); p2.SetBottomMargin(0.35); p2.SetLeftMargin(0.12); p2.SetLogx()
    p1.Draw(); p2.Draw()

    p1.cd()
    mg = ROOT.TMultiGraph()
    grs = []
    for sp, rgb, mk in zip(sps, smp["rgb"], (20, 24)):
        idx = np.where(shown(sp))[0]
        g = ROOT.TGraphErrors(len(idx))
        for j, i in enumerate(idx):
            g.SetPoint(j, sp["bg"][i], sp["y"][i])
            g.SetPointError(j, 0, sp["ey"][i])
        col = ROOT.TColor.GetColor(*rgb)
        g.SetMarkerStyle(mk); g.SetMarkerColor(col); g.SetLineColor(col)
        mg.Add(g, "P"); grs.append(g)
    mg.SetTitle(";#beta#gamma;#LT dE/dx #GT")
    mg.Draw("A")
    mg.GetXaxis().SetLimits(lo, hi)
    mg.GetXaxis().SetLabelSize(0)
    if SHOW_BANDS:
        b = band(bg, f, s, col0); b.Draw("F SAME"); keep.append(b)
    cv = line(bg, f, col0); cv.Draw("L SAME"); keep.append(cv)
    for g in grs:
        g.Draw("P SAME")
    leg = ROOT.TLegend(0.55, 0.62, 0.88, 0.85)
    leg.SetBorderSize(0); leg.SetFillStyle(0)
    for g, sp in zip(grs, sps):
        leg.AddEntry(g, f"{smp['label']} {sp['name']}", "P")
    leg.AddEntry(cv, "Joint Bethe-Bloch", "L")
    leg.Draw()
    p1.Update()
    for xb in (BG_FIT_MIN, BG_FIT_MAX):          # limits of the fit region
        if xb is not None and not SHOW_ONLY_FIT_REGION:
            lb = ROOT.TLine(xb, p1.GetUymin(), xb, p1.GetUymax())
            lb.SetLineStyle(3); lb.Draw("same"); keep.append(lb)

    p2.cd()
    mg2 = ROOT.TMultiGraph()
    for sp, rgb, mk in zip(sps, smp["rgb"], (20, 24)):
        fr = bb(sp["bg"], smp["par"])
        idx = np.where(shown(sp))[0]
        g = ROOT.TGraphErrors(len(idx))
        for j, i in enumerate(idx):
            g.SetPoint(j, sp["bg"][i], sp["y"][i] / fr[i])
            g.SetPointError(j, 0, sp["ey"][i] / fr[i])
        col = ROOT.TColor.GetColor(*rgb)
        g.SetMarkerStyle(mk); g.SetMarkerColor(col); g.SetLineColor(col)
        mg2.Add(g, "P"); keep.append(g)
    mg2.SetTitle(";#beta#gamma;point / curve")
    mg2.Draw("A")
    mg2.GetXaxis().SetLimits(lo, hi)
    mg2.GetYaxis().SetRangeUser(1 - REL_RANGE, 1 + REL_RANGE)
    mg2.GetYaxis().SetNdivisions(5)
    for ax in (mg2.GetXaxis(), mg2.GetYaxis()):
        ax.SetLabelSize(0.07); ax.SetTitleSize(0.07)
    mg2.GetYaxis().SetTitleOffset(0.8); mg2.GetXaxis().SetTitleOffset(1.2)
    if SHOW_BANDS:
        rb = band(bg, np.ones(N_GRID), s / f, col0); rb.Draw("F SAME"); keep.append(rb)
    ul = ROOT.TLine(lo, 1, hi, 1); ul.SetLineStyle(2); ul.Draw("same")
    for xb in (BG_FIT_MIN, BG_FIT_MAX):
        if xb is not None and not SHOW_ONLY_FIT_REGION:
            lb2 = ROOT.TLine(xb, 1 - REL_RANGE, xb, 1 + REL_RANGE)
            lb2.SetLineStyle(3); lb2.Draw("same"); keep.append(lb2)
    c.SaveAs(os.path.join(OUTPUT_DIR, f"megafit_{smp['name']}_{RANGE_TAG}.pdf"))
    c.Close()


for smp in SAMPLES:
    for sp in smp["species"]:
        points(sp)
        print(f"[{smp['label']}/{sp['name']}] {len(sp['y'])} points")
    joint_fit(smp)
    plot(smp)