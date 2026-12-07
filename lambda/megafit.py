"""
import os, sys, ast
import numpy as np
import uproot
import awkward as ak
import ROOT
ROOT.gROOT.SetBatch(True)

# --------------------------------------------------------------------------
# Configuration. One joint Bethe-Bloch fit per sample type (MC, data), with
# parameters shared by all species; the mass enters only through
# beta*gamma = p/m.
# --------------------------------------------------------------------------
TREE_NAME = "events"
OUTPUT_DIR = "megafit"
FREE_PION_SCALE = False     # True: free scale k on the second species (universality test)
SHOW_BANDS = True
MEAN_IDX = 0                # first entry of each line of fit_parameters.txt = peak position
EPS = 1e-9
N_GRID = 300
REL_RANGE = 0.08


def species(name, mass, fit_dir, ntuple, pdg, pfx, truth, vtx="lam", qt_min=0.05,
            p_min=0.65, p_max=20.0, require_mother=False, mother_pdg=3122, vz_abs=False):
    "pfx: track prefix, or a list of prefixes if several tracks enter the fits."
    pfxs = [pfx] if isinstance(pfx, str) else list(pfx)
    return dict(name=name, mass=mass, fit_dir=fit_dir, ntuple=ntuple, true_pdg=pdg,
                truth=truth, p_min=p_min, p_max=p_max, pfxs=pfxs,
                vx=f"{vtx}_vx", vy=f"{vtx}_vy", vz=f"{vtx}_vz", qt=f"{vtx}_qt",
                lxy_max=30.0, vz_max=100.0, vz_abs=vz_abs, qt_min=qt_min,
                require_mother=require_mother, mother_pdg=mother_pdg)


PION_MC_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/MC_range_dynamic"
PION_DATA_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/data_range_dynamic"

SAMPLES = [
    dict(name="mc", label="MC truth", rgb=[(0, 0, 0), (120, 120, 120)],
         species=[
             species("proton", 0.93827, "MC_range_truth_dynamic_proton1",
                     "/eos/user/s/sjamoldi/lambda/mc/mc.root", 2212, "lam_trk1", True),
             species("pion", 0.13957, PION_MC_DIR,
                     "/eos/user/s/sjamoldi/k_short/mc/combined.root", 211,
                     ["ks_trk1", "ks_trk2"], True,          # use "ks_trk1" alone if only track 1 was fitted
                     vtx="ks", qt_min=0.11, mother_pdg=310, p_min=0.1, vz_abs=True),
         ]),
    dict(name="data", label="Data", rgb=[(41, 98, 211), (120, 160, 230)],
         species=[
             species("proton", 0.93827, "data_dynamic_proton1",
                     "/eos/user/s/sjamoldi/lambda/data/data.root", 2212, "lam_trk1", False),
             species("pion", 0.13957, PION_DATA_DIR,
                     "/eos/user/s/sjamoldi/k_short/data/data.root", 211,
                     ["ks_trk1", "ks_trk2"], False,
                     vtx="ks", qt_min=0.11, mother_pdg=310, p_min=0.1, vz_abs=True),
         ]),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
for smp in SAMPLES:
    for sp in smp["species"]:
        if not os.path.isdir(sp["fit_dir"]):
            sys.exit(f"ERROR: fit_dir of {smp['name']}/{sp['name']} not found: {sp['fit_dir']}")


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


def momenta(sp):
    "Momenta of the candidates entering the fits (all tracks of the species)."
    out = []
    for pfx in sp["pfxs"]:
        p_br, d_br = f"{pfx}_p", f"{pfx}_dEdx_wires_value"
        pdg_br, mom_br = f"{pfx}_truePdg", f"{pfx}_trueMotherPdg"
        br = [p_br, d_br, sp["vx"], sp["vy"], sp["vz"], sp["qt"]]
        if sp["truth"]:
            br.append(pdg_br)
            if sp["require_mother"]:
                br.append(mom_br)
        a = uproot.concatenate(f"{sp['ntuple']}:{TREE_NAME}", br, library="ak")
        vz = abs(a[sp["vz"]]) if sp["vz_abs"] else a[sp["vz"]]
        sel = ((np.sqrt(a[sp["vx"]] ** 2 + a[sp["vy"]] ** 2) < sp["lxy_max"])
               & (vz < sp["vz_max"]) & (a[sp["qt"]] > sp["qt_min"])
               & (a[d_br] > 0))
        if sp["truth"]:
            sel = sel & (abs(a[pdg_br]) == sp["true_pdg"])
            if sp["require_mother"]:
                sel = sel & (abs(a[mom_br]) == sp["mother_pdg"])
        out.append(ak.to_numpy(ak.flatten(a[p_br][sel], axis=None)))
    return np.concatenate(out).astype(np.float64)


def points(sp):
    means = parse_fit_parameters(os.path.join(sp["fit_dir"], "fit_parameters.txt"))
    edges = read_bin_edges(os.path.join(sp["fit_dir"], "bin_edges.txt"))
    p_lows = [p for p in sorted(means)
              if sp["p_min"] - EPS <= p < sp["p_max"] - EPS and p in edges]
    p_all = momenta(sp)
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
    "Joint chi2 minimisation with ROOT's Minuit2 (no external package needed)."
    sps = smp["species"]
    names = ("P2", "P3", "P4", "P5")

    def fcn(x):
        par = (x[0], x[1], x[2], x[3])
        k = x[4]
        tot = 0.0
        for i, sp in enumerate(sps):
            scale = k if i == 1 else 1.0
            tot += float(np.sum(((sp["y"] - scale * bb(sp["bg"], par)) / sp["ey"]) ** 2))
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
    ndf = sum(len(sp["y"]) for sp in sps) - (5 if FREE_PION_SCALE else 4)
    chi2 = mini.MinValue()
    smp["chi2"], smp["ndf"] = chi2, ndf
    print(f"\n[{smp['label']}] converged = {ok}, status = {mini.Status()}, "
          f"cov status = {mini.CovMatrixStatus()} (3 = accurate)")
    print(f"  chi2/ndf = {chi2:.1f}/{ndf} = {chi2 / ndf:.2f}")
    if FREE_PION_SCALE:
        print(f"  pion scale k = {x[4]:.4f} +- {err[4]:.4f}")
    for i, sp in enumerate(sps):
        k = smp["k"][0] if i == 1 else 1.0
        c = np.sum(((sp["y"] - k * bb(sp["bg"], smp["par"])) / sp["ey"]) ** 2)
        print(f"  {sp['name']}: chi2 = {c:.1f} for {len(sp['y'])} points")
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
    lo = min(sp["bg"].min() for sp in sps) * 0.8
    hi = max(sp["bg"].max() for sp in sps) * 1.2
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
        g = ROOT.TGraphErrors(len(sp["y"]))
        for i in range(len(sp["y"])):
            g.SetPoint(i, sp["bg"][i], sp["y"][i])
            g.SetPointError(i, 0, sp["ey"][i])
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

    p2.cd()
    mg2 = ROOT.TMultiGraph()
    for sp, rgb, mk in zip(sps, smp["rgb"], (20, 24)):
        fr = bb(sp["bg"], smp["par"])
        g = ROOT.TGraphErrors(len(sp["y"]))
        for i in range(len(sp["y"])):
            g.SetPoint(i, sp["bg"][i], sp["y"][i] / fr[i])
            g.SetPointError(i, 0, sp["ey"][i] / fr[i])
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
    c.SaveAs(os.path.join(OUTPUT_DIR, f"megafit_{smp['name']}.pdf"))
    c.Close()


for smp in SAMPLES:
    for sp in smp["species"]:
        points(sp)
        print(f"[{smp['label']}/{sp['name']}] {len(sp['y'])} points")
    joint_fit(smp)
    plot(smp)
"""
import os, sys, ast
import numpy as np
import uproot
import awkward as ak
import ROOT
ROOT.gROOT.SetBatch(True)

# --------------------------------------------------------------------------
# Configuration. One joint Bethe-Bloch fit per sample type (MC, data), with
# parameters shared by all species; the mass enters only through
# beta*gamma = p/m.
# --------------------------------------------------------------------------
TREE_NAME = "events"
OUTPUT_DIR = "megafit"
FREE_PION_SCALE = False     # True: free scale k on the second species (universality test)
SHOW_BANDS = True
MEAN_IDX = 0                # first entry of each line of fit_parameters.txt = peak position
EPS = 1e-9
N_GRID = 300
REL_RANGE = 0.08

# Region of beta*gamma entering the chi2 (None = no limit). Points outside it
# are still drawn, but do not contribute to the fit.
BG_FIT_MIN = 0.6
BG_FIT_MAX = 200
SHOW_ONLY_FIT_REGION = True   # True: draw only the points, curve and axis range inside the fit region


def species(name, mass, fit_dir, ntuple, pdg, pfx, truth, vtx="lam", qt_min=0.05,
            p_min=0.65, p_max=20.0, require_mother=False, mother_pdg=3122, vz_abs=False,
            lxy_max=30.0, vz_max=100.0):
    """pfx: track prefix, or a list of prefixes if several tracks enter the fits."""
    pfxs = [pfx] if isinstance(pfx, str) else list(pfx)
    return dict(name=name, mass=mass, fit_dir=fit_dir, ntuple=ntuple, true_pdg=pdg,
                truth=truth, p_min=p_min, p_max=p_max, pfxs=pfxs,
                vx=f"{vtx}_vx", vy=f"{vtx}_vy", vz=f"{vtx}_vz", qt=f"{vtx}_qt",
                lxy_max=lxy_max, vz_max=vz_max, vz_abs=vz_abs, qt_min=qt_min,
                require_mother=require_mother, mother_pdg=mother_pdg)


PION_MC_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/MC_range_dynamic"
PION_DATA_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/k_short/bethe_bloch/data_range_dynamic"

SAMPLES = [
    dict(name="mc", label="MC truth", rgb=[(0, 0, 0), (120, 120, 120)],
         species=[
             species("proton", 0.93827, "MC_range_truth_dynamic_proton1",
                     "/eos/user/s/sjamoldi/lambda/mc/mc.root", 2212, "lam_trk1", True,
                     vtx="lam", qt_min=0.05, lxy_max=30.0, vz_max=100.0, vz_abs=False),
             species("pion", 0.13957, PION_MC_DIR,
                     "/eos/user/s/sjamoldi/k_short/mc/combined.root", 211,
                     ["ks_trk1", "ks_trk2"], True,          # use "ks_trk1" alone if only track 1 was fitted
                     vtx="ks", qt_min=0.11, lxy_max=30.0, vz_max=100.0, vz_abs=True,
                     mother_pdg=310, p_min=0.1),
         ]),
    dict(name="data", label="Data", rgb=[(41, 98, 211), (120, 160, 230)],
         species=[
             species("proton", 0.93827, "data_dynamic_proton1",
                     "/eos/user/s/sjamoldi/lambda/data/data.root", 2212, "lam_trk1", False,
                     vtx="lam", qt_min=0.05, lxy_max=30.0, vz_max=100.0, vz_abs=False),
             species("pion", 0.13957, PION_DATA_DIR,
                     "/eos/user/s/sjamoldi/k_short/data/data.root", 211,
                     ["ks_trk1", "ks_trk2"], False,
                     vtx="ks", qt_min=0.11, lxy_max=30.0, vz_max=100.0, vz_abs=True,
                     mother_pdg=310, p_min=0.1),
         ]),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
for smp in SAMPLES:
    for sp in smp["species"]:
        if not os.path.isdir(sp["fit_dir"]):
            sys.exit(f"ERROR: fit_dir of {smp['name']}/{sp['name']} not found: {sp['fit_dir']}")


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


def momenta(sp):
    """Momenta of the candidates entering the fits (all tracks of the species)."""
    out = []
    for pfx in sp["pfxs"]:
        p_br, d_br = f"{pfx}_p", f"{pfx}_dEdx_wires_value"
        pdg_br, mom_br = f"{pfx}_truePdg", f"{pfx}_trueMotherPdg"
        br = [p_br, d_br, sp["vx"], sp["vy"], sp["vz"], sp["qt"]]
        if sp["truth"]:
            br.append(pdg_br)
            if sp["require_mother"]:
                br.append(mom_br)
        a = uproot.concatenate(f"{sp['ntuple']}:{TREE_NAME}", br, library="ak")
        vz = abs(a[sp["vz"]]) if sp["vz_abs"] else a[sp["vz"]]
        sel = ((np.sqrt(a[sp["vx"]] ** 2 + a[sp["vy"]] ** 2) < sp["lxy_max"])
               & (vz < sp["vz_max"]) & (a[sp["qt"]] > sp["qt_min"])
               & (a[d_br] > 0))
        if sp["truth"]:
            sel = sel & (abs(a[pdg_br]) == sp["true_pdg"])
            if sp["require_mother"]:
                sel = sel & (abs(a[mom_br]) == sp["mother_pdg"])
        out.append(ak.to_numpy(ak.flatten(a[p_br][sel], axis=None)))
    return np.concatenate(out).astype(np.float64)


def points(sp):
    means = parse_fit_parameters(os.path.join(sp["fit_dir"], "fit_parameters.txt"))
    edges = read_bin_edges(os.path.join(sp["fit_dir"], "bin_edges.txt"))
    p_lows = [p for p in sorted(means)
              if sp["p_min"] - EPS <= p < sp["p_max"] - EPS and p in edges]
    p_all = momenta(sp)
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
    """Joint chi2 minimisation with ROOT's Minuit2 (no external package needed)."""
    sps = smp["species"]
    names = ("P2", "P3", "P4", "P5")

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
    c.SaveAs(os.path.join(OUTPUT_DIR, f"megafit_1_{smp['name']}.pdf"))
    c.Close()


for smp in SAMPLES:
    for sp in smp["species"]:
        points(sp)
        print(f"[{smp['label']}/{sp['name']}] {len(sp['y'])} points")
    joint_fit(smp)
    plot(smp)