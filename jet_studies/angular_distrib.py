import os
import ROOT

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

BASE = "/eos/user/m/mdefranc/scratch/ntuple_production/stage1_dfinal_newvars_20261019"
PATHS = {"mc": f"{BASE}/mc/*.root", "data": f"{BASE}/data/*.root"}
TREE_NAME = "events"

output_dir = "jet_pair_cosines"
os.makedirs(output_dir, exist_ok=True)

# Optional event selection applied to both samples, as an RDataFrame expression
# (e.g. a ClassBitset veto). Empty string = no selection.
EVENT_SELECTION = ""

# Which track pairs within a jet are used: "all", "os" (opposite sign) or "ss" (same sign)
PAIR_MODE = "all"
MIN_TRACKS = 2           # jets with fewer charged tracks are skipped

# Branch prefix of the per-candidate branches (doubly nested: outer = jet, inner = candidate).
# Directions are auto-detected: (px, py, pz) if present, otherwise (theta, phi) in radians.
PREFIX = "pfcand_"
DIRECTION_BRANCHES = None   # e.g. ("pfcand_px", "pfcand_py", "pfcand_pz")
CHARGE_BRANCH = None        # e.g. "pfcand_charge"; None = auto-detect

# (label, cos_min, cos_max, n_bins)
RANGES = [
    ("full", -1.0, 1.0, 100),
    ("zoom", 0.8, 1.0, 100),
]
LOG_Y = True
NORMALIZE = True         # True: both samples scaled to the fraction of all pairs in the full range

ROOT.gInterpreter.Declare(r'''
#include "ROOT/RVec.hxx"
#include <cmath>
#include <vector>
#include <algorithm>

// cos of the angle between two vectors; returns 2 (invalid) for a zero-length vector
inline double cos_angle(double ax, double ay, double az, double bx, double by, double bz) {
  double na = std::sqrt(ax * ax + ay * ay + az * az);
  double nb = std::sqrt(bx * bx + by * by + bz * bz);
  if (na <= 0 || nb <= 0) return 2.0;
  double c = (ax * bx + ay * by + az * bz) / (na * nb);
  return std::max(-1.0, std::min(1.0, c));
}

// mode: 0 = all pairs, 1 = opposite-sign pairs, 2 = same-sign pairs
inline bool pair_allowed(double qa, double qb, int mode) {
  if (mode == 0) return true;
  if (mode == 1) return qa * qb < 0;
  return qa * qb > 0;
}

// cos(theta) of all pairs of charged tracks inside each jet, for all jets of the event
template <typename T, typename Q>
ROOT::VecOps::RVec<double> jet_pair_cos_xyz(const ROOT::VecOps::RVec<ROOT::VecOps::RVec<T>>& px,
                                            const ROOT::VecOps::RVec<ROOT::VecOps::RVec<T>>& py,
                                            const ROOT::VecOps::RVec<ROOT::VecOps::RVec<T>>& pz,
                                            const ROOT::VecOps::RVec<ROOT::VecOps::RVec<Q>>& q,
                                            int mode, int min_tracks) {
  ROOT::VecOps::RVec<double> out;
  for (size_t j = 0; j < px.size(); ++j) {
    std::vector<size_t> idx;
    for (size_t i = 0; i < px[j].size(); ++i)
      if (q[j][i] != 0) idx.push_back(i);
    if ((int)idx.size() < min_tracks) continue;
    for (size_t a = 0; a < idx.size(); ++a) {
      for (size_t b = a + 1; b < idx.size(); ++b) {
        size_t ia = idx[a], ib = idx[b];
        if (!pair_allowed(q[j][ia], q[j][ib], mode)) continue;
        double c = cos_angle(px[j][ia], py[j][ia], pz[j][ia], px[j][ib], py[j][ib], pz[j][ib]);
        if (c <= 1.0) out.push_back(c);
      }
    }
  }
  return out;
}

template <typename T, typename Q>
ROOT::VecOps::RVec<double> jet_pair_cos_angles(const ROOT::VecOps::RVec<ROOT::VecOps::RVec<T>>& theta,
                                               const ROOT::VecOps::RVec<ROOT::VecOps::RVec<T>>& phi,
                                               const ROOT::VecOps::RVec<ROOT::VecOps::RVec<Q>>& q,
                                               int mode, int min_tracks) {
  ROOT::VecOps::RVec<double> out;
  for (size_t j = 0; j < theta.size(); ++j) {
    std::vector<size_t> idx;
    for (size_t i = 0; i < theta[j].size(); ++i)
      if (q[j][i] != 0) idx.push_back(i);
    if ((int)idx.size() < min_tracks) continue;
    for (size_t a = 0; a < idx.size(); ++a) {
      for (size_t b = a + 1; b < idx.size(); ++b) {
        size_t ia = idx[a], ib = idx[b];
        if (!pair_allowed(q[j][ia], q[j][ib], mode)) continue;
        double ta = theta[j][ia], pa = phi[j][ia], tb = theta[j][ib], pb = phi[j][ib];
        double c = cos_angle(std::sin(ta) * std::cos(pa), std::sin(ta) * std::sin(pa), std::cos(ta),
                             std::sin(tb) * std::cos(pb), std::sin(tb) * std::sin(pb), std::cos(tb));
        if (c <= 1.0) out.push_back(c);
      }
    }
  }
  return out;
}
''')

MODES = {"all": 0, "os": 1, "ss": 2}
mode = MODES[PAIR_MODE]

# --------------------------------------------------------------------------
# Booking: one RDataFrame per sample, same selection and same pair definition
# --------------------------------------------------------------------------
dfs = {name: ROOT.RDataFrame(TREE_NAME, path) for name, path in PATHS.items()}
columns = [str(c) for c in dfs["mc"].GetColumnNames()]


def find_direction_columns():
    if DIRECTION_BRANCHES is not None:
        return DIRECTION_BRANCHES
    xyz = tuple(PREFIX + s for s in ("px", "py", "pz"))
    if all(c in columns for c in xyz):
        return xyz
    ang = tuple(PREFIX + s for s in ("theta", "phi"))
    if all(c in columns for c in ang):
        return ang
    available = sorted(c for c in columns if c.startswith(PREFIX))
    raise SystemExit("No direction branches found. Set DIRECTION_BRANCHES. Available branches:\n  "
                     + "\n  ".join(available))


def find_charge_column():
    if CHARGE_BRANCH is not None:
        return CHARGE_BRANCH
    for c in (PREFIX + "charge", PREFIX + "q"):
        if c in columns:
            return c
    available = sorted(c for c in columns if c.startswith(PREFIX))
    raise SystemExit("No charge branch found. Set CHARGE_BRANCH. Available branches:\n  "
                     + "\n  ".join(available))


dir_cols = find_direction_columns()
charge_col = find_charge_column()
print(f"Directions from {dir_cols}; charged tracks: {charge_col} != 0; pairs: {PAIR_MODE}")

if len(dir_cols) == 3:
    expr = f"jet_pair_cos_xyz({dir_cols[0]}, {dir_cols[1]}, {dir_cols[2]}, {charge_col}, {mode}, {MIN_TRACKS})"
else:
    expr = f"jet_pair_cos_angles({dir_cols[0]}, {dir_cols[1]}, {charge_col}, {mode}, {MIN_TRACKS})"

hists, n_events, n_pairs = {}, {}, {}
for name, df in dfs.items():
    if EVENT_SELECTION:
        df = df.Filter(EVENT_SELECTION, "event_selection")
    n_events[name] = df.Count()
    df = df.Define("pair_cos", expr).Define("n_pair_cos", "(double)pair_cos.size()")
    n_pairs[name] = df.Sum("n_pair_cos")
    for label, lo, hi, nb in RANGES:
        hists[(name, label)] = df.Histo1D((f"h_{name}_{label}", "", nb, lo, hi), "pair_cos")

for name in dfs:
    print(f"{name:5s}: {int(n_events[name].GetValue())} events, "
          f"{int(n_pairs[name].GetValue())} track pairs")

# --------------------------------------------------------------------------
# Plots: data (points) and MC (filled) overlaid, with the data/MC ratio below
# --------------------------------------------------------------------------
mc_colour = ROOT.TColor.GetColor(3, 171, 197)
keep = []
for label, lo, hi, nb in RANGES:
    h_mc = hists[("mc", label)].GetValue().Clone(f"mc_{label}")
    h_da = hists[("data", label)].GetValue().Clone(f"data_{label}")
    for hist in (h_mc, h_da):
        hist.Sumw2()
    if NORMALIZE:
        h_mc.Scale(1.0 / n_pairs["mc"].GetValue())
        h_da.Scale(1.0 / n_pairs["data"].GetValue())

    canvas = ROOT.TCanvas(f"c_{label}", " ", 800, 800)
    top = ROOT.TPad(f"top_{label}", "", 0, 0.3, 1, 1)
    bot = ROOT.TPad(f"bot_{label}", "", 0, 0, 1, 0.3)
    top.SetBottomMargin(0.02)
    top.SetLeftMargin(0.14)
    top.SetLogy(LOG_Y)
    bot.SetTopMargin(0.03)
    bot.SetBottomMargin(0.35)
    bot.SetLeftMargin(0.14)
    top.Draw()
    bot.Draw()

    top.cd()
    h_mc.SetStats(0)
    h_mc.SetFillColorAlpha(mc_colour, 0.45)
    h_mc.SetLineColor(mc_colour)
    h_mc.SetLineWidth(2)
    ymax = max(h_mc.GetMaximum(), h_da.GetMaximum())
    h_mc.SetMaximum(1.5 * ymax if not LOG_Y else 5.0 * ymax)
    h_mc.SetMinimum(1e-7 if (LOG_Y and NORMALIZE) else (0.5 if LOG_Y else 0.0))
    h_mc.SetTitle(";;" + ("Fraction of pairs per bin" if NORMALIZE else "Pairs per bin"))
    h_mc.GetXaxis().SetLabelSize(0)
    h_mc.GetYaxis().SetTitleSize(0.05)
    h_mc.GetYaxis().SetLabelSize(0.045)
    h_mc.Draw("HIST")
    h_da.SetMarkerStyle(20)
    h_da.SetMarkerSize(0.8)
    h_da.SetLineColor(ROOT.kBlack)
    h_da.SetMarkerColor(ROOT.kBlack)
    h_da.Draw("E SAME")

    leg = ROOT.TLegend(0.16, 0.76, 0.50, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.AddEntry(h_da, "Data", "PE")
    leg.AddEntry(h_mc, "MC", "F")
    leg.Draw()

    bot.cd()
    ratio = h_da.Clone(f"ratio_{label}")
    ratio.Divide(h_mc)
    ratio.SetTitle(";cos#theta (track pairs in the same jet);Data / MC")
    ratio.GetYaxis().SetRangeUser(0.93, 1.05)
    ratio.GetYaxis().SetNdivisions(505)
    ratio.GetXaxis().SetTitleSize(0.12)
    ratio.GetXaxis().SetLabelSize(0.10)
    ratio.GetYaxis().SetTitleSize(0.10)
    ratio.GetYaxis().SetLabelSize(0.09)
    ratio.GetYaxis().SetTitleOffset(0.5)
    ratio.SetStats(0)
    ratio.Draw("E")
    line = ROOT.TLine(lo, 1.0, hi, 1.0)
    line.SetLineStyle(2)
    line.Draw()

    keep += [h_mc, h_da, ratio, leg, line, top, bot]
    for ext in ("pdf", "png"):
        canvas.SaveAs(os.path.join(output_dir, f"jet_pair_cos_{PAIR_MODE}_{label}.{ext}"))
    canvas.Close()

print(f"\nPlots saved in '{output_dir}/'")