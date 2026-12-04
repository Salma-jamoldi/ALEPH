import os
import math
import ROOT

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)

output_dir = "pair_cosines_3prong_ordered"
os.makedirs(output_dir, exist_ok=True)

file_paths = "/eos/user/s/sjamoldi/new/data_try1.root"
tree_name = "events"

# Conversion veto (same cuts as the dynamic fit). Set APPLY_VETO = False to look
# at the sample before the veto.
APPLY_VETO = True
CUT_HIGH_CHI2 = 0.139    # cut on the pair with the higher chi2
CUT_LOW_CHI2 = 0.144     # cut on the pair with the lower chi2

# If True, an event is only used when all three tracks have dE/dx > 0 (as in the dE/dx fit)
REQUIRE_DEDX = False

# Histogram of cos(theta). Each event has three opening angles (one per track pair).
# They are sorted per event: "largest" = largest angle (smallest cos), then "middle",
# then "smallest" angle (largest cos). Ranges can be set per rank, e.g. (0.9, 1.0)
# for the smallest angle to resolve the small-angle region.
N_BINS = 40
COS_RANGES = {"largest": (0.95, 1.0), "middle": (0.95, 1.0), "smallest": (0.95, 1.0)}
SMALL_ANGLE = 0.2       # rad; fraction of events below this angle is printed
LOG_Y = False
NORMALIZE = False        # True: unit area

# Direction branches of the pfcand3 entries. Left as None they are auto-detected:
# (px, py, pz) if present, otherwise (theta, phi) in radians.
DIRECTION_BRANCHES = None   # e.g. ("pfcand3_px", "pfcand3_py", "pfcand3_pz")

# Charge branch of the pfcand3 entries. pfcand3 also holds the neutral candidates, so
# the three charged tracks are selected with charge != 0.
CHARGE_BRANCH = None        # e.g. "pfcand3_charge"; None = auto-detect

ROOT.gInterpreter.Declare(r'''
#include "ROOT/RVec.hxx"
#include <cmath>
#include <algorithm>

// Requires exactly two selected pairs; the pair with the lower chi2 must pass cut_low
// and the pair with the higher chi2 must pass cut_high.
template <typename TM, typename TV, typename TC>
bool pass_split(const ROOT::VecOps::RVec<TM>& mask,
                const ROOT::VecOps::RVec<TV>& mll,
                const ROOT::VecOps::RVec<TC>& chi2,
                double cut_high, double cut_low) {
  int idx[2];
  int n = 0;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (!mask[i]) continue;
    if (n == 2) return false;
    idx[n++] = (int)i;
  }
  if (n != 2) return false;
  int lo = (chi2[idx[0]] <= chi2[idx[1]]) ? idx[0] : idx[1];
  int hi = (lo == idx[0]) ? idx[1] : idx[0];
  return mll[lo] > cut_low && mll[hi] > cut_high;
}

// cos(theta) for the three pairs of the three charged tracks, returned in ascending
// order of cos(theta), i.e. {largest angle, middle angle, smallest angle}.
template <typename T>
ROOT::VecOps::RVec<double> sorted_cos(const ROOT::VecOps::RVec<T>& ux,
                                      const ROOT::VecOps::RVec<T>& uy,
                                      const ROOT::VecOps::RVec<T>& uz) {
  const int pa[3] = {0, 0, 1};
  const int pb[3] = {1, 2, 2};
  ROOT::VecOps::RVec<double> out(3);
  for (int k = 0; k < 3; ++k) {
    double ax = ux[pa[k]], ay = uy[pa[k]], az = uz[pa[k]];
    double bx = ux[pb[k]], by = uy[pb[k]], bz = uz[pb[k]];
    double na = std::sqrt(ax * ax + ay * ay + az * az);
    double nb = std::sqrt(bx * bx + by * by + bz * bz);
    double c = (ax * bx + ay * by + az * bz) / (na * nb);
    out[k] = std::max(-1.0, std::min(1.0, c));
  }
  std::sort(out.begin(), out.end());
  return out;
}
''')

# --------------------------------------------------------------------------
# Selection: the one of the dynamic fit, with exactly three charged tracks
# --------------------------------------------------------------------------
df = ROOT.RDataFrame(tree_name, file_paths)
columns = [str(c) for c in df.GetColumnNames()]


def find_direction_columns():
    if DIRECTION_BRANCHES is not None:
        return DIRECTION_BRANCHES, "cartesian"
    if all(c in columns for c in ("pfcand3_px", "pfcand3_py", "pfcand3_pz")):
        return ("pfcand3_px", "pfcand3_py", "pfcand3_pz"), "cartesian"
    if all(c in columns for c in ("pfcand3_theta", "pfcand3_phi")):
        return ("pfcand3_theta", "pfcand3_phi"), "angles"
    available = sorted(c for c in columns if c.startswith("pfcand3"))
    raise SystemExit("No direction branches found for the 3-prong tracks. "
                     "Set DIRECTION_BRANCHES. Available pfcand3 branches:\n  " + "\n  ".join(available))


def find_charge_column():
    if CHARGE_BRANCH is not None:
        return CHARGE_BRANCH
    for c in ("pfcand3_charge", "pfcand3_q"):
        if c in columns:
            return c
    available = sorted(c for c in columns if c.startswith("pfcand3"))
    raise SystemExit("No charge branch found for the pfcand3 entries. "
                     "Set CHARGE_BRANCH. Available pfcand3 branches:\n  " + "\n  ".join(available))


dir_cols, dir_kind = find_direction_columns()
charge_col = find_charge_column()
print(f"Track directions from {dir_cols} ({dir_kind}); charged tracks: {charge_col} != 0")

df = df.Filter("pfcand3_p.size() > 0")
n_all = df.Count()

df = df.Define("is_charged", f"{charge_col} != 0")
df = df.Filter("ROOT::VecOps::Sum(is_charged) == 3", "three_charged_tracks")
n_three = df.Count()

if APPLY_VETO:
    df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")
    df = df.Filter("ROOT::VecOps::Sum(m_charge) == 2", "two_selected_pairs")
    df = df.Define("pass_veto",
                   f"pass_split(m_charge, tau3_pair_mee, tau3_pair_chi2, {CUT_HIGH_CHI2}, {CUT_LOW_CHI2})")
    df = df.Filter("pass_veto", "mll_veto")

if dir_kind == "cartesian":
    df = df.Define("dir_x", dir_cols[0]).Define("dir_y", dir_cols[1]).Define("dir_z", dir_cols[2])
else:
    th, ph = dir_cols
    df = (df.Define("dir_x", f"sin({th}) * cos({ph})")
            .Define("dir_y", f"sin({th}) * sin({ph})")
            .Define("dir_z", f"cos({th})"))

# the three charged tracks only (the neutrals are dropped from every vector)
df = (df.Define("c_dx", "dir_x[is_charged]")
        .Define("c_dy", "dir_y[is_charged]")
        .Define("c_dz", "dir_z[is_charged]"))

if REQUIRE_DEDX:
    df = df.Define("c_dedx", "pfcand3_dEdx_wires_value[is_charged]")
    df = df.Filter("ROOT::VecOps::All(c_dedx > 0)", "dedx_all_three")

# three cos(theta) per event, sorted: index 0 = largest angle, 2 = smallest angle
df = df.Define("cos_sorted", "sorted_cos(c_dx, c_dy, c_dz)")

RANKS = {"largest": 0, "middle": 1, "smallest": 2}
RANK_LABELS = {
    "largest": "largest angle of the three pairs",
    "middle": "middle angle of the three pairs",
    "smallest": "smallest angle of the three pairs",
}

cos_small = math.cos(SMALL_ANGLE)
hists = {}
n_small = {}
for name, idx in RANKS.items():
    d = df.Define(f"cos_{name}", f"cos_sorted[{idx}]")
    lo, hi = COS_RANGES[name]
    hists[name] = d.Histo1D((f"h_{name}", "", N_BINS, lo, hi), f"cos_{name}")
    n_small[name] = d.Filter(f"cos_{name} > {cos_small}").Count()

n_final = df.Count()
report = df.Report()      # booked before the event loop so that no second loop is needed

print(f"events with at least one track     : {n_all.GetValue()}")
print(f"events with three charged tracks   : {n_three.GetValue()}")

h = {name: res.GetValue() for name, res in hists.items()}
N = int(n_final.GetValue())

# --------------------------------------------------------------------------
# Summary numbers (before normalisation)
# --------------------------------------------------------------------------
print(f"\nSelection: three charged tracks{', conversion veto' if APPLY_VETO else ''}"
      f"{', all tracks with dE/dx > 0' if REQUIRE_DEDX else ''}; N = {N} events")
for name in RANKS:
    hist = h[name]
    total = hist.Integral(0, hist.GetNbinsX() + 1)
    if total <= 0:
        print(f"  {name}: no entries")
        continue
    frac_small = int(n_small[name].GetValue()) / N
    print(f"  {name:9s}: mean cos = {hist.GetMean():.5f}, "
          f"theta < {SMALL_ANGLE * 1000:.0f} mrad = {100 * frac_small:.2f}%")

# --------------------------------------------------------------------------
# Plots: largest, middle and smallest angle side by side
# --------------------------------------------------------------------------
pink_flora = ROOT.TColor.GetColor(211, 41, 104)
blue_bloom = ROOT.TColor.GetColor(3, 171, 197)
green_layla = ROOT.TColor.GetColor(80, 173, 73)
COLORS = {"largest": blue_bloom, "middle": pink_flora, "smallest": green_layla}

canvas = ROOT.TCanvas("c_all", " ", 1500, 500)
canvas.Divide(3, 1)
keep = []
for k, name in enumerate(RANKS, start=1):
    pad = canvas.cd(k)
    pad.SetLeftMargin(0.14)
    pad.SetLogy(LOG_Y)

    hist = h[name]
    hist.SetStats(0)
    if NORMALIZE and hist.Integral() > 0:
        hist.Scale(1.0 / hist.Integral())
    hist.SetLineColor(COLORS[name])
    hist.SetLineWidth(3)
    hist.SetMaximum(1.4 * hist.GetMaximum())
    hist.SetMinimum(0.5 if (LOG_Y and not NORMALIZE) else (1e-4 if LOG_Y else 0.0))
    hist.SetTitle(f";cos#theta, {RANK_LABELS[name]};"
                  f"{'Normalized entries' if NORMALIZE else 'Entries'}")
    hist.Draw("HIST")

    leg = ROOT.TLegend(0.14, 0.78, 0.60, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.04)
    leg.AddEntry(hist, f"N = {N}", "L")
    leg.Draw()
    keep.append(leg)

suffix = "after_veto" if APPLY_VETO else "no_veto"
canvas.SaveAs(os.path.join(output_dir, f"cos_theta_ordered_{suffix}.pdf"))
canvas.SaveAs(os.path.join(output_dir, f"cos_theta_ordered_{suffix}.png"))
canvas.Close()

print(f"\nPlots saved in '{output_dir}/'")
report.Print()