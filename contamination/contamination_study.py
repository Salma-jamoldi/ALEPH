"""Contamination of the dE/dx samples versus momentum, from MC truth.

contamination = fraction of selected candidates (dE/dx > 0) whose truth |pdg|
is not the target species.

  pions   (pfcand3)        : no selection / isChargedHad flag / conversion veto
  protons (Lambda track 1) : fit selection, with and without the |alpha| cut
  pions   (K_S daughters)  : fit selection
Every selection is shown before and after the dE/dx fit window of the
corresponding fit script.

Usage
  python contamination_study.py --pion-edges   PION_DATA_DIR/bin_edges.txt \
                                --proton-edges LAMBDA_DATA_DIR/bin_edges.txt \
                                --ks-edges     KS_DATA_DIR/bin_edges.txt
Without an --*-edges file, coarse default momentum bins are used.
"""
import argparse
import csv
import os
import sys

import numpy as np
import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--outdir", default="contamination_plots")
parser.add_argument("--flag", default="pfcand3_isChargedHad",
                    help="branch holding the charged-hadron flag")
parser.add_argument("--pion-edges", help="bin_edges.txt of the pfcand3 data fit")
parser.add_argument("--proton-edges", help="bin_edges.txt of the plain Lambda data fit")
parser.add_argument("--ks-edges", help="bin_edges.txt of the K_S data fit")
parser.add_argument("--dedx-corrected", action="store_true",
                    help="Lambda and K_S: place the fit window on the dE/dx corrected for the sample length")
args = parser.parse_args()

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration (same values as in the fit scripts) -------------------
TREE = "events"
DEDX = "dEdx_wires_valueCorr" if args.dedx_corrected else "dEdx_wires_value"   # Lambda and K_S
PION_MC = "/eos/user/s/sjamoldi/new/mc_try1.root"
LAMBDA_MC = "/eos/user/s/sjamoldi/lambda/mc/mc.root"
KS_MC = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"

CUT_HIGH_CHI2, CUT_LOW_CHI2 = 0.139, 0.144      # conversion veto
WINDOW = 0.15                                   # fit window: centre +- WINDOW
LXY_MAX, VZ_MAX = 30.0, 100.0
QT_MIN_LAMBDA, QT_MIN_KS = 0.05, 0.11
ALPHA_MAX, ALPHA_P_END = 0.65, 8.0

DEFAULT_EDGES = {
    "pion":   [1, 1.5, 2, 3, 4, 5, 7, 10, 14, 20],
    "proton": [0.65, 0.8, 1.0, 1.2, 1.6, 2.0, 2.5, 3.7, 5.5, 8.0, 11.5, 15.5],
    "ks":     [0.4, 0.7, 1.0, 1.5, 2, 3, 4, 5, 7, 10, 14, 20],
}

PURPLE = (109/255, 92/255, 160/255)
PINK = (211/255, 41/255, 104/255)
GREEN = (80/255, 173/255, 73/255)
RED = (148/255, 17/255, 59/255)
BLUE = (3/255, 171/255, 197/255)

SPECIES = {"e": 11, "mu": 13, "pi": 211, "K": 321, "p": 2212}
SPECIES_STYLE = {"e": (PINK, "e"), "mu": (GREEN, r"$\mu$"), "pi": (PURPLE, r"$\pi$"),
                 "K": (BLUE, "K"), "p": (RED, "p"), "other": ((0.6, 0.6, 0.6), "other")}

ROOT.gInterpreter.Declare(r'''
#include "ROOT/RVec.hxx"

// Identical to the veto in the pion fit script.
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
''')


# ---- helpers -------------------------------------------------------------
def require(df, names, path):
    have = {str(c) for c in df.GetColumnNames()}
    missing = [n for n in names if n not in have]
    if missing:
        hints = sorted(c for c in have if "had" in c.lower() or "pdg" in c.lower())
        sys.exit(f"{path}: missing branches {missing}\nSimilar branches: {hints}")


def flatten(column):
    if len(column) == 0:
        return np.array([], dtype=np.float64)
    return np.concatenate([np.asarray(v, dtype=np.float64) for v in column])


def read_edges(path, key):
    if path is None:
        print(f"[{key}] no bin_edges.txt given, using default bins")
        return np.array(DEFAULT_EDGES[key], dtype=float)
    arr = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    return np.unique(arr)


def wilson(k, n):
    """Fraction k/n with 68% Wilson interval, returned as (value, err_low, err_up)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    f = k / n
    den = 1 + 1 / n
    mid = (f + 0.5 / n) / den
    half = np.sqrt(f * (1 - f) / n + 0.25 / n**2) / den
    return f, max(f - (mid - half), 0), max(mid + half - f, 0)


def window_mask(p, dedx, sel, edges, centre):
    """Candidates of `sel` inside the fit window of their momentum bin. The centre
    is computed from all candidates of the selection, as in the fits without --pdg."""
    out = np.zeros(len(p), dtype=bool)
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = sel & (p >= lo) & (p < hi)
        if not in_bin.any():
            continue
        c = centre(dedx[in_bin])
        out |= in_bin & (dedx >= c - WINDOW) & (dedx < c + WINDOW)
    return out


def per_bin(p, pdg, sel, edges, target):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = sel & (p >= lo) & (p < hi)
        n = int(m.sum())
        row = {"p_low": lo, "p_high": hi, "n": n}
        cont = wilson(int((m & (pdg != target)).sum()), n)
        row["contamination_pct"], row["err_low_pct"], row["err_up_pct"] = (100 * v for v in cont)
        other = n
        for name, code in SPECIES.items():
            k = int((m & (pdg == code)).sum())
            other -= k
            row[f"pct_{name}"] = 100 * k / n if n else np.nan
        row["pct_other"] = 100 * other / n if n else np.nan
        rows.append(row)
    return rows


def study(tag, title, p, dedx, pdg, selections, edges, target_name, centre, p_max=None):
    """selections: list of (name, label, colour, mask)."""
    target = SPECIES[target_name]
    p_max = p_max or {}
    in_range = (p >= edges[0]) & (p < edges[-1]) & (dedx > 0)
    n_target_all = int((in_range & (pdg == target)).sum())

    fig, ax = plt.subplots(figsize=(9, 6))
    table = []
    print(f"\n=== {title} ({edges[0]:.3g} - {edges[-1]:.3g} GeV) ===")
    print(f"{'selection':<42}{'N':>10}{'contamination %':>18}{target_name + ' kept %':>14}")

    for name, label, colour, mask in selections:
        stop = p_max.get(name, edges[-1])
        e = edges[edges <= stop + 1e-9]
        if len(e) < 2:
            continue
        base = mask & in_range & (p < e[-1])
        windowed = window_mask(p, dedx, base, e, centre)
        for suffix, sel, style in (("", base, "--"), (" + fit window", windowed, "-")):
            rows = per_bin(p, pdg, sel, e, target)
            x = np.array([0.5 * (r["p_low"] + r["p_high"]) for r in rows])
            half = np.array([0.5 * (r["p_high"] - r["p_low"]) for r in rows])
            y = np.array([r["contamination_pct"] for r in rows])
            err = np.array([[r["err_low_pct"] for r in rows], [r["err_up_pct"] for r in rows]])
            ax.errorbar(x, y, yerr=err, xerr=half if suffix else None, color=colour,
                        ls=style, marker="o" if suffix else None, ms=4,
                        label=label + suffix)
            for r in rows:
                table.append({"selection": name + ("_window" if suffix else ""), **r})

            n = int(sel.sum())
            cont = wilson(int((sel & (pdg != target)).sum()), n)[0]
            # efficiency is only comparable for selections covering the full range
            eff = ((sel & (pdg == target)).sum() / n_target_all
                   if n_target_all and e[-1] == edges[-1] else np.nan)
            print(f"{label + suffix:<42}{n:>10}{100 * cont:>18.2f}{100 * eff:>14.1f}")

        # composition of the windowed sample
        rows = per_bin(p, pdg, windowed, e, target)
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        x = [r["p_low"] for r in rows]
        width = [r["p_high"] - r["p_low"] for r in rows]
        bottom = np.zeros(len(rows))
        for sp, (col, lab) in SPECIES_STYLE.items():
            if sp == target_name:
                continue
            h = np.nan_to_num([r[f"pct_{sp}"] for r in rows])
            ax2.bar(x, h, width=width, bottom=bottom, align="edge", color=col,
                    edgecolor="white", linewidth=0.5, label=lab)
            bottom += h
        ax2.set_xlabel("p [GeV]")
        ax2.set_ylabel("Contamination [%]")
        ax2.set_title(f"{title}: {label} + fit window")
        ax2.legend()
        fig2.tight_layout()
        fig2.savefig(os.path.join(args.outdir, f"composition_{tag}_{name}.png"), dpi=150)
        plt.close(fig2)

    ax.set_xlabel("p [GeV]")
    ax.set_ylabel("Contamination [%]")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"contamination_{tag}.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(args.outdir, f"contamination_{tag}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


os.makedirs(args.outdir, exist_ok=True)

# ---- pions from pfcand3: flag vs conversion veto -------------------------
df = ROOT.RDataFrame(TREE, PION_MC)
require(df, ["pfcand3_p", "pfcand3_dEdx_wires_value", "pfcand3_mc_pdg", args.flag], PION_MC)
df = df.Filter("pfcand3_p.size() > 0")
df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")
df = df.Define("veto_cand",
               "ROOT::VecOps::RVec<int>(pfcand3_p.size(), (int)pass_split(m_charge, tau3_pair_mee, "
               f"tau3_pair_chi2, {CUT_HIGH_CHI2}, {CUT_LOW_CHI2}))")
df = df.Define("flag_cand", f"ROOT::VecOps::RVec<int>({args.flag} != 0)")
arr = df.AsNumpy(["pfcand3_p", "pfcand3_dEdx_wires_value", "pfcand3_mc_pdg",
                  "veto_cand", "flag_cand"])
p = flatten(arr["pfcand3_p"])
dedx = flatten(arr["pfcand3_dEdx_wires_value"])
pdg = np.abs(flatten(arr["pfcand3_mc_pdg"]))
veto = flatten(arr["veto_cand"]) > 0
flag = flatten(arr["flag_cand"]) > 0

study("pion", "Pion sample (pfcand3)", p, dedx, pdg,
      [("nocut", "No rejection", "grey", np.ones(len(p), dtype=bool)),
       ("flag", "isChargedHad", BLUE, flag),
       ("veto", "Conversion veto", PINK, veto)],
      read_edges(args.pion_edges, "pion"), "pi", np.median)

# ---- protons from Lambda (track 1) ---------------------------------------
df = ROOT.RDataFrame(TREE, LAMBDA_MC)
require(df, ["lam_trk1_p", f"lam_trk1_{DEDX}", "lam_trk1_truePdg"], LAMBDA_MC)
df = df.Define("radius", "sqrt(lam_vx*lam_vx + lam_vy*lam_vy)")
df = df.Define("sel", f"radius < {LXY_MAX} && abs(lam_vz) < {VZ_MAX} && lam_qt > {QT_MIN_LAMBDA}")
df = df.Define("p_c", "lam_trk1_p[sel]")
df = df.Define("dedx_c", f"lam_trk1_{DEDX}[sel]")
df = df.Define("pdg_c", "lam_trk1_truePdg[sel]")
df = df.Define("alpha_c", f"ROOT::VecOps::RVec<int>(abs(lam_alpha[sel]) < {ALPHA_MAX})")
arr = df.AsNumpy(["p_c", "dedx_c", "pdg_c", "alpha_c"])
p = flatten(arr["p_c"])
dedx = flatten(arr["dedx_c"])
pdg = np.abs(flatten(arr["pdg_c"]))
alpha = flatten(arr["alpha_c"]) > 0

study("proton", r"Proton sample ($\Lambda$ track 1)", p, dedx, pdg,
      [("fit", "Fit selection", PURPLE, np.ones(len(p), dtype=bool)),
       ("alpha", r"Fit selection + $|\alpha|$ cut", PINK, alpha)],
      read_edges(args.proton_edges, "proton"), "p", np.median,
      p_max={"alpha": ALPHA_P_END})

# ---- pions from K_S (both daughters) -------------------------------------
df = ROOT.RDataFrame(TREE, KS_MC)
require(df, ["ks_trk1_truePdg", "ks_trk2_truePdg", f"ks_trk1_{DEDX}", f"ks_trk2_{DEDX}"], KS_MC)
df = df.Define("radius", "sqrt(ks_vx*ks_vx + ks_vy*ks_vy)")
df = df.Define("sel", f"radius < {LXY_MAX} && abs(ks_vz) < {VZ_MAX} && ks_qt > {QT_MIN_KS}")
for out, branch in (("p_c", "p"), ("dedx_c", DEDX), ("pdg_c", "truePdg")):
    df = df.Define(out, f"ROOT::VecOps::Concatenate(ks_trk1_{branch}[sel], ks_trk2_{branch}[sel])")
arr = df.AsNumpy(["p_c", "dedx_c", "pdg_c"])
p = flatten(arr["p_c"])
dedx = flatten(arr["dedx_c"])
pdg = np.abs(flatten(arr["pdg_c"]))

study("ks_pion", r"Pion sample ($K_S$ daughters)", p, dedx, pdg,
      [("fit", "Fit selection", PURPLE, np.ones(len(p), dtype=bool))],
      read_edges(args.ks_edges, "ks"), "pi", np.median)

print(f"\nPlots and tables saved in '{args.outdir}/'")