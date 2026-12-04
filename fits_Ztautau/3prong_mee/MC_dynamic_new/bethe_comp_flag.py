import os
import numpy as np
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- configuration -------------------------------------------------------
# bin_edges.txt of the veto fit: this defines the binning for both selections
EDGES_DIR = "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fits_Ztautau/3prong_mee/MC_dynamic_new"
TREE = "events"
NTUPLE_VETO = "/eos/user/s/sjamoldi/new/mc_try1.root"    # file with the tau3_pair_* branches
NTUPLE_FLAG = "/eos/user/s/sjamoldi/new/mc.root"        # file used for the isChargedHad selection
CUT_HIGH_CHI2, CUT_LOW_CHI2 = 0.139, 0.142              # m_ll cuts, approach 1
OUT_DIR = "contamination_overlay"
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)

pink_flora = (211 / 255, 41 / 255, 104 / 255)
green_layla  = (80/255, 173/255, 73/255)

rows = np.loadtxt(os.path.join(EDGES_DIR, "bin_edges.txt"), ndmin=2)
p_low, p_high = rows[:, 0], rows[:, 1]

TRACK_BRANCHES = ["pfcand3_p", "pfcand3_dEdx_wires_value", "pfcand3_mc_pdg"]
PAIR_BRANCHES = ["tau3_pair_charge", "tau3_pair_converged", "tau3_pair_mee", "tau3_pair_chi2"]


def veto_mask(a):
    """Exactly two opposite-sign converged pairs; m_ll(lower chi2) > CUT_LOW_CHI2
    and m_ll(higher chi2) > CUT_HIGH_CHI2 (as pass_split in the fit script)."""
    m = (a["tau3_pair_charge"] == 0) & (a["tau3_pair_converged"] == 1)
    n_sel = ak.to_numpy(ak.sum(m, axis=1))
    mee = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_mee"][m], np.float64), 2, axis=1, clip=True), np.nan))
    chi = ak.to_numpy(ak.fill_none(ak.pad_none(
        ak.values_astype(a["tau3_pair_chi2"][m], np.float64), 2, axis=1, clip=True), np.nan))
    first_low = chi[:, 0] <= chi[:, 1]
    mll_low = np.where(first_low, mee[:, 0], mee[:, 1])
    mll_high = np.where(first_low, mee[:, 1], mee[:, 0])
    return (n_sel == 2) & (mll_low > CUT_LOW_CHI2) & (mll_high > CUT_HIGH_CHI2)


def flag_mask(a):
    return ak.to_numpy(ak.all(a["pfcand3_isChargedHad"] == 1, axis=1))


# label: (ntuple, extra branches, event-level mask, colour, tag)
selections = {
    r"$m_{\ell\ell}$ veto (no flag)": (NTUPLE_VETO, PAIR_BRANCHES, veto_mask, pink_flora, "veto"),
    "isChargedHad flag": (NTUPLE_FLAG, ["pfcand3_isChargedHad"], flag_mask, green_layla, "flag"),
}


def contamination(ntuple, extra_branches, mask_fn):
    a = uproot.concatenate(f"{ntuple}:{TREE}", TRACK_BRANCHES + extra_branches, library="ak")
    has_tracks = ak.to_numpy(ak.num(a["pfcand3_p"], axis=1) > 0)
    ev_sel = has_tracks & mask_fn(a)
    trk_sel = ev_sel & (a["pfcand3_dEdx_wires_value"] > 0)
    p = ak.to_numpy(ak.flatten(a["pfcand3_p"][trk_sel], axis=None)).astype(np.float64)
    apdg = np.abs(ak.to_numpy(ak.flatten(a["pfcand3_mc_pdg"][trk_sel], axis=None))).astype(int)
    is_el = apdg == 11

    n_tot = np.zeros(len(p_low), dtype=int)
    n_el = np.zeros(len(p_low), dtype=int)
    p_mean = 0.5 * (p_low + p_high)
    for i, (lo, hi) in enumerate(zip(p_low, p_high)):
        m = (p >= lo) & (p < hi)
        n_tot[i] = m.sum()
        n_el[i] = (m & is_el).sum()
        if m.any():
            p_mean[i] = p[m].mean()
    frac = np.divide(n_el, n_tot, out=np.zeros(len(p_low)), where=n_tot > 0)
    err = np.sqrt(frac * (1.0 - frac) / np.maximum(n_tot, 1))
    return int(ev_sel.sum()), len(ev_sel), p_mean, n_tot, n_el, frac, err


fig, ax = plt.subplots(figsize=(7, 5))
for label, (ntuple, extra, mask_fn, colour, tag) in selections.items():
    n_pass, n_all, p_mean, n_tot, n_el, frac, err = contamination(ntuple, extra, mask_fn)
    print(f"{label} [{os.path.basename(ntuple)}]: {n_pass}/{n_all} events, "
          f"{n_el.sum()} electrons / {n_tot.sum()} tracks = {100 * n_el.sum() / n_tot.sum():.3f} %")
    with open(os.path.join(OUT_DIR, f"electron_contamination_{tag}.txt"), "w") as f:
        f.write("# p_low p_high N N_electron fraction_percent error_percent\n")
        for i in range(len(p_low)):
            f.write(f"{p_low[i]:.6f} {p_high[i]:.6f} {n_tot[i]} {n_el[i]} "
                    f"{100 * frac[i]:.4f} {100 * err[i]:.4f}\n")
    ax.errorbar(p_mean, 100 * frac, yerr=100 * err, fmt="o", ms=4, color=colour, label=label)

ax.set_xscale("log")
ax.set_xlabel("p [GeV]")
ax.set_ylabel("Electron contamination [%]")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "electron_contamination_overlay.png"), dpi=150)