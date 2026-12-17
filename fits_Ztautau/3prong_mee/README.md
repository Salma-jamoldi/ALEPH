# dE/dx of the three-prong pions with the conversion veto: fits, Bethe-Bloch parametrisation and comparisons

This directory contains the analysis chain for the $\mathrm{d}E/\mathrm{d}x$ (wires) of the `pfcand3` candidates of the three-prong sample, with the $m_{ee}$ conversion veto applied. The chain fits the core of the $\mathrm{d}E/\mathrm{d}x$ distribution in momentum bins, parametrises the fitted peak position with an ALEPH-style Bethe-Bloch curve, compares the parametrisations of different samples and selections, and derives and tests a data/MC correction from the $K_S$ pions. A separate script studies the opening angles of the three charged tracks.

## Scripts

| Script | Purpose | Reads | Writes |
|---|---|---|---|
| `dedx_fit.py` | Gaussian-core fits of $\mathrm{d}E/\mathrm{d}x$ in momentum bins | ntuples | `fit_parameters.txt`, `bin_edges.txt`, one PNG per bin |
| `bethe.py` | Bethe-Bloch fit of the fitted peak positions | output of `dedx_fit.py`, ntuples | `bethe_bloch_<name>.json`, `bethe_bloch_<name>.pdf` |
| `bethe_comp.py` | comparison of data, MC and truth-matched MC (three-prong) | `bethe_bloch_<name>.json` | `compare_<tag>.pdf` |
| `ks_tau_comp.py` | comparison of the $K_S$ and three-prong parametrisations | `bethe_bloch_<name>.json` of both samples | `b_ks_vs_3prong_<name><suffix>.pdf` |
| `flag_vs_noflag.py` | comparison of the `isChargedHad` selection with the veto selection | `bethe_bloch_<name>.json` of both selections | `flag_vs_veto_<name>.pdf` |
| `correction.py` | $K_S$-based correction of the MC $\mathrm{d}E/\mathrm{d}x$ and its test in data | $K_S$ `bethe_bloch_<name>.json`, ntuples | PDF per momentum bin, `summary.txt` |
| `pair_cosines.py` | opening angles of the three charged tracks | data ntuple | `cos_theta_ordered_<suffix>.pdf` and `.png` |

All scripts read the tree `events`. The input ntuples are `/eos/user/s/sjamoldi/new/data_try1.root` and `/eos/user/s/sjamoldi/new/mc_try1.root`, set at the top of each script. The $K_S$ parametrisations used by `ks_tau_comp.py` and `correction.py` come from the separate $K_S$ analysis and have the same JSON format as those written by `bethe.py`.

## Selection

Events without a `pfcand3` candidate are discarded. The conversion veto then requires exactly two opposite-sign pairs with a converged vertex fit (`tau3_pair_charge == 0` and `tau3_pair_converged == 1`). The pair with the lower vertex-fit $\chi^2$ must have $m_{ee} > 0.144$ GeV, and the pair with the higher $\chi^2$ must have $m_{ee} > 0.139$ GeV. Candidates with $\mathrm{d}E/\mathrm{d}x \le 0$ are discarded as unphysical. In `dedx_fit.py` the veto is applied in RDataFrame, and in `bethe.py` and `correction.py` it is reproduced in awkward arrays with the same logic. The cut values are set in each of these scripts and must be identical in all of them.

Three configurations are studied. The truth-matched configuration requires, in addition, the truth PDG identifier and the same-vertex flag.

| Configuration | Sample | Fit command | Additional candidate requirements |
|---|---|---|---|
| `data` | data | `--sample data` | none |
| `mc` | MC | `--sample mc` | none |
| `mc_truth` | MC | `--sample mc --pdg` | $\lvert\mathrm{pdg}\rvert = 211$ and `jet3_same_vertex == 1` |

## Workflow

The bins are defined on the data and reused by the MC. The scripts are run in the following order.

```bash
# 1. Gaussian-core fits in momentum bins
python dedx_fit.py --sample data --outdir DATA_DIR
python dedx_fit.py --sample mc --outdir MC_DIR --edges DATA_DIR/bin_edges.txt
python dedx_fit.py --sample mc --outdir MC_PDG_DIR --edges DATA_DIR/bin_edges.txt --pdg

# 2. Bethe-Bloch parametrisation (any subset of the three directories can be given)
python bethe.py --outdir BB_DIR --data-dir DATA_DIR --mc-dir MC_DIR --mc-truth-dir MC_PDG_DIR

# 3. Comparisons
python bethe_comp.py --bb-dir BB_DIR --outdir CMP_DIR
python ks_tau_comp.py --ks-dir KS_BB_DIR --tau-dir BB_DIR --outdir KS_CMP_DIR [--suffix _veto]
python flag_vs_noflag.py --flag-dir BB_FLAG_DIR --veto-dir BB_DIR --outdir FLAG_CMP_DIR

# 4. Correction from the K_S pions
python correction.py --ks-dir KS_BB_DIR --outdir CORR_DIR --selection veto

# 5. Opening angles of the three tracks
python pair_cosines.py
```

## Gaussian-core fits (`dedx_fit.py`)

The momentum range is $1 \le p < 20$ GeV. For the data, the bin edges are computed such that each bin holds `N_PER_BIN = 250` candidates passing the selection. The last bin takes the remainder and holds between 250 and 499 candidates. For MC, `--edges` is mandatory and the edges of the data run are read from `bin_edges.txt`. The truth requirement of `--pdg` is applied to the fitted candidates but not to the definition of the edges.

Each bin is fitted independently. The fit window is centred on the median $\mu_0$ of the $\mathrm{d}E/\mathrm{d}x$ values in the bin and spans $[\mu_0 - 0.15,\, \mu_0 + 0.15]$, which restricts the fit to the core of the distribution. A bin with fewer than 30 candidates, or fewer than 30 inside the window, is skipped. The model is a Gaussian with a free yield,

$$
\mathrm{d}N/\mathrm{d}x = N\,\mathcal{G}(x;\,\mu,\,\sigma),
$$

fitted with an unbinned extended maximum-likelihood fit in RooFit. The parameters `mean1` ($\mu$), `width1` ($\sigma$) and `n_sig1` ($N$) float. The starting value of $\mu$ is the position of the maximum of a 25-bin histogram of the windowed values, and $\sigma$ starts at 0.06 and is bounded between 0.01 and 0.15. The fitted $\mu$ and $\sigma$ describe the truncated core and not the full moments of the distribution. The $\chi^2/\mathrm{ndf}$ shown in each plot is computed on a 25-bin display histogram and serves as a visual check only.

The outputs are `fit_parameters.txt` (one line `<p_low>: ['mean1 pm err', 'width1 pm err', 'N pm err']` per fitted bin), `bin_edges.txt` (columns `p_low p_high n_candidates n_in_window` for every bin, with `n_in_window = 0` for skipped bins) and one PNG with a pull panel per fitted bin. The RDataFrame cutflow of the two veto filters is printed at the end of the run.

## Bethe-Bloch parametrisation (`bethe.py`)

The script fits the fitted peak position `mean1` as a function of momentum, for each configuration given on the command line. The momentum of each point is the mean momentum of the candidates entering the fit of the bin, computed from the ntuple with the selection described above. It is not the geometric bin centre. A bin without candidates falls back to its centre and a warning is printed.

The function is the ALEPH semi-empirical form with the overall scale $P_1$ fixed to one,

$$
\langle \mathrm{d}E/\mathrm{d}x \rangle (\beta\gamma) = \frac{1}{\beta^{P_4}} \left[ P_2 - \beta^{P_4} - \ln\!\left( P_3 + \frac{1}{(\beta\gamma)^{P_5}} \right) \right],
$$

where $\beta\gamma = p/m$ and $\beta = p/\sqrt{p^2 + m^2}$, with the pion mass $m = 0.13957$ GeV. The four parameters keep their ALEPH labels $P_2, \dots, P_5$. All start at one and are bounded to $[0, 10]$ for $P_2$, $P_4$ and $P_5$ and to $[0, 50]$ for $P_3$. The $\chi^2$ minimisation runs over $1 \le p < 20$ GeV in ROOT. Only the uncertainty of the fitted peak position enters, on the $y$ axis. Since $\beta \to 1$ over most of the range, the parameters are strongly correlated, so the full covariance matrix is stored.

For each configuration `<name>`, the script writes `bethe_bloch_<name>.pdf`, with a pull panel, and `bethe_bloch_<name>.json`. All comparison scripts read the JSON file, which contains the following entries.

| Key | Content |
|---|---|
| `settings` | particle mass, fitted momentum range, recorded selection, input paths |
| `fit` | status, covariance quality, $\chi^2$, ndf, $\chi^2/\mathrm{ndf}$, number of points |
| `parameters`, `parameter_order` | value and uncertainty of $P_2, \dots, P_5$ |
| `covariance`, `correlation` | matrices, ordered as `parameter_order` |
| `points` | per bin: `p_low`, `p_high`, `p_mean`, `dedx`, `dedx_err` |

## Comparisons

In all comparison scripts, the curves are drawn with their central parameters, and the $1\sigma$ band is the 16th to 84th percentile of 50 000 toy curves drawn from a multivariate Gaussian with the fitted parameters and their full covariance matrix. Toys that produce non-finite values are excluded, with a warning. The ratio of two parametrisations is computed toy by toy. The two fits are treated as independent, so any correlation between them is neglected, and the ratio band is overestimated where the fits share events.

### Three-prong samples (`bethe_comp.py`)

The script compares the MC selected like the data, without truth matching, with the data (`compare_mc_over_data.pdf`), the truth-matched MC with the data (`compare_mc_truth_over_data.pdf`) and the MC without truth matching with the truth-matched MC (`compare_mc_over_mc_truth.pdf`). The main pad shows the points, curves and bands of both samples. The ratio pad shows the ratio of the curves with its band and the ratio of the fitted points, taken bin by bin over the bins common to both samples. The script requires the same particle mass and fitted momentum range in all JSON files, and skips a comparison if one of its files is missing.

### $K_S$ against three-prong pions (`ks_tau_comp.py`)

The script compares the parametrisation of the pions from $K_S$ decays with that of the three-prong pions, for `data`, `mc` and `mc_truth` (`--sample`). Each curve is drawn only over its own fitted range and the ratio over the range common to both. With `--no-fitted-range-only`, the curves, bands and the ratio are drawn over the whole range from `--xmin` (default 0.3 GeV) to the upper end of the fitted ranges, which extrapolates a curve outside its own fitted range.

The $K_S$ and the three-prong samples have different bins, so the fitted points cannot be divided bin by bin. Each point is therefore divided by the other sample's curve at its own momentum, and carries only its own error, since the uncertainty of the curve is the band. The option `--ratio-points` selects the $K_S$ points over the three-prong curve (`ks`, the default), the $K_S$ curve over the three-prong points (`tau`, open markers) or both. If the two samples share identical bins, the points are divided bin by bin with both errors combined. The option `--suffix` is appended to the output file names, which keeps the results for different three-prong selections apart.

### `isChargedHad` selection against veto selection (`flag_vs_noflag.py`)

The script compares the parametrisation obtained with the `isChargedHad` selection and no veto (`--flag-dir`) with that of the veto selection of this directory (`--veto-dir`). Both directories are `bethe.py` output directories, and the two selections are assumed to share the momentum bins, so the ratio veto/flag is taken bin by bin. The script checks the selection recorded in the JSON files: it stops if it does not correspond to the expected pairing, and warns if the truth requirements differ between the two runs. The axis ranges are determined from the curves and points, and can be fixed with `--y-range` and `--ratio-range`.

## Correction from the $K_S$ pions (`correction.py`)

The correction is derived on the $K_S$ pions and applied unchanged to the three-prong pions. Every MC candidate has its $\mathrm{d}E/\mathrm{d}x$ multiplied by

$$
w(p) = \frac{\mathrm{BB}_\mathrm{data}(p)}{\mathrm{BB}_\mathrm{MC}(p)},
$$

evaluated at the momentum of the candidate, where $\mathrm{BB}_\mathrm{data}$ and $\mathrm{BB}_\mathrm{MC}$ are the central Bethe-Bloch parametrisations of the $K_S$ pions in data and in MC selected like the data. They are read from `bethe_bloch_data.json` and `bethe_bloch_mc.json` in `--ks-dir`. The uncertainty of the parametrisations is not propagated. The script warns if the fitted range of the $K_S$ parametrisations does not cover 1 to 20 GeV.

In each momentum bin, the normalised $\mathrm{d}E/\mathrm{d}x$ distributions of data, raw MC and corrected MC are drawn in the window $0.8 \le \mathrm{d}E/\mathrm{d}x < 2.0$, together with the MC/data ratios. For both the raw and the corrected MC, two figures of merit against the data are computed on the candidates in this window. The first is the two-sample $\chi^2/\mathrm{ndf}$ of the 40-bin histograms of unweighted counts, with the totals of the two samples taken into account and ndf equal to the number of non-empty bins minus one. The second is the Kolmogorov-Smirnov distance $D$, the maximum difference between the empirical cumulative distributions, computed unbinned. Both are shown in the legend and written, together with $\chi^2$ and ndf separately, to `summary.txt`.

Three momentum binnings run in one go, each in its own subdirectory of `--outdir`: `1_20GeV_fine` (1 to 2 GeV in 0.5 GeV bins, then 2 to 20 GeV in 1 GeV bins), `10_15_20GeV` (the bins 10 to 15 GeV and 15 to 20 GeV) and `8_20GeV_step3` (8 to 20 GeV in 3 GeV bins). The option `--selection veto` reproduces the selection of this directory, while `--selection flag` requires `pfcand3_isChargedHad == 1` without the veto. The MC is selected like the data; `MC_REQUIRE_TRUTH_PION` and `MC_REQUIRE_SAME_VERTEX` add the truth and same-vertex requirements.

## Opening angles of the three tracks (`pair_cosines.py`)

The script selects the events with exactly three charged tracks, identified by a non-zero charge among the `pfcand3` entries, and applies the conversion veto (`APPLY_VETO`). It optionally requires $\mathrm{d}E/\mathrm{d}x > 0$ for all three tracks (`REQUIRE_DEDX`). The track directions are taken from `pfcand3_px`, `pfcand3_py` and `pfcand3_pz`, or from `pfcand3_theta` and `pfcand3_phi` if these are absent, and the charge branch is detected automatically unless `DIRECTION_BRANCHES` and `CHARGE_BRANCH` are set. The script reads the data ntuple only.

For each event, the cosines of the opening angles of the three track pairs are sorted, and the distributions of the largest, middle and smallest angle are drawn side by side in `cos_theta_ordered_after_veto.pdf` and `.png` (`cos_theta_ordered_no_veto` if the veto is switched off). The mean $\cos\theta$ of each distribution and the fraction of events with an angle below `SMALL_ANGLE` are printed.

## Consistency requirements

The veto cuts, the truth requirements, the momentum range and the particle mass must be identical in every script that applies them, because the bin-mean momenta in `bethe.py`, the bands in the comparison scripts and the selections in `correction.py` are only meaningful for the candidates that were fitted. The three `bethe.py` configurations must be produced from fits that share the data bin edges. The $K_S$ and the three-prong parametrisations must use the same particle mass, which is checked by the comparison scripts.

## Requirements

`dedx_fit.py` requires Python 3 with PyROOT including RooFit and NumPy. The remaining scripts require PyROOT and NumPy, and `bethe.py` and `correction.py` additionally require `uproot` and `awkward`.