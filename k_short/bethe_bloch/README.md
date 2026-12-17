# dE/dx calibration fits with $K_S^0 \to \pi^+\pi^-$ daughters

`dedx_fit_unified.py` measures the position and width of the wire-based dE/dx distribution (`dEdx_wires_value`) of $K_S^0$ daughter tracks as a function of momentum. It runs on data and on simulation with an identical procedure, so that the two can be compared bin by bin. The same script covers three configurations: data, MC without truth requirements, and MC restricted to truth-matched pions.

## Method

**Selection.** The $K_S^0$ decay vertex must satisfy $r < 30$ and `|ks_vz| < 100`, so that the decay occurs before the TPC. The Armenteros-Podolanski variable $q_\mathrm{T}$ must exceed 0.11, which removes electrons from photon conversions and $\Lambda$ decays. Both daughter tracks are pooled into a single sample, and candidates with dE/dx $\leq 0$ are discarded as unphysical. In MC with the `--pdg` option, only tracks with $|\text{pdg}| = 211$ are kept.

**Momentum binning.** The bin edges are defined by the data. From 0.4 to 5 GeV, each bin contains $10^4$ candidates (the last dynamic bin absorbs the remainder), and from 5 to 20 GeV the bins have a fixed width of 1 GeV. The data run writes the edges to `bin_edges.txt`, and every MC run reads them from this file. All samples therefore share exactly the same binning, although the per-bin statistics in MC differ from $10^4$.

**Fit window.** In each bin, the window is centred on the median dE/dx of the candidates in that bin, with a half-width of 0.15. The centre is defined identically for all samples.

**Fit.** The dE/dx values inside the window are fitted with an unbinned extended Gaussian (RooFit), with free mean, width and yield. The mean starts at the maximum of a 25-bin histogram of the window, and the width starts at 0.06 within $[0.01, 0.15]$. The likelihood is offset for numerical stability. A $\chi^2/\mathrm{ndf}$ is computed on 25 display bins and shown with the pull distribution, which is for visual inspection only and does not enter the fit. A bin is skipped if it contains fewer than 30 candidates, or fewer than 30 inside the window.

## Usage

The output directory name is free. The data run must come first, because it produces the bin edges.

```
python dedx_fit_unified.py --sample data --outdir DATA_DIR
python dedx_fit_unified.py --sample mc --outdir MC_DIR --edges DATA_DIR/bin_edges.txt
python dedx_fit_unified.py --sample mc --outdir MC_PDG_DIR --edges DATA_DIR/bin_edges.txt --pdg
```

The script checks that the input matches `--sample` (MC is identified by the presence of the `ks_trk*_truePdg` branches), refuses `--pdg` on data, and refuses an MC run without `--edges`.

With `--dedx-corrected`, the MC fits use the dE/dx corrected for the sample length. `bethe.py` and the correction scripts take the same option, see "Simulation corrected for the sample length" in `lambda/README.md`.

## Output

Each run writes the following to its output directory.

| File | Content |
|---|---|
| `dedx_<p_low>_<p_high>_unbinned.png` | Fit and pull plot for each fitted bin |
| `fit_parameters.txt` | One line per fitted bin: `p_low: ['mean pm error', 'width pm error', 'N pm error']` |
| `bin_edges.txt` | One line per bin: `p_low p_high n_candidates n_in_window`, with `n_in_window = 0` for skipped bins |


## Notes

The dE/dx distribution is right-skewed, so the median lies slightly above the peak and the window is not exactly symmetric about the core. This affects data and MC in the same way, but it can make the fitted mean sensitive to the window width. The binning parameters, window half-widths and minimum entries are set in the configuration block of the script.

# Bethe-Bloch parametrisation of the fitted dE/dx

`bethe.py` takes the per-bin dE/dx peak positions produced by `dedx_fit_unified.py` and fits a four-parameter ALEPH-style semi-empirical Bethe-Bloch curve to them. It processes up to three configurations in one run: `data`, `mc` (no truth requirement) and `mc_truth` (MC restricted to truth-matched pions). The three are fitted identically, and the results are written in a format intended for a later comparison.

## Method

**Input.** For each configuration the script reads `fit_parameters.txt` and `bin_edges.txt` from the output directory of the corresponding dE/dx fit. The fitted quantity is the first entry of each line of `fit_parameters.txt`, the Gaussian mean, with its fit uncertainty. Bins that appear in `fit_parameters.txt` but not in `bin_edges.txt`, and bins with a non-positive uncertainty, are dropped.

**Abscissa.** Each point is placed at the mean momentum of the candidates that entered the dE/dx fit of that bin, not at the geometric bin centre. This mean is computed from the ntuple with the selection of the dE/dx fits (decay radius $< 30$, `|ks_vz|` $< 100$, $q_\mathrm{T} > 0.11$, dE/dx $> 0$ for each daughter, and $|\text{pdg}| = 211$ for `mc_truth`). The two daughters are pooled. These cuts must stay identical to those of `dedx_fit_unified.py`.

**Model.** The mean dE/dx is described as a function of $\beta\gamma = p/m$, with the mass $m$ fixed to the pion mass:

$$\langle \mathrm{d}E/\mathrm{d}x \rangle = \frac{1}{\beta^{P_4}} \left( P_2 - \beta^{P_4} - \ln\left( P_3 + \frac{1}{(\beta\gamma)^{P_5}} \right) \right)$$

This is the ALEPH parametrisation with the overall scale $P_1$ set to 1, so four parameters $P_2$ to $P_5$ float. They keep their ALEPH labels. The fit uses the $\chi^2$ with the per-bin uncertainties on the fitted means, over the range 0.1 to 20 GeV.

**Pulls.** The plot shows $(y_\mathrm{data} - y_\mathrm{fit}) / \sigma_y$ for each point beneath the fit.

## Usage

Any subset of the three directories can be given. The output directory name is free.

```
python bethe.py --outdir BB_DIR \
    --data-dir DATA_DIR \
    --mc-dir MC_DIR \
    --mc-truth-dir MC_PDG_DIR
```

The directories are those written by the three runs of `dedx_fit_unified.py`. The script warns if the configurations do not use the same set of bins, because a point-by-point comparison then covers only the common bins.

## Output

Each configuration writes `bethe_bloch_<name>.json` and `bethe_bloch_<name>.pdf` to the output directory, with `<name>` being `data`, `mc` or `mc_truth`. The JSON file contains the following keys.

| Key | Content |
|---|---|
| `configuration`, `label` | Name and description of the configuration |
| `settings` | Particle, mass, fit range, selection, input paths and the formula |
| `fit` | Minuit `status`, covariance quality `cov_status`, `chi2`, `ndf`, `chi2_ndf`, `n_points` |
| `parameters` | For each of `P2` to `P5`: `value`, `error` |
| `parameter_order` | Ordered names of the parameters |
| `covariance`, `correlation` | Matrices over the four parameters, with rows and columns in the order of `parameter_order` |
| `points` | The fitted points: `p_low`, `p_high`, `p_mean`, `dedx`, `dedx_err` |

## Reading the results

```python
import json

names = ["data", "mc", "mc_truth"]
res = {n: json.load(open(f"BB_DIR/bethe_bloch_{n}.json")) for n in names}

for n, r in res.items():
    print(n, r["fit"]["chi2_ndf"])
    for p in r["parameter_order"]:
        d = r["parameters"][p]
        print(f"  {p} = {d['value']:.4f} +- {d['error']:.4f}")

# Difference of a parameter between data and MC, in units of the combined uncertainty
d, m = res["data"]["parameters"]["P3"], res["mc"]["parameters"]["P3"]
print((d["value"] - m["value"]) / (d["error"]**2 + m["error"]**2) ** 0.5)
```

The stored points allow ratio and overlay plots without refitting. The correlation matrix is needed for any comparison that propagates the parameter uncertainties to the curve, since the parameters are strongly correlated.

## Notes

The correlation between parameters is typically large, so differences in individual parameters between data and MC should be interpreted together with the full matrix, or by comparing the fitted curves. The fit quality of each configuration is stored in `fit`, and a `status` other than 0 or a `cov_status` below 3 indicates that the covariance matrix should not be trusted.

# Comparison of the Bethe-Bloch results

`compare.py` compares the Bethe-Bloch fits produced by `bethe.py` for the three configurations `data`, `mc_truth` (MC with truth-matched pions) and `mc` (MC without truth matching). It makes three comparisons: MC without truth matching over data, which quantifies the data and simulation agreement of the dE/dx response with the same selection in both, MC truth over data, and MC without truth over MC truth, which quantifies the effect of the truth-matching requirement.

## Method

**Input.** The script reads `bethe_bloch_<name>.json` from the output directory of `bethe.py`. The fitted parameters $P_2$ to $P_5$, their full covariance matrix, the pion mass and the fitted points are all taken from these files, so nothing is hard-coded. The script checks that the parameter order is as expected and that all files use the same mass and momentum range.

**Curves and bands.** The central curve of each sample is the four-parameter Bethe-Bloch function evaluated at the fitted parameters. Its $1\sigma$ band is the interval between the 16th and 84th percentiles of $5\times10^4$ toy curves, with parameters drawn from a multivariate Gaussian with the fitted covariance matrix. Using the full matrix is necessary because the parameters are strongly correlated. Toys that produce an undefined curve, which occurs when the argument of the logarithm becomes negative, are excluded and counted in a warning.

**Ratio of curves.** The ratio of the central curves is shown with a band obtained from the ratio of the toy curves, formed toy by toy.

**Ratio of points.** The fitted points of the two samples are divided bin by bin over the bins that both share, which is every bin when the MC reuses the data binning. The abscissa is the mean of the two bin-mean momenta, and the uncertainty is the quadrature sum of the two relative point uncertainties.

**Independence.** The two samples of each comparison are treated as independent. For data against MC this is correct. For the two MC samples it is an approximation, because the truth-matched candidates are a subset of the others, so the uncertainties on the ratio are overestimated and any significant deviation remains significant when the correlation is included.

## Usage

The output directory name is free.

```
python compare.py --bb-dir BB_DIR --outdir CMP_DIR
```

`BB_DIR` is the directory written by `bethe.py`. A comparison is skipped, with a message, if one of the two JSON files it needs is missing.

## Output

| File | Content |
|---|---|
| `compare_mc_over_data.pdf` | MC without truth matching and data: points, curves and bands, with the ratio MC / data beneath |
| `compare_mc_truth_over_data.pdf` | MC (truth) and data: points, curves and bands, with the ratio MC / data beneath |
| `compare_mc_over_mc_truth.pdf` | MC without and with truth matching: points, curves and bands, with the ratio no truth / truth beneath |

The upper pad shows the fitted $\langle \mathrm{d}E/\mathrm{d}x \rangle$ against momentum on a logarithmic axis. The lower pad shows the ratio of the curves as a line with its band, and the ratio of the points with their uncertainties, around unity. Each sample has the same colour in all plots: data in blue, MC with truth matching in pink and MC without it in green.

The script also prints, for a few momenta, the difference between the two central curves, the combined $1\sigma$ of the two bands, and their ratio. This gives a quick numerical measure of the significance of the difference as a function of momentum.

# dE/dx corrections from the $K_S$ pions

This directory contains the scripts that test a data/MC correction of the $\mathrm{d}E/\mathrm{d}x$ (wires) of the pions from $K_S \to \pi^+\pi^-$ decays. The correction is built from the Bethe-Bloch parametrisations of the fitted peak positions, and its quality is quantified with a two-sample $\chi^2/\mathrm{ndf}$ and the Kolmogorov-Smirnov distance between the data and the MC distributions. It is tested on the full $K_S$ sample and on the $K_S$ sample split by the opening angle of the two daughters.

## Scripts

| Script | Sample | Binning | Output |
|---|---|---|---|
| `correction_ks.py` | all selected $K_S$ pions | three momentum binnings, 1 to 20 GeV | one PDF per bin and `summary.txt` per binning |
| `dedx_ks_by_pair_angle.py` | $K_S$ pions, split by the opening angle of the daughters | 1 GeV bins, 5 to 10 GeV | PDF and PNG per momentum bin, `summary.txt` |

## Correction

Every MC pion has its $\mathrm{d}E/\mathrm{d}x$ multiplied by

$$
w(p) = \frac{\mathrm{BB}_\mathrm{data}(p)}{\mathrm{BB}_\mathrm{MC}(p)},
$$

evaluated at the momentum $p$ of the pion, where $\mathrm{BB}_\mathrm{data}$ and $\mathrm{BB}_\mathrm{MC}$ are the ALEPH-style Bethe-Bloch parametrisations of the $K_S$ pions in data and in MC selected like the data,

$$
\langle \mathrm{d}E/\mathrm{d}x \rangle (\beta\gamma) = \frac{1}{\beta^{P_4}} \left[ P_2 - \beta^{P_4} - \ln\!\left( P_3 + \frac{1}{(\beta\gamma)^{P_5}} \right) \right], \qquad \beta\gamma = \frac{p}{m}.
$$

The factor multiplies the $\mathrm{d}E/\mathrm{d}x$ of each pion and is not a histogram weight. The central parameters are read from the JSON files written by `bethe.py` of the $K_S$ analysis, which are looked up in `--ks-dir`.

| File | Content |
|---|---|
| `bethe_bloch_data.json` | $K_S$ pions in data |
| `bethe_bloch_mc.json` | $K_S$ pions in MC, without truth matching |

The particle mass is taken from the JSON files and must be the same in both. Each script warns if the fitted momentum range of the parametrisations does not cover the momentum range of the correction, in which case the correction is an extrapolation. The uncertainty of the parametrisations is not propagated, so the correction is applied with its central values only.

## $K_S$ selection

The selection is the one of the $K_S$ $\mathrm{d}E/\mathrm{d}x$ fits, and the two daughters are pooled. The ntuples are `/eos/user/s/sjamoldi/k_short/data/data.root` and `/eos/user/s/sjamoldi/k_short/mc/*/mc.root`, which can be changed with `--data-path` and `--mc-path` in `correction_ks.py`.

| Requirement | Value |
|---|---|
| $L_{xy} = \sqrt{v_x^2 + v_y^2}$ | $< 30$ |
| $\lvert v_z \rvert$ | $< 100$ |
| $q_T$ | $> 0.11$ |
| $\mathrm{d}E/\mathrm{d}x$ | $> 0$ |

The MC is selected like the data; `MC_REQUIRE_TRUTH_PION` adds $\lvert\mathrm{pdg}\rvert = 211$.

## Figures of merit

In every momentum bin, the normalised $\mathrm{d}E/\mathrm{d}x$ distributions of data, raw MC and corrected MC are drawn in the window $0.8 \le \mathrm{d}E/\mathrm{d}x < 2.0$, together with the ratios MC/data. For both the raw and the corrected MC, two figures of merit against the data are computed on the pions inside this window, and both are shown in the legend as single numbers.

The first is the two-sample $\chi^2/\mathrm{ndf}$ of the histograms of unweighted counts with 40 bins. With $n_i$ and $m_i$ the counts of data and MC in bin $i$ and $N$ and $M$ their totals, the $\chi^2$ is

$$
\chi^2 = \sum_i \frac{\left(\sqrt{M/N}\, n_i - \sqrt{N/M}\, m_i\right)^2}{n_i + m_i},
$$

summed over the bins with $n_i + m_i > 0$, so that the different sizes of the two samples are taken into account. The number of degrees of freedom is the number of these bins minus one. The second is the Kolmogorov-Smirnov distance $D$, the maximum difference between the empirical cumulative distributions of data and MC, computed on the unbinned values.

The numbers of each bin are also written to `summary.txt`, where $\chi^2$ and ndf are listed separately. For large samples, a small difference between the distributions already gives a large $\chi^2/\mathrm{ndf}$, so the values are meant to be compared between the raw and the corrected MC and not read against an absolute expectation.

## Full $K_S$ sample (`correction_ks.py`)

The script applies the correction to the pions of the sample it was derived on. This is a closure test. The correction is built from the fitted peak positions, so the test shows whether it also brings the full distributions into agreement, and it is not an independent validation.

Three momentum binnings run in one go, each in its own subdirectory of `--outdir`.

| Subdirectory | Bins |
|---|---|
| `1_20GeV_fine` | 1 to 2 GeV in 0.5 GeV bins, then 2 to 20 GeV in 1 GeV bins |
| `10_15_20GeV` | 10 to 15 GeV and 15 to 20 GeV |
| `8_20GeV_step3` | 8 to 20 GeV in 3 GeV bins |

Each subdirectory contains `dedx_dist_<p_low>_<p_high>.pdf` for every bin and a `summary.txt` with the columns `p_low p_high n_data n_mc chi2_raw ndf_raw chi2_corr ndf_corr ks_raw ks_corr`.

```bash
python correction_ks.py --ks-dir KS_BB_DIR --outdir OUT_DIR
```

## Opening angle of the daughters (`dedx_ks_by_pair_angle.py`)

The script tests the correction separately for the $K_S$ with a large and a small opening angle between the two daughters. Each pion keeps the angle of the $K_S$ it comes from, and both daughters are pooled. The sample is split at $\cos\theta = 0.996$ into the pairs with the larger opening angle ($\cos\theta < 0.996$) and the pairs with the smaller one ($\cos\theta \ge 0.996$). The selection above is applied to the track that is drawn, and the partner track is only used for the angle. The directions are taken from `ks_trk{1,2}_px`, `_py` and `_pz`, or from the costheta and phi, or theta and phi branches if these are absent, unless `DIRECTION_BRANCHES` is set.

The momentum bins are 1 GeV wide from 5 to 10 GeV. One canvas per bin shows the two angle classes side by side, each with the data, raw MC and corrected MC distributions, the ratios and the figures of merit in the legend. The output is `dedx_pair_angle_<p_low>_<p_high>.pdf` and `.png` for each bin, and `summary.txt` with one line per angle class and bin, with the columns `class p_low p_high n_data n_mc chi2_raw ndf_raw chi2_corr ndf_corr ks_raw ks_corr`.

```bash
python dedx_ks_by_pair_angle.py --ks-dir KS_BB_DIR --outdir OUT_DIR
```

## Consistency requirements

The $K_S$ selection in the scripts must be identical to that of the $K_S$ $\mathrm{d}E/\mathrm{d}x$ fits from which the JSON files come. Otherwise the correction describes different pions from those it is tested on.

## Requirements

The scripts require Python 3 with PyROOT, NumPy, `uproot` and `awkward`.