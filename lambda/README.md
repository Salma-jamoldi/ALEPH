# dE/dx calibration fits with protons from $\Lambda$ decays

`dEdx_fits_unified.py` measures the position and width of the wire-based dE/dx distribution (`dEdx_wires_value`) of protons and antiprotons from $\Lambda \to p\pi^-$ and $\bar{\Lambda} \to \bar{p}\pi^+$ decays as a function of momentum. It follows the same procedure as the $K_S^0$ pion fits and covers the same three configurations: data, MC without truth requirements, and MC restricted to truth-matched protons and antiprotons. The three are processed identically so that they can be compared bin by bin.

## Method

**Selection.** The $\Lambda$ decay vertex must satisfy a transverse radius $r < 30$ and $\lvert$`lam_vz`$\rvert < 100$, so that the decay occurs before the TPC. The Armenteros-Podolanski variable $q_\mathrm{T}$ must exceed 0.05. Only track 1, the proton leg, is used, since track 2 is mostly not a proton. Candidates with dE/dx $\leq 0$ are discarded as unphysical. In MC with the `--pdg` option, only tracks with $\lvert\text{pdg}\rvert = 2212$ are kept, and no requirement is placed on the parent particle. The selection is identical for data and MC.

**Momentum binning.** The bin edges are defined by the data in three segments. From 0.65 to 1.2 GeV, each bin contains 300 candidates. From 1.2 to 2.5 GeV, each bin contains 1000 candidates. From 2.5 GeV upwards, the bins have a fixed width of 0.6 GeV up to about 15.5 GeV. In each dynamic segment the last bin absorbs the remainder, and 1.2 GeV is always a bin edge. The data run writes the edges to `bin_edges.txt`, and every MC run reads them from this file. All samples therefore share exactly the same binning, although the per-bin statistics in MC differ from the data values.

**Fit window.** In each bin, the window is centred on the median dE/dx of the candidates in that bin, with a half-width of 0.15. The centre is defined identically for all samples.

**Fit.** The dE/dx values inside the window are fitted with an unbinned extended Gaussian (RooFit), with free mean, width and yield. The likelihood is offset for numerical stability. A $\chi^2/\mathrm{ndf}$ is computed on 25 display bins and shown with the pull distribution, which is for visual inspection only and does not enter the fit. A bin is skipped if it contains fewer than 30 candidates, or fewer than 30 inside the window.

## Usage

The output directory name is free. The data run must come first, because it produces the bin edges.

```
python dEdx_fits_unified.py --sample data --outdir DATA_DIR
python dEdx_fits_unified.py --sample mc --outdir MC_DIR --edges DATA_DIR/bin_edges.txt
python dEdx_fits_unified.py --sample mc --outdir MC_PDG_DIR --edges DATA_DIR/bin_edges.txt --pdg
```

The script checks that the input matches `--sample` (MC is identified by the presence of the `lam_trk1_truePdg` branch), refuses `--pdg` on data, and refuses an MC run without `--edges`.

## Output

Each run writes the following to its output directory.

| File | Content |
|---|---|
| `dedx_<p_low>_<p_high>_unbinned.png` | Fit and pull plot for each fitted bin |
| `fit_parameters.txt` | One line per fitted bin: `p_low: ['mean pm error', 'width pm error', 'N pm error']` |
| `bin_edges.txt` | One line per bin: `p_low p_high n_candidates n_in_window`, with `n_in_window = 0` for skipped bins |

## Notes
 The fixed-width grid does not land exactly on 15.5 GeV, so the last bin ends at 15.7 GeV. The momentum range is limited by the data statistics, and MC bins above the last data edge are not fitted.

 # Proton Bethe-Bloch parametrisation and joint multi-species fits

This directory contains the Bethe-Bloch analysis of the $\mathrm{d}E/\mathrm{d}x$ (wires) of the protons and antiprotons from $\Lambda$ decays, and the joint fits of the protons with the pions from $K_S$ decays and from three-prong $\tau$ decays. The proton fits parametrise the fitted peak positions with an ALEPH-style Bethe-Bloch curve and compare the parametrisations of data, MC and truth-matched MC. The joint fits (the two megafits) fit the protons and the pions with one set of parameters, as a function of $\beta\gamma = p/m$, to test whether the two species follow the same curve.

## Scripts

| Script | Purpose | Reads | Writes |
|---|---|---|---|
| `bethe.py` | Bethe-Bloch fit of the fitted proton peak positions | proton fit output (`fit_parameters.txt`, `bin_edges.txt`), ntuples | `bethe_bloch_<name>.json`, `bethe_bloch_<name>.pdf` |
| `compare_proton.py` | comparison of the proton parametrisations | `bethe_bloch_<name>.json` | `compare_proton_<tag>.pdf` |
| `megafit.py` | joint fit of the protons and the pions from $K_S$ | fit output of both species, ntuples | `megafit_zoom_<sample>_bg_<lo>_<hi>.pdf` |
| `megafit_tau.py` | joint fit of the protons and the pions from three-prong $\tau$ | fit output of both species, ntuples | `megafit_<sample>_bg_<lo>_<hi>.pdf` |

The proton fits themselves (Gaussian-core fits in momentum bins) are made by a separate script, which writes `fit_parameters.txt` and `bin_edges.txt` for each configuration. The files have the same format as for the pions. In `fit_parameters.txt`, each line is `<p_low>: ['mean1 pm err', 'width1 pm err', 'N pm err']`, and the first entry is the peak position that is parametrised. In `bin_edges.txt`, each line is `p_low p_high n_candidates n_in_window`.

## Proton selection

The protons are the first track of the $\Lambda$ candidate (`lam_trk1`). The selection is the one of the proton $\mathrm{d}E/\mathrm{d}x$ fits.

| Requirement | Value |
|---|---|
| $L_{xy} = \sqrt{v_x^2 + v_y^2}$ | $< 30$ |
| $\lvert v_z \rvert$ | $< 100$ |
| $q_T$ (Armenteros) | $> 0.05$ |
| $\mathrm{d}E/\mathrm{d}x$ | $> 0$ |

Four configurations are studied.

| Configuration | Sample | Additional requirement |
|---|---|---|
| `data` | data | none |
| `data_alpha` | data | $\lvert\alpha\rvert < 0.65$ (the fits stop at about 8 GeV) |
| `mc` | MC | none |
| `mc_truth` | MC | $\lvert\mathrm{pdg}\rvert = 2212$ |

## Bethe-Bloch parametrisation (`bethe.py`)

The script fits the fitted peak position as a function of momentum, for each configuration for which a fit directory is given. Any subset of the four can be given.

```bash
python bethe.py --outdir BB_DIR --data-dir DATA_DIR --mc-dir MC_DIR \
    --mc-truth-dir MC_PDG_DIR --data-alpha-dir DATA_ALPHA_DIR
```

The momentum of each point is the mean momentum of the candidates that enter the fit of the bin, computed from the ntuple with the selection above. It is not the geometric bin centre. The function is the ALEPH semi-empirical form with the overall scale $P_1$ fixed to one,

$$
\langle \mathrm{d}E/\mathrm{d}x \rangle (\beta\gamma) = \frac{1}{\beta^{P_4}} \left[ P_2 - \beta^{P_4} - \ln\!\left( P_3 + \frac{1}{(\beta\gamma)^{P_5}} \right) \right],
$$

where $\beta\gamma = p/m$ and $\beta = p/\sqrt{p^2 + m^2}$, with the proton mass $m = 0.93827$ GeV. The parameters $P_2, \dots, P_5$ start at one and are bounded to $[0, 10]$ for $P_2$, $P_4$ and $P_5$ and to $[0, 50]$ for $P_3$. The $\chi^2$ minimisation in ROOT runs over $0.5 \le p < 16$ GeV and uses only the uncertainty of the fitted peak position, on the $y$ axis. The parameters are strongly correlated, so the full covariance matrix is stored.

For each configuration `<name>`, the script writes `bethe_bloch_<name>.pdf`, with a pull panel, and `bethe_bloch_<name>.json`. The JSON file contains the settings and the recorded selection, the fit status and $\chi^2$, the parameters with their uncertainties, the covariance and correlation matrices ordered as `parameter_order`, and the fitted points with `p_low`, `p_high`, `p_mean`, `dedx` and `dedx_err`. At the end, the script notes whether the bins of the configurations differ, which is expected for `data_alpha`.

## Comparison of the parametrisations (`compare_proton.py`)

```bash
python compare_proton.py --bb-dir BB_DIR --outdir CMP_DIR
```

The script compares the MC selected like the data, without truth matching, with the data (`mc_over_data`), the truth-matched MC with the data (`mc_truth_over_data`), the MC without truth matching with the truth-matched MC (`mc_over_mc_truth`) and the data with the $\alpha$ cut with the data without it (`data_alpha_over_data`). A comparison is skipped if one of its files is missing. The main pad shows the fitted points and the curves of both samples with their $1\sigma$ bands. The ratio pad shows the ratio of the curves with its band and the ratio of the fitted points, taken bin by bin over the bins common to both samples.

The $1\sigma$ band is the 16th to 84th percentile of 50 000 toy curves drawn from a multivariate Gaussian with the fitted parameters and their full covariance matrix. The ratio band is computed toy by toy. The two samples of a comparison are treated as independent, although the two MC samples, and the $\alpha$-cut data and the data, share events. The uncertainties of those ratios are therefore overestimated. All JSON files must have the same particle, mass and fitted momentum range. The settings are at the top of the script.

| Setting | Meaning |
|---|---|
| `CURVES_OVER_FULL_RANGE` | curves and bands span the whole axis if true, and only the fitted range if false (default) |
| `Y_RANGE` | range of the main pad, or `None` for an automatic range |
| `RATIO_RANGES` | ratio range per comparison, which is automatic and symmetric around one if not given |

## Joint fits (`megafit.py` and `megafit_tau.py`)

### Method

The two scripts fit the proton and the pion peak positions together, for each sample type. The fitted peak positions come from the Gaussian-core fits of each species, and the mass enters only through $\beta\gamma = p/m$, with $m = 0.93827$ GeV for the protons and $m = 0.13957$ GeV for the pions. The parameters $P_2, \dots, P_5$ of the Bethe-Bloch function above are shared by the two species. The $\chi^2$ is

$$
\chi^2 = \sum_{s}\sum_i \frac{\left(y_{s,i} - k_s\, f(\beta\gamma_{s,i};\, P_2, \dots, P_5)\right)^2}{\sigma_{s,i}^2},
$$

where $y_{s,i}$ and $\sigma_{s,i}$ are the fitted peak position and its uncertainty in bin $i$ of species $s$, and $k_s = 1$ for the protons. With `FREE_PION_SCALE = False` the scale of the pions is also fixed to one. With `FREE_PION_SCALE = True`, it floats as a fifth parameter, which tests the universality of the curve between the species. The minimisation uses Minuit2 (Migrad followed by Hesse, error definition 1, strategy 2). The parameter $P_3$ is bounded to $[10^{-3}, 100]$. The momentum of each point is the mean momentum of the candidates that enter the fit of the bin, computed from the ntuple.

The plot shows the points of both species and the joint curve with its $1\sigma$ band, which is obtained by propagating the covariance matrix of the parameters through numerical derivatives of the function. The lower pad shows the ratio of each point to the curve, within $\pm 8\,\%$. The scripts also print the fitted parameters and their covariance matrix as arrays, which can be copied into other scripts, and the $\chi^2$ of each species. No JSON file is written.

### Range of the fit

The range of $\beta\gamma$ that enters the $\chi^2$ is chosen with `--bg-min` and `--bg-max`, where `none` removes a limit. The number of degrees of freedom follows the range. With `SHOW_ONLY_FIT_REGION = True`, only the points, the curve and the axis range inside the fit region are drawn. Otherwise all points are drawn, and the limits of the fit region are marked by dotted lines. The range is part of the name of the output file, for example `bg_2_20`, and a removed limit appears as `min` or `max`.

```bash
python megafit.py --bg-min 2 --bg-max 20
python megafit_tau.py --bg-min 2 --bg-max none
```

### The two scripts

| | `megafit.py` | `megafit_tau.py` |
|---|---|---|
| Second species | pions from $K_S$, both daughters pooled | pions from three-prong $\tau$ decays (`pfcand3`) |
| Sample types | `mc` (truth), `mc_nontruth`, `data` | `mc` (truth), `mc_nontruth`, `data` |
| Default $\beta\gamma$ range | 2 to 20 | no limit |
| Output directory | `megafit` | `megafit_tau` |
| Output file | `megafit_zoom_<sample>_bg_<lo>_<hi>.pdf` | `megafit_<sample>_bg_<lo>_<hi>.pdf` |

The protons come from the $\Lambda$ ntuples with the selection above. The momentum range of the points is $0.65 \le p < 20$ GeV for the protons. The pion selections are the following.

| Pions from | Selection |
|---|---|
| $K_S$ (`megafit.py`) | $L_{xy} < 30$, $\lvert v_z\rvert < 100$, $q_T > 0.11$, $\mathrm{d}E/\mathrm{d}x > 0$; $0.1 \le p < 20$ GeV; in the truth-matched MC $\lvert\mathrm{pdg}\rvert = 211$ |
| three-prong $\tau$ (`megafit_tau.py`) | exactly two opposite-sign converged pairs, the pair with the lower $\chi^2$ with $m_{ee} > 0.144$ GeV and the other with $m_{ee} > 0.139$ GeV, $\mathrm{d}E/\mathrm{d}x > 0$; $1 \le p < 20$ GeV; in the truth-matched MC $\lvert\mathrm{pdg}\rvert = 211$ and `jet3_same_vertex == 1` |

The sample `mc_nontruth` uses the same MC ntuples without the truth requirement, and the fit directories of the fits made without truth matching. The input directories and ntuples are set at the top of each script: the pion fits are read from `k_short/bethe_bloch/` and `fits_Ztautau/3prong_mee/` of this repository, the proton fits from the current directory. The directory of the proton fits without truth matching must be set in `PROTON_MC_NONTRUTH_DIR`, as well as `TAU_MC_NONTRUTH_DIR` in `megafit_tau.py`. A script exits at the start if one of the directories does not exist.

### Simulation corrected for the sample length

In the simulation the wire $\mathrm{d}E/\mathrm{d}x$ of tracks near minimum ionisation rises with the sample length, the track length divided by the number of wire samples. The data show no such rise. Protons from $\Lambda$ and pions from $K_S$ with the same $\beta\gamma$ have different sample lengths, so in the simulation they do not lie on one curve. `src/dedx_mc_correction.h` corrects the value of every simulated track. The correction is off by default and is never applied to data. To use it:

```bash
# 1. in src/: MC ntuples with the additional branches *_dEdx_wires_valueCorr (the stored branches are kept),
#    from the same input files as the present MC ntuples
fccanalysis run Lambdappi_example.py -i INPUT.root -o OUTPUT.root -- --dedxCorrected
fccanalysis run Kspipi_example.py -i INPUT.root -o OUTPUT.root -- --dedxCorrected
# Then set the MC paths at the top of the scripts below to the new ntuples.
# 2. in lambda/
python dEdx_fits_unified.py --sample mc --outdir mc_nontruth_fits_results_corrected --edges data_fits_results/bin_edges.txt --dedx-corrected
python dEdx_fits_unified.py --sample mc --pdg --outdir mc_truth_fits_results_corrected --edges data_fits_results/bin_edges.txt --dedx-corrected
# 3. in k_short/bethe_bloch/
python dEdx_fits_unified.py --sample mc --outdir MC_nontruth_fit_results_corrected --edges data_fit_results/bin_edges.txt --dedx-corrected
python dEdx_fits_unified.py --sample mc --pdg --outdir MC_truth_fit_results_corrected --edges data_fit_results/bin_edges.txt --dedx-corrected
# 4. in lambda/ (bethe.py of the K_S analysis takes the same option)
python bethe.py --outdir bethe_corrected --data-dir data_fits_results --mc-dir mc_nontruth_fits_results_corrected --mc-truth-dir mc_truth_fits_results_corrected --dedx-corrected
python megafit.py --dedx-corrected     # needs the directory names above, writes to megafit_corrected
```

The data fits do not change. `bethe.py` records the option in the MC JSON files. `corrections.py` and `corrections_byangle.py` of the $K_S$ analysis take the option too, and stop if it does not match the JSON files in `--ks-dir`. `contamination_study.py` uses it for the fit window of the $\Lambda$ and $K_S$ samples. Give `corrections_byangle.py` and `contamination_study.py` a separate `--outdir`, otherwise they overwrite the uncorrected results. The three-prong $\tau$ ntuples have no corrected branch: do not combine corrected results with them in `megafit_tau.py` or `ks_tau_comp.py`.

## Consistency requirements

The selection used to compute the bin-mean momenta must be identical to the one of the fits that produced the peak positions, for every species and sample. This applies to the cuts on the vertex and $q_T$, the truth requirements, and for the tau pions the veto cuts. The parameters of `bethe.py` and of the compared JSON files must use the same particle mass and momentum range, which `compare_proton.py` checks.