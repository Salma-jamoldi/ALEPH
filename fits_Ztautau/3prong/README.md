# dE/dx calibration of the three-prong candidates: Gaussian-core fits and Bethe-Bloch parametrisation

This directory contains two scripts. `dedx_fit.py` fits the core of the $\mathrm{d}E/\mathrm{d}x$ (wires) distribution of the `pfcand3` candidates in bins of momentum. `bethe.py` parametrises the fitted peak position as a function of momentum with an ALEPH-style semi-empirical Bethe-Bloch curve. The second script reads the output of the first.

No conversion veto ($m_{ee}$ and $\chi^2$ selection) is applied in this setup. The candidate selection is built from the `pfcand3_isChargedHad` flag and, for the truth-matched MC configuration, from the truth PDG identifier and the same-vertex flag.

## Selection

Events without any `pfcand3` candidate are discarded. Within an event, a candidate enters a fit if its $\mathrm{d}E/\mathrm{d}x$ is positive, because non-positive values are unphysical. The remaining requirements depend on the configuration, as summarised below.

| Configuration | Sample | Command-line flags | Additional candidate requirements |
|---|---|---|---|
| `data` | data | `--sample data` | none |
| `mc` | MC | `--sample mc` | none |
| `mc_truth` | MC | `--sample mc --pdg` | $\lvert\mathrm{pdg}\rvert = 211$ and `jet3_same_vertex == 1` |

The flag `--ischarged` is available in every configuration. It adds the requirement `pfcand3_isChargedHad == 1` both when the momentum bins are defined and when the bins are fitted. The flags must be identical in all runs that share a set of bins, and in the corresponding `bethe.py` run, otherwise the bin-mean momenta in the second step describe different candidates from those that were fitted.

## Momentum binning

The momentum range is $1 \le p < 20$ GeV. By default the bin edges are computed from the data such that each bin contains `N_PER_BIN = 250` candidates passing the selection above. The last bin also takes the remainder, so it holds between 250 and 499 candidates. The edges are written to `bin_edges.txt`.

Alternatively, `--edges` reads the edges from an existing `bin_edges.txt`. This is mandatory for MC, which always reuses a given set of edges, and optional for data. A file in this format is accepted from any location, provided that only its first two columns are used. When the edges come from a different run, the same `--ischarged` setting must have been used to produce them. The format of `bin_edges.txt` is one line per bin with the columns `p_low p_high n_candidates n_in_window`, where `n_in_window` is zero for bins that are skipped.

The plots obtained here however, use the same binning as with the mee veto (so that we can have a fair comparision in the ratio of points).

## Gaussian-core fit

Each momentum bin is fitted independently. The fitting procedure is the following. The window is centred on the median $\mu_0$ of the selected $\mathrm{d}E/\mathrm{d}x$ values of the bin and spans $[\mu_0 - 0.15,\, \mu_0 + 0.15]$. Only candidates inside the window enter the fit, which restricts the fit to the core of the distribution and suppresses the tails. A bin is skipped if it holds fewer than 30 candidates in total or fewer than 30 inside the window.

The model is a Gaussian multiplied by a free yield,

$$
\mathrm{d}N/\mathrm{d}x = N \, \mathcal{G}(x;\, \mu, \sigma),
$$

with $\mu$ (`mean1`), $\sigma$ (`width1`) and $N$ (`n_sig1`) floating. The probability density function is normalised over the fit window. The fit is an unbinned extended maximum-likelihood fit performed with RooFit. The starting value of $\mu$ is the position of the maximum of a 25-bin histogram of the windowed values, $\sigma$ starts at 0.06 and is bounded between 0.01 and 0.15, and the likelihood is evaluated with the `Offset` option for numerical stability.

The plots of each bin show the fit over the data and a pull panel underneath. The quoted $\chi^2/\mathrm{ndf}$ is computed from a 25-bin display histogram and serves as a visual check of the fit quality only, since the fit itself is unbinned. Because the window is centred on the sample median and truncated, the fitted $\mu$ and $\sigma$ describe the core of the distribution and not its full moments.

### Output of `dedx_fit.py`

| File | Content |
|---|---|
| `fit_parameters.txt` | one line per fitted bin, `<p_low>: ['mean1 pm err', 'width1 pm err', 'N pm err']` |
| `bin_edges.txt` | `p_low p_high n_candidates n_in_window` for every bin, including skipped ones |
| `dedx_<p_low>_<p_high>_unbinned.png` | fit and pull plot of each fitted bin |

At the end of the run the ROOT cutflow report of the event-level filters is printed.

## Bethe-Bloch parametrisation

`bethe.py` fits the fitted peak position $\mu$ (the first entry of each line of `fit_parameters.txt`) as a function of momentum. The momentum assigned to each point is the mean momentum of the candidates that enter the fit of the bin, computed from the ntuple with exactly the selection described above. It is not the geometric bin centre, which differs from it, in particular in the wide high-momentum bins. A bin without candidates falls back to its centre, and a warning is printed.

The function is the ALEPH semi-empirical form with the overall scale $P_1$ fixed to one,

$$
\langle \mathrm{d}E/\mathrm{d}x \rangle (\beta\gamma) = \frac{1}{\beta^{P_4}} \left[ P_2 - \beta^{P_4} - \ln\!\left( P_3 + \frac{1}{(\beta\gamma)^{P_5}} \right) \right],
$$

where $\beta\gamma = p/m$ and $\beta = p/\sqrt{p^2 + m^2}$ are computed from the momentum and the fixed particle mass $m$. The pion mass $m = 0.13957$ GeV is used by default, and the particle is selected in the configuration block of the script. The four free parameters keep their ALEPH labels $P_2, \dots, P_5$. They start at one and are bounded to $[0, 10]$ for $P_2$, $P_4$, $P_5$ and to $[0, 50]$ for $P_3$. Since $P_1$ is fixed, the curve describes $\mathrm{d}E/\mathrm{d}x$ in the units of the input branch, without a free scale.

The fit is a $\chi^2$ minimisation in ROOT over $1 \le p < 20$ GeV. Only the uncertainty of the fitted peak position enters the $\chi^2$, on the $y$ axis, and the momentum is taken without uncertainty. The fit quality is therefore the quality of the parametrisation of the fitted points. The correlations between $P_2, \dots, P_5$ are expected to be large over a momentum range in which $\beta \to 1$, and the full covariance and correlation matrices are stored for this reason.

### Output of `bethe.py`

For each configuration `<name>` in `data`, `mc` and `mc_truth`, the script writes `bethe_bloch_<name>.pdf`, a plot of the points, the fitted curve and a pull panel, and `bethe_bloch_<name>.json`. The JSON file contains the fitted parameters with their uncertainties, the covariance and correlation matrices (ordered as `parameter_order`), the fit status, $\chi^2$ and number of degrees of freedom, the selection flags that were used, and the fitted points with $p_\mathrm{low}$, $p_\mathrm{high}$, $p_\mathrm{mean}$, $\mathrm{d}E/\mathrm{d}x$ and its uncertainty.

## Usage

The bins are defined on the data and reused by the MC. The `--ischarged` flag is given to every command.

```bash
# 1. data: defines the bins and writes DATA_DIR/bin_edges.txt
python dedx_fit.py --sample data --outdir DATA_DIR --ischarged

# 2. MC, no truth requirement
python dedx_fit.py --sample mc --outdir MC_DIR --edges DATA_DIR/bin_edges.txt --ischarged

# 3. MC, truth-matched pions with the same-vertex requirement
python dedx_fit.py --sample mc --outdir MC_PDG_DIR --edges DATA_DIR/bin_edges.txt --ischarged --pdg

# 4. Bethe-Bloch parametrisation of the three configurations
python bethe.py --outdir BB_DIR --ischarged \
    --data-dir DATA_DIR --mc-dir MC_DIR --mc-truth-dir MC_PDG_DIR
```

To run data with bins taken from another location, replace step 1 with `python dedx_fit.py --sample data --outdir DATA_DIR --edges OTHER_DIR/bin_edges.txt --ischarged`. Any subset of the three input directories can be given to `bethe.py`. If the fitted bins of the configurations differ, a warning is printed, because a point-by-point comparison is then only meaningful for the common bins. The runs with and without `--ischarged` should use separate output directories, since the output filenames do not encode the flag.

## Configuration

The input ntuples, the tree name, the branch names and the fit settings are set at the top of each script. The input paths are `/eos/user/s/sjamoldi/new/data_try1.root` and `/eos/user/s/sjamoldi/new/mc_try1.root`, and the tree is `events`. The main tunable settings are the momentum range (`P_START`, `P_END`), the number of candidates per bin (`N_PER_BIN`), the half-width of the fit window (`WINDOW_BELOW`, `WINDOW_ABOVE`), the minimum number of entries (`MIN_ENTRIES`) and, in `bethe.py`, the particle mass (`MASS_GEV`), the starting values and the parameter limits.