# Pair studies: distributions and ROC curves

Two scripts that study one opposite-sign pair per jet, chosen by the lowest or highest pair χ², and compare truth electron pairs with everything else.

| Script | What it does |
|---|---|
| `plot_pairs.py` | Plots `m_ee`, `q_T` and pair radius, split into electron and non-electron pairs |
| `roc_pairs.py` | Measures how well a cut on each of those variables rejects electron pairs |

## Requirements

- Python 3
- ROOT with PyROOT. `roc_pairs.py` needs a version that supports `AsNumpy(lazy=True)`.
- NumPy and Matplotlib (`roc_pairs.py` only)
- Read access to the input file on EOS

## Running

```bash
python3 plot_pairs.py
python3 roc_pairs.py
```

The scripts are independent and can be run in either order. Both save PNGs to `plots/`, relative to the directory you run them from. The folder is created if needed, and files with the same name are overwritten.

## Input

Both read the tree `events` from `/eos/user/s/sjamoldi/new/mc_try1.root`, using these branches (one value per pair):

- `tau3_pair_charge`, `tau3_pair_converged`, `tau3_pair_chi2`
- `tau3_pair_mee`, `tau3_pair_qt`
- `tau3_pair_x`, `tau3_pair_y`
- `tau3_pair_mc_pdg_a`, `tau3_pair_mc_pdg_b`

## Selection

1. A pair is selected if its charge is 0 and its fit converged.
2. A jet is kept only if it has **exactly two** selected pairs.
3. Of those two, one is taken: the lowest or the highest `tau3_pair_chi2` (not divided by ndf). Both choices are run.
4. The chosen pair is an **electron pair** if both daughters have truth |PDG ID| = 11.

The pair radius is computed as √(x² + y²).

## `plot_pairs.py`

Writes six files, `<variable>_<pick>chi2.png`, where `<variable>` is `pair_mee`, `pair_qt` or `pair_radius`, and `<pick>` is `lowest` or `highest`.

The legend shows the number of pairs in each category, including any outside the plotted range.

| Setting | Meaning |
|---|---|
| `FILE`, `TREE` | Input file and tree |
| `OUTDIR` | Output folder |
| `PICKS` | Which χ² choices to run |
| `NORMALISE` | Scale each histogram to unit area within the plotted range |
| `LOGY` | Logarithmic y-axis |
| `VARIABLES` | Expression, axis title, number of bins and range |
| `YLIMS` | Optional fixed y-range per variable, e.g. `{"pair_mee": (0.5, 1e4)}` |

## `roc_pairs.py`

**Signal is the non-electron pair and background is the electron pair.** Each variable is cut in one direction:

| Variable | Pairs kept |
|---|---|
| `pair_mee` | above the cut |
| `pair_qt` | above the cut |
| `pair_radius` | below the cut |

For each χ² choice it writes:

- `roc_<variable>_<pick>chi2.png`: the ROC curve (left), and signal and background efficiency against the cut value (right)
- `roc_overlay_<pick>chi2.png`: the three ROC curves together

That is eight files in total. It also prints, for each variable:

- **AUC:** 0.5 means no separation. A value well below 0.5 suggests the cut direction should be reversed.
- **Youden point:** the cut that maximises ε_S − ε_B. It is also marked on the plots.
- **Equal error point:** the cut where the fraction of signal lost is closest to the fraction of background kept. It is printed only.

| Setting | Meaning |
|---|---|
| `FILE`, `TREE` | Input file and tree |
| `OUTDIR` | Output folder |
| `PICKS` | Which χ² choices to run |
| `N_THRESHOLDS` | Maximum number of cut values scanned, placed at quantiles of the data |
| `VARIABLES` | Expression, axis label and cut direction |

## Changing things

- The selection and the `best_pair` function are duplicated in the two scripts, so change both to keep them consistent.
- The file path, tree, output folder and `PICKS` are also set separately in each script.