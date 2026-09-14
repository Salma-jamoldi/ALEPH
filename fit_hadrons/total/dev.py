import ast
import numpy as np
import pandas as pd

PARAM_NAMES = ["mean1", "width1", "width2", "alpha", "n", "alpha1", "n1", "nsig"]


def split_val_err(s):
    v, e = s.split("pm")
    return float(v.strip()), float(e.strip())


def parse_combined(filepath):
    """Combined-fit file: '2.0: {"K": [...], "pi": [...], "p": [...], "status": 0, "covQual": 3}'"""
    result = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val_str = line.split(":", 1)
            result[float(key_str.strip())] = ast.literal_eval(val_str.strip())
    return result


def parse_individual(filepath):
    """Single-species fit file: '2.0: [\"1.0073 pm 0.0009\", ...]'"""
    result = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_str, val_str = line.split(":", 1)
            result[float(key_str.strip())] = ast.literal_eval(val_str.strip())
    return result


def compute_pulls(combined, individual_files):
    """individual_files: {"K": path, "pi": path, "p": path}"""
    rows = []
    for species, path in individual_files.items():
        indiv = parse_individual(path)
        common_bins = sorted(set(combined) & set(indiv))
        for b in common_bins:
            comb_vals = combined[b].get(species)
            if comb_vals is None:
                continue
            indiv_vals = indiv[b]
            for name, cs, is_ in zip(PARAM_NAMES, comb_vals, indiv_vals):
                vc, ec = split_val_err(cs)
                vi, ei = split_val_err(is_)
                denom = np.sqrt(ec ** 2 + ei ** 2)
                pull = (vc - vi) / denom if denom > 0 else np.nan
                rows.append({
                    "species": species, "bin": b, "param": name,
                    "combined_val": vc, "combined_err": ec,
                    "individual_val": vi, "individual_err": ei,
                    "pull": pull,
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    combined = parse_combined("/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fit_hadrons/total/MC/total/fit_parameters_combined.txt")
    individual_files = {
        "K": "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fit_hadrons/kaons/MC/total_fix/fit_parameters.txt",
        "pi": "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fit_hadrons/pions/MC/total_fix/fit_parameters.txt",
        "p": "/afs/cern.ch/work/s/sjamoldi/private/ALEPH/ntuple-production/fit_hadrons/protons/MC/total_fix/fit_parameters.txt",
    }
    df = compute_pulls(combined, individual_files)
    df.to_csv("pulls_notfix_3.txt", sep="\t", index=False)

    summary = (
        df.groupby(["species", "param"])["pull"]
        .agg(mean="mean", std="std", n_gt3=lambda x: (x.abs() > 3).sum(), n="count")
        .reset_index()
    )
    print(summary.to_string(index=False))