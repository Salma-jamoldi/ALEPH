1st: Do unbinned fits (fitting only the gaussian core) for MC (truth-matched and non truth-matched) and data:
    fit_data.py-> fit for data
    fit_MCuntrue.py-> fit for MC non-truth matched
    fit_MC.py-> fit for MC truth-matched
    (fit_2stage was a previous try that we did fixing all the tail parameters or something like this, kept just in case)
2nd: Do the Bethe Bloch parametrization for data, mc truth, and mc (done in each folder respectively)
3rd: Compare the bands from mc truth and non-truh (inside mc folder)
4th: Compute the ratio o truth-matched mc and data
    bethe_data_MC.py
5th: Correct the MC histograms using said ratio
    corrected_hist.py

in the file new, we see everything done in an analogous proceedure but using the new ntuples from the different conversor 