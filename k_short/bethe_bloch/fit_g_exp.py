import os
import numpy as np
import ROOT

ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)

output_dir = "MC_0p1_gauss_exp_tail"
os.makedirs(output_dir, exist_ok=True)

P_LOW, P_HIGH = 0.1, 0.2         # the only momentum bin fitted here

# The fit window is taken from the data itself: between these two percentiles
# of the bin's dE/dx distribution. Adjust if the tails are cut or outliers leak in.
WINDOW_PERCENTILES = (1.0, 99.0)

file_paths = "/eos/user/s/sjamoldi/k_short/mc/*/mc.root"
tree_name = "events"
df = ROOT.RDataFrame(tree_name, file_paths)

df = df.Define("radius", "sqrt(ks_vx*ks_vx + ks_vy*ks_vy)")
df = df.Define("radius_sel1", "radius < 30 && ks_vz<100")
df = df.Define("sel_qt", "ks_qt>0.11")
df = df.Define("radius_sel", "radius_sel1 && sel_qt")

df = df.Define("momentum", "ks_trk1_p[radius_sel]")
df = df.Define("dedx",     "ks_trk1_dEdx_wires_value[radius_sel]")
df = df.Define("mc_pdg",   "ks_trk1_truePdg[radius_sel]")

df = df.Define("momentum1", "ks_trk2_p[radius_sel]")
df = df.Define("dedx1",     "ks_trk2_dEdx_wires_value[radius_sel]")
df = df.Define("mc_pdg1",   "ks_trk2_truePdg[radius_sel]")

colname = "dedx_bin"
expr = (
    f"Concatenate("
    f"dedx[momentum >= {P_LOW:.2f} && momentum < {P_HIGH:.2f} && abs(mc_pdg)==211], "
    f"dedx1[momentum1 >= {P_LOW:.2f} && momentum1 < {P_HIGH:.2f} && abs(mc_pdg1)==211])"
)
df_bin = df.Define(colname, expr)

# --------------------------------------------------------------------------
# Flatten to per-candidate values (values <= 0 are unphysical)
# --------------------------------------------------------------------------
arr = df_bin.AsNumpy([colname])[colname]
flat_all = np.concatenate([np.asarray(v, dtype=np.float64) for v in arr]) if len(arr) else np.array([])
flat_all = flat_all[flat_all > 0]
print(f"candidates in [{P_LOW}, {P_HIGH}) GeV: {len(flat_all)}")
if len(flat_all) < 100:
    raise SystemExit("Too few candidates to fit.")

fit_range_low, fit_range_high = np.percentile(flat_all, WINDOW_PERCENTILES)
flat_vals = flat_all[(flat_all >= fit_range_low) & (flat_all < fit_range_high)]
n_entries = len(flat_vals)
print(f"fit window: [{fit_range_low:.4f}, {fit_range_high:.4f}], entries: {n_entries}")

N_bins = 40  # display binning only

dedx_var = ROOT.RooRealVar(colname, "dedx", fit_range_low, fit_range_high)
dedx_var.setBins(N_bins)

data = ROOT.RooDataSet("data", "data", ROOT.RooArgSet(dedx_var))
for v in flat_vals:
    dedx_var.setVal(float(v))
    data.add(ROOT.RooArgSet(dedx_var))

# --------------------------------------------------------------------------
# Gaussian convolved with a one-sided decaying exponential
# (exponentially modified Gaussian): Gaussian core on the left, exponential
# tail on the right only. RooDecay (SingleSided) with a RooGaussModel
# resolution is exactly this convolution, computed analytically.
#   mu    : position of the start of the exponential (Gaussian offset)
#   sigma : Gaussian width
#   tau   : decay constant of the right-hand tail
# The mean of the shape is mu + tau.
# --------------------------------------------------------------------------
counts, edges = np.histogram(flat_vals, bins=N_bins)
k = int(np.argmax(counts))
peak_init = 0.5 * (edges[k] + edges[k + 1])

mu = ROOT.RooRealVar("mu", "mu", peak_init - 0.05, fit_range_low, fit_range_high)
sigma = ROOT.RooRealVar("sigma", "sigma", 0.05, 0.005, 0.3)
tau = ROOT.RooRealVar("tau", "tau", 0.15, 0.01, 1.0)
n_sig = ROOT.RooRealVar("n_sig", "n_sig", n_entries, 10, 5000000)

gauss_model = ROOT.RooGaussModel("gauss_model", "gaussian resolution", dedx_var, mu, sigma)
emg = ROOT.RooDecay("emg", "gauss (x) exp, right tail", dedx_var, tau, gauss_model,
                    ROOT.RooDecay.SingleSided)
model = ROOT.RooExtendPdf("model", "Gauss x Exp model", emg, n_sig)

result = model.fitTo(
    data,
    ROOT.RooFit.Extended(True),
    ROOT.RooFit.Offset(True),
    ROOT.RooFit.Save(True),
)
print(f"fit status = {result.status()}, covQual = {result.covQual()}")

# Mean of the shape = mu + tau, with the error including the mu-tau correlation
rho = result.correlation(mu, tau)
mean_val = mu.getVal() + tau.getVal()
mean_err = np.sqrt(mu.getError() ** 2 + tau.getError() ** 2
                   + 2.0 * rho * mu.getError() * tau.getError())

# --------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
green_layla = ROOT.TColor.GetColor(80, 173, 73)

canvas = ROOT.TCanvas("canvas", " ", 900, 800)
pad1 = ROOT.TPad("pad1", "pad1", 0, 0.3, 1, 1.0)
pad2 = ROOT.TPad("pad2", "pad2", 0, 0.0, 1, 0.3)
pad1.SetBottomMargin(0.02)
pad1.SetLeftMargin(0.12)
pad2.SetTopMargin(0.02)
pad2.SetBottomMargin(0.35)
pad2.SetLeftMargin(0.12)
pad1.Draw()
pad2.Draw()

pad1.cd()
frame = dedx_var.frame(ROOT.RooFit.Title(f"Momentum bin: {P_LOW:.1f} - {P_HIGH:.1f} GeV (Gaussian #otimes exponential tail, unbinned)"))
data.plotOn(frame, ROOT.RooFit.Name("data"))
model.plotOn(frame, ROOT.RooFit.Name("Total fit"), ROOT.RooFit.LineColor(purple_tecna), ROOT.RooFit.LineWidth(4))

n_free = result.floatParsFinal().getSize()
chi2_ndf = frame.chiSquare("Total fit", "data", n_free)
print(f"chi2/ndf (display binning) = {chi2_ndf:.2f}")

frame.GetXaxis().SetLabelSize(0)
frame.GetYaxis().SetTitle("Entries")
frame.Draw()

leg = ROOT.TLegend(0.56, 0.68, 0.88, 0.85)
leg.SetBorderSize(0)
leg.SetFillStyle(0)
leg.SetTextSize(0.035)
leg.AddEntry(frame.findObject("data"), "MC (truth-matched #pi)")
leg.AddEntry(frame.findObject("Total fit"), "Gauss #otimes exp (right tail)", "L")
leg.AddEntry(0, f"#chi^{{2}}/ndf = {chi2_ndf:.2f}", "")
leg.Draw()

pad2.cd()
pull_frame = dedx_var.frame(ROOT.RooFit.Title(" "))
pull_hist = frame.pullHist("data", "Total fit")
pull_frame.addPlotable(pull_hist, "P")
pull_frame.GetYaxis().SetRangeUser(-5, 5)
pull_frame.GetYaxis().SetTitle("Pull")
pull_frame.GetYaxis().SetNdivisions(5)
pull_frame.GetXaxis().SetTitle("dE/dx (wires)")
pull_frame.GetYaxis().SetTitleSize(0.07)
pull_frame.GetXaxis().SetLabelSize(0.07)
pull_frame.GetXaxis().SetTitleSize(0.07)
pull_frame.GetXaxis().SetTitleOffset(1.2)
pull_frame.Draw()

zero_line = ROOT.TLine(fit_range_low, 0, fit_range_high, 0)
zero_line.SetLineColor(green_layla)
zero_line.SetLineWidth(2)
zero_line.Draw("same")

canvas.SaveAs(os.path.join(output_dir, "dedx_0.1_0.2_gauss_exp_tail.png"))
canvas.Close()

# --------------------------------------------------------------------------
# Save parameters: [mu, sigma, tau, N, mean = mu + tau]
# --------------------------------------------------------------------------
fit_params = [f"{p.getVal():.4f} pm {p.getError():.4f}" for p in [mu, sigma, tau, n_sig]]
fit_params.append(f"{mean_val:.4f} pm {mean_err:.4f}")
with open(os.path.join(output_dir, "fit_parameters.txt"), "w") as f:
    f.write(f"{P_LOW:.1f}: {fit_params}\n")

print("order: mu, sigma, tau, N, mean(mu+tau)")
print(fit_params)
print(f"\nDone. Output in '{output_dir}/'")

from scipy.stats import exponnorm
from scipy.optimize import minimize_scalar

def emg_mode(mu, sigma, tau):
    K = tau / sigma
    xs = np.linspace(mu - 3 * sigma, mu + tau + sigma, 4001)   # the mode lies in here
    x0 = xs[np.argmax(exponnorm.pdf(xs, K, loc=mu, scale=sigma))]
    step = xs[1] - xs[0]
    res = minimize_scalar(lambda x: -exponnorm.pdf(x, K, loc=mu, scale=sigma),
                          bounds=(x0 - step, x0 + step), method="bounded",
                          options={"xatol": 1e-9})
    return res.x

def emg_mode_error(mu, sigma, tau, cov):
    """cov: 3x3 covariance of (mu, sigma, tau). The mode is mu + f(sigma, tau),
    so d(mode)/d(mu) = 1 and the other two derivatives are numerical."""
    hs, ht = 1e-3 * sigma, 1e-3 * tau
    d_sigma = (emg_mode(mu, sigma + hs, tau) - emg_mode(mu, sigma - hs, tau)) / (2 * hs)
    d_tau = (emg_mode(mu, sigma, tau + ht) - emg_mode(mu, sigma, tau - ht)) / (2 * ht)
    grad = np.array([1.0, d_sigma, d_tau])
    return float(np.sqrt(grad @ cov @ grad))

M = result.reducedCovarianceMatrix(ROOT.RooArgList(mu, sigma, tau))
cov = np.array([[M(a, b) for b in range(3)] for a in range(3)])
mode_val = emg_mode(mu.getVal(), sigma.getVal(), tau.getVal())
mode_err = emg_mode_error(mu.getVal(), sigma.getVal(), tau.getVal(), cov)
print(mode_val)
print(mode_err)

rng = np.random.default_rng(1)
pars = rng.multivariate_normal([mu.getVal(), sigma.getVal(), tau.getVal()], cov, size=2000)
pars = pars[(pars[:, 1] > 0) & (pars[:, 2] > 0)]
modes = np.array([emg_mode(*p) for p in pars])
print(np.std(modes), np.percentile(modes, [16, 84]))