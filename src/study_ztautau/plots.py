import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

# ---- configuration -------------------------------------------------------
FILE = "/eos/user/s/sjamoldi/new/mc_try1.root"
TREE = "events"
NORMALISE = False
LOGY = False

# name: (expression, axis title, nbins, xmin, xmax)
VARIABLES = {
    "pair_mee":    ("tau3_pair_mee", "m_{ee} [GeV]",     60, 0.0, 0.9),
    "pair_qt":     ("tau3_pair_qt",  "q_{T} [GeV]",      60, 0.0, 0.7),
    "pair_radius": ("pair_radius",   "Pair radius [cm]", 60, 0.0, 40.0),
}
YLIMS = {}   # optional, e.g. {"pair_mee": (0.5, 1e4)}
# ---------------------------------------------------------------------------
purple_tecna = ROOT.TColor.GetColor(109, 92, 160)
pink_flora = ROOT.TColor.GetColor(211, 41, 104)
green_layla = ROOT.TColor.GetColor(80, 173, 73)
red_musa = ROOT.TColor.GetColor(148, 17, 59)
blue_bloom = ROOT.TColor.GetColor(3, 171, 197)
t_pink = ROOT.TColor.GetColorTransparent(pink_flora, 0.65)
t_purple = ROOT.TColor.GetColorTransparent(purple_tecna, 0.65)
t_red = ROOT.TColor.GetColorTransparent(red_musa, 0.80)
t_blue = ROOT.TColor.GetColorTransparent(blue_bloom, 0.80)

df = ROOT.RDataFrame(TREE, FILE)

df = df.Define("pair_radius",
               "ROOT::VecOps::sqrt(tau3_pair_x*tau3_pair_x + tau3_pair_y*tau3_pair_y)")

# Per-pair masks (one entry per pair)
df = df.Define("m_charge", "tau3_pair_charge == 0 && tau3_pair_converged == 1")

# Same selection as the fits: exactly two opposite-sign converged pairs
df = df.Filter("ROOT::VecOps::Sum(m_charge) == 2", "two_selected_pairs")

df = df.Define("m_ee",
               "m_charge && ROOT::VecOps::abs(tau3_pair_mc_pdg_a) == 11 "
               "&& ROOT::VecOps::abs(tau3_pair_mc_pdg_b) == 11")
df = df.Define("m_notee", "m_charge && !(m_ee)")

categories = [
    ("Electron pair (truth)", "m_ee",    "ee",    pink_flora),
    ("Not an electron pair",  "m_notee", "notee", green_layla),
]

booked = {}
for key, (expr, title, nb, lo, hi) in VARIABLES.items():
    booked[key] = []
    for label, mask, tag, colour in categories:
        col = f"{key}_{tag}"
        df = df.Define(col, f"({expr})[{mask}]")
        model = (f"h_{col}", f";{title};{'Normalised entries' if NORMALISE else 'Pairs'}", nb, lo, hi)
        booked[key].append((label, colour, df.Histo1D(model, col)))

keep = []
for key in VARIABLES:
    canvas = ROOT.TCanvas(f"c_{key}", "", 800, 600)
    canvas.SetLogy(1 if LOGY else 0)
    leg = ROOT.TLegend(0.55, 0.72, 0.88, 0.88)
    leg.SetBorderSize(0)

    hs = []
    for label, colour, rptr in booked[key]:
        h = rptr.GetValue()
        n = int(h.GetEntries())
        if NORMALISE and h.Integral() > 0:
            h.Scale(1.0 / h.Integral())
        h.SetLineColor(colour)
        h.SetLineWidth(2)
        h.SetStats(False)
        hs.append((label, n, h))

    first = hs[0][2]
    if key in YLIMS:
        first.SetMinimum(YLIMS[key][0])
        first.SetMaximum(YLIMS[key][1])
    else:
        ymax = max(h.GetMaximum() for _, _, h in hs)
        if LOGY:
            ymin = min((h.GetMinimum(0.0) for _, _, h in hs if h.Integral() > 0), default=0.5)
            first.SetMinimum(max(ymin * 0.5, 1e-6))
            first.SetMaximum(ymax * 5.0)
        else:
            first.SetMinimum(0.0)
            first.SetMaximum(ymax * 1.2)

    for i, (label, n, h) in enumerate(hs):
        h.Draw("HIST" if i == 0 else "HIST SAME")
        leg.AddEntry(h, f"{label} ({n})", "l")
    leg.Draw()
    canvas.SaveAs(f"{key}.png")
    keep.append((canvas, leg, hs))