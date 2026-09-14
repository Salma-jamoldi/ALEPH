"""
Empirically identify which ClassBitset bit corresponds to Z->tau+tau-.

Strategy:
1. Run over ALEPH LEP1 data with NO class filter applied, and record which
   bit(s) are set per event (AlephSelection::bitsetToIndices already does this).
2. Histogram the primary class bit across all events. Z boson branching
   fractions predict: hadronic ~70% (bit 16, already known), and three
   further peaks of comparable size (~3-4% each) for e+e-, mu+mu-, tau+tau-.
3. For each of those candidate bits, look at total visible energy and
   charged-track multiplicity. e+e-/mu+mu- pairs are back-to-back,
   fully-energetic 2-track events (total visible energy close to sqrt(s)).
   tau+tau- pairs carry missing energy/momentum from the neutrinos, so
   visible energy sits well below sqrt(s), and multiplicity is slightly
   higher on average (1- and 3-prong decays mixed in) with broader spread.

Run with: python find_tautau_classbit.py
(needs the same ROOT/FCCAnalyses/key4hep environment as the stage1 treemaker)
"""

import ROOT

ROOT.gInterpreter.Declare('#include "analyzer.h"')

INPUT = "/eos/experiment/fcc/ee/analyses/case-studies/aleph/LEP1_DATA/1994/*.root"
TREE = "events"
BEAM_ENERGY_GEV = 45.6  # LEP1, sqrt(s) ~ 91.2 GeV -> adjust if your data differs

df = ROOT.RDataFrame(TREE, INPUT)
self.include_paths = ["analyzer.h"]
df = df.Filter("AlephSelection::sel_class_filter(16)(ClassBitset) ") #basically each events are classified into distinct categories; this one says that we have hadrons in the final ztate so Z->qq
df = df.Define("jetPID", "-999")
# --- no class filter here: we want the full, unbiased class distribution ---
df = df.Define("event_class", "AlephSelection::bitsetToIndices(ClassBitset)")
df = df.Define("primary_class",
                "event_class.empty() ? -1 : (int)event_class[0]")

df = df.Define("RP_e", "ReconstructedParticle::get_e(RecoParticles)")
df = df.Define("RP_charge", "ReconstructedParticle::get_charge(RecoParticles)")
df = df.Define("total_visible_e", "Sum(RP_e)")
df = df.Define("n_charged",
                "Sum(ROOT::VecOps::Map(RP_charge, [](float c){ return std::abs(c) > 0.5f; }))")
df = df.Define("n_tracks_all", "Tracks.size()")

# 1) frequency of each class bit, to spot the three sub-leading peaks
h_class = df.Histo1D(("h_class", "Primary class bit;bit index;events",
                       33, -1.5, 31.5), "primary_class")

# 2) per-bit kinematics, filled only for a chosen candidate bit at a time
def profile_bit(bit):
    dfb = df.Filter(f"primary_class == {bit}")
    h_e = dfb.Histo1D((f"h_e_bit{bit}", f"Visible energy, class {bit};E_vis [GeV];events",
                        60, 0, 100), "total_visible_e")
    h_n = dfb.Histo1D((f"h_n_bit{bit}", f"Charged multiplicity, class {bit};N_charged;events",
                        20, -0.5, 19.5), "n_charged")
    n_events = dfb.Count()
    return h_e, h_n, n_events

# candidate bits: fill this in once h_class shows you the sub-leading peaks
# (bit 16 = hadronic is already known and should dominate the histogram)
candidate_bits = [15, 17, 18]  # placeholder guesses -- read off from h_class first

results = {bit: profile_bit(bit) for bit in candidate_bits}

# trigger the event loop
h_class_val = h_class.GetValue()
total = df.Count().GetValue()

print(f"Total events: {total}")
print("Class bit occupancy (top 10):")
bins = [(i, h_class_val.GetBinContent(i)) for i in range(1, h_class_val.GetNbinsX() + 1)]
bins.sort(key=lambda x: -x[1])
for i, content in bins[:10]:
    bit = h_class_val.GetBinCenter(i)
    if content > 0:
        print(f"  bit {bit:.0f}: {content:.0f} events ({100*content/total:.2f}%)")

print()
print("Per-candidate-bit kinematics (mean visible energy, mean N_charged):")
for bit, (h_e, h_n, n_ev) in results.items():
    n = n_ev.GetValue()
    if n == 0:
        print(f"  bit {bit}: 0 events, skipping")
        continue
    mean_e = h_e.GetValue().GetMean()
    mean_n = h_n.GetValue().GetMean()
    print(f"  bit {bit}: N={n}, <E_vis>={mean_e:.1f} GeV, <N_charged>={mean_n:.2f}")
    print(f"    -> expect e+e-/mu+mu- near <E_vis>~{2*BEAM_ENERGY_GEV:.0f} GeV, "
          f"N_charged~2; tau+tau- clearly below that in <E_vis>, "
          f"broader/slightly higher <N_charged> from 3-prong decays")

# optional: save histograms for visual inspection
out = ROOT.TFile("classbit_scan.root", "RECREATE")
h_class_val.Write()
for bit, (h_e, h_n, _) in results.items():
    h_e.GetValue().Write()
    h_n.GetValue().Write()
out.Close()
print("\nHistograms written to classbit_scan.root for visual inspection.")