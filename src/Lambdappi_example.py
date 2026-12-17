"""Tight Lambda -> p pi example. Analogue of Kspipi_example.py: same event filter, same
reconstruction chain, same dE/dx and truth branches, but for the Lambda / anti-Lambda candidates
of stage1's V0 module (AlephV0New::getLambda).

    fccanalysis run Lambdappi_example.py -i <data.root> -o <out.root> -j 16 -- --doData
    fccanalysis run Lambdappi_example.py -i <mc.root> -o <out.root> -j 16

Options after `--`: those of Kspipi_example.py plus
  --includeLoose   use getLambda(V0sNew_event) (loose tier, tight included) instead of the tight
                   subset; lam_tight tells the two apart.

Selection. No selection is added here: the cuts are those of AlephV0New::evalV0Selection, applied
inside findV0s before any branch is filled. For a candidate to be in Lambda_event it has passed
the vertex chi2 and displacement cuts, the Lambda mass window (LAM_M_LO..LAM_M_HI) on the p pi
mass, the pointing cut and the Lambda Armenteros band (lamBandEll) of the tight package (lamTight)
or, for the loose tier, of the widened package. A candidate that also passes the Ks selection is
booked as the hypothesis with the smaller distance to its mass window centre, and a track belongs
to at most one candidate. So the Lambda sample is cleaned of Ks by construction; cut further on
the branches below.

The proton is the higher-momentum track (findV0s gives it the proton mass), which is leg 0 =
trk1; trk2 is the pion. The charge of trk1 tells Lambda (+) from anti-Lambda (-).

Output branches (one entry per Lambda candidate of the event, except event_number, run_number,
n_lam). Same names as the Ks example with ks_ -> lam_, plus
    lam_invM        p pi mass of the candidate (proton mass on trk1) [GeV]
    lam_dM          lam_invM - 1.115683 [GeV], for a narrower mass cut offline
    lam_invM_pipi   mass of the same daughters under the pi pi hypothesis [GeV]: a Ks reflection
                    peaks near 0.4976 and can be vetoed offline
    lam_tight       1 = tight package, 0 = loose tier
    lam_type        +1 = Lambda (trk1 positive), -1 = anti-Lambda (trk1 negative), 0 = trk1 charge undefined
    lam_alpha, lam_qt   Armenteros-Podolanski variables, positive daughter first, as the module
"""
import os
import sys
from argparse import ArgumentParser
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_list

DATA_CLASS_BIT = 16
MC_FLAVOURS = {1: "dd", 2: "uu", 3: "ss", 4: "cc", 5: "bb"}
BEAMSPOT_JSON = "/eos/experiment/fcc/ee/analyses/case-studies/aleph/utils/beamspot_position_data/beamspot.json"
DEDX_HYPOS = ("ele", "mu", "pi", "kaon", "proton")
ALEPH_DEDX_COLLS = ("dEdxWiresPID", "_dEdxWiresPID_parameters", "dEdxPadsPID", "_dEdxPadsPID_parameters")
ALEPH_TRUTH_COLLS = ("dEdxWiresQDEDXMPID", "_dEdxWiresQDEDXMPID_parameters", "_dEdxWiresQDEDXMMCLink_from",
                     "_dEdxWiresQDEDXMMCLink_to", "_MCParticles_parents", "trackMCLink", "_trackMCLink_from",
                     "_trackMCLink_to")
M_PION = 0.139570      # GeV
M_LAMBDA = 1.115683    # GeV


class Analysis():

    def __init__(self, cmdline_args):
        parser = ArgumentParser(description='Lambda example arguments (after --)')
        parser.add_argument('--doData', action='store_true')
        parser.add_argument('--MCflavour', default=None, type=int)
        parser.add_argument('--year', default='1994')
        parser.add_argument('--excludeRuns', nargs='+', action='extend', default=[], type=run_list.run_number, metavar='RUN')
        parser.add_argument('--noRunList', action='store_true')
        parser.add_argument('--beamspotJson', default=os.environ.get("ALEPH_BEAMSPOT_JSON", BEAMSPOT_JSON))
        parser.add_argument('--includeLoose', action='store_true')
        parser.add_argument('--dedxCorrected', action='store_true')
        self.ana_args, unknown = parser.parse_known_args(cmdline_args['remaining'])
        if unknown:
            print(f"----> ERROR: unrecognised arguments: {' '.join(unknown)}")
            sys.exit(1)
        if not self.ana_args.doData and (self.ana_args.excludeRuns or self.ana_args.noRunList):
            print("----> ERROR: --excludeRuns and --noRunList apply to data only (--doData).")
            sys.exit(1)
        if self.ana_args.doData and self.ana_args.dedxCorrected:
            print("----> ERROR: --dedxCorrected applies to simulation only.")
            sys.exit(1)
        if self.ana_args.doData and self.ana_args.MCflavour is not None:
            print("----> WARNING: --MCflavour defined with --doData, will be ignored.")
        if self.ana_args.MCflavour is not None and self.ana_args.MCflavour not in MC_FLAVOURS:
            print(f"----> ERROR: Requested unknown --MCflavour {self.ana_args.MCflavour}. Options: "
                  + ", ".join(f"{k} = {v}" for k, v in MC_FLAVOURS.items()))
            sys.exit(1)
        if not cmdline_args.get('input') and not cmdline_args.get('input_file_list'):
            sys.exit("Lambdappi_example.py: give the input file(s) with -i and the output file with -o")
        self.n_threads = 16
        self.include_paths = ["aleph_units.h", "analyzer.h", "analyzer_pvnew.h", "analyzer_truth.h", "analyzer_trkaux.h", "analyzer_v0new.h", "analyzer_alephvars.h", "dedx_mc_correction.h"]

    def analyzers(self, df):
        have = set(str(c) for c in df.GetColumnNames())
        absent = [c for c in ALEPH_DEDX_COLLS + (() if self.ana_args.doData else ALEPH_TRUTH_COLLS) if c not in have]
        if absent:
            print(f"----> ERROR: the input lacks the converter collections {', '.join(absent)}: it comes from an "
                  "older converter version; convert it again with a current one.")
            sys.exit(1)

        # ---- event filter (identical to the Ks example) -----------------------
        if self.ana_args.doData:
            df = run_list.filter_runs(df, self.ana_args.year, self.ana_args.excludeRuns, self.ana_args.noRunList)
            df = df.Filter(f"AlephSelection::sel_class_filter({DATA_CLASS_BIT})(ClassBitset)")
        else:
            df = df.Define("jetPID", "AlephSelection::getJetPID(ClassBitset, MCParticles)")
            df = df.Filter("jetPID > 0" if self.ana_args.MCflavour is None else f"jetPID == {self.ana_args.MCflavour}")
        df = df.Define("RecoParticlesNoLumiCal_subset", "AlephSelection::filterParticles(RecoParticles, _RecoParticles_tracks.index, ParticleID, _ParticleID_particle.index, AlephSelection::isAnalysisType())")
        df = df.Define("RecoParticlesNoLumiCal",         "RecoParticlesNoLumiCal_subset.particles")
        df = df.Define("ParticleIDNoLumiCal",            "RecoParticlesNoLumiCal_subset.pid")
        df = df.Define("_RecoParticlesNoLumiCal_tracks", "RecoParticlesNoLumiCal_subset.tracks")
        df = df.Define("AnalysisParticles", "AlephSelection::filterParticles(RecoParticlesNoLumiCal_subset, AlephSelection::notSoftNeutral(AlephSelection::kNeutralMinE)).particles")
        df = df.Define("pjetc", "JetClusteringUtils::set_pseudoJets(ReconstructedParticle::get_px(AnalysisParticles), ReconstructedParticle::get_py(AnalysisParticles), "
                                "ReconstructedParticle::get_pz(AnalysisParticles), ReconstructedParticle::get_e(AnalysisParticles))")
        df = df.Define("_jet", "JetClustering::clustering_ee_kt(2, 2, 1, 0)(pjetc)")
        df = df.Filter("JetConstituentsUtils::count_jets(JetConstituentsUtils::build_constituents_cluster(AnalysisParticles, JetClusteringUtils::get_constituents(_jet))) > 1")
        df = df.Define("event_number", "EventHeader.eventNumber")
        df = df.Define("run_number", "EventHeader.runNumber")

        # ---- track selection --------------------------------------------------
        df = df.Define("tracks_selected_baseline_result", "AlephSelection::select_tracks_baseline(Tracks, _Tracks_trackStates, _Tracks_subdetectorHitNumbers, AlephSelection::kTrackMinTPCHits, AlephSelection::kTrackMaxAbsZ0)")
        df = df.Define("trackstates_selected_baseline", "tracks_selected_baseline_result.trackStates")
        df = df.Define("selBaselineOrigIdx", "tracks_selected_baseline_result.origIdx")

        # ---- beam spot ----------------------------------------------------------
        if self.ana_args.doData:
            df = df.Define("BeamspotVec", f'AlephSelection::get_beamspot(run_number[0], true, "{self.ana_args.beamspotJson}")')
            df = df.Define("Beamspot_x", "BeamspotVec.X()")
            df = df.Define("Beamspot_y", "BeamspotVec.Y()")
            df = df.Define("Beamspot_z", "BeamspotVec.Z()")
        else:
            df = df.Define("Beamspot_x", "0.0")
            df = df.Define("Beamspot_y", "0.0")
            df = df.Define("Beamspot_z", "0.0")
        df = df.Define("Beamspot_x_cm", "Beamspot_x*1e-3")
        df = df.Define("Beamspot_y_cm", "Beamspot_y*1e-3")
        df = df.Define("Beamspot_z_cm", "Beamspot_z*1e-3")

        # ---- primary vertex ---------------------------------------------------
        df = df.Define("tracks_selected_for_vertexfit_result",
                       "AlephSelection::select_tracks_impactparameters_bs(tracks_selected_baseline_result, FCCAnalyses::AlephPVNew::PVN_D0_MAX, FCCAnalyses::AlephPVNew::PVN_Z0_MAX, Beamspot_x_cm, Beamspot_y_cm, Beamspot_z_cm)")
        df = df.Define("trackstates_selected_for_vertexfit", "tracks_selected_for_vertexfit_result.trackStates")
        df = df.Define("trackstates_selected_for_vertexfit_flipped", "AlephSelection::flipD0_copy(trackstates_selected_for_vertexfit)")
        df = df.Define("trackstates_selected_baseline_flipped", "AlephSelection::flipD0_copy(trackstates_selected_baseline)")
        df = df.Define("PVSelNew", "FCCAnalyses::AlephPVNew::select_primary_tracks(trackstates_selected_for_vertexfit_flipped, "
                                   "FCCAnalyses::AlephPVNew::beamSpot(Beamspot_x_cm, Beamspot_y_cm, Beamspot_z_cm))")
        df = df.Define("pv_good", "int(FCCAnalyses::AlephPVNew::goodPV(PVSelNew))")
        df = df.Define("RecoedPrimaryTracks_looseBS",
                       "FCCAnalyses::AlephPVNew::primaryTracksFromSel(trackstates_selected_for_vertexfit_flipped, PVSelNew, Beamspot_x_cm, Beamspot_y_cm, Beamspot_z_cm)")
        df = df.Define("VertexObject_looseBS", "FCCAnalyses::AlephPVNew::toFCCVertex(PVSelNew)")

        # ---- secondary tracks and particle-flow join --------------------------
        df = df.Define("SecondaryTracks_looseBS", "VertexFitterSimple::get_NonPrimaryTracks(trackstates_selected_baseline_flipped, RecoedPrimaryTracks_looseBS)")
        df = df.Define("sec2origIdx", "FCCAnalyses::AlephTruth::secondaryToOriginalTrack(SecondaryTracks_looseBS, trackstates_selected_baseline_flipped, selBaselineOrigIdx)")
        df = df.Define("rpOfTrack", "FCCAnalyses::AlephTrkAux::rpIndexByTrack(RecoParticlesNoLumiCal, _RecoParticlesNoLumiCal_tracks, Tracks.size())")

        # ---- V0 module --------------------------------------------------------
        df = df.Define("V0sNew_event",      "pv_good ? FCCAnalyses::AlephV0New::findV0s(SecondaryTracks_looseBS, VertexObject_looseBS, FCCAnalyses::AlephUnits::kBz) "
                                            ": FCCAnalyses::AlephV0New::V0Collection{}")
        df = df.Define("V0sNewTight_event", "FCCAnalyses::AlephV0New::tightV0s(V0sNew_event)")
        src = "V0sNew_event" if self.ana_args.includeLoose else "V0sNewTight_event"
        df = df.Define("Lambda_event",      f"FCCAnalyses::AlephV0New::getLambda({src})")

        # ---- the Lambda candidates --------------------------------------------
        df = df.Define("n_lam",    "int(Lambda_event.vtx.size())")
        df = df.Define("lam_invM", "Lambda_event.invM")
        df = df.Define("lam_dM",   f"Lambda_event.invM - {M_LAMBDA}")
        df = df.Define("lam_tight", "Lambda_event.tight")
        df = df.Define("lam_p",    "FCCAnalyses::AlephTruth::candP(Lambda_event)")
        df = df.Define("lam_px",   "FCCAnalyses::AlephTruth::candPcomp(Lambda_event, 0)")
        df = df.Define("lam_py",   "FCCAnalyses::AlephTruth::candPcomp(Lambda_event, 1)")
        df = df.Define("lam_pz",   "FCCAnalyses::AlephTruth::candPcomp(Lambda_event, 2)")
        df = df.Define("lam_vx",   "FCCAnalyses::AlephTruth::candVtxPos(Lambda_event, 0)")
        df = df.Define("lam_vy",   "FCCAnalyses::AlephTruth::candVtxPos(Lambda_event, 1)")
        df = df.Define("lam_vz",   "FCCAnalyses::AlephTruth::candVtxPos(Lambda_event, 2)")
        df = df.Define("lam_dxyz", "FCCAnalyses::AlephTruth::candDxyz(Lambda_event, VertexObject_looseBS)")
        df = df.Define("lam_Lxy",  "FCCAnalyses::AlephV0New::candLxy(Lambda_event, VertexObject_looseBS)")
        df = df.Define("lam_cosPointing", "FCCAnalyses::AlephTruth::candCosPointing(Lambda_event, VertexObject_looseBS)")
        df = df.Define("lam_chi2", "FCCAnalyses::AlephTruth::candChi2(Lambda_event)")
        df = df.Define("lam_alpha", "FCCAnalyses::AlephV0New::candAlpha(Lambda_event, SecondaryTracks_looseBS)")
        df = df.Define("lam_qt",    "FCCAnalyses::AlephV0New::candQt(Lambda_event)")

        # ---- daughters: trk1 = proton (higher momentum), trk2 = pion ----------
        for i, t in enumerate(("trk1", "trk2")):
            df = df.Define(f"lam_{t}_origIdx", f"FCCAnalyses::AlephV0New::candDaughterOrigIdx(Lambda_event, sec2origIdx, {i})")
            df = df.Define(f"lam_{t}_q",       f"FCCAnalyses::AlephV0New::candDaughterCharge(Lambda_event, SecondaryTracks_looseBS, {i})")
            df = df.Define(f"lam_{t}_p",       f"FCCAnalyses::AlephV0New::candDaughterP(Lambda_event, {i})")
            df = df.Define(f"lam_{t}_costheta", f"FCCAnalyses::AlephV0New::candDaughterCosTheta(Lambda_event, {i})")
            df = df.Define(f"lam_{t}_phi",     f"FCCAnalyses::AlephV0New::candDaughterPhi(Lambda_event, {i})")
            df = df.Define(f"lam_{t}_nTPC",    f"FCCAnalyses::AlephTrkAux::subdetHits(lam_{t}_origIdx, Tracks.subdetectorHitNumbers_begin, Tracks.subdetectorHitNumbers_end, _Tracks_subdetectorHitNumbers, 2)")
            df = df.Define(f"lam_{t}_isChargedHad", f"FCCAnalyses::AlephTrkAux::legIsChargedHad(lam_{t}_origIdx, rpOfTrack, ParticleIDNoLumiCal)")

        # Lambda (+1) / anti-Lambda (-1) from the charge of the proton leg
        df = df.Define("lam_type", "ROOT::VecOps::Where(lam_trk1_q > 0, 1, ROOT::VecOps::Where(lam_trk1_q < 0, -1, 0))")
        # Ks reflection: the same two daughters with the pion mass on both
        df = df.Define("lam_invM_pipi",
                       f"ROOT::VecOps::sqrt(ROOT::VecOps::pow(ROOT::VecOps::sqrt(lam_trk1_p * lam_trk1_p + {M_PION**2}) "
                       f"+ ROOT::VecOps::sqrt(lam_trk2_p * lam_trk2_p + {M_PION**2}), 2) - lam_p * lam_p)")

        # ---- ALPHA dE/dx and best-match truth ----------------------------------
        AV = "FCCAnalyses::AlephVars"
        self.aleph_branches = []
        dets = [("wires", "dEdxWiresPID", "kNParDedx", "false"),
                ("pads", "dEdxPadsPID", "kNParDedx", "false")]
        if not self.ana_args.doData:
            dets.append(("wiresQDEDXM", "dEdxWiresQDEDXMPID", "kNParQDEDXM", "true"))
        for name, coll, npar, empty_ok in dets:
            df = df.Define(f"trkDedx_{name}", f'{AV}::trackDedx({coll}, _{coll}_parameters, Tracks.size(), '
                                              f'{AV}::{npar}, "{coll}", {empty_ok})')
        # simulation only: wire dE/dx corrected for the sample length (dedx_mc_correction.h)
        if self.ana_args.dedxCorrected:
            df = df.Define("trkDedxWiresCorr", "FCCAnalyses::AlephDedxMc::correctedWires(trkDedx_wires.value, "
                                               "trkDedx_wires.nSamples, trkDedx_wires.trackLength, Tracks, _Tracks_trackStates)")
        if not self.ana_args.doData:
            df = df.Define("trkBestMatch", f"{AV}::trackBestMatchTruth(Tracks.size(), dEdxWiresQDEDXMPID.empty(), "
                                           "_dEdxWiresQDEDXMMCLink_from, _dEdxWiresQDEDXMMCLink_to, MCParticles, "
                                           "_MCParticles_parents, _trackMCLink_from, _trackMCLink_to, "
                                           "trackMCLink.weight)")
        for t in ("trk1", "trk2"):
            df = df.Define(f"_lam_{t}_take", f"ROOT::VecOps::RVec<std::size_t>(lam_{t}_origIdx.begin(), lam_{t}_origIdx.end())")
            for name, _, _, _ in dets:
                members = [("value", "value")] + ([("nSamples", "nSamples")] if name != "wiresQDEDXM" else []) + \
                          [(f"{q}_{h}", f"{q}[{k}]") for k, h in enumerate(DEDX_HYPOS) for q in ("expected", "sigma")]
                for b, m in members:
                    self.aleph_branches.append(f"lam_{t}_dEdx_{name}_{b}")
                    df = df.Define(self.aleph_branches[-1], f"ROOT::VecOps::Take(trkDedx_{name}.{m}, _lam_{t}_take, {AV}::kNotAvailable)")
                for k, h in enumerate(DEDX_HYPOS):
                    self.aleph_branches.append(f"lam_{t}_dEdx_{name}_pull_{h}")
                    df = df.Define(self.aleph_branches[-1], f"ROOT::VecOps::Take(trkDedx_{name}.pull[{k}], _lam_{t}_take, {AV}::kNotAvailable)")
            if self.ana_args.dedxCorrected:
                self.aleph_branches.append(f"lam_{t}_dEdx_wires_valueCorr")
                df = df.Define(self.aleph_branches[-1], f"ROOT::VecOps::Take(trkDedxWiresCorr, _lam_{t}_take, {AV}::kNotAvailable)")
            if not self.ana_args.doData:
                for b, m in (("truePdg", "pdg"), ("trueMotherPdg", "motherPdg")):
                    self.aleph_branches.append(f"lam_{t}_{b}")
                    df = df.Define(self.aleph_branches[-1], f"ROOT::VecOps::Take(trkBestMatch.{m}, _lam_{t}_take, {AV}::kNotAvailableInt)")
        return df

    def output(self):
        branches = [
            "event_number", "run_number", "n_lam",
            "lam_invM", "lam_dM", "lam_invM_pipi", "lam_tight", "lam_type",
            "lam_p", "lam_px", "lam_py", "lam_pz",
            "lam_vx", "lam_vy", "lam_vz", "lam_dxyz", "lam_Lxy", "lam_cosPointing", "lam_chi2",
            "lam_alpha", "lam_qt",
        ]
        for t in ("trk1", "trk2"):
            branches += [f"lam_{t}_{b}" for b in ("origIdx", "q", "p", "costheta", "phi", "nTPC", "isChargedHad")]
        return branches + self.aleph_branches