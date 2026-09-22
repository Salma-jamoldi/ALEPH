from argparse import ArgumentParser
import os

class Analysis():
    # ------------------------------------------------------------------
    # Argument handling / I-O configuration
    # ------------------------------------------------------------------
    def __init__(self, cmdline_args):
        parser = ArgumentParser(
            description='Additional analysis arguments',
            usage='Provide additional arguments after analysis script path')
        parser.add_argument('--doData', action='store_true',
                            help='Run on data, instead of MC (which is the default behaviour).')
        parser.add_argument('--fraction', default=1.0, type=float,
                            help='Fraction of events to run, default is 1.0 = 100%')
        self.ana_args, _ = parser.parse_known_args(cmdline_args['remaining'])

        """
        Track-based version of the 1p1p stage1 treemaker.

        No jet clustering is used anywhere in this file. The 1p1p topology
        is defined directly by requiring exactly two charged RecoParticles
        in the event; each one IS a hemisphere, by construction, so there
        is no clustering-algorithm step that can mis-assign a track to the
        wrong side. Neutral candidates (needed only for the visible-mass
        sum and the extra-neutrals isolation check) are associated to
        whichever of the two tracks they are angularly closer to - a
        single nearest-neighbour assignment against two known, physical
        track directions, not an iterative merge against a fitted axis.
        """

        base_user_eos = "/eos/user/s/sjamoldi/stage1_Ztautau"
        if self.ana_args.doData:
            self.input_dir = "/eos/experiment/fcc/ee/analyses/case-studies/aleph/LEP1_DATA/"
            self.output_dir = os.path.join(base_user_eos, "1p1p_tracks_data")
            self.process_list = {"1994": {"fraction": self.ana_args.fraction}}
            self.n_threads = 1
        else:
            self.input_dir = "/eos/user/s/sjamoldi/Ztautau/processed"
            self.output_dir = os.path.join(base_user_eos, "1p1p_tracks_MC")
            self.process_list = {"MC": {"fraction": self.ana_args.fraction}}
            self.n_threads = 1

        self.include_paths = ["analyzer.h", "analyzer_additions_tracks.h"]

    #------------------------------------------------------------------
    # Event loop
    # ------------------------------------------------------------------
    def analyzers(self, df):

        coll = {
            "GenParticles": "MCParticles",
            "PFParticles": "RecoParticles",
            "PFTracks": "EFlowTrack",
            "PFPhotons": "EFlowPhoton",
            "PFNeutralHadrons": "EFlowNeutralHadron",
            "TrackState": "_Tracks_trackStates",
            "TrackerHits": "TrackerHits",
            "CalorimeterHits": "CalorimeterHits",
            "PathLength": "EFlowTrack_L",
            "Bz": "magFieldBz",
        }
        E_cm = 100

        df = df.Define("event_number", "EventHeader.eventNumber")
        df = df.Define("run_number", "EventHeader.runNumber")

        if not self.ana_args.doData:
            df = df.Define("MC_pdg", "MCParticle::get_pdg(MCParticles)")
            df = df.Define("MC_status", "MCParticle::get_genStatus(MCParticles)")
            df = df.Define("MC_momentum_x", "MCParticle::get_px(MCParticles)")
            df = df.Define("MC_momentum_y", "MCParticle::get_py(MCParticles)")
            df = df.Define("MC_momentum_z", "MCParticle::get_pz(MCParticles)")
            df = df.Define("RPtoMC", "FCCAnalyses::MCTruthMatching::build_RP2MC_via_track(RecoParticles, "
                                       "_RecoParticles_tracks.index, _trackMCLink_from.index, "
                                        "_trackMCLink_to.index, trackMCLink.weight)")

        # Flat RP kinematics (all PF candidates, unclustered - unchanged)
        df = df.Define("RP_px", "ReconstructedParticle::get_px(RecoParticles)")
        df = df.Define("RP_py", "ReconstructedParticle::get_py(RecoParticles)")
        df = df.Define("RP_pz", "ReconstructedParticle::get_pz(RecoParticles)")
        df = df.Define("RP_e",  "ReconstructedParticle::get_e(RecoParticles)")
        df = df.Define("RP_m",  "ReconstructedParticle::get_mass(RecoParticles)")
        df = df.Define("RP_charge", "ReconstructedParticle::get_charge(RecoParticles)")

        # ------------------------------------------------------------
        # 1p1p topology: exactly two charged RecoParticles in the event.
        # No clustering, no event_njet, no jet_nCharged. Each of the two
        # charged tracks IS one hemisphere by definition.
        # ------------------------------------------------------------
        df = df.Define("RP_isCharged", "abs(RP_charge) > 0.5")
        df = df.Define("n_charged", "(int)Sum(RP_isCharged)")
        df = df.Filter("n_charged == 2", "two_charged_tracks")

        # RP indices of the two charged tracks, sorted hard -> soft.
        # NEW helper, see analyzer_additions_tracks.h.
        df = df.Define("chg_idx", "AlephSelection::sorted_charged_indices(RP_isCharged, RP_e)")
        df = df.Define("pfcand1_idx", "chg_idx[0]")   # harder track
        df = df.Define("pfcand2_idx", "chg_idx[1]")   # softer track

        # ------------------------------------------------------------
        # Vertex-proximity / TPC-crossing quality cuts, straight per track.
        # A single track = a single hemisphere, so the old "worst value
        # among a jet's constituents" reductions (max_abs_per_jet_charged
        # etc.) are unnecessary - there is only ever one value to take.
        # ------------------------------------------------------------
        df = df.Define("TrackStateFlipped", f"AlephSelection::flipD0_copy( {coll['TrackState']} )")
        # reindexByRPLink already produces an RP-indexed array (it did the
        # same job for TrackState in the jet version). Apply it once more
        # to Tracks itself and to the hit-number collection so that every
        # per-track quantity below is a single array index, not a
        # get_constituent_* call over a nested per-jet structure. If
        # reindexByRPLink is not yet templated over element type, this is
        # a one-line change (it does not touch the existing TrackState use).
        df = df.Define("TrackStateByRP", "AlephSelection::reindexByRPLink(TrackStateFlipped, _RecoParticles_tracks.index)")
        df = df.Define("TrackByRP",      "AlephSelection::reindexByRPLink(Tracks, _RecoParticles_tracks.index)")
        df = df.Define("TrackHitsByRP",  "AlephSelection::reindexByRPLink(_Tracks_subdetectorHitNumbers, _RecoParticles_tracks.index)")

        # d0 / z0: same single-track accessor your get_constituent_trackParam
        # already calls internally per constituent - call it once per track
        # instead of looping it over a jet's constituent list.
        df = df.Define("pfcand1_d0", "AlephSelection::get_trackParam(TrackStateByRP[pfcand1_idx], 0)")
        df = df.Define("pfcand1_z0", "AlephSelection::get_trackParam(TrackStateByRP[pfcand1_idx], 1)")
        df = df.Define("pfcand2_d0", "AlephSelection::get_trackParam(TrackStateByRP[pfcand2_idx], 0)")
        df = df.Define("pfcand2_z0", "AlephSelection::get_trackParam(TrackStateByRP[pfcand2_idx], 1)")

        df = df.Filter("std::abs(pfcand1_d0)<2 && std::abs(pfcand2_d0)<2 && "
                       "std::abs(pfcand1_z0)<10 && std::abs(pfcand2_z0)<10", "IP_cuts")

        df = df.Define("pfcand1_nTPChits", "AlephSelection::get_nTrackHits_TPC(TrackHitsByRP[pfcand1_idx])")
        df = df.Define("pfcand2_nTPChits", "AlephSelection::get_nTrackHits_TPC(TrackHitsByRP[pfcand2_idx])")
        df = df.Filter("pfcand1_nTPChits > 0 && pfcand2_nTPChits > 0", "TPC_hits")

        df = df.Define("cos_tracktrack",
            "double dot = RP_px[pfcand1_idx]*RP_px[pfcand2_idx] + RP_py[pfcand1_idx]*RP_py[pfcand2_idx] "
            "+ RP_pz[pfcand1_idx]*RP_pz[pfcand2_idx]; "
            "double p1 = std::sqrt(RP_px[pfcand1_idx]*RP_px[pfcand1_idx]+RP_py[pfcand1_idx]*RP_py[pfcand1_idx]+RP_pz[pfcand1_idx]*RP_pz[pfcand1_idx]); "
            "double p2 = std::sqrt(RP_px[pfcand2_idx]*RP_px[pfcand2_idx]+RP_py[pfcand2_idx]*RP_py[pfcand2_idx]+RP_pz[pfcand2_idx]*RP_pz[pfcand2_idx]); "
            "return dot / (p1 * p2);")

        # ------------------------------------------------------------
        # Track kinematics = the tau daughters. This is now literally
        # "per track", matching the filter's name (it was per-jet-leading
        # -track before, despite the name).
        # ------------------------------------------------------------
        df = df.Define("pfcand1_e", "RP_e[pfcand1_idx]")
        df = df.Define("pfcand2_e", "RP_e[pfcand2_idx]")
        df = df.Define("pfcand1_p", "std::sqrt(RP_px[pfcand1_idx]*RP_px[pfcand1_idx]+RP_py[pfcand1_idx]*RP_py[pfcand1_idx]+RP_pz[pfcand1_idx]*RP_pz[pfcand1_idx])")
        df = df.Define("pfcand2_p", "std::sqrt(RP_px[pfcand2_idx]*RP_px[pfcand2_idx]+RP_py[pfcand2_idx]*RP_py[pfcand2_idx]+RP_pz[pfcand2_idx]*RP_pz[pfcand2_idx])")
        df = df.Define("pfcand1_charge", "RP_charge[pfcand1_idx]")
        df = df.Define("pfcand2_charge", "RP_charge[pfcand2_idx]")

        df = df.Filter("pfcand1_e > 10 || pfcand2_e > 10", "leading_track_energy")

        # Whole-event visible energy. With n_charged==2 this is exactly
        # equivalent to the old Sum(pfcand_e[0])+Sum(pfcand_e[1]), since
        # that sum ran over every constituent of both jets, i.e. every
        # reconstructed particle in the event.
        df = df.Filter(f"Sum(RP_e) > 0.2*{E_cm}", "total_energy")

        # ------------------------------------------------------------
        # Lepton veto, straight per track. Still only DEFINED here, not
        # filtered, to match the original code (jet_isHadronic was never
        # used in a Filter either) - flip this to an actual Filter call
        # if that was in fact meant to be applied.
        # ------------------------------------------------------------
        # RP_type: flat, RP-indexed particle-type code. Same one-line body
        # as build_constituents_Types(ParticleID, _jetc) with its outer
        # per-jet loop removed (cf. the get_isType flattening discussed
        # earlier).
        df = df.Define("RP_type", "AlephSelection::build_types_flat()(ParticleID)")
        df = df.Define("pfcand1_isEl", "RP_type[pfcand1_idx] == 1")
        df = df.Define("pfcand1_isMu", "RP_type[pfcand1_idx] == 2")
        df = df.Define("pfcand2_isEl", "RP_type[pfcand2_idx] == 1")
        df = df.Define("pfcand2_isMu", "RP_type[pfcand2_idx] == 2")
        df = df.Define("pfcand1_ischargedHadron", "RP_type[pfcand1_idx] == 0")
        df = df.Define("pfcand2_ischargedHadron", "RP_type[pfcand2_idx] == 0")

        # ------------------------------------------------------------
        # Neutral-candidate association, by nearest track in angle.
        # NEW helper - this is the only genuine "grouping" logic left,
        # and it needs no iterative merging: the two reference directions
        # are the tracks themselves, not a fitted/derived axis, so there
        # is no analogue of the small-N clustering instability discussed
        # for full jet reclustering.
        # ------------------------------------------------------------
        df = df.Define("neutral_hemis",
            "AlephSelection::assign_neutrals_to_nearest_track(RP_px, RP_py, RP_pz, RP_isCharged, pfcand1_idx, pfcand2_idx)")
        # neutral_hemis[i] == 0 -> candidate i (if neutral) is grouped with pfcand1
        #                   == 1 -> grouped with pfcand2
        #                   == -1 -> charged (not a neutral candidate)

        df = df.Define("pfcand1_n_extra_neutrals", "(int)Sum(neutral_hemis == 0)")
        df = df.Define("pfcand2_n_extra_neutrals", "(int)Sum(neutral_hemis == 1)")
        # Same "defined, not filtered" status as the jet version's
        # no-extra-neutrals comment (rho/a1 feed-down is not excluded here
        # either, unless you turn this into a Filter).

        # Per-hemisphere visible 4-vector = track + its assigned neutrals.
        # NEW helper.
        df = df.Define("hemis1_p4", "AlephSelection::sum_hemisphere_p4(RP_px, RP_py, RP_pz, RP_e, neutral_hemis, pfcand1_idx, 0)")
        df = df.Define("hemis2_p4", "AlephSelection::sum_hemisphere_p4(RP_px, RP_py, RP_pz, RP_e, neutral_hemis, pfcand2_idx, 1)")
        df = df.Define("tau1_visible_mass", "hemis1_p4.M()")
        df = df.Define("tau2_visible_mass", "hemis2_p4.M()")
        # tau1_charged_mass / tau2_charged_mass are no longer meaningful
        # quantities: with exactly one charged track per hemisphere, the
        # "charged-only invariant mass" of a hemisphere is just that
        # track's own rest mass (RP_m[pfcand{1,2}_idx]), not an
        # independent observable. Dropped rather than kept for interface
        # parity.

        # ------------------------------------------------------------
        # dE/dx (unchanged target quantities - do not cut on these above,
        # for the same anti-circularity reason as before).
        # build_constituents_dEdx_PIDhypo currently takes _jetc purely to
        # know which RP indices to look up per jet; the actual dE/dx
        # lookup is per-track via _RecoParticles_tracks.index /
        # _dEdxPads_track.index regardless. Replace the _jetc argument
        # with a flat RVec<int>{pfcand1_idx, pfcand2_idx} and have the
        # builder return one result per requested index instead of one
        # nested vector per jet - same inner lookup, one fewer loop level.
        # ------------------------------------------------------------
        df = df.Define("sel_idx", "ROOT::VecOps::RVec<int>{pfcand1_idx, pfcand2_idx}")

        df = df.Define("dEdx_pads_result",
            "AlephSelection::build_dEdx_PIDhypo_for_tracks()(RecoParticles, _RecoParticles_tracks.index, "
            "dEdxPads, _dEdxPads_track.index, sel_idx, _Tracks_trackStates, false)")
        df = df.Define("pfcand1_dEdx_pads_value", "dEdx_pads_result.dedx_value[0]")
        df = df.Define("pfcand2_dEdx_pads_value", "dEdx_pads_result.dedx_value[1]")
        df = df.Define("pfcand1_PID_pval_pads_pi", "dEdx_pads_result.pid_pvalue[0][2]")
        df = df.Define("pfcand2_PID_pval_pads_pi", "dEdx_pads_result.pid_pvalue[1][2]")

        df = df.Define("dEdx_wires_result",
            "AlephSelection::build_dEdx_PIDhypo_for_tracks()(RecoParticles, _RecoParticles_tracks.index, "
            "dEdxWires, _dEdxWires_track.index, sel_idx, _Tracks_trackStates, true)")
        df = df.Define("pfcand1_dEdx_wires_value", "dEdx_wires_result.dedx_value[0]")
        df = df.Define("pfcand2_dEdx_wires_value", "dEdx_wires_result.dedx_value[1]")

        # Track-quality bookkeeping, straight per track.
        df = df.Define("pfcand1_trackChi2", "TrackByRP[pfcand1_idx].chi2")
        df = df.Define("pfcand2_trackChi2", "TrackByRP[pfcand2_idx].chi2")
        df = df.Define("pfcand1_trackNdof", "TrackByRP[pfcand1_idx].ndf")
        df = df.Define("pfcand2_trackNdof", "TrackByRP[pfcand2_idx].ndf")

        if not self.ana_args.doData:
            df = df.Define("pfcand1_mc_pdg",
                "AlephSelection::get_MCpdg_for_index(RPtoMC.recind, RPtoMC.mcind, RecoParticles, MCParticles, pfcand1_idx)")
            df = df.Define("pfcand2_mc_pdg",
                "AlephSelection::get_MCpdg_for_index(RPtoMC.recind, RPtoMC.mcind, RecoParticles, MCParticles, pfcand2_idx)")
            df = df.Define("pfcand1_mc_momentum",
                "AlephSelection::get_true_p_for_index(RPtoMC.recind, RPtoMC.mcind, RecoParticles, MCParticles, pfcand1_idx)")
            df = df.Define("pfcand2_mc_momentum",
                "AlephSelection::get_true_p_for_index(RPtoMC.recind, RPtoMC.mcind, RecoParticles, MCParticles, pfcand2_idx)")

        report = df.Report()
        report.Print()

        return df