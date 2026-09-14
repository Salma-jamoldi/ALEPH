
from argparse import ArgumentParser
import os 
class Analysis():
    #define some arguments with parser
    def __init__(self, cmdline_args):
        parser = ArgumentParser(
            description='Additional analysis arguments',
            usage='Provide additional arguments after analysis script path')
        parser.add_argument('--tag', required=True, type=str,
                            help='Production tag to indicate version.')
        parser.add_argument('--doData', action='store_true',
                            help='Run on data, instead of MC (which is the default behaviour).')
        parser.add_argument('--year', default='1994',
                            help='MC/data year to run on - currently only 1994 as option.')
        parser.add_argument('--MCtype', default="zqq", type=str,
                            help='Type of MC to run on - currently only zqq as option.')
        parser.add_argument('--MCflavour', default=None, type=str,
                            help='For MC only: filter out events based on truth quark flavours. Default is none. Options: \
                            1 = dd, 2 = uu, 3 = ss, 4 = cc, 5 = bb')
        parser.add_argument('--fraction', default=1.0, type=float,
                            help='Fraction of events to run, default is 1.0 = 100%')
        parser.add_argument('--batch', action='store_true', 
                            help='Submit to HTCondor batch')
        parser.add_argument('--valid', action='store_true', 
                            help='Run tester file only for validation against Lukas ntuples.')
        parser.add_argument('--chunks', default=None, type=int,
                            help='Number of chunks per process/file')
        parser.add_argument('--diag', action='store_true',
                            help='Run the class-bit diagnostic instead of the normal treemaker.')
        # Parse additional arguments not known to the FCCAnalyses parsers
        # All command line arguments know to fccanalysis are provided in the
        # `cmdline_arg` dictionary.
        self.ana_args, _ = parser.parse_known_args(cmdline_args['remaining'])

        #Dictionary for setting output names:
        outnames_dict = {
            # proc: {flavour_id_1:{flavour_name_1}, flavour_id_2:{flavour_name_2}, ..}
            "zqq":{
                "1":"Zdd2",
                "2":"Zuu2",
                "3":"Zss2",
                "4":"Zcc2",
                "5":"Zbb2",
                }
        }

        # sanity checks for the command line arguments:
        if self.ana_args.doData and self.ana_args.MCtype:
            print("----> WARNING: Incompatible input arguments: --MCtype defined with --doData, will be ignored.")

        if self.ana_args.doData and self.ana_args.MCflavour:
            print("----> WARNING: Incompatible input arguments: --MCflavour defined with --doData, will be ignored.")

        if self.ana_args.MCflavour and not self.ana_args.MCtype:
            print("----> ERROR: Requested truth flavour filter with --MCflavour without specifying --MCtype.")
            exit()
        
        if self.ana_args.MCtype and not self.ana_args.MCtype in outnames_dict:
            print("----> ERROR: Requested unknown --MCtype. Currently only zqq available.")
            exit()
        
        if not self.ana_args.doData and not self.ana_args.MCflavour:
            print(f"----> ERROR: Requested MC run but did not specify --MCflavour. Please pick one..")
            exit()
        
        if self.ana_args.MCflavour and not self.ana_args.MCflavour in outnames_dict[self.ana_args.MCtype]:
            print(f"----> ERROR: Requested unknown --MCflavour for --MCtype {self.ana_args.MCtype}. Check the dictionary.")
            exit()

        base_user_eos = "/eos/user/s/sjamoldi/stage1_output/data"
        #set the input/output directories:
        if self.ana_args.doData:
            self.input_dir = "/eos/experiment/fcc/ee/analyses/case-studies/aleph/LEP1_DATA/"
            self.output_dir_eos = f"{base_user_eos}"
            self.output_dir = "."
            
            if self.ana_args.batch:
                self.output_dir = "./data/"
                if self.ana_args.chunks:
                    self.process_list = {
                        "1994" : {"fraction" : self.ana_args.fraction, "chunks":self.ana_args.chunks},           
                    }
                else:
                    self.process_list = {
                        "1994" : {"fraction" : self.ana_args.fraction},           
                    }

                self.n_threads = 8 

            else:
                self.process_list = {
                    "1994" : {"fraction" : self.ana_args.fraction},           
                }

                self.n_threads = 32 

        else:
            self.input_dir = f"/eos/experiment/aleph/EDM4HEP/MC/{self.ana_args.year}/"
            # self.output_dir = "."

            #set the output file name depending on resonance flavour 
            output_name = outnames_dict[self.ana_args.MCtype][self.ana_args.MCflavour]

            if self.ana_args.batch:

                self.output_dir_eos = f"{base_user_eos}"
                self.output_dir = f"./{output_name}/"
                
                #split in chunks or not (if works well should make this default)
                if self.ana_args.chunks:
                    self.process_list = {
                        "QQB" : {"fraction" : self.ana_args.fraction, "output":output_name, "chunks":self.ana_args.chunks},        
                    }
                else:
                    # After (adding files_to_skip):
                    self.process_list = {
                        "QQB" : {
                            "fraction" : self.ana_args.fraction, 
                            "output" : output_name,
                            #"files_to_skip" : ["ZM4212_51_AL.root"]
                        },        
                    }

                self.n_threads = 8
            
            else:
                self.output_dir = os.path.join(base_user_eos, output_name)

                #local tester for validation
                if self.ana_args.valid:

                    self.process_list = { 
                        "QQB/ZM4212_39_AL" : {"fraction" : self.ana_args.fraction, "output":"ntuple_valid_tester_{}".format(self.ana_args.MCflavour)},           
                    }
                
                #process full files: 
                else:
                    self.process_list = {
                            "QQB" : {"fraction" : self.ana_args.fraction, "output":output_name},        
                        }

            
                self.n_threads = 32 


        #set run options:
        
        self.include_paths = ["analyzer.h"]

        # #submit to batch if requested:
        # self.run_batch = self.ana_args.batch # no longer supported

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
             
            if self.ana_args.diag:
                return self._analyzers_classbit_diag(df)

            if self.ana_args.doData:
                #df = df.Filter("AlephSelection::sel_class_filter(16)(ClassBitset)   || AlephSelection::sel_class_filter(17)(ClassBitset) ")
                df = df.Filter("AlephSelection::sel_class_filter(16)(ClassBitset) ") #basically each events are classified into distinct categories; this one says that we have hadrons in the final ztate so Z->qq
                df = df.Define("jetPID", "-999")
            else:
                # Using Classbit to filter out QQbar samples and then get a specific flavor of jets
                # d-quark: 1, u-quark:2, s-quark:3, c-quark:4, b-quark: 5
                df = df.Define("jetPID", f"AlephSelection::getJetPID(ClassBitset, {coll['GenParticles']})")
                df = df.Filter(f"jetPID == {self.ana_args.MCflavour}")

            # store the classbitset in the output
            df = df.Define("event_class", "AlephSelection::bitsetToIndices(ClassBitset)")
            df = df.Define("event_number", "EventHeader.eventNumber")
            df = df.Define("run_number", "EventHeader.runNumber")

            #MC info 
            if not self.ana_args.doData:
                df = df.Define("MC_pdg", "MCParticle::get_pdg(MCParticles)")
                df = df.Define("MC_status", "MCParticle::get_genStatus(MCParticles)")
                df = df.Define("MC_momentum_x", "MCParticle::get_px(MCParticles)")
                df = df.Define("MC_momentum_y", "MCParticle::get_py(MCParticles)")
                df = df.Define("MC_momentum_z", "MCParticle::get_pz(MCParticles)")
                df = df.Define("RPtoMC", "FCCAnalyses::MCTruthMatching::build_RP2MC_via_track(RecoParticles, "
                                           "_RecoParticles_tracks.index, _trackMCLink_from.index, "
                                            "_trackMCLink_to.index, trackMCLink.weight)")
                
            # Define RP kinematics
            ####################################################################################################
            df = df.Define("RP_px", "ReconstructedParticle::get_px(RecoParticles)")
            df = df.Define("RP_py", "ReconstructedParticle::get_py(RecoParticles)")
            df = df.Define("RP_pz", "ReconstructedParticle::get_pz(RecoParticles)")
            df = df.Define("RP_e", "ReconstructedParticle::get_e(RecoParticles)")
            df = df.Define("RP_m", "ReconstructedParticle::get_mass(RecoParticles)")
            df = df.Define("RP_charge", "ReconstructedParticle::get_charge(RecoParticles)")
            
            # Define pseudo-jets
            ####################################################################################################
            df = df.Define("pjetc", "JetClusteringUtils::set_pseudoJets(RP_px, RP_py, RP_pz, RP_e)") #not yet a jet, but every single individual particle input is treated as a standalone jet

            # Anti-kt clustering and jet constituents ->bc we want to start with the soft ones
            ####################################################################################################
            df = df.Define("_jet", "JetClustering::clustering_ee_kt(2, 2, 1, 0)(pjetc)")#2(exclusive mode), 2 (two jets), 1 (sort de jets by energy), 0 (four momenta of particle gets added together)->store info in _jet
            df = df.Define("jets","JetClusteringUtils::get_pseudoJets(_jet)" )# extract the final 2 jets and get their momentum and save in jets
            df = df.Define("_jetc", "JetClusteringUtils::get_constituents(_jet)") #get all variables
            df = df.Define("jetc", "JetConstituentsUtils::build_constituents_cluster(RecoParticles, _jetc)") # 
            df = df.Define("jetConstitutentsTypes", f"AlephSelection::build_constituents_Types()(ParticleID, _jetc)")
            df = df.Define("JetClustering_d23", "std::sqrt(JetClusteringUtils::get_exclusive_dmerge(_jet, 2))")
            df = df.Define("JetClustering_d34", "std::sqrt(JetClusteringUtils::get_exclusive_dmerge(_jet, 3))")

            if not self.ana_args.doData:
                df = df.Define("pfcand_mc_pdg", "JetConstituentsUtils::get_PIDs_cluster(RPtoMC.recind, RPtoMC.mcind, RecoParticles, MCParticles, _jetc)") #to get it in the nested version
                df = df.Define("pfcand_mc_index", "AlephSelection::get_MCindex(RPtoMC.recind, RPtoMC.mcind, RecoParticles, _jetc)")
                df = df.Define("pfcand_mc_momentum", "AlephSelection::get_true_p_from_index(pfcand_mc_index, MCParticles)")

            ############################################# Event Level Variables #######################################################
            df = df.Define("jet_p4", "JetConstituentsUtils::compute_tlv_jets(jets)" )
            df = df.Define("event_invariant_mass", "JetConstituentsUtils::InvariantMass(jet_p4[0], jet_p4[1])")
            ############################################# Jet Level Variables and selection #######################################################
            
            df = df.Define("event_njet",   "JetConstituentsUtils::count_jets(jetc)")
            df = df.Filter("event_njet > 1") #more than 1 jet per event
            # Get the dE/dx value and matching PID hypothesis pvalue from Bethe-Bloch fits for the jet constituents

            #ALEPH TPC record ionization enegry in two different ways->wires and pads; wires primary source for dE/dx particles ID but in 2D (give you r, z but not phi), pads in 3D; both of them are independent measurment
            ## Pads
            df = df.Define("jet_constituents_dEdx_PIDhypo_pads_result", "AlephSelection::build_constituents_dEdx_PIDhypo()(RecoParticles, _RecoParticles_tracks.index, dEdxWires, _dEdxWires_track.index, _jetc, _Tracks_trackStates, false)" )
            df = df.Define("jet_constituents_dEdx_pads_objs", "jet_constituents_dEdx_PIDhypo_pads_result.dedx_constituents") #extract info from previous struct
            df = df.Define("pfcand_dEdx_pads_type", "AlephSelection::get_dEdx_type(jet_constituents_dEdx_pads_objs)") #flag to denote quality of the pad cluster (fully isolated or slightly overlapping with neighbor track)
            df = df.Define("pfcand_dEdx_pads_value", "AlephSelection::get_dEdx_value(jet_constituents_dEdx_pads_objs)") #truncated mean of ionization loss dE/dx calculated from pads
            df = df.Define("pfcand_dEdx_pads_error", "AlephSelection::get_dEdx_error(jet_constituents_dEdx_pads_objs)") #uncertainty, larger for pads bc they are pixels rather than thing wires

            # ==== Track selection (to harmonize with Luka's code)
            # Note: The selection strategy here only works if there is one trackstate stored pre track.
            # The code includes an assertion for that, if it is somehow not the case it will fail. 
            # df = df.Define("n_tracks_all", f"AlephSelection::select_tracks( {coll['PFTracks']} )")
            df = df.Define("n_tracks_all", "Tracks.size()")
            df = df.Define("chi2_tracks_all","AlephSelection::get_track_chi2( Tracks )") #TODO: use collection here
            df = df.Define("ndf_tracks_all","AlephSelection::get_track_ndf( Tracks )") #TODO: use collection here

            ############################################# Particle Flow Level Variables #######################################################-> Particle flow candidate; basic building block of a jet; single reconstructed subatomic particle traveling through the detector (considering all info)
            df = df.Define("pfcand_isMu",     "AlephSelection::get_isType(jetConstitutentsTypes,2)") #PID but binary choice (true or false)
            df = df.Define("pfcand_isEl",     "AlephSelection::get_isType(jetConstitutentsTypes,1)")
            df = df.Define("pfcand_isGamma",  "AlephSelection::get_isType(jetConstitutentsTypes,4)")
            df = df.Define("pfcand_isChargedHad", "AlephSelection::get_isType(jetConstitutentsTypes,0)")
            df = df.Define("pfcand_isNeutralHad", "AlephSelection::get_isType(jetConstitutentsTypes,5)")
            ############################################# Kinematics and PID #######################################################
            
            df = df.Define("pfcand_e",        "JetConstituentsUtils::get_e(jetc)") #kinematic variables for particle flow var (several for jet)
            df = df.Define("pfcand_p",        "JetConstituentsUtils::get_p(jetc)") 

            ## extract the pvalues for different PID hyptheses based on Bethe-Bloch dE/dx vs p fits - order: ["e", "mu", "pi", "K", "p"]
            df = df.Define("jet_constituents_PID_pvals_pads", "jet_constituents_dEdx_PIDhypo_pads_result.pid_array_constituents") 
            df = df.Define("pfcand_PID_pval_pads_ele", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_pads, 0)") #get the p value for each one (is the null hypothesis correct)?
            df = df.Define("pfcand_PID_pval_pads_mu", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_pads, 1)")
            df = df.Define("pfcand_PID_pval_pads_pi", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_pads, 2)")
            df = df.Define("pfcand_PID_pval_pads_kaon", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_pads, 3)")
            df = df.Define("pfcand_PID_pval_pads_proton", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_pads, 4)")

            ## Wires; now for the wires
            df = df.Define("jet_constituents_dEdx_PIDhypo_wires_result", "AlephSelection::build_constituents_dEdx_PIDhypo()(RecoParticles, _RecoParticles_tracks.index, dEdxWires, _dEdxWires_track.index, _jetc, _Tracks_trackStates, true)" )
            df = df.Define("jet_constituents_dEdx_wires_objs", "jet_constituents_dEdx_PIDhypo_wires_result.dedx_constituents")
            df = df.Define("pfcand_dEdx_wires_type", "AlephSelection::get_dEdx_type(jet_constituents_dEdx_wires_objs)")
            df = df.Define("pfcand_dEdx_wires_value", "AlephSelection::get_dEdx_value(jet_constituents_dEdx_wires_objs)")
            df = df.Define("pfcand_dEdx_wires_error", "AlephSelection::get_dEdx_error(jet_constituents_dEdx_wires_objs)")

            ## extract the pvalues for different PID hyptheses based on Bethe-Bloch dE/dx vs p fits - order: ["e", "mu", "pi", "K", "p"]
            df = df.Define("jet_constituents_PID_pvals_wires", "jet_constituents_dEdx_PIDhypo_wires_result.pid_array_constituents")
            df = df.Define("pfcand_PID_pval_wires_ele", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_wires, 0)")
            df = df.Define("pfcand_PID_pval_wires_mu", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_wires, 1)")
            df = df.Define("pfcand_PID_pval_wires_pi", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_wires, 2)")
            df = df.Define("pfcand_PID_pval_wires_kaon", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_wires, 3)")
            df = df.Define("pfcand_PID_pval_wires_proton", "AlephSelection::get_PID_pvalue(jet_constituents_PID_pvals_wires, 4)")

           
             # track fit quality per constituent (-1 for neutrals, which have no track)
            df = df.Define("pfcand_trackChi2",     "AlephSelection::get_constituent_trackChi2(jetc, Tracks)")
            df = df.Define("pfcand_trackNdof",     "AlephSelection::get_constituent_trackNdof(jetc, Tracks)")
            df = df.Define("pfcand_trackChi2Norm", "AlephSelection::get_constituent_trackChi2Norm(jetc, Tracks)")

            df = df.Define("pfcand_nTrackHits_VDET", "AlephSelection::get_constituent_nTrackHits_VDET(jetc, Tracks, _Tracks_subdetectorHitNumbers)")
            df = df.Define("pfcand_nTrackHits_ITC",  "AlephSelection::get_constituent_nTrackHits_ITC(jetc, Tracks, _Tracks_subdetectorHitNumbers)")
            df = df.Define("pfcand_nTrackHits_TPC",  "AlephSelection::get_constituent_nTrackHits_TPC(jetc, Tracks, _Tracks_subdetectorHitNumbers)")

            df = df.Define("TrackStateFlipped",f"AlephSelection::flipD0_copy( {coll['TrackState']} )")
            df = df.Define("pfcand_dptdpt",     f'JetConstituentsUtils::get_omega_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_dxydxy",     f'JetConstituentsUtils::get_d0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_dzdz",       f'JetConstituentsUtils::get_z0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_dphidphi",   f'JetConstituentsUtils::get_phi0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_detadeta",   f'JetConstituentsUtils::get_tanlambda_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_dxydz",      f'JetConstituentsUtils::get_d0_z0_cov(jetc, TrackStateFlipped)') # do we not need to recalculate this? 
            df = df.Define("pfcand_dphidxy",    f'JetConstituentsUtils::get_phi0_d0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_phidz",      f'JetConstituentsUtils::get_phi0_z0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_phictgtheta",f'JetConstituentsUtils::get_tanlambda_phi0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_dxyctgtheta",f'JetConstituentsUtils::get_tanlambda_d0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_dlambdadz",  f'JetConstituentsUtils::get_tanlambda_z0_cov(jetc, TrackStateFlipped)') 
            df = df.Define("pfcand_cctgtheta",  f'JetConstituentsUtils::get_omega_tanlambda_cov(jetc, TrackStateFlipped)') 

     
            #for debug: check that the 3 have the same length (they should)
            df = df.Define("pfcand_dEdx_len", "pfcand_dEdx_wires_value[0].size()")
            df = df.Define("pfcand_pval_ele_len", "pfcand_PID_pval_wires_ele[0].size()")
            df = df.Define("pfcand_E_len", "pfcand_e[0].size()")

            return df

    def output(self): 
        return [
            #DEBUG
            "pfcand_dEdx_len", "pfcand_E_len", "pfcand_pval_ele_len",

            # Event variables
            "event_class",
            "event_number",
            "run_number",
            #"event_type",
            # Jet variables

            # Pfcand/jet constituent variables
            "pfcand_isMu", 
            "pfcand_isEl", 
            "pfcand_isChargedHad", 
            "pfcand_isGamma", 
            "pfcand_isNeutralHad",
            "pfcand_e", 
            "pfcand_p", 

            # jet constituent PID 
            "pfcand_dEdx_pads_type", 
            "pfcand_dEdx_pads_value", 
            "pfcand_dEdx_pads_error",
            "pfcand_PID_pval_pads_ele",
            "pfcand_PID_pval_pads_mu",
            "pfcand_PID_pval_pads_pi",
            "pfcand_PID_pval_pads_kaon",
            "pfcand_PID_pval_pads_proton",

            "pfcand_dEdx_wires_type", 
            "pfcand_dEdx_wires_value", 
            "pfcand_dEdx_wires_error",
            "pfcand_PID_pval_wires_ele",
            "pfcand_PID_pval_wires_mu",
            "pfcand_PID_pval_wires_pi",
            "pfcand_PID_pval_wires_kaon",
            "pfcand_PID_pval_wires_proton",
            "pfcand_trackChi2",
            "pfcand_trackNdof",
            "pfcand_trackChi2Norm",
            #"pfcand_mc_pdg",
            "pfcand_nTrackHits_VDET",
            "pfcand_nTrackHits_ITC",
            "pfcand_nTrackHits_TPC",
            "pfcand_dxydxy",
            "pfcand_dzdz",

            #"pfcand_mc_momentum"
            # to check if needed still? 
            # "dEdxPadsValue", "dEdxPadsError", "dEdxWiresValue", "dEdxWiresError",
            # #"Bz",

                
            ]
