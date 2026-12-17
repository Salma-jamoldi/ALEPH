#ifndef DEDX_MC_CORRECTION_H
#define DEDX_MC_CORRECTION_H
/*
  Correction of the wire dE/dx of the 1994 simulation for the length of the wire
  samples, L = track length / number of samples. SIMULATION ONLY, not for data.

  In the simulation the truncated mean rises with L, by about 10 % between 0.42 and
  1.0 cm for minimum-ionising tracks and less at higher ionisation. The data show no
  such rise, and fall with L above minimum ionisation. L depends on the
  polar angle and on the curvature of the track, so two species with the same
  beta*gamma but different kinematics get a different dE/dx.

  Model of the simulated value v of a track, for an ionisation level Q:
    v = Q [1 + b(Q) ln(L/L0) + g ln(max(Lt, L0)/L0)] - a(Q, D) L0 / [L (1 + J ln(L/L0))]
    b(Q) = b0 + b1 lnQ + b2 ln^2 Q,   a(Q, D) = [a0 + a1 (Q - 1)] [1 + kD (D - 150 cm)/100 cm]
  with Lt = L sin(theta) the sample length in the transverse plane and D the mean drift
  length. The equation is solved for Q, and the corrected value is the one expected at
  the average geometry of the simulated tracks, Q G(lnQ), so the scale changes little
  (median by -2 to +1 %, depending on species and beta*gamma).

  The parameters were fitted to truth-matched primary tracks of the hadronic 1994
  simulation with at least 30 samples and L between 0.40 and 1.50 cm, and checked for
  dE/dx below 3 and L below 1.45 cm. In the simulation the daughters of K_S and Lambda
  agree with primary tracks of the same beta*gamma and L within about 0.1 % on average.

  Lengths cm, momenta GeV.
*/
#include <algorithm>
#include <array>
#include <cmath>

#include "ROOT/RVec.hxx"
#include "edm4hep/TrackData.h"
#include "edm4hep/TrackState.h"

#include "aleph_units.h"

namespace FCCAnalyses {
namespace AlephDedxMc {

constexpr double kB0 = -0.0321649020752358, kB1 = -0.07315452546417567, kB2 = 0.023872124223038093;
constexpr double kA0 = 0.2203842497110785, kA1 = 0.0382202307179392, kKD = 0.028755150668346004;
constexpr double kG = -0.027622939807718815, kJ = 0.25;
constexpr double kL0 = 0.4, kD0 = 150.0;   // [cm]
// wire radii and half length of the TPC [cm]
constexpr double kRIn = 40.0, kROut = 180.0, kZHalf = 220.0;
constexpr int kNRadii = 38;

// G against lnQ: value at the average geometry over Q
constexpr std::array<double, 60> kLnQ = {
    -0.22314, -0.15684, -0.09053, -0.02423, 0.04208, 0.10838, 0.17469, 0.24099, 0.3073, 0.37361,
    0.43991, 0.50622, 0.57252, 0.63883, 0.70513, 0.77144, 0.83774, 0.90405, 0.97035, 1.03666,
    1.10297, 1.16927, 1.23558, 1.30188, 1.36819, 1.43449, 1.5008, 1.5671, 1.63341, 1.69972,
    1.76602, 1.83233, 1.89863, 1.96494, 2.03124, 2.09755, 2.16385, 2.23016, 2.29646, 2.36277,
    2.42908, 2.49538, 2.56169, 2.62799, 2.6943, 2.7606, 2.82691, 2.89321, 2.95952, 3.02582,
    3.09213, 3.15844, 3.22474, 3.29105, 3.35735, 3.42366, 3.48996, 3.55627, 3.62257, 3.68888};
constexpr std::array<double, 60> kGeomAverage = {
    0.81005, 0.818081, 0.825547, 0.832488, 0.838943, 0.844948, 0.850537, 0.85574, 0.860589, 0.86511,
    0.86933, 0.873272, 0.876959, 0.880413, 0.883652, 0.886697, 0.889564, 0.89227, 0.894829, 0.897256,
    0.899565, 0.901767, 0.903875, 0.9059, 0.907851, 0.909738, 0.91157, 0.913356, 0.915103, 0.916819,
    0.918511, 0.920184, 0.921846, 0.923502, 0.925156, 0.926814, 0.928481, 0.930161, 0.931857, 0.933574,
    0.935315, 0.937084, 0.938884, 0.940717, 0.942586, 0.944494, 0.946443, 0.948436, 0.950473, 0.952559,
    0.954693, 0.956879, 0.959117, 0.961409, 0.963757, 0.966161, 0.968623, 0.971144, 0.973726, 0.976369};

// mean drift length of a helix over the wire radii inside the TPC
inline double meanDrift(double cosTheta, double z0, double pt) {
  const double R = std::max(pt, 1e-3) / (0.003 * AlephUnits::kBz);
  const double cot = cosTheta / std::sqrt(std::max(1. - cosTheta * cosTheta, 1e-6));
  double sum = 0.;
  int n = 0;
  for (int k = 0; k < kNRadii; ++k) {
    const double r = kRIn + (kROut - kRIn) * k / (kNRadii - 1);
    if (r >= 2. * R) continue;
    const double z = std::abs(z0 + 2. * R * std::asin(r / (2. * R)) * cot);
    if (z < kZHalf) { sum += kZHalf - z; ++n; }
  }
  return n > 0 ? sum / n : kD0;
}

// Corrected dE/dx of one track. A value that is not positive (no measurement) or
// comes with an invalid input is returned unchanged.
inline double corrected(double v, double L, double cosTheta, double z0, double pt) {
  if (!std::isfinite(v) || !std::isfinite(L) || !std::isfinite(cosTheta) ||
      !std::isfinite(z0) || !std::isfinite(pt) || v <= 0. || L <= 0.) return v;
  const double drift = 1. + kKD * (meanDrift(cosTheta, z0, pt) - kD0) / 100.;
  const double Lt = L * std::sqrt(std::max(1. - cosTheta * cosTheta, 0.));
  const double lnL = std::log(L / kL0), lnLt = std::log(std::max(Lt, kL0) / kL0);
  double Q = std::max(v, 0.3);
  for (int i = 0; i < 14; ++i) {
    const double lnQ = std::log(Q);
    const double loss = (kA0 + kA1 * (Q - 1.)) * drift * kL0 / (L * (1. + kJ * lnL));
    Q = std::max((v + loss) / (1. + (kB0 + kB1 * lnQ + kB2 * lnQ * lnQ) * lnL + kG * lnLt), 0.3);
  }
  const double x = std::log(Q);
  if (x <= kLnQ.front()) return Q * kGeomAverage.front();
  if (x >= kLnQ.back()) return Q * kGeomAverage.back();
  const size_t i = std::upper_bound(kLnQ.begin(), kLnQ.end(), x) - kLnQ.begin();
  const double t = (x - kLnQ[i - 1]) / (kLnQ[i] - kLnQ[i - 1]);
  return Q * (kGeomAverage[i - 1] + t * (kGeomAverage[i] - kGeomAverage[i - 1]));
}

// Corrected wire dE/dx of every Tracks entry, from the arrays of AlephVars::trackDedx
// (dEdxWiresPID) and the perigee track states.
inline ROOT::VecOps::RVec<float> correctedWires(
    const ROOT::VecOps::RVec<float>& value, const ROOT::VecOps::RVec<float>& nSamples,
    const ROOT::VecOps::RVec<float>& trackLength,
    const ROOT::VecOps::RVec<edm4hep::TrackData>& tracks,
    const ROOT::VecOps::RVec<edm4hep::TrackState>& states) {
  ROOT::VecOps::RVec<float> out(value);
  for (size_t t = 0; t < value.size(); ++t) {
    if (!(value[t] > 0.f) || !(nSamples[t] > 0.f)) continue;
    const auto& s = states.at(tracks.at(t).trackStates_begin);
    const double pt = AlephUnits::kPtPerTeslaCm * AlephUnits::kBz / std::max(std::abs(double(s.omega)), 1e-12);
    const double cosTheta = s.tanLambda / std::sqrt(1. + double(s.tanLambda) * s.tanLambda);
    out[t] = corrected(value[t], trackLength[t] / nSamples[t], cosTheta, s.Z0, pt);
  }
  return out;
}

}  // namespace AlephDedxMc
}  // namespace FCCAnalyses
#endif
