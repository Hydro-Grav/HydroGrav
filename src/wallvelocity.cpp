// wallvelocity.cpp
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

#include "wallvelocity.hpp"
#include "logger.hpp"
#include "maths.hpp"
#include "physics.hpp"
#include "profile.hpp"

namespace Hydrodynamics {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/*
 * Sign of Delta(vw) = gamma_+ T_+ / (gamma_- T_-) - 1 when the driving force
 * exceeds the LTE (hydrodynamic) obstruction, i.e. when the wall would keep
 * accelerating. Fixed empirically on the template EoS (see
 * unit_tests/test_wallvelocity.cpp): Delta > 0 at small vw and changes sign
 * just below vJ, where the obstruction peaks; a transition too strong for a
 * steady state keeps Delta > 0 up to vJ, one too weak has Delta < 0 throughout.
 * The physical (stable) root is therefore the + -> - crossing.
 */
constexpr double kDrivingSign = +1.0;

bool same_sign(double a, double b) { return (a > 0.0) == (b > 0.0); }

} // namespace

std::string to_string(LTEStatus status) {
    switch (status) {
        case LTEStatus::Converged:   return "converged";
        case LTEStatus::Runaway:     return "runaway";
        case LTEStatus::NoExpansion: return "no expansion";
        case LTEStatus::Failed:      return "failed";
    }
    return "unknown";
}

double lte_entropy_residual(const WallState& wall) {
    // gamma_+ T_+ / (gamma_- T_-) - 1, with gamma^2 = 1/(1 - v^2)
    const auto resi = std::sqrt(gammaSq(wall.vp) / gammaSq(wall.vm)) * wall.TpTN / wall.TmTN - 1.0;
    return std::isfinite(resi) ? resi : kNaN;
}

double max_entropy_inconsistency(const PhaseTransition::PTParams_Veff& params) {
    // Skip the outermost 5% of the table, where the smoothing spline's derivative is least reliable.
    const auto lo = params.TTN_min();
    const auto hi = params.TTN_max();
    const auto pad = 0.05 * (hi - lo);
    double worst = 0.0;
    for (const auto TTN : linspace(lo + pad, hi - pad, 100)) {
        worst = std::max(worst, std::abs(params.entropy_consistency(TTN, false)));
        worst = std::max(worst, std::abs(params.entropy_consistency(TTN, true)));
    }
    return worst;
}

namespace detail {

LTEResult find_lte_root(double vJ, const LTEOptions& opts, const std::function<double(double)>& resi) {
    if (opts.scan_points < 2) throw std::invalid_argument("LTE solve: scan_points must be >= 2");
    if (!(opts.vw_min > 0.0)) throw std::invalid_argument("LTE solve: vw_min must be > 0");
    if (opts.vw_min >= vJ - opts.vJ_margin) {
        throw std::invalid_argument("LTE solve: vw_min must lie below vJ - vJ_margin (vJ=" + std::to_string(vJ) + ")");
    }

    LTEResult res;
    res.vJ = vJ;

    // 1. scan Delta(vw) below the Jouguet velocity
    res.vw_scan = linspace(opts.vw_min, vJ - opts.vJ_margin, static_cast<size_t>(opts.scan_points));
    res.resi_scan.resize(res.vw_scan.size());
    for (size_t i = 0; i < res.vw_scan.size(); ++i) {
        res.resi_scan[i] = resi(res.vw_scan[i]);
        HG_LOG(Debug) << "LTE scan: vw=" << res.vw_scan[i] << ", Delta=" << res.resi_scan[i];
    }

    // 2. bracket sign changes between neighbouring finite points
    std::vector<std::pair<double, double>> brackets;
    size_t n_finite = 0;
    double last_vw = kNaN, last_resi = kNaN;
    for (size_t i = 0; i < res.vw_scan.size(); ++i) {
        const auto r = res.resi_scan[i];
        if (!std::isfinite(r)) continue;
        ++n_finite;
        if (std::isfinite(last_resi) && !same_sign(last_resi, r)) {
            brackets.emplace_back(last_vw, res.vw_scan[i]);
        }
        last_vw = res.vw_scan[i];
        last_resi = r;
    }

    if (n_finite < 2) {
        HG_LOG(Error) << "LTE wall velocity: the wall matching could not be solved over the scan range.";
        res.status = LTEStatus::Failed;
        return res;
    }

    // 3. no sign change: classify by the sign of Delta
    if (brackets.empty()) {
        double sum = 0.0;
        for (const auto r : res.resi_scan) if (std::isfinite(r)) sum += r;
        res.status = (sum * kDrivingSign > 0.0) ? LTEStatus::Runaway : LTEStatus::NoExpansion;
        if (res.status == LTEStatus::Runaway) {
            HG_LOG(Warn) << "No LTE steady state below vJ=" << vJ
                         << ": the driving force exceeds the maximal hydrodynamic obstruction (runaway in LTE).";
        } else {
            HG_LOG(Warn) << "No LTE steady state above vw=" << opts.vw_min
                         << ": the driving force is too weak to sustain an expanding wall.";
        }
        return res;
    }

    if (brackets.size() > 1) {
        HG_LOG(Warn) << "LTE residual changes sign " << brackets.size()
                     << " times below vJ; taking the lowest root. Inspect the scan (LTEWallSolver::write_scan) to check.";
    }

    // 4. refine the lowest root
    const auto [a, b] = brackets.front();
    double vw = kNaN;
    try {
        vw = brent_root(resi, a, b, opts.root_tol);
    } catch (const std::exception& e) {
        // a NaN inside the bracket breaks Brent's method: fall back to linear interpolation of the scan
        const auto fa = resi(a);
        const auto fb = resi(b);
        vw = a - fa * (b - a) / (fb - fa);
        HG_LOG(Warn) << "Brent refinement of the LTE root failed (" << e.what()
                     << "); using linear interpolation between scan points, vw=" << vw;
    }

    // the caller rebuilds the profile from its evaluation at the root, so make sure there is one
    if (!std::isfinite(resi(vw))) {
        HG_LOG(Error) << "LTE wall velocity: wall matching failed at the refined root vw=" << vw;
        res.status = LTEStatus::Failed;
        return res;
    }

    res.status = LTEStatus::Converged;
    res.vw = vw;
    return res;
}

} // namespace detail

LTEWallSolver::LTEWallSolver(const PhaseTransition::PTParams& params, LTEOptions options)
    : params_(params), opts_(options), vJ_(Hydrodynamics::jouguet_velocity(params)) {
    if (opts_.scan_points < 2) throw std::invalid_argument("LTEWallSolver: scan_points must be >= 2");
    if (!(opts_.vw_min > 0.0)) throw std::invalid_argument("LTEWallSolver: vw_min must be > 0");
    if (opts_.vw_min >= vJ_ - opts_.vJ_margin) {
        throw std::invalid_argument("LTEWallSolver: vw_min must lie below vJ - vJ_margin (vJ=" + std::to_string(vJ_) + ")");
    }
}

LTEResult LTEWallSolver::solve() const {
    try {
        const FluidProfile fp(params_, opts_, opts_.profile_n);
        return *fp.lte_result();
    } catch (const LTEError& e) {
        return e.result();
    }
}

double LTEWallSolver::entropy_residual(double vw) const {
    // trial solves report fallbacks as warnings; they are expected here
    logging::ScopedLevel quiet(logging::Level::Error);
    try {
        return lte_entropy_residual(FluidProfile::solve_wall_state(params_, vw, opts_.profile_n));
    } catch (const std::exception&) {
        return kNaN;
    }
}

double LTEWallSolver::max_entropy_inconsistency() const {
    if (params_.eos() != PhaseTransition::PTParams::ModelType::Veff) return 0.0;
    return Hydrodynamics::max_entropy_inconsistency(dynamic_cast<const PhaseTransition::PTParams_Veff&>(params_));
}

void LTEWallSolver::write_scan(const LTEResult& result, const std::string& filename) {
    std::ofstream file(filename);
    if (!file) throw std::runtime_error("LTEWallSolver::write_scan: could not open " + filename);

    file << "# LTE wall velocity scan: Delta = gamma+ T+ / (gamma- T-) - 1\n"
         << "# status = " << to_string(result.status) << ", vw = " << result.vw << ", vJ = " << result.vJ << "\n"
         << "vw,Delta\n";
    file << std::setprecision(10);
    for (size_t i = 0; i < result.vw_scan.size(); ++i) {
        file << result.vw_scan[i] << "," << result.resi_scan[i] << "\n";
    }

    HG_LOG(Info) << "Wrote LTE wall-velocity scan to " << filename;
}

} // namespace Hydrodynamics
