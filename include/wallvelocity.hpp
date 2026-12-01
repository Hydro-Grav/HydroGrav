/**
 * @file wallvelocity.hpp
 * @brief Bubble-wall velocity in local thermal equilibrium (LTE).
 *
 * In LTE the particle distributions are in equilibrium, so the entropy current
 * \f$s u^\mu\f$ is conserved across the wall (Ai, Garbrecht & Tamarit,
 * arXiv:2109.13710). Combined with energy-flux conservation and \f$w = Ts\f$ this
 * gives a third junction condition (Ai, Laurent & van de Vis, arXiv:2303.10171):
 *
 * \f[ \gamma_+ T_+ = \gamma_- T_- , \f]
 *
 * which, together with the energy-momentum junction conditions, the shock
 * conditions and the fluid equations of motion, fixes the wall velocity.
 *
 * The calculation is part of the fluid-profile solve: constructing
 * Hydrodynamics::FluidProfile without a wall velocity, @c FluidProfile(params),
 * solves for it. For each trial \f$v_w\f$ the profile's inner shooting
 * enforces the energy-momentum and shock conditions; an outer root search then
 * finds the zero of
 *
 * \f[ \Delta(v_w) = \frac{\gamma(v_+)T_+}{\gamma(v_-)T_-} - 1 \f]
 *
 * over \f$v_w \in [v_{\rm min}, v_J - \delta]\f$ (scan, then Brent's method).
 * Detonations are not searched: in LTE their friction decreases with
 * \f$v_w\f$, so they are unstable (arXiv:2303.10171).
 *
 * - Veff EoS: \f$T_\pm\f$ come from the tabulated \f$p_{s,b}(T)\f$, \f$e_{s,b}(T)\f$.
 * - Bag / mu-nu EoS: the template model of arXiv:2303.10171 is used,
 *   \f$T_+/T_N = (w_+/w_N)^{1/\mu}\f$, \f$T_-/T_N = (w_-/(\Psi_N w_N))^{1/\nu}\f$
 *   with \f$\mu = 1 + 1/c_s^2\f$, \f$\nu = 1 + 1/c_b^2\f$, so
 *   \f$\Psi_N = w_b(T_N)/w_s(T_N)\f$ must be supplied to PTParams_Bag.
 *
 * Caveats: LTE is the minimum-friction limit, so the result is an upper bound
 * on the true wall velocity (arXiv:2411.13641); close to \f$v_J\f$ the
 * steady-state assumption itself is questionable (arXiv:2402.15408).
 */
#ifndef INCLUDE_WALLVELOCITY_HPP_H
#define INCLUDE_WALLVELOCITY_HPP_H

#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "phasetransition.hpp"

namespace Hydrodynamics {

/**
 * @brief Fluid state immediately either side of the bubble wall.
 *
 * Velocities are in the wall frame and given as magnitudes; temperatures and
 * enthalpies are normalised to their values at nucleation. For the bag/mu-nu
 * EoS the temperatures are those of the template model (see file docs).
 */
struct WallState {
    double vp    = std::numeric_limits<double>::quiet_NaN(); ///< \f$|v_+|\f$, fluid speed in front of the wall (symmetric phase).
    double vm    = std::numeric_limits<double>::quiet_NaN(); ///< \f$|v_-|\f$, fluid speed behind the wall (broken phase).
    double TpTN  = std::numeric_limits<double>::quiet_NaN(); ///< \f$T_+/T_N\f$.
    double TmTN  = std::numeric_limits<double>::quiet_NaN(); ///< \f$T_-/T_N\f$.
    double wpwN  = std::numeric_limits<double>::quiet_NaN(); ///< \f$w_+/w_N\f$.
    double wmwN  = std::numeric_limits<double>::quiet_NaN(); ///< \f$w_-/w_N\f$.
    double xi_sh = std::numeric_limits<double>::quiet_NaN(); ///< Shock position (NaN for detonations).
};

/**
 * @brief Outcome of an LTE wall-velocity calculation.
 */
enum class LTEStatus {
    Converged,   ///< A steady-state deflagration/hybrid solution was found.
    Runaway,     ///< The driving force beats the maximal hydrodynamic obstruction (at v_J): no steady state below v_J.
    NoExpansion, ///< The driving force is too weak for any expanding steady state in the scanned range.
    Failed       ///< The residual could not be evaluated or bracketed reliably.
};

/** @brief Name of an LTEStatus value. */
std::string to_string(LTEStatus status);

/**
 * @brief Numerical options for the LTE wall-velocity solve. Defaults are taken from config.hpp.
 */
struct LTEOptions {
    double vw_min    = config::lte_vw_min;        ///< Smallest wall velocity in the scan.
    double vJ_margin = config::lte_vJ_margin;     ///< Scan stops at v_J - vJ_margin.
    double root_tol  = config::lte_root_tol;      ///< Absolute tolerance on the returned v_w.
    int scan_points  = config::lte_scan_points;   ///< Number of scan points.
    size_t profile_n = config::lte_profile_steps; ///< Integration steps for each trial wall velocity.
};

/**
 * @brief Result of an LTE wall-velocity solve (see FluidProfile::lte_result()).
 */
struct LTEResult {
    LTEStatus status = LTEStatus::Failed; ///< Outcome.
    double vw = std::numeric_limits<double>::quiet_NaN(); ///< LTE wall velocity (NaN unless Converged).
    int mode = -1;                        ///< Hydrodynamic mode at the solution (0 = deflagration, 1 = hybrid).
    double vJ = std::numeric_limits<double>::quiet_NaN(); ///< Jouguet velocity (upper end of the search).
    WallState wall;                       ///< Fluid state either side of the wall at the solution.
    std::vector<double> vw_scan;          ///< Scanned wall velocities.
    std::vector<double> resi_scan;        ///< \f$\Delta(v_w)\f$ at each scanned velocity (NaN where evaluation failed).
};

/**
 * @brief Thrown by the LTE FluidProfile constructors when no steady-state wall velocity exists.
 *
 * No fluid profile can be built in that case. The attached result holds the
 * status (Runaway, NoExpansion or Failed) and the scanned residual.
 */
class LTEError : public std::runtime_error {
  public:
    LTEError(const std::string& what, LTEResult result)
        : std::runtime_error(what), result_(std::move(result)) {}

    /** @brief Status and scan of the failed solve. */
    const LTEResult& result() const { return result_; }

  private:
    LTEResult result_;
};

/**
 * @brief LTE entropy-matching residual \f$\Delta = \gamma(v_+)T_+/(\gamma(v_-)T_-) - 1\f$.
 *
 * Positive when the driving force exceeds the hydrodynamic obstruction.
 * NaN if the wall state is incomplete.
 */
double lte_entropy_residual(const WallState& wall);

/**
 * @brief Largest \f$|w/(T\,dp/dT) - 1|\f$ over the EoS table, in either phase.
 *
 * The LTE condition relies on \f$w = Ts\f$ with \f$s = dp/dT\f$. The outermost
 * 5% of the table, where the spline derivative is least reliable, is skipped.
 */
double max_entropy_inconsistency(const PhaseTransition::PTParams_Veff& params);

namespace detail {

/**
 * @brief Outer root search of the LTE solve: scan, bracket, classify, refine.
 *
 * Scans @p resi on a uniform grid in \f$[v_{\rm min}, v_J - \delta]\f$, brackets
 * sign changes between neighbouring finite values, and refines the lowest one
 * with Brent's method. Without a sign change the status is Runaway (residual
 * positive) or NoExpansion (negative). Fills status, vw, vJ and the scan.
 *
 * @param vJ      Jouguet velocity.
 * @param opts    Numerical options.
 * @param resi    \f$\Delta(v_w)\f$, returning NaN where it cannot be evaluated.
 *                It may be called more than once at the same \f$v_w\f$, so an
 *                expensive residual should cache its evaluations.
 */
LTEResult find_lte_root(double vJ, const LTEOptions& opts, const std::function<double(double)>& resi);

} // namespace detail

/**
 * @class LTEWallSolver
 * @brief Diagnostic front end to the LTE wall-velocity solve.
 *
 * To compute a fluid profile with its LTE wall velocity, construct
 * @c FluidProfile(params) directly. This class is for inspecting the
 * calculation: it reports a status instead of throwing, and evaluates the
 * residual \f$\Delta(v_w)\f$ at arbitrary wall velocities.
 *
 * @code
 * Hydrodynamics::LTEWallSolver lte(params);
 * const auto res = lte.solve();               // never throws for Runaway/NoExpansion
 * Hydrodynamics::LTEWallSolver::write_scan(res);
 * @endcode
 */
class LTEWallSolver {
  public:
    /**
     * @param params  Phase transition parameters (bag/mu-nu or Veff).
     * @param options Numerical options.
     */
    explicit LTEWallSolver(const PhaseTransition::PTParams& params, LTEOptions options = {});

    /** @brief Solve for the LTE wall velocity (builds the profile with @c options.profile_n steps). */
    LTEResult solve() const;

    /**
     * @brief Entropy-matching residual \f$\Delta(v_w)\f$ at a trial wall velocity.
     *
     * Solves only the wall and shock matching for @p vw, not the full profile.
     *
     * The residual is only as precise as the inner shooting in FluidProfile:
     * for the Veff EoS it is piecewise smooth in \f$v_w\f$ with jumps of
     * \f$O(10^{-5})\f$. In tests against the reference code of arXiv:2303.10171
     * the resulting wall velocity agrees to better than \f$10^{-4}\f$.
     *
     * @return The residual, or NaN if the matching could not be solved
     *         (this happens for slow walls, \f$v_w \lesssim 0.1\f$).
     */
    double entropy_residual(double vw) const;

    /** @brief Jouguet velocity (computed once at construction). */
    double jouguet_velocity() const { return vJ_; }

    /** @brief max_entropy_inconsistency() for a Veff EoS; 0 for bag/mu-nu (consistent by construction). */
    double max_entropy_inconsistency() const;

    /** @brief Write the scanned \f$\Delta(v_w)\f$ curve to a CSV file. */
    static void write_scan(const LTEResult& result, const std::string& filename = "lte_scan.csv");

  private:
    const PhaseTransition::PTParams& params_;
    LTEOptions opts_;
    double vJ_;
};

} // namespace Hydrodynamics

#endif // INCLUDE_WALLVELOCITY_HPP_H
