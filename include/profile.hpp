/**
 * @file profile.hpp
 * @brief Constructs fluid profiles using the bag/mu-nu equations of state
 *        and from generic Veff(T).
 *
 * This header provides the 'FluidProfile' class to construct fluid
 * profiles by solving the fluid equations of motion and enforcing 
 * matching conditions at the wall/shock.
 */
#ifndef INCLUDE_PROFILE_HPP_H
#define INCLUDE_PROFILE_HPP_H

#include <vector>
#include <array>
#include <string>
#include <variant>
#include <limits>
#include <map>
#include <optional>

#include "ap.h"
#include "interpolation.h"

#include "maths.hpp"
#include "phasetransition.hpp"
#include "wallvelocity.hpp"

/**
 * @namespace Hydrodynamics
 * @brief Hydrodynamic calculations for FOPT.
 */
namespace Hydrodynamics {

using prof_type = std::vector<double>;
using state_type = std::array<double, 3>;
using deriv_func = std::function<std::array<double, 3>(double, const std::array<double, 3>&)>;

/**
 * @brief Computes the Lorentz factor between the wall frame and the universe frame.
 *
 * @param xi Fluid velocity in the wall frame.
 * @param v Fluid velocity in the universe frame.
 * 
 * @return Lorentz factor (mu).
 */
double mu(double xi, double v);

/**
 * @brief Derivative \f$d\xi/dv\f$ along a fluid profile characteristic.
 *
 * @param xi  Self-similar coordinate \f$\xi = r/t\f$.
 * @param v   Fluid velocity in the universe frame.
 * @param csq Local speed of sound squared.
 * @return \f$d\xi/dv\f$.
 */
double dxidv(double xi, double v, const double csq);

/**
 * @brief Derivative \f$d\xi/dw\f$ along a fluid profile characteristic.
 *
 * @param xi  Self-similar coordinate.
 * @param v   Fluid velocity.
 * @param w   Enthalpy density.
 * @param csq Local speed of sound squared.
 * @return \f$d\xi/dw\f$.
 */
double dxidw(double xi, double v, double w, const double csq);

/**
 * @brief Derivative \f$d\xi/dT\f$ along a fluid profile characteristic.
 *
 * @param xi  Self-similar coordinate.
 * @param v   Fluid velocity.
 * @param T   Temperature.
 * @param csq Local speed of sound squared.
 * @return \f$d\xi/dT\f$.
 */
double dxidT(double xi, double v, double T, const double csq);

/**
 * @brief Equations of motion for the fluid profile ODE system.
 *
 * Returns the derivative vector \f$(d\xi/dv,\, dw/dv,\, dT/dv)\f$ at
 * the current state, suitable for passing to an RK4 solver.
 *
 * @param v     Current velocity (independent variable).
 * @param y     State vector \f$(\xi, w, T)\f$.
 * @param vw    Wall velocity.
 * @param cmsq  Speed of sound squared in the broken phase.
 * @param cpsq  Speed of sound squared in the symmetric phase.
 * @return Derivative state vector.
 */
state_type dydv_vec(double v, const state_type& y, double vw, double cmsq, double cpsq);

/**
 * @brief Write velocity streamplot data to file for a given set of PT parameters.
 *
 * Samples the fluid velocity field on a 2D grid of \f$(\xi, v)\f$ values
 * and writes the result to @p filename in CSV format.
 *
 * @param params   Phase transition parameters.
 * @param vw       Wall velocity.
 * @param xi_pts   Number of grid points in the \f$\xi\f$ direction.
 * @param y_pts    Number of grid points in the \f$v\f$ direction.
 * @param filename Output filename.
 */
void generate_streamplot_data(const PhaseTransition::PTParams& params, double vw, int xi_pts, int y_pts, const std::string& filename);

/**
 * @brief Write velocity streamplot data to file using default grid dimensions.
 *
 * @param params Phase transition parameters.
 * @param vw     Wall velocity.
 */
void generate_streamplot_data(const PhaseTransition::PTParams& params, double vw);

/**
 * @brief Energy-momentum junction conditions across the wall for a generic (Veff) EoS.
 *
 * Imposes \f$w_+\gamma_+^2 v_+ = w_-\gamma_-^2 v_-\f$ and
 * \f$w_+\gamma_+^2 v_+^2 + p_+ = w_-\gamma_-^2 v_-^2 + p_-\f$ in the combined form
 * \f$v_+ v_- = (p_+ - p_-)/(e_+ - e_-)\f$, \f$v_+/v_- = (e_- + p_+)/(e_+ + p_-)\f$.
 * Residuals are scaled to O(1) by the largest of |p|, |e|.
 *
 * @param params Veff phase transition parameters.
 * @param vp     Fluid velocity in the symmetric phase (wall frame).
 * @param TpTN   Temperature ratio \f$T_+/T_N\f$.
 * @param vm     Fluid velocity in the broken phase (wall frame).
 * @param TmTN   Temperature ratio \f$T_-/T_N\f$.
 * @return Two-component residual vector.
 *
 * @throws std::runtime_error if a temperature lies outside the EoS table.
 */
std::array<double, 2> veff_matching_eqs_wall(const PhaseTransition::PTParams_Veff& params, double vp, double TpTN, double vm, double TmTN);

/**
 * @brief Jouguet velocity for a generic (Veff) EoS.
 *
 * The wall velocity at which the hybrid branch meets the detonation branch:
 * \f$v_J = v_+\f$ solving the junction conditions with \f$T_+ = T_N\f$ and
 * \f$|v_-| = c_-\f$ (evaluated at \f$T_N\f$).
 *
 * @param params Veff phase transition parameters.
 * @return \f$v_J\f$.
 *
 * @throws std::runtime_error if the matching equations cannot be solved.
 */
double jouguet_velocity_veff(const PhaseTransition::PTParams_Veff& params);

/**
 * @brief Jouguet velocity for either equation of state.
 *
 * Veff: jouguet_velocity_veff(). Bag/mu-nu: \f$v_J = v_+(|v_-| = c_b, \alpha_N)\f$
 * from the mu-nu matching conditions.
 */
double jouguet_velocity(const PhaseTransition::PTParams& params);

/**
 * @class FluidProfile
 * @brief Represents the hydrodynamic profile of a bubble wall in a first-order phase transition.
 *
 * Given a set of phase transition parameters, this class solves the relativistic
 * fluid equations to obtain the self-similar velocity \f$v(\xi)\f$, enthalpy
 * \f$w(\xi)\f$, and temperature \f$T(\xi)\f$ profiles across the bubble wall.
 * Both bag and effective-potential (Veff) equations of state are supported.
 */
class FluidProfile {
  public:
    /**
     * @brief Construct a fluid profile for a given wall velocity by solving the hydrodynamic ODEs.
     *
     * Use this when the wall velocity is known, e.g. from a solver that goes
     * beyond local thermal equilibrium.
     *
     * @param params  Phase transition parameters (bag or Veff EoS).
     * @param vw      Wall velocity, 0 < vw < 1.
     * @param n       Number of integration steps (default: 5000).
     * @param dev_log Enable verbose developer logging (default: false).
     */
    FluidProfile(const PhaseTransition::PTParams& params, double vw, size_t n=5000, bool dev_log=false);

    /**
     * @brief Construct a fluid profile, solving for the wall velocity in local thermal equilibrium.
     *
     * No wall velocity is given, so it is determined as part of the matching:
     * on top of the energy-momentum and shock conditions, the LTE condition
     * \f$\gamma_+T_+ = \gamma_-T_-\f$ is imposed at the wall (see wallvelocity.hpp).
     * Uses the default LTEOptions and n = 5000 steps.
     *
     * @throws LTEError if there is no steady state below the Jouguet velocity
     *         (runaway or no expansion); the error carries the scanned residual.
     */
    explicit FluidProfile(const PhaseTransition::PTParams& params);

    /**
     * @brief As FluidProfile(params), with explicit LTE solver options.
     *
     * @param params  Phase transition parameters (bag/mu-nu or Veff EoS).
     * @param opts    Options of the LTE wall-velocity solve.
     * @param n       Number of integration steps of the final profile (default: 5000).
     * @param dev_log Enable verbose developer logging (default: false).
     */
    FluidProfile(const PhaseTransition::PTParams& params, const LTEOptions& opts, size_t n=5000, bool dev_log=false);

    /// Pointer to the phase transition parameters used to construct this profile.
    const PhaseTransition::PTParams* params() const { return params_; }; // PT parameters

    /// Wall velocity of this profile (given, or solved for in LTE).
    double vw() const { return vw_; }

    // unused?
    std::string eos() const { return eos_; }; // Equation of state (bag or veff)
    
    /// Vector of self-similar coordinate values \f$\xi = r/t\f$.
    prof_type xi_vals() const { return xi_vals_; };
    /// Fluid velocity profile \f$v(\xi)\f$.
    prof_type v_vals() const { return v_vals_; };
    /// Enthalpy density profile \f$w(\xi)\f$ normalised to the nucleation value.
    prof_type w_vals() const { return w_vals_; };
    /// Lambda profile \f$\lambda(\xi)\f$.
    prof_type la_vals() const { return la_vals_; };
    /// Temperature profile \f$T(\xi)/T_N\f$.
    prof_type T_vals() const { return T_vals_; }

    /// Outer boundary of the profile integration domain (shock position \f$\xi_{\rm sh}\f$).
    double xi_max() const { return xi_max_integrate_; } // xi_sh
    /// Inner boundary of the integration domain (\f$v_w\f$ for deflagrations, \f$c_-\f$ for hybrids/detonations).
    double xi_min() const { return xi_min_integrate_; } // vw (def), cm (det/hyb)

    double cpsq() const { return cpsq_; }
    double cmsq() const { return cmsq_; }

    /**
     * @brief Integer code identifying the hydrodynamic mode.
     * @return 0 = deflagration, 1 = hybrid, 2 = detonation.
     */
    int mode() const { return mode_; }; // Hydrodynamic mode (0=deflagration, 1=hybrid, 2=detonation)
    /// String for the hydrodynamic mode.
    std::string mode_str() const;

    /**
     * @brief Write the fluid profile to a CSV file.
     * @param filename Output filename (default: "fp.csv").
     */
    void write(const std::string& filename = "fp.csv") const; // write bubble profile to disk

    /**
     * @brief Flag indicating whether the shock front converged during integration.
     *
     * If @c false the profile uses mu-nu shock matching condition as a fallback.
     */
    bool shock_flag() const { return shock_flag_; }

    /**
     * @brief Fluid state either side of the wall for the solved profile (deflagrations/hybrids).
     *
     * For the bag/mu-nu EoS the temperatures are those of the template model,
     * which uses PTParams::psiN().
     */
    const WallState& wall_state() const { return wall_state_; }

    /**
     * @brief Details of the LTE wall-velocity solve (status, Jouguet velocity, scanned residual).
     *
     * @return nullptr if the profile was built for a given wall velocity.
     */
    const LTEResult* lte_result() const { return lte_ ? &*lte_ : nullptr; }
    
    #ifdef ENABLE_MATPLOTLIB
    void plot(const std::string& filename = "fp.png", double xi_min = 0.0, double xi_max = 1.0) const; // Plots bubble profiles
    #endif

  private:
    friend class LTEWallSolver;

    /************************ Wall-velocity solve ************************/

    /// Tag selecting the constructor that only initialises members.
    struct InitOnly {};

    /**
     * @brief Result of the inner shooting at one wall velocity.
     *
     * Enough to rebuild the profile at that wall velocity without repeating the
     * shooting (see solve_profile() and solve_profile_veff()).
     */
    struct WallSolution {
        bool ok = false;       ///< false if the matching could not be solved.
        double TmTN = std::numeric_limits<double>::quiet_NaN();          ///< Veff: \f$T_-/T_N\f$ used for the wall state.
        double TmTN_primary = std::numeric_limits<double>::quiet_NaN();  ///< Veff: find_TmTN_veff() result.
        double TmTN_fallback = std::numeric_limits<double>::quiet_NaN(); ///< Veff: find_TmTN_veff(fallback) result (NaN if not needed).
        bool fallback = false; ///< Veff: the mu-nu shock fallback was needed.
        double vpUF = std::numeric_limits<double>::quiet_NaN();          ///< Bag/mu-nu: \f$v_+\f$ (universe frame) from find_vpUF().
        WallState wall;        ///< Fluid state either side of the wall.
    };

    /// Initialise members and the EoS pointers without solving anything.
    FluidProfile(InitOnly, const PhaseTransition::PTParams& params, bool dev_log);

    /// Solve the profile for the wall velocity in @c vw_ (the given-vw constructor body).
    void solve_given_vw(size_t n);

    /// Solve for the LTE wall velocity, then build the profile there (the LTE constructor body).
    void solve_lte(const LTEOptions& opts, size_t n);

    /**
     * @brief Prepare a trial wall velocity: set @c vw_, reset the sound speeds,
     *        mode, alpha_+ bounds, shock flag and wall state.
     *
     * @throws std::runtime_error if alpha_N is too small for a shock.
     */
    void reset_trial(double vw);

    /// Inner shooting at the current @c vw_ (deflagrations/hybrids), dispatching on the EoS.
    WallSolution solve_wall(size_t n);

    /// Veff inner shooting: find_TmTN_veff(), shock check and mu-nu fallback.
    WallSolution solve_wall_veff(size_t n);

    /// Bag/mu-nu inner shooting: find_vpUF() and the wall matching.
    WallSolution solve_wall_bag(size_t n);

    /**
     * @brief Wall state at a trial wall velocity, without building the profile.
     *
     * Used by LTEWallSolver::entropy_residual().
     */
    static WallState solve_wall_state(const PhaseTransition::PTParams& params, double vw, size_t n);

    std::optional<LTEResult> lte_; ///< Set when the wall velocity was solved for in LTE.

    WallState wall_state_; ///< Fluid state either side of the wall (Veff EoS only).

    const PhaseTransition::PTParams* params_;       ///< Pointer to the phase transition parameters.
    const PhaseTransition::PTParams_Bag* bag_params_ = nullptr;   ///< Downcast pointer for bag EoS (null if Veff).
    const PhaseTransition::PTParams_Veff* veff_params_ = nullptr; ///< Downcast pointer for Veff EoS (null if bag).

    std::string eos_; ///< Equation of state identifier: "bag" or "veff".
    
    double cpsq_;       ///< Speed of sound squared in the symmetric phase.
    double cmsq_;       ///< Speed of sound squared in the broken phase.
    double vw_;         ///< Wall velocity (given, or the current trial/solution of the LTE solve).
    const double alN_;  ///< Phase transition strength parameter at the nucleation temperature.
    double alp_min_;    ///< Minimum physical value of \f$\alpha_+\f$ (lower bound for root search).
    double alp_max_;    ///< Maximum physical value of \f$\alpha_+\f$ (upper bound for root search).
    int mode_;          ///< Hydrodynamic mode: 0 = deflagration, 1 = hybrid, 2 = detonation.
    prof_type xi_vals_, v_vals_, w_vals_, T_vals_, la_vals_; ///< Profile arrays: \f$\xi\f$, \f$v(\xi)\f$, \f$w(\xi)\f$, \f$T(\xi)\f$, \f$\lambda(\xi)\f$.
    double xi_min_integrate_; ///< Lower limit of the profile integration domain.
    double xi_max_integrate_; ///< Upper limit of the profile integration domain (shock position).

    bool shock_flag_;    ///< Set to @c false if shock convergence failed during Veff integration.
    const bool dev_log_; ///< If @c true, emit verbose diagnostic output during profile construction.

    /************************** Bag EoS **************************/

    /**
     * @brief Determine the hydrodynamic mode for the bag/mu-nu equation of state.
     *
     * Compares the wall velocity against the Jouguet velocity to classify
     * the solution as deflagration, hybrid, or detonation.
     *
     * @param vw   Wall velocity.
     * @param cmsq Speed of sound squared in the broken phase.
     * @param alN  Phase transition strength parameter.
     * @return Integer mode code: 0 = deflagration, 1 = hybrid, 2 = detonation.
     */
    int get_mode_bag(double vw, double cmsq, double alN) const;

    /**
     * @brief Compute the Jouguet detonation velocity for a given \f$\alpha_+\f$.
     *
     * @param alp Strength parameter \f$\alpha_+\f$ immediately ahead of the wall.
     * @return Jouguet velocity \f$v_J(\alpha_+)\f$.
     */
    double vJ_det(double alp) const;

    /**
     * @brief Compute the physically allowed range of \f$\alpha_+\f$ for a given wall velocity.
     *
     * @param vw Wall velocity.
     * @return Array {alpha_min, alpha_max}.
     */
    std::array<double, 2> get_alp_minmax(double vw) const;

    /**
     * @brief Compute \f$\alpha_+\f$ at the wall from the fluid velocities on each side.
     *
     * Uses the bag-model matching conditions to infer the local strength
     * parameter from the velocities immediately ahead (\f$v_+\f$) and
     * behind (\f$v_-\f$) the wall.
     *
     * @param vp Fluid velocity in the symmetric phase just ahead of the wall (wall frame).
     * @param vm Fluid velocity in the broken phase just behind the wall (wall frame).
     * @return \f$\alpha_+\f$.
     */
    double get_alp_wall(double vp, double vm) const;

    /**
     * @brief Compute \f$v_+\f$ from \f$v_-\f$ and \f$\alpha_+\f$ via the bag matching conditions.
     *
     * @param vm      Fluid velocity behind the wall (wall frame).
     * @param alpha_p Strength parameter \f$\alpha_+\f$.
     * @return \f$v_+\f$.
     */
    double vp_from_matching(double vm, double alpha_p) const;

    /**
     * @brief Compute \f$v_-\f$ from \f$v_+\f$ and \f$\alpha_+\f$ via the bag matching conditions.
     *
     * @param vp      Fluid velocity ahead of the wall (wall frame).
     * @param alpha_p Strength parameter \f$\alpha_+\f$.
     * @return \f$v_-\f$.
     */
    double vm_from_matching(double vp, double alpha_p) const;

    /**
     * @brief Compute the temperature ratio \f$T_-/T_N\f$ from the enthalpy ratio \f$w_-/w_N\f$.
     *
     * @param wmwN Ratio of enthalpy density behind the wall to the nucleation value.
     * @return \f$T_-/T_N\f$.
     */
    double get_TmTN(double wmwN) const;

    /**
     * @brief Compute the enthalpy ratio and temperature immediately behind shock.
     *
     * Applies the Rankine–Hugoniot shock-matching conditions at shock
     * position \f$\xi_{\rm sh}\f$.
     *
     * @param xi_sh Self-similar shock position.
     * @return Pair {w_shock/w_N, T_shock/T_N}.
     */
    std::pair<double, double> wT_from_shock(double xi_sh) const;

    /**
     * @brief Find the fluid velocity \f$v_+^{\rm UF}\f$ (universe frame) ahead of the wall
     *        for a deflagration, using a root search over the \f$\alpha_N\f$ residual.
     *
     * @param dydv Fluid ODE right-hand side.
     * @param n    Number of integration steps (default: 1000).
     * @return \f$v_+^{\rm UF}\f$.
     */
    double find_vpUF(const deriv_func& dydv, const size_t n=1000) const;

    /**
     * @brief Integrate the deflagration profile and locate the shock front.
     *
     * Integrates the fluid ODEs from the wall outward and identifies
     * the shock position by monitoring the Rankine–Hugoniot residual.
     *
     * @param dydv      Fluid ODE right-hand side.
     * @param vpUF      Universe-frame fluid velocity ahead of the wall.
     * @param test_resi If @c true, print diagnostic residual information.
     * @param n         Number of ODE integration steps.
     * @param tol       Shock-finding convergence tolerance.
     * @return Tuple {v_solution, y_solution, shock_found_flag}.
     */
    std::tuple<std::vector<double>, std::vector<state_type>, bool> deflagration_profile(const deriv_func& dydv, double vpUF, const bool test_resi=false, const size_t n=1000) const;

    /**
     * @brief Compute the \f$\alpha_N\f$ residual for a deflagration given trial initial conditions.
     *
     * Used internally as the objective function for the root search in
     * @c find_vpUF().
     *
     * @param dydv  Fluid ODE right-hand side.
     * @param vpUF  Trial universe-frame velocity ahead of the wall.
     * @param vm    Fluid velocity behind the wall (wall frame).
     * @param n     Number of integration steps.
     * @return Residual \f$\alpha_N^{\rm computed} - \alpha_N^{\rm target}\f$.
     */
    double alN_residual(const deriv_func& dydv, double vpUF, double vm, const size_t n=1000) const;

    /**
     * @brief Integrate the deflagration profile from explicit internal initial conditions.
     *
     * @param dydv      Fluid ODE right-hand side.
     * @param vpUF      Universe-frame velocity ahead of the wall.
     * @param wpwN      Enthalpy ratio \f$w_+/w_N\f$.
     * @param TpTN      Temperature ratio \f$T_+/T_N\f$.
     * @param test_resi If @c true, print diagnostic residual information.
     * @param n         Number of integration steps.
     * @return Tuple {v_solution, y_solution, shock_found_flag}.
     */
    std::tuple<std::vector<double>, std::vector<state_type>, bool> deflagration_profile_internal(const deriv_func& dydv, double vpUF, double wpwN, double TpTN, const bool test_resi=false, const size_t n=1000) const;

    /**
     * @brief Locate the shock front index in a solved deflagration profile.
     *
     * Scans the integrated solution and returns the index at which the
     * Rankine–Hugoniot shock conditions are first satisfied.
     *
     * @param v_sol     Vector of velocity values along the ODE solution.
     * @param y_sol     Corresponding state vectors.
     * @param test_resi If @c true, print diagnostic information.
     * @return Index of the shock in @p v_sol / @p y_sol.
     */
    size_t find_shock_idx(const std::vector<double>& v_sol, const std::vector<state_type>& y_sol, const bool test_resi=false) const;

    /** @brief Developer diagnostic: print the \f$\alpha_N\f$ residual over a range of \f$v_+^{\rm UF}\f$ values. */
    void test_alN_residual(const deriv_func& dydv, double vm, const size_t n) const;
    /** @brief Developer diagnostic: verify that the bag-model shock conditions are satisfied. */
    void test_shock_bag(const std::vector<double>& v_sol, const std::vector<state_type>& y_sol) const;

    /**
     * @brief Compute the initial conditions for a bag/mu-nu model detonation profile.
     *
     * Returns the self-similar starting coordinate and state vector
     * \f$(\xi_0, v_0, w_0, T_0)\f$ immediately behind the detonation front.
     *
     * @return Pair {xi_0, state_0}.
     */
    std::pair<double, state_type> get_IC_detonation() const;

    /**
     * @brief Lambda profile \f$\lambda_b\f$ in the broken phase (bag/mu-nu EoS).
     * @param wowN Enthalpy ratio \f$w/w_N\f$.
     * @return \f$\lambda_b(w/w_N)\f$.
     */
    double lambda_b(double wowN) const;

    /**
     * @brief Lambda profile \f$\lambda_s\f$ in the symmetric phase (bag/mu-nu EoS).
     * @param wowN Enthalpy ratio \f$w/w_N\f$.
     * @return \f$\lambda_s(w/w_N)\f$.
     */
    double lambda_s(double wowN) const;

    /************************** Veff EoS *************************/

    /**
     * @brief Determine the hydrodynamic mode for the Veff equation of state.
     *
     * @param vw   Wall velocity.
     * @param cmsq Speed of sound squared in the broken phase evaluated at \f$T_N\f$.
     * @return Integer mode code: 0 = deflagration, 1 = hybrid, 2 = detonation.
     */
    int get_mode_veff(double vw, double cmsq) const;

    /**
     * @brief Evaluate the Veff wall-matching equations.
     *
     * Returns the two-component residual of the energy-momentum junction
     * conditions at the bubble wall (see veff_matching_eqs_wall()).
     *
     * @param vp   Fluid velocity in the symmetric phase (wall frame).
     * @param TpTN Temperature ratio \f$T_+/T_N\f$.
     * @param vm   Fluid velocity in the broken phase (wall frame).
     * @param TmTN Temperature ratio \f$T_-/T_N\f$.
     * @return Two-component residual vector.
     */
    std::array<double, 2> matching_eqs_wall(double vp, double TpTN, double vm, double TmTN) const;

    /**
     * @brief Evaluate the Veff shock-matching equations.
     *
     * Returns the two-component residual of the Rankine–Hugoniot conditions
     * across the shock front.
     *
     * @param v1   Fluid velocity ahead of the shock (universe frame).
     * @param T1TN Temperature ratio ahead of the shock.
     * @param v2   Fluid velocity behind the shock (universe frame).
     * @param T2TN Temperature ratio behind the shock.
     * @return Two-component residual vector.
     */
    std::array<double, 2> matching_eqs_shock(double v1, double T1TN, double v2, double T2TN) const;

    /**
     * @brief Find \f$T_-/T_N\f$ for a Veff deflagration by root-finding on the shock residual.
     *
     * @param dydv    Fluid ODE right-hand side.
     * @param fallback If @c true, use a fallback bisection algorithm.
     * @return \f$T_-/T_N\f$ at the wall.
     */
    double find_TmTN_veff(const deriv_func& dydv, const bool fallback=false) const;

    /**
     * @brief Compute the universe-frame velocity residual at the shock for a given \f$T_-/T_N\f$.
     *
     * Used as the objective in the root search performed by @c find_TmTN_veff().
     *
     * @param dydv    Fluid ODE right-hand side.
     * @param TmTN    Trial temperature ratio \f$T_-/T_N\f$.
     * @param fallback If @c true, use the fallback shock-finding algorithm.
     * @param n       Number of ODE integration steps.
     * @return Residual of the universe-frame velocity at the shock.
     */
    double v1_residual_veff(const deriv_func& dydv, double TmTN, const bool fallback=false, const size_t n=1000) const;

    /**
     * @brief Solve the Veff wall-matching conditions given the broken-phase state.
     *
     * Given \f$v_-\f$, \f$T_-/T_N\f$, and \f$w_-/w_N\f$, determines the
     * symmetric-phase state \f$(v_+, T_+/T_N, w_+/w_N)\f$ by satisfying the
     * junction conditions.
     *
     * @param vm   Fluid velocity behind the wall (wall frame).
     * @param TmTN Temperature ratio \f$T_-/T_N\f$.
     * @param wmwN Enthalpy ratio \f$w_-/w_N\f$.
     * @return Tuple {v_+, T_+/T_N, w_+/w_N}.
     */
    std::tuple<double, double, double> wall_matching_veff(const double vm, const double TmTN, const double wmwN) const;

    /**
     * @brief Locate the shock front index in a Veff deflagration solution.
     *
     * @param v_sol   Integrated velocity values.
     * @param y_sol   Integrated state vectors.
     * @param fallback If @c true, use the fallback shock-detection criterion.
     * @return Index of the shock in the solution arrays.
     */
    size_t find_shock_idx_veff(const std::vector<double>& v_sol, const std::vector<state_type>& y_sol, const bool fallback=false) const;

    /**
     * @brief Integrate the full Veff deflagration profile from the wall to the shock.
     *
     * @param dydv      Fluid ODE right-hand side.
     * @param vm        Fluid velocity behind the wall (wall frame).
     * @param wmwN      Enthalpy ratio \f$w_-/w_N\f$.
     * @param TmTN      Temperature ratio \f$T_-/T_N\f$.
     * @param fallback  If @c true, use fallback algorithms for shock finding.
     * @param test_resi If @c true, print diagnostic residual information.
     * @param n         Number of ODE integration steps.
     * @return Pair {v_solution, y_solution}.
     */
    std::pair<std::vector<double>, std::vector<state_type>> deflagration_profile_veff(const deriv_func& dydv, double vm, double wmwN, double TmTN, const bool fallback=false, const bool test_resi=false, const size_t n=1000) const;

    /**
     * @brief Check whether the Veff shock conditions have converged to the required tolerance.
     *
     * Updates @c shock_flag_ as a side-effect.
     *
     * @param v_sol Integrated velocity values.
     * @param y_sol Integrated state vectors.
     * @return @c true if the shock is converged.
     */
    bool check_shock_convergence(const std::vector<double>& v_sol, const std::vector<state_type>& y_sol);

    /**
     * @brief Fallback convergence check with a relaxed tolerance.
     *
     * @param v_sol Integrated velocity values.
     * @param y_sol Integrated state vectors.
     * @return @c true if the shock satisfies the fallback criterion.
     */
    bool check_shock_convergence_fallback(const std::vector<double>& v_sol, const std::vector<state_type>& y_sol) const;

    /** @brief Developer diagnostic: print the Veff velocity residual over a scan of \f$T_-/T_N\f$. */
    void test_residual_veff(const deriv_func& dydv, const size_t n) const;
    /** @brief Developer diagnostic: verify that the Veff shock conditions are satisfied at the detected shock. */
    void test_shock_veff(const std::vector<double>& v_sol, const std::vector<state_type>& y_sol) const;

    /**
     * @brief Compute the initial conditions for a Veff detonation profile.
     *
     * Searches for \f$v_-\f$ in [vm_min, vm_max] satisfying the wall
     * matching conditions, then returns the corresponding initial state.
     *
     * @param vm_min Lower bound of the \f$v_-\f$ search interval.
     * @param vm_max Upper bound of the \f$v_-\f$ search interval.
     * @return Pair {xi_0, state_0}.
     */
    std::pair<double, state_type> get_IC_detonation_veff(const double vm_min=0.0, const double vm_max=1.0) const;

    /**
     * @brief Lambda profile \f$\lambda_s\f$ in the symmetric phase (Veff EoS).
     * @param ToTN    Temperature ratio \f$T/T_N\f$.
     * @param eN      Energy density at the nucleation temperature.
     * @param wN_inv  Inverse of the enthalpy density at nucleation.
     * @return \f$\lambda_s(T/T_N)\f$.
     */
    double lambda_s_veff(double ToTN, const double eN, const double wN_inv) const;

    /**
     * @brief Lambda profile \f$\lambda_b\f$ in the broken phase (Veff EoS).
     * @param ToTN    Temperature ratio \f$T/T_N\f$.
     * @param eN      Energy density at the nucleation temperature.
     * @param wN_inv  Inverse of the enthalpy density at nucleation.
     * @return \f$\lambda_b(T/T_N)\f$.
     */
    double lambda_b_veff(double ToTN, const double eN, const double wN_inv) const;

    /********************** Both Bag/Veff EoS ********************/

    /**
     * @brief Compute the enthalpy ratio \f$w_-/w_N\f$ behind the wall from the matching conditions.
     *
     * Uses the junction condition \f$w_- = w_+ v_+ / v_-\f$ (in the wall frame),
     * valid for both bag and Veff equations of state.
     *
     * @param wp Enthalpy density ahead of the wall (wall frame).
     * @param vp Fluid velocity ahead of the wall (wall frame).
     * @param vm Fluid velocity behind the wall (wall frame).
     * @return Enthalpy density behind the wall.
     */
    double w_from_matching(double wp, double vp, double vm) const;

    /**
     * @brief Solve for the full bag/mu-nu model fluid profile and return all profile arrays.
     *
     * @param n    Number of integration steps (default: 5000).
     * @param seed Inner-shooting result at this wall velocity to reuse (skips find_vpUF()).
     * @return Vector of profile arrays {xi, v, w, T, lambda}.
     */
    std::vector<prof_type> solve_profile(int n=5000, const WallSolution* seed=nullptr);

    /**
     * @brief Solve for the full Veff fluid profile and return all profile arrays.
     *
     * @param n    Number of integration steps (default: 5000).
     * @param seed Inner-shooting result at this wall velocity to reuse: its \f$T_-\f$ roots
     *             replace find_TmTN_veff(), while the shock checks are redone at
     *             resolution @p n, so the result equals an unseeded solve.
     * @return Vector of profile arrays {xi, v, w, T, lambda}.
     */
    std::vector<prof_type> solve_profile_veff(int n=5000, const WallSolution* seed=nullptr);

    /**
     * @brief Veff wall-to-shock shooting: \f$T_-/T_N\f$ (from @p seed or find_TmTN_veff()),
     *        integration, shock check and mu-nu fallback.
     *
     * @param dydv Fluid ODE right-hand side.
     * @param n    Number of integration steps.
     * @param seed Previous solution to reuse, or nullptr.
     * @param sol  Filled with TmTN and the fallback flag.
     * @return Pair {v_solution, y_solution}, running from the wall to the shock.
     */
    std::pair<std::vector<double>, std::vector<state_type>> shoot_wall_veff(const deriv_func& dydv, size_t n, const WallSolution* seed, WallSolution& sol);

    /**
     * @brief Validate a Veff wall-to-shock solution and extract the wall state.
     *
     * @throws std::runtime_error if the solution is unphysical (shock behind the
     *         wall, wrong sign of the velocity, no heating ahead of the wall).
     */
    WallState wall_state_from_shot_veff(const std::vector<double>& v_sol, const std::vector<state_type>& y_sol, double vm, double wmwN, double TmTN) const;

    /**
     * @brief Wall state of the bag/mu-nu model from the enthalpy and velocity just ahead of the wall.
     *
     * Temperatures follow the template model with PTParams::psiN().
     */
    WallState wall_state_bag(double vp, double vm, double wpwN, double xi_sh) const;
};

#ifdef ENABLE_MATPLOTLIB
void plot_profiles(const FluidProfile& fp_bag, const FluidProfile& fp_munu, const FluidProfile& fp_veff, const std::string& filename="fp_combined.png", const double xi_min=0.0, const double xi_max=1.0);
#endif

} // namespace Hydrodynamics

#endif // INCLUDE_PROFILE_HPP_H
