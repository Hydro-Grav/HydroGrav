/**
 * @file config.hpp
 * @brief Global numerical configuration parameters used in the fluid profile 
 *        construction and sound shell model implementation.
 *
 * All tunable constants that control quadrature accuracy, spline grid
 * bounds and integration limits are collected here.  Modify these values
 * to trade accuracy for speed (or vice-versa); the defaults marked below
 * are the values used in the accompanying publication.
 *
 * @note Do **not** change these values unless you understand the effect on
 *       numerical accuracy.  The "safe" alternatives noted in the comments
 *       reduce runtime at the cost of some precision.
 */
#ifndef INCLUDE_CONFIG_HPP_H
#define INCLUDE_CONFIG_HPP_H

/**
 * @namespace config
 * @brief Compile-time numerical configuration constants.
 */
namespace config {

    /**
     * @brief Default number of steps used in rk4 integrator.
     */
    const static double rk4_steps = 1000;

    /**
     * @brief Default convergence tolerance for 2D bounded Newton solver.
     */
    const static double newton_solver_tol = 1e-8;

    /**
     * @brief Default max. number of iterations for 2D bounded Newton solver.
     */
    const static double newton_solver_max_its = 100;

    /**
     * @brief Default convergence tolerance for golden section minimisation method.
     */
    const static double golden_sec_tol = 1e-8;

     /**
     * @brief Default max. number of iterations for golden section minimisation method.
     */
    const static double golden_sec_max_its = 100;

    /**
     * @brief Default convergence tolerance for Nelder-Mead minimisation method.
     */
    const static double nelder_mead_tol = 1e-8;

    /**
     * @brief Default max. number of iterations for Nelder-Mead minimisation method.
     */
    const static double nelder_mead_max_its = 10000;

    /**
     * @brief Tolerance for residual functions in FluidProfile class.
     *
     * For EoS with p(T), e(T) ~ O(1e+8), need residuals to converge
     * to at least O(1e+10). Not used for bag/mu-nu model.
     */
    const static double minimiser_tol = 1e-9;

    /**
     * @brief Tolerance for shock finding fallback in FluidProfile class.
     */
    const static double sh_fallback_tol = 1e-2;

    /**
     * @brief Tolerance for shock matching in FluidProfile class.
     */
    const static double sh_resi_tol = 1e-5;

    /**
     * @brief Number of fluid profile integration steps.
     */
    const static double fp_steps = 5000;
    
    /**
     * @brief Momentum threshold χ above which Filon quadrature replaces
     *        Gauss–Legendre for the fluid-profile integrals.
     *
     * For χ > chi_threshold the integrand oscillates rapidly and
     * Filon quadrature is more efficient; below this value the
     * standard Boost Gauss–Legendre rule is used.
     */
    constexpr double chi_threshold = 1e1; // default = 1e1

    /// Polynomial order used in the Filon quadrature for oscillatory integrals.
    constexpr int filon_polynomial_order = 16; // default = 16

    /// Number of sample points per subinterval for Gauss–Legendre quadrature
    /// used in the fluid-profile integrals \f$f'(\chi)\f$ and \f$l(\chi)\f$.
    constexpr int fd_l_gauss_legendre_samples = 15; // default = 15

    /**
     * @name Gauss–Kronrod parameters for kinetic energy (Ekin) integration
     * @{
     */
    /// Number of Gauss–Kronrod points for Ekin integration.
    constexpr int Ekin_samples = 31; // default = 61, safe = 31
    /// Maximum number of adaptive refinements for Ekin integration.
    constexpr int Ekin_max_refinements = 5; // default = 10, safe = 5
    /// Absolute tolerance for Ekin integration convergence.
    constexpr double Ekin_tolerance = 1e-6; // default = 1e-12, safe = 1e-6
    /** @} */

    /**
     * @name Spline grid for |A+|^2(chi)
     * @{
     */
    /// Lower bound of the χ grid used to fit the \f$|A_+|^2(\chi)\f$ spline.
    constexpr double chi_min = 1e-3; // default = 1e-3
    /// Upper bound of the χ grid used to fit the \f$|A_+|^2(\chi)\f$ spline.
    constexpr double chi_max = 1e4; // default = 1e4
    /// Number of sample points on the χ grid.
    constexpr int chi_points = 5000; // default = 5000
    /** @} */

    /**
     * @name Spline grid for the momentum variable pRs
     * @{
     */
    /// Minimum value of p·R_* used in the kinetic-spectrum spline and integration.
    constexpr double pRs_minimum = 1e-3; // default = 1e-3
    /// Maximum value of p·R_* used in the kinetic-spectrum spline and integration.
    constexpr double pRs_maximum = 1e+3; // default = 1e+3
    /// Number of points in the p·R_* grid.
    constexpr int n_pRs = 500; // default = 500
    /** @} */

    /**
     * @name Momentum grid for the non-linear timescale (tau_nl) calculation
     * @{
     */
    /// Minimum k·R_* value for the Ekin integration used in tau_nl.
    constexpr double kRs_minimum = 1e-4; // default = 1e-4
    /// Maximum k·R_* value for the Ekin integration used in tau_nl.
    constexpr double kRs_maximum = 1e+5; // default = 1e+5
    /// Number of k·R_* grid points for tau_nl.
    constexpr int n_kRs = 5000; // default = 5000
    /** @} */

    /**
     * @brief Fractional extension factor for the zetaKin spline range.
     *
     * The spline bounds are extended by this fraction beyond the min/max
     * p·R_* values encountered during GWSpec to avoid edge artefacts.
     */
    constexpr double kinetic_spectrum_spline_factor = 0.01; // default = 1%

    /// Number of evaluation points for the zetaKin spline constructed inside GWSpec.
    constexpr int kinetic_spectrum_spline_points = 2 * n_pRs; // default = 2 * n_pRs

    /**
     * @name Resonance-aligned quadrature for the inner momentum integral in GWSpec
     *
     * The inner integral runs over \f$\tilde p\f$ (rather than the angle \f$z\f$) so that it
     * shares a coordinate with the one resonance of the integrand.  Only the branch
     * \f$c_s(p+\tilde p) = k\f$ has a solution inside the kinematic range
     * \f$|k-p| \le \tilde p \le k+p\f$, at
     *
     *   \f$\tilde p_* = k/c_s - p\f$,
     *
     * around which \f$\Delta_{\rm SSM}\f$ is a \f$\mathrm{sinc}^2\f$ of half-width at half
     * maximum \f$2.783/(c_s\Delta\tau)\f$ and falls off as \f$1/(\tilde p - \tilde p_*)^2\f$.
     * The integration range is therefore split into fixed-order Gauss–Legendre panels whose
     * widths grow geometrically away from \f$\tilde p_*\f$: the peak is resolved regardless of
     * how small it is compared with the range, and the power-law tails need only
     * logarithmically many panels.
     * @{
     */
    /// Gauss–Legendre points per panel of the \f$\tilde p\f$ integral.
    constexpr int pt_gauss_legendre_samples = 15; // default = 15
    /// Width of the panels adjacent to the resonance, in units of its half-width.
    constexpr double pt_panel_inner_width = 2.0; // default = 2.0
    /// Geometric growth factor of the panel widths away from the resonance.
    constexpr double pt_panel_growth = 3.0; // default = 3.0
    /// Cap on the number of panels on each side of the resonance.
    constexpr int pt_max_panels = 32; // default = 32
    /// Half-width at half maximum of sinc^2, used to size the innermost panels.
    constexpr double sinc_sq_hwhm = 1.39155737825151;
    /** @} */

    /**
     * @name Gauss–Kronrod parameters for the pRs integral in GWSpec
     *
     * The resonance of the inner integral only exists for
     * \f$k(1/c_s-1)/2 \le p \le k(1/c_s+1)/2\f$, so the p range is split at those two points
     * and each piece integrated separately -- otherwise the adaptive rule has to discover a
     * band covering under a tenth of the (logarithmic) range on its own.
     * @{
     */
    /// Number of Gauss–Kronrod points for the p·R_* integral in GWSpec.
    constexpr int pRs_samples = 15; // default = 31, safe = 15
    /// Maximum adaptive refinements for the p·R_* integral.
    ///
    /// Splitting the range at the band edges above, and making the inner integral
    /// deterministic, means this rule converges quickly; the residual error of the spectrum is
    /// set by the panel resolution of the inner integral rather than by this.
    constexpr int pRs_max_refinements = 4; // default = 4
    /// Convergence tolerance for the p·R_* integral.
    constexpr double pRs_tolerance = 1e-5; // default = 1e-5
    /** @} */

    /**
     * @name LTE wall-velocity solve (Hydrodynamics::FluidProfile without a given vw)
     *
     * In local thermal equilibrium the wall velocity is fixed by entropy
     * conservation across the wall, \f$\gamma_+ T_+ = \gamma_- T_-\f$
     * (Ai, Laurent & van de Vis, arXiv:2303.10171). @c FluidProfile(params)
     * scans the residual of that condition over
     * \f$v_w \in [v_{\rm min}, v_J - \delta]\f$ and refines sign changes with
     * Brent's method. These are the defaults of Hydrodynamics::LTEOptions.
     * @{
     */
    /// Smallest wall velocity included in the scan.
    constexpr double lte_vw_min = 1e-2; // default = 1e-2
    /// Distance below the Jouguet velocity at which the scan stops (the shock collapses onto the wall at v_J).
    constexpr double lte_vJ_margin = 1e-3; // default = 1e-3
    /// Number of wall velocities sampled in the scan.
    constexpr int lte_scan_points = 8; // default = 8
    /// Absolute tolerance on the wall velocity returned by the root finder. Finer values buy nothing:
    /// for the Veff EoS the residual is only resolved to ~1e-5 by the inner shooting in FluidProfile.
    constexpr double lte_root_tol = 1e-5; // default = 1e-5
    /// Integration steps of the wall-to-shock shooting at each trial wall velocity
    /// (the final profile uses the n passed to the constructor).
    constexpr int lte_profile_steps = 1000; // default = 1000
    /// Maximum allowed |w/(T dp/dT) - 1| before the EoS is flagged as thermodynamically inconsistent.
    constexpr double lte_entropy_consistency_tol = 1e-2; // default = 1e-2
    /// Warn when the solved v_w exceeds this fraction of v_J (steady state is questionable there).
    constexpr double lte_near_vJ_warn = 0.95; // default = 0.95
    /** @} */

}

#endif // INCLUDE_CONFIG_HPP_H
