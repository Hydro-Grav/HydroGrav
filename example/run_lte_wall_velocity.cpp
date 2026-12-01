#include <cstdlib>
#include <iostream>

#include "hydrograv.hpp"

/*
    This example builds fluid profiles whose bubble-wall velocity is solved
    for in local thermal equilibrium (LTE), then computes the gravitational
    wave spectrum.

    In LTE, entropy is conserved across the wall, which adds the junction
    condition gamma+ T+ = gamma- T- to the usual energy-momentum conditions.
    That extra condition fixes the wall velocity
    (Ai, Laurent & van de Vis, arXiv:2303.10171). Constructing
    Hydrodynamics::FluidProfile without a wall velocity solves for it as part
    of the matching; FluidProfile(params, vw) instead takes a given vw.

    The same transition is described twice:
      1. a tabulated equation of state (PTParams_Veff), the general case;
      2. the template (bag) model (PTParams_Bag with psiN), for which the
         temperatures follow from the enthalpies analytically.

    Usage:  ./bin/run_lte_wall_velocity [alN] [psiN]
      alN   template-model strength parameter at T_N     (default 0.05)
      psiN  enthalpy ratio w_b(T_N)/w_s(T_N)              (default 0.90)
*/

int main(int argc, char* argv[]) {
    const double alN  = (argc > 1) ? std::atof(argv[1]) : 0.05;
    const double psiN = (argc > 2) ? std::atof(argv[2]) : 0.90;

    const PhaseTransition::Universe un;
    const auto TN = PhaseTransition::dflt_PTParams::TN;
    const auto beta = PhaseTransition::dflt_PTParams::beta;
    const auto nuc_type = PhaseTransition::dflt_PTParams::nuc_type;

    /*
        Rs and Rbar are not supplied: they are estimated from the solved wall
        velocity when the GW spectrum is computed (PTParams::Rs(vw), Rbar(vw)).
    */
    const auto Rs = PhaseTransition::PTParams::length_from_vw;
    const auto Rbar = PhaseTransition::PTParams::length_from_vw;

    /*
        1. Mock equation of state: the template (bag) model with c_s^2 = c_b^2 = 1/3,
            p_s = a_s T^4/3 - eps,  e_s = a_s T^4 + eps,
            p_b = a_b T^4/3,        e_b = a_b T^4,
        with a_b = psiN * a_s and eps = alN * a_s * TN^4, so that
        alN = (theta_s - theta_b) / (3 w_s(TN)) with theta = e - 3p.
        In practice this table would come from the finite-temperature
        effective potential of a particle physics model.
    */
    const double a_s = M_PI * M_PI / 30.0 * un.gs();
    const double a_b = psiN * a_s;
    const double eps = alN * a_s * std::pow(TN, 4);

    std::vector<double> T, ps, pb, es, eb;
    const int n_points = 400;
    const double Tmin = 0.5 * TN, Tmax = 2.0 * TN;
    for (int i = 0; i < n_points; ++i) {
        const double tt = Tmin + (Tmax - Tmin) * i / (n_points - 1);
        const double tt4 = std::pow(tt, 4);
        T.push_back(tt);
        ps.push_back(a_s / 3.0 * tt4 - eps);
        pb.push_back(a_b / 3.0 * tt4);
        es.push_back(a_s * tt4 + eps);
        eb.push_back(a_b * tt4);
    }
    PhaseTransition::EquationOfState eos(T, ps, pb, es, eb);

    /*
        This table is exact, so fit it without smoothing. The default smoothing
        (meant for noisy tables from an effective potential) biases p(T) and
        breaks w = T dp/dT, which the LTE condition relies on.
    */
    eos.smoothing = 0.0;

    const PhaseTransition::PTParams_Veff params_veff(alN, TN, beta, Rs, Rbar, nuc_type, un, eos);

    /*
        2. The same transition in the template model: psiN is the extra input
           that the LTE condition needs beyond (alN, c_s, c_b).
    */
    const PhaseTransition::PTParams_Bag params_bag(alN, TN, beta, Rs, Rbar, nuc_type, un, 1.0 / 3.0, 1.0 / 3.0, psiN);

    std::cout << "\n  alN = " << alN << ", psiN = " << psiN << "\n";

    try {
        /*
            No wall velocity given: it is solved for in LTE. A transition
            without an LTE steady state (runaway or no expansion) throws
            Hydrodynamics::LTEError, which carries the scanned residual.
        */
        const Hydrodynamics::FluidProfile profile(params_veff);
        const Hydrodynamics::FluidProfile profile_bag(params_bag);

        const auto& res = *profile.lte_result();
        Hydrodynamics::LTEWallSolver::write_scan(res, "lte_scan.csv");

        std::cout << "  Veff EoS:       vw = " << profile.vw() << " (" << profile.mode_str() << ", vJ = " << res.vJ << ")\n"
                  << "                  T+/TN = " << profile.wall_state().TpTN << ", T-/TN = " << profile.wall_state().TmTN
                  << ", v+ = " << profile.wall_state().vp << ", v- = " << profile.wall_state().vm << "\n"
                  << "  template model: vw = " << profile_bag.vw() << " (" << profile_bag.mode_str() << ")\n\n";

        profile.write("fluid_profile_lte.csv");

        const auto kRs_vals = logspace(-3.0, 3.0, 100);
        const auto dtau = 10.0 * params_veff.Rs(profile.vw());
        const auto OmegaGW = Spectrum::GWSpec(kRs_vals, profile, dtau);
        OmegaGW.write("gw_spectrum_lte.csv");

        #ifdef ENABLE_MATPLOTLIB
        profile.plot("fluid_profile_lte.png");
        OmegaGW.plot("gw_spectrum_lte.png");
        #endif
    } catch (const Hydrodynamics::LTEError& e) {
        Hydrodynamics::LTEWallSolver::write_scan(e.result(), "lte_scan.csv");
        std::cout << "  status = " << Hydrodynamics::to_string(e.result().status)
                  << ", vJ = " << e.result().vJ << ": no LTE wall velocity\n";
    }

    return 0;
}
