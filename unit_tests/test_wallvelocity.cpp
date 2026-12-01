#include "catch/catch.hpp"

#include <cmath>
#include <memory>
#include <vector>

#include "logger.hpp"
#include "phasetransition.hpp"
#include "profile.hpp"
#include "ssm.hpp"
#include "wallvelocity.hpp"

namespace {

using D = PhaseTransition::dflt_PTParams;

/*
 * Template (bag) EoS with c_s^2 = c_b^2 = 1/3:
 *   p_s = a_s T^4/3 - eps,  e_s = a_s T^4 + eps,  p_b = a_b T^4/3,  e_b = a_b T^4,
 * with a_b = psiN a_s and eps = alN a_s TN^4, so that the template-model
 * strength alN = (theta_s - theta_b)/(3 w_s(TN)) with theta = e - 3p, and
 * psiN = w_b(TN)/w_s(TN).
 */
PhaseTransition::EquationOfState template_eos(double alN, double psiN, double TN, double smoothing = 0.0) {
    const double a_s = M_PI * M_PI / 30.0 * 106.75;
    const double a_b = psiN * a_s;
    const double eps = alN * a_s * std::pow(TN, 4);

    std::vector<double> T, ps, pb, es, eb;
    const int n = 400;
    for (int i = 0; i < n; ++i) {
        const double t = TN * (0.5 + 1.5 * i / (n - 1.0));
        const double t4 = std::pow(t, 4);
        T.push_back(t);
        ps.push_back(a_s / 3.0 * t4 - eps);
        pb.push_back(a_b / 3.0 * t4);
        es.push_back(a_s * t4 + eps);
        eb.push_back(a_b * t4);
    }

    PhaseTransition::EquationOfState eos(T, ps, pb, es, eb);
    eos.smoothing = smoothing;
    return eos;
}

// Veff parameters for the template EoS; lengths are left to be estimated from the solved vw
std::unique_ptr<PhaseTransition::PTParams_Veff> template_params(double alN, double psiN, double smoothing = 0.0) {
    return std::make_unique<PhaseTransition::PTParams_Veff>(
        alN, D::TN, D::beta,
        PhaseTransition::PTParams::length_from_vw, PhaseTransition::PTParams::length_from_vw,
        "exp", PhaseTransition::default_universe(), template_eos(alN, psiN, D::TN, smoothing));
}

// Bag/mu-nu parameters with the template-model enthalpy ratio psiN
PhaseTransition::PTParams_Bag bag_params(double alN, double psiN, double cpsq = 1.0 / 3.0, double cmsq = 1.0 / 3.0) {
    return PhaseTransition::PTParams_Bag(alN, D::TN, D::beta,
                                         PhaseTransition::PTParams::length_from_vw, PhaseTransition::PTParams::length_from_vw,
                                         "exp", PhaseTransition::default_universe(), cpsq, cmsq, psiN);
}

// Analytic Jouguet velocity of the template model (arXiv:2303.10171)
double vJ_template(double alN, double cb2 = 1.0 / 3.0) {
    return std::sqrt(cb2) * (1.0 + std::sqrt(3.0 * alN * (1.0 - cb2 + 3.0 * cb2 * alN))) / (1.0 + 3.0 * cb2 * alN);
}

/*
 * Reference values from the Python code in Appendix C of arXiv:2303.10171
 * (find_vw), which solves the template-model matching conditions analytically
 * and shoots on the shock condition: an independent formulation from the
 * profile shooting + entropy residual used here.
 */
struct Ref { double alN, psiN, vw; int mode; };
const std::vector<Ref> bag_refs = {
    {0.04, 0.90, 0.51356792, 0}, // deflagration (vw < c_b)
    {0.05, 0.90, 0.59741829, 1}, // hybrid
    {0.10, 0.85, 0.65312869, 1}, // hybrid
};

} // namespace

TEST_CASE("PTParams_Veff template-model diagnostics", "[lte][ptparams]") {
    logging::ScopedLevel quiet(logging::Level::Error);

    const auto p = template_params(0.05, 0.9);

    SECTION("alN_munu and psiN reproduce the EoS inputs") {
        REQUIRE(p->alN_munu() == Approx(0.05).epsilon(1e-5));
        REQUIRE(p->psiN() == Approx(0.9).epsilon(1e-6));
    }

    SECTION("exact EoS is thermodynamically consistent") {
        for (double TTN : {0.7, 1.0, 1.3, 1.7}) {
            REQUIRE(std::abs(p->entropy_consistency(TTN, false)) < 1e-3);
            REQUIRE(std::abs(p->entropy_consistency(TTN, true)) < 1e-3);
        }
        REQUIRE(Hydrodynamics::max_entropy_inconsistency(*p) < config::lte_entropy_consistency_tol);
    }

    SECTION("default spline smoothing is flagged as inconsistent") {
        const auto smoothed = template_params(0.05, 0.9, 1e-2);
        const Hydrodynamics::LTEWallSolver lte(*smoothed);
        REQUIRE(lte.max_entropy_inconsistency() > config::lte_entropy_consistency_tol);
    }
}

TEST_CASE("Jouguet velocity matches the template model", "[lte]") {
    logging::ScopedLevel quiet(logging::Level::Error);
    for (double alN : {0.02, 0.05, 0.1}) {
        INFO("alN=" << alN);
        const auto p = template_params(alN, 0.9);
        REQUIRE(Hydrodynamics::jouguet_velocity_veff(*p) == Approx(vJ_template(alN)).epsilon(1e-4));
        REQUIRE(Hydrodynamics::jouguet_velocity(*p) == Approx(vJ_template(alN)).epsilon(1e-4));
        REQUIRE(Hydrodynamics::jouguet_velocity(bag_params(alN, 0.9)) == Approx(vJ_template(alN)).epsilon(1e-12));
        REQUIRE(Hydrodynamics::jouguet_velocity(bag_params(alN, 0.9, 1.0 / 3.0, 0.3)) == Approx(vJ_template(alN, 0.3)).epsilon(1e-12));
    }
}

TEST_CASE("FluidProfile(params) solves the LTE wall velocity (Veff EoS)", "[lte]") {
    logging::ScopedLevel quiet(logging::Level::Error);

    for (const auto& ref : bag_refs) {
        INFO("alN=" << ref.alN << ", psiN=" << ref.psiN);
        const auto p = template_params(ref.alN, ref.psiN);
        const Hydrodynamics::FluidProfile fp(*p);

        REQUIRE(fp.lte_result() != nullptr);
        const auto& res = *fp.lte_result();
        REQUIRE(res.status == Hydrodynamics::LTEStatus::Converged);
        REQUIRE(fp.vw() == res.vw);
        REQUIRE(res.vw == Approx(ref.vw).margin(1e-3));
        REQUIRE(fp.mode() == ref.mode);
        REQUIRE(res.mode == ref.mode);
        REQUIRE(res.vw < res.vJ);
        REQUIRE(fp.params() == p.get());
        REQUIRE_FALSE(fp.xi_vals().empty());

        // The LTE condition holds at the solution, to the precision of the inner
        // T-/TN shooting in FluidProfile: Delta(vw) is piecewise smooth with
        // jumps of O(1e-5), so the root can sit on one of them.
        REQUIRE(std::abs(Hydrodynamics::lte_entropy_residual(fp.wall_state())) < 1e-4);

        // lengths not supplied to PTParams are estimated from the solved vw
        REQUIRE(p->Rs(fp.vw()) == Approx(PhaseTransition::Rs_approx(res.vw, p->beta())).epsilon(1e-14));
    }
}

TEST_CASE("FluidProfile(params) solves the LTE wall velocity (bag/mu-nu template model)", "[lte]") {
    logging::ScopedLevel quiet(logging::Level::Error);

    SECTION("bag (c_s^2 = c_b^2 = 1/3) reproduces the reference values") {
        for (const auto& ref : bag_refs) {
            INFO("alN=" << ref.alN << ", psiN=" << ref.psiN);
            const auto p = bag_params(ref.alN, ref.psiN);
            const Hydrodynamics::FluidProfile fp(p);

            REQUIRE(fp.lte_result()->status == Hydrodynamics::LTEStatus::Converged);
            REQUIRE(fp.vw() == Approx(ref.vw).margin(1e-3));
            REQUIRE(fp.mode() == ref.mode);
            REQUIRE(std::abs(Hydrodynamics::lte_entropy_residual(fp.wall_state())) < 1e-4);
        }
    }

    SECTION("mu-nu (c_b^2 != 1/3) reproduces the reference values") {
        struct MunuRef { double cs2, cb2, alN, psiN, vw; };
        for (const auto& ref : {MunuRef{1.0 / 3.0, 0.30, 0.05, 0.9, 0.60755307},
                                MunuRef{0.32, 0.30, 0.06, 0.9, 0.65362272}}) {
            INFO("cs2=" << ref.cs2 << ", cb2=" << ref.cb2 << ", alN=" << ref.alN);
            const auto p = bag_params(ref.alN, ref.psiN, ref.cs2, ref.cb2);
            const Hydrodynamics::FluidProfile fp(p);

            REQUIRE(fp.lte_result()->status == Hydrodynamics::LTEStatus::Converged);
            REQUIRE(fp.vw() == Approx(ref.vw).margin(1e-3));
        }
    }

    SECTION("bag and Veff descriptions of the same EoS agree") {
        const auto ref = bag_refs[1];
        const Hydrodynamics::FluidProfile fp_bag(bag_params(ref.alN, ref.psiN));
        const Hydrodynamics::FluidProfile fp_veff(*template_params(ref.alN, ref.psiN));
        REQUIRE(fp_bag.vw() == Approx(fp_veff.vw()).margin(1e-3));
    }
}

TEST_CASE("LTE options and given-vw consistency", "[lte]") {
    logging::ScopedLevel quiet(logging::Level::Error);

    const auto p = template_params(0.05, 0.9);
    const Hydrodynamics::FluidProfile fp(*p);

    SECTION("explicit default options give the identical result") {
        const Hydrodynamics::FluidProfile fp_opts(*p, Hydrodynamics::LTEOptions{});
        REQUIRE(fp_opts.vw() == fp.vw());
    }

    SECTION("a profile built for the solved vw has the same wall state") {
        const Hydrodynamics::FluidProfile fp_given(*p, fp.vw());
        REQUIRE(fp_given.lte_result() == nullptr);
        REQUIRE(fp_given.wall_state().TmTN == Approx(fp.wall_state().TmTN).epsilon(1e-12));
        REQUIRE(fp_given.wall_state().TpTN == Approx(fp.wall_state().TpTN).epsilon(1e-12));
        REQUIRE(fp_given.v_vals().size() == fp.v_vals().size());
    }

    SECTION("the GW spectrum resolves the length scales with the solved vw") {
        const auto kRs_vals = logspace(-1.0, 1.0, 5);
        const auto Rs = p->Rs(fp.vw());
        const auto gw = Spectrum::GWSpec(kRs_vals, fp, 10.0 * Rs);
        REQUIRE(gw.dtau() == Approx(10.0 * Rs).epsilon(1e-12));
    }
}

TEST_CASE("LTE wall velocity classifies runaway and non-expanding walls", "[lte]") {
    logging::ScopedLevel quiet(logging::Level::Error);

    auto expect_status = [](const PhaseTransition::PTParams& p, Hydrodynamics::LTEStatus status) {
        // the constructor throws, carrying the result ...
        try {
            const Hydrodynamics::FluidProfile fp(p);
            FAIL("expected Hydrodynamics::LTEError");
        } catch (const Hydrodynamics::LTEError& e) {
            REQUIRE(e.result().status == status);
            REQUIRE_FALSE(e.result().vw_scan.empty());
        }
        // ... while the diagnostic wrapper reports it
        REQUIRE(Hydrodynamics::LTEWallSolver(p).solve().status == status);
    };

    SECTION("alN below alpha_min = (1 - psiN)/3: no expansion") {
        expect_status(*template_params(0.02, 0.9), Hydrodynamics::LTEStatus::NoExpansion);
        expect_status(bag_params(0.02, 0.9), Hydrodynamics::LTEStatus::NoExpansion);
    }

    SECTION("alN above alpha_max^hyb: runaway") {
        // reference code: alN_max^hyb(psiN=0.9) = 0.123
        expect_status(*template_params(0.3, 0.9), Hydrodynamics::LTEStatus::Runaway);
        expect_status(bag_params(0.3, 0.9), Hydrodynamics::LTEStatus::Runaway);
    }

    SECTION("bag with psiN = 1 has no LTE obstruction: runaway") {
        expect_status(bag_params(0.05, 1.0), Hydrodynamics::LTEStatus::Runaway);
    }
}

TEST_CASE("LTEWallSolver diagnostic wrapper", "[lte]") {
    logging::ScopedLevel quiet(logging::Level::Error);

    const auto ref = bag_refs[0];
    const auto p = template_params(ref.alN, ref.psiN);
    const Hydrodynamics::LTEWallSolver lte(*p);
    const auto res = lte.solve();

    REQUIRE(res.status == Hydrodynamics::LTEStatus::Converged);
    REQUIRE(res.vw == Approx(ref.vw).margin(1e-3));
    REQUIRE(lte.jouguet_velocity() == Approx(res.vJ));
    REQUIRE(std::abs(lte.entropy_residual(res.vw)) < 1e-4);
    REQUIRE(lte.entropy_residual(0.3) > 0.0);  // driving wins well below the root
    REQUIRE(lte.entropy_residual(0.7) < 0.0);  // obstruction wins just below vJ
}
