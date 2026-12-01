#include "hydrograv.hpp"

int main(int argc, char* argv[]) {
    // Create default universe parameters (temperature, Hubble and DoF today and at PT)
    const PhaseTransition::Universe un;

    // define PT parameters
    double alN, beta, vw;
    if (argc == 4) {
        alN = std::stod(argv[1]);
        beta = std::stod(argv[2])*(1e-15);
        vw = std::stod(argv[3]);
    } else { // dlft values
        alN = PhaseTransition::dflt_PTParams::alN_bag;
        beta = PhaseTransition::dflt_PTParams::beta;
        vw = PhaseTransition::dflt_PTParams::vw;
    }

    auto Rs = PhaseTransition::dflt_PTParams::Rs;
    auto Rbar = PhaseTransition::dflt_PTParams::Rbar;
    auto TN = PhaseTransition::dflt_PTParams::TN;
    auto cpsq = PhaseTransition::dflt_PTParams::cpsq;
    auto cmsq = PhaseTransition::dflt_PTParams::cmsq;
    auto nuc_type = PhaseTransition::dflt_PTParams::nuc_type;

    const PhaseTransition::PTParams_Bag params(alN, TN, beta, Rs, Rbar, nuc_type, un, cpsq, cmsq);

    // Momentum values
    const auto kRs_vals = logspace(-1.0, 3.0, 100);

    // Kinetic power spectrum
    Spectrum::PowerSpec Ek = Spectrum::Ekin(kRs_vals, Hydrodynamics::FluidProfile(params, vw));
    Spectrum::PowerSpec Eks = Spectrum::norm_spec(Ek); // Normalised spectrum

    Eks.write("kinetic_spectrum.csv");

    #ifdef ENABLE_MATPLOTLIB
    Eks.plot("kinetic_spectrum.png");
    #endif

    return 0;
}