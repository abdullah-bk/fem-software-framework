#pragma once

#include <vector>
#include <array>
#include <cmath>
#include <stdexcept>

namespace fem {

struct GaussPoint2D {
    double xi;
    double eta;
    double weight;
};

// 2x2 Gauss Quadrature rule on reference domain [-1, 1] x [-1, 1]
inline const std::array<GaussPoint2D, 4>& get_gauss_quadrature_2x2() {
    static const double g = 1.0 / std::sqrt(3.0);
    static const std::array<GaussPoint2D, 4> gp = {{
        {-g, -g, 1.0},
        { g, -g, 1.0},
        { g,  g, 1.0},
        {-g,  g, 1.0}
    }};
    return gp;
}

// Shape functions for 4-node quad: N1(-1,-1), N2(1,-1), N3(1,1), N4(-1,1)
inline std::array<double, 4> shape_functions(double xi, double eta) {
    return {
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta)
    };
}

// Natural derivatives of shape functions: dN_dxi (row 0), dN_deta (row 1)
inline std::array<std::array<double, 4>, 2> shape_function_derivatives(double xi, double eta) {
    std::array<std::array<double, 4>, 2> dN;
    // dN/dxi
    dN[0][0] = -0.25 * (1.0 - eta);
    dN[0][1] =  0.25 * (1.0 - eta);
    dN[0][2] =  0.25 * (1.0 + eta);
    dN[0][3] = -0.25 * (1.0 + eta);

    // dN/deta
    dN[1][0] = -0.25 * (1.0 - xi);
    dN[1][1] = -0.25 * (1.0 + xi);
    dN[1][2] =  0.25 * (1.0 + xi);
    dN[1][3] =  0.25 * (1.0 - xi);

    return dN;
}

// Computes 2D Neo-Hookean PK2 stress (S11, S22, S12) and 3x3 plane stress/strain tangent modulus
inline void compute_neo_hookean_pk2(
    double F11, double F12, double F21, double F22,
    double mu, double lambda,
    double S[3], double C_tan[3][3])
{
    double J = F11 * F22 - F12 * F21;
    if (J <= 0.0) {
        throw std::runtime_error("Element inverted: Non-positive Jacobian determinant det(F) <= 0");
    }

    double C11 = F11 * F11 + F21 * F21;
    double C12 = F11 * F12 + F21 * F22;
    double C22 = F12 * F12 + F22 * F22;

    double detC = J * J;
    double invC11 =  C22 / detC;
    double invC12 = -C12 / detC;
    double invC22 =  C11 / detC;

    double lnJ = std::log(J);

    S[0] = mu * (1.0 - invC11) + lambda * lnJ * invC11;
    S[1] = mu * (1.0 - invC22) + lambda * lnJ * invC22;
    S[2] = mu * (0.0 - invC12) + lambda * lnJ * invC12;

    double coeff2 = mu - lambda * lnJ;

    C_tan[0][0] = lambda * invC11 * invC11 + 2.0 * coeff2 * (invC11 * invC11);
    C_tan[1][1] = lambda * invC22 * invC22 + 2.0 * coeff2 * (invC22 * invC22);
    C_tan[0][1] = lambda * invC11 * invC22 + 2.0 * coeff2 * (invC12 * invC12);
    C_tan[1][0] = C_tan[0][1];

    C_tan[2][2] = lambda * invC12 * invC12 + coeff2 * (invC11 * invC22 + invC12 * invC12);
    C_tan[0][2] = lambda * invC11 * invC12 + 2.0 * coeff2 * (invC11 * invC12);
    C_tan[2][0] = C_tan[0][2];
    C_tan[1][2] = lambda * invC22 * invC12 + 2.0 * coeff2 * (invC22 * invC12);
    C_tan[2][1] = C_tan[1][2];
}

// Element assembly declaration
void compute_q4_hyperelastic_element(
    const double coords[8],
    const double disp[8],
    double E, double nu, double thickness,
    std::vector<double>& f_int,
    std::vector<double>& k_tan);

} // namespace fem