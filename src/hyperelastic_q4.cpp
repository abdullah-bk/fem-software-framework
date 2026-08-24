#include "hyperelastic_q4.hpp"
#include <vector>

namespace fem {

// Computes internal force vector (8x1) and consistent tangent stiffness matrix (8x8)
void compute_q4_hyperelastic_element(
    const double coords[8],       // [X1, Y1, X2, Y2, X3, Y3, X4, Y4]
    const double disp[8],         // [u1, v1, u2, v2, u3, v3, u4, v4]
    double E, double nu, double thickness,
    std::vector<double>& f_int,   // Size 8
    std::vector<double>& k_tan)   // Size 64 (8x8 row-major)
{
    f_int.assign(8, 0.0);
    k_tan.assign(64, 0.0);

    // Lamé parameters
    double lambda = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    double mu = E / (2.0 * (1.0 + nu));

    const auto& quad_points = get_gauss_quadrature_2x2();

    for (const auto& gp : quad_points) {
        auto dN_dxi = shape_function_derivatives(gp.xi, gp.eta);

        // Compute reference Jacobian matrix J0 = [dX/dxi, dY/dxi; dX/deta, dY/deta]
        double J0_11 = 0.0, J0_12 = 0.0, J0_21 = 0.0, J0_22 = 0.0;
        for (int a = 0; a < 4; ++a) {
            double Xa = coords[2 * a];
            double Ya = coords[2 * a + 1];
            J0_11 += dN_dxi[0][a] * Xa;
            J0_12 += dN_dxi[0][a] * Ya;
            J0_21 += dN_dxi[1][a] * Xa;
            J0_22 += dN_dxi[1][a] * Ya;
        }

        double detJ0 = J0_11 * J0_22 - J0_12 * J0_21;
        if (detJ0 <= 0.0) {
            throw std::runtime_error("Mesh distortion error: det(J0) <= 0 in reference geometry.");
        }

        double invJ0_11 =  J0_22 / detJ0;
        double invJ0_12 = -J0_12 / detJ0;
        double invJ0_21 = -J0_21 / detJ0;
        double invJ0_22 =  J0_11 / detJ0;

        // Compute spatial shape function derivatives dN/dX, dN/dY
        double dN_dX[4];
        double dN_dY[4];
        for (int a = 0; a < 4; ++a) {
            dN_dX[a] = invJ0_11 * dN_dxi[0][a] + invJ0_12 * dN_dxi[1][a];
            dN_dY[a] = invJ0_21 * dN_dxi[0][a] + invJ0_22 * dN_dxi[1][a];
        }

        // Deformation gradient F = I + grad(u)
        double F11 = 1.0, F12 = 0.0, F21 = 0.0, F22 = 1.0;
        for (int a = 0; a < 4; ++a) {
            double ua = disp[2 * a];
            double va = disp[2 * a + 1];
            F11 += dN_dX[a] * ua;
            F12 += dN_dY[a] * ua;
            F21 += dN_dX[a] * va;
            F22 += dN_dY[a] * va;
        }

        // Compute PK2 Stress and Tangent Modulus
        double S[3];
        double C_tan[3][3];
        compute_neo_hookean_pk2(F11, F12, F21, F22, mu, lambda, S, C_tan);

        // Build non-linear B-matrix (BL): 3 x 8
        double BL[3][8] = {0};
        for (int a = 0; a < 4; ++a) {
            int col_u = 2 * a;
            int col_v = 2 * a + 1;

            BL[0][col_u] = F11 * dN_dX[a];
            BL[0][col_v] = F21 * dN_dX[a];

            BL[1][col_u] = F12 * dN_dY[a];
            BL[1][col_v] = F22 * dN_dY[a];

            BL[2][col_u] = F11 * dN_dY[a] + F12 * dN_dX[a];
            BL[2][col_v] = F21 * dN_dY[a] + F22 * dN_dX[a];
        }

        double dV = detJ0 * gp.weight * thickness;

        // Assemble Internal Force: f_int += BL^T * S * dV
        for (int i = 0; i < 8; ++i) {
            f_int[i] += (BL[0][i] * S[0] + BL[1][i] * S[1] + BL[2][i] * S[2]) * dV;
        }

        // Material Tangent Stiffness: K_mat += BL^T * C_tan * BL * dV
        double CBL[3][8] = {0};
        for (int alpha = 0; alpha < 3; ++alpha) {
            for (int j = 0; j < 8; ++j) {
                for (int beta = 0; beta < 3; ++beta) {
                    CBL[alpha][j] += C_tan[alpha][beta] * BL[beta][j];
                }
            }
        }

        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                double k_mat_ij = (BL[0][i] * CBL[0][j] + BL[1][i] * CBL[1][j] + BL[2][i] * CBL[2][j]) * dV;
                k_tan[i * 8 + j] += k_mat_ij;
            }
        }

        // Geometric (Initial Stress) Stiffness: K_geo
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                double g_val = (dN_dX[a] * S[0] * dN_dX[b] +
                                dN_dY[a] * S[1] * dN_dY[b] +
                                (dN_dX[a] * dN_dY[b] + dN_dY[a] * dN_dX[b]) * S[2]) * dV;

                k_tan[(2 * a) * 8 + (2 * b)]         += g_val; // u-u
                k_tan[(2 * a + 1) * 8 + (2 * b + 1)] += g_val; // v-v
            }
        }
    }
}

} // namespace fem