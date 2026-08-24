import numpy as np
import pytest
import fem_core

def test_consistent_tangent_stiffness():
    """
    Verifies that the analytical tangent stiffness K_tan matches
    the finite difference derivative of internal force:
    K_ij ≈ (f_int_i(u + eps*e_j) - f_int_i(u - eps*e_j)) / (2 * eps)
    """
    coords = [0.0, 0.0,  1.0, 0.0,  1.0, 1.0,  0.0, 1.0] # Unit square
    # Apply moderate non-linear stretch and shear
    disp = [0.0, 0.0,  0.1, -0.05,  0.15, 0.2,  -0.05, 0.1]
    E = 1.0e6
    nu = 0.3
    thickness = 1.0
    eps = 1e-7

    f_int, k_tan_flat = fem_core.compute_hyperelastic_q4(coords, disp, E, nu, thickness)
    K_analytic = np.array(k_tan_flat).reshape((8, 8))

    # Numerical tangent via central differences
    K_numeric = np.zeros((8, 8))
    for j in range(8):
        disp_plus = list(disp)
        disp_minus = list(disp)
        disp_plus[j] += eps
        disp_minus[j] -= eps

        f_plus, _ = fem_core.compute_hyperelastic_q4(coords, disp_plus, E, nu, thickness)
        f_minus, _ = fem_core.compute_hyperelastic_q4(coords, disp_minus, E, nu, thickness)

        K_numeric[:, j] = (np.array(f_plus) - np.array(f_minus)) / (2.0 * eps)

    # Check symmetry
    assert np.allclose(K_analytic, K_analytic.T, rtol=1e-5, atol=1e-5)
    # Check analytical matches numerical tangent
    assert np.allclose(K_analytic, K_numeric, rtol=1e-5, atol=1e-5)