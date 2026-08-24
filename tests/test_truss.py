import numpy as np
import pytest
import fem_core

def test_truss_stiffness_symmetry():
    # 2D Truss element: node 1 at (0, 0), node 2 at (1, 1), E=210 GPa, A=0.01 m^2
    K = np.array(fem_core.compute_truss_stiffness(0.0, 0.0, 1.0, 1.0, 210e9, 0.01))
    
    # Check shape
    assert K.shape == (4, 4)
    # Check symmetry: K = K^T
    assert np.allclose(K, K.T)

def test_truss_rigid_body_modes():
    # A free 2D element has 3 rigid body modes (2 translations, 1 rotation)
    # -> 3 zero eigenvalues and 1 non-zero axial mode eigenvalue
    K = np.array(fem_core.compute_truss_stiffness(0.0, 0.0, 2.0, 0.0, 210e9, 0.005))
    eigenvalues = np.linalg.eigvalsh(K)
    
    # Three zero eigenvalues (within numerical tolerance)
    assert np.count_nonzero(np.isclose(eigenvalues, 0.0, atol=1e-5)) == 3
    # Exactly one positive axial stiffness eigenvalue
    assert np.count_nonzero(eigenvalues > 1e-5) == 1