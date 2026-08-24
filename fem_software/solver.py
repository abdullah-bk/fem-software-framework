import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import fem_core
from .mesh import QuadMesh2D

class NonLinearStaticSolver:
    def __init__(self, mesh: QuadMesh2D, E: float, nu: float, thickness: float = 1.0):
        self.mesh = mesh
        self.E = E
        self.nu = nu
        self.thickness = thickness
        self.total_dofs = 2 * mesh.num_nodes

    def assemble_system(self, u: np.ndarray):
        rows = []
        cols = []
        data = []
        F_int = np.zeros(self.total_dofs)

        for elem in self.mesh.elements:
            elem_dofs = []
            for n in elem:
                elem_dofs.extend([2 * n, 2 * n + 1])

            elem_coords = self.mesh.nodes[elem].flatten().tolist()
            elem_u = u[elem_dofs].tolist()

            f_elem, k_elem = fem_core.compute_hyperelastic_q4(
                elem_coords, elem_u, self.E, self.nu, self.thickness
            )

            F_int[elem_dofs] += f_elem

            k_mat = np.array(k_elem).reshape((8, 8))
            for i in range(8):
                for j in range(8):
                    rows.append(elem_dofs[i])
                    cols.append(elem_dofs[j])
                    data.append(k_mat[i, j])

        K_tan = sp.coo_matrix((data, (rows, cols)), shape=(self.total_dofs, self.total_dofs)).tocsr()
        return F_int, K_tan

    def solve(self, fixed_dofs: np.ndarray, F_ext_total: np.ndarray, 
              num_steps: int = 20, max_iter: int = 30, tol: float = 1e-4):
        """
        Incremental Newton-Raphson solver with backtracking line search to handle large deformations safely.
        """
        u = np.zeros(self.total_dofs)
        free_dofs = np.setdiff1d(np.arange(self.total_dofs), fixed_dofs)

        print(f"\n--- Starting Non-Linear Solver ({num_steps} Increments) ---")

        for step in range(1, num_steps + 1):
            load_factor = step / num_steps
            F_ext = load_factor * F_ext_total
            print(f"\n[Load Step {step:02d}/{num_steps:02d}] Load Factor: {load_factor:.2f}")

            for iteration in range(1, max_iter + 1):
                try:
                    F_int, K_tan = self.assemble_system(u)
                except RuntimeError:
                    raise RuntimeError(f"Element inverted during assembly at step {step}, iteration {iteration}")

                residual = F_ext - F_int
                res_norm = np.linalg.norm(residual[free_dofs])

                if res_norm < tol:
                    print(f"  Iter {iteration:02d}: Converged | Res Norm = {res_norm:.3e}")
                    break

                # Linearized tangent solve
                K_free = K_tan[free_dofs, :][:, free_dofs]
                res_free = residual[free_dofs]
                delta_u_free = spla.spsolve(K_free, res_free)

                # Backtracking line search to guarantee valid deformation gradient det(F) > 0
                alpha = 1.0
                min_alpha = 1e-3
                step_accepted = False

                while alpha >= min_alpha:
                    u_trial = u.copy()
                    u_trial[free_dofs] += alpha * delta_u_free
                    try:
                        F_int_trial, _ = self.assemble_system(u_trial)
                        res_trial_norm = np.linalg.norm((F_ext - F_int_trial)[free_dofs])
                        
                        # Accept step if residual decreases or is reasonable
                        if res_trial_norm < res_norm or alpha < 0.2:
                            u = u_trial
                            step_accepted = True
                            break
                    except RuntimeError:
                        # Element inverted, decrease step size
                        pass
                    alpha *= 0.5

                if not step_accepted:
                    raise RuntimeError(f"Line search failed at Step {step}, Iteration {iteration}. Try increasing num_steps.")

                print(f"  Iter {iteration:02d}: Res Norm = {res_norm:.3e} (alpha = {alpha:.3f})")
            else:
                raise RuntimeError(f"Failed to reach tolerance within {max_iter} iterations.")

        return u