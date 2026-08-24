import numpy as np
import matplotlib.pyplot as plt
from fem_software.mesh import QuadMesh2D
from fem_software.solver import NonLinearStaticSolver

def run_cantilever_benchmark():
    # Geometry: Cantilever beam (Length = 1.0 m, Height = 0.1 m)
    Lx = 1.0
    Ly = 0.1
    nx = 30
    ny = 6
    mesh = QuadMesh2D(Lx, Ly, nx, ny)

    # Neo-Hookean material parameters (E = 10 MPa, nu = 0.33)
    E = 1.0e7
    nu = 0.33
    thickness = 0.05

    solver = NonLinearStaticSolver(mesh, E, nu, thickness)

    # Clamped boundary at x = 0
    left_nodes = mesh.get_left_boundary_nodes()
    fixed_dofs = []
    for n in left_nodes:
        fixed_dofs.extend([2 * n, 2 * n + 1])
    fixed_dofs = np.array(fixed_dofs, dtype=int)

    # Downward shear load at free tip (x = Lx)
    F_ext = np.zeros(solver.total_dofs)
    right_nodes = mesh.get_right_boundary_nodes()
    total_tip_force = -600.0  # -600 N downwards
    force_per_node = total_tip_force / len(right_nodes)
    for n in right_nodes:
        F_ext[2 * n + 1] = force_per_node

    # Run non-linear solver with 20 load increments
    u = solver.solve(fixed_dofs, F_ext, num_steps=20, max_iter=30, tol=1e-4)

    # Deformed coordinates
    displaced_nodes = mesh.nodes + u.reshape((-1, 2))
    displacement_magnitude = np.hypot(u[0::2], u[1::2])

    print("\nBenchmark completed successfully!")
    print(f"Maximum Vertical Tip Deflection: {np.min(u[1::2]):.4f} m")

    # Plot initial vs deformed state
    plt.figure(figsize=(10, 4.5))
    for elem in mesh.elements:
        orig = mesh.nodes[elem]
        deformed = displaced_nodes[elem]
        orig_poly = np.vstack([orig, orig[0]])
        def_poly = np.vstack([deformed, deformed[0]])

        plt.plot(orig_poly[:, 0], orig_poly[:, 1], 'k--', alpha=0.25)
        plt.plot(def_poly[:, 0], def_poly[:, 1], 'b-', lw=1.0)

    scatter = plt.scatter(
        displaced_nodes[:, 0], displaced_nodes[:, 1],
        c=displacement_magnitude, cmap='turbo', s=20, zorder=3
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label('Displacement Magnitude |u| [m]')
    plt.title('Non-Linear Hyperelastic Cantilever Beam (Neo-Hookean Large Deflection)')
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.axis('equal')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig('cantilever_hyperelastic_deformation.png', dpi=300)
    print("Plot saved as 'cantilever_hyperelastic_deformation.png'")
    plt.show()

if __name__ == "__main__":
    run_cantilever_benchmark()