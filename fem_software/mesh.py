import numpy as np

class QuadMesh2D:
    def __init__(self, Lx: float, Ly: float, nx: int, ny: int):
        """
        Generates a regular structured 2D 4-node quadrilateral mesh.
        """
        self.Lx = Lx
        self.Ly = Ly
        self.nx = nx
        self.ny = ny
        
        x = np.linspace(0, Lx, nx + 1)
        y = linspace_y = np.linspace(0, Ly, ny + 1)
        X, Y = np.meshgrid(x, y)
        
        # Nodes: [num_nodes, 2] -> [X, Y]
        self.nodes = np.column_stack((X.ravel(), Y.ravel()))
        self.num_nodes = len(self.nodes)
        
        # Elements connectivity: [num_elements, 4] with counter-clockwise node ordering
        elements = []
        for j in range(ny):
            for i in range(nx):
                n1 = j * (nx + 1) + i
                n2 = n1 + 1
                n3 = (j + 1) * (nx + 1) + i + 1
                n4 = (j + 1) * (nx + 1) + i
                elements.append([n1, n2, n3, n4])
        self.elements = np.array(elements, dtype=int)
        self.num_elements = len(self.elements)

    def get_left_boundary_nodes(self) -> np.ndarray:
        return np.where(np.isclose(self.nodes[:, 0], 0.0))[0]

    def get_right_boundary_nodes(self) -> np.ndarray:
        return np.where(np.isclose(self.nodes[:, 0], self.Lx))[0]

    def get_top_right_node(self) -> int:
        dists = np.hypot(self.nodes[:, 0] - self.Lx, self.nodes[:, 1] - self.Ly)
        return int(np.argmin(dists))