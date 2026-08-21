#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace py = pybind11;

// Computes the 4x4 element stiffness matrix for a 2D truss element
std::vector<std::vector<double>> compute_truss_stiffness(
    double x1, double y1, double x2, double y2, double E, double A) {
    
    double dx = x2 - x1;
    double dy = y2 - y1;
    double L = std::sqrt(dx * dx + dy * dy);

    if (L <= 0.0) {
        throw std::invalid_argument("Element length must be greater than zero.");
    }

    double c = dx / L;
    double s = dy / L;
    double k = (E * A) / L;

    // 4x4 Stiffness matrix for a 2D truss
    std::vector<std::vector<double>> Ke = {
        { k * c * c,  k * c * s, -k * c * c, -k * c * s},
        { k * c * s,  k * s * s, -k * c * s, -k * s * s},
        {-k * c * c, -k * c * s,  k * c * c,  k * c * s},
        {-k * c * s, -k * s * s,  k * c * s,  k * s * s}
    };

    return Ke;
}

// Pybind11 module definition
PYBIND11_MODULE(fem_core, m) {
    m.doc() = "C++ Core for FEM calculations";
    m.def("compute_truss_stiffness", &compute_truss_stiffness, 
          "Computes the 2D truss element stiffness matrix",
          py::arg("x1"), py::arg("y1"), py::arg("x2"), py::arg("y2"),
          py::arg("E"), py::arg("A"));
}