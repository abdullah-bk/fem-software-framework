#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "hyperelastic_q4.hpp"

namespace py = pybind11;

// Existing linear truss function
std::vector<std::vector<double>> compute_truss_stiffness(
    double x1, double y1, double x2, double y2, double E, double A)
{
    double L = std::sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
    double c = (x2 - x1) / L;
    double s = (y2 - y1) / L;
    double k = (E * A) / L;

    return {
        { k * c * c,     k * c * s,    -k * c * c,    -k * c * s },
        { k * c * s,     k * s * s,    -k * c * s,    -k * s * s },
        {-k * c * c,    -k * c * s,     k * c * c,     k * c * s },
        {-k * c * s,    -k * s * s,     k * c * s,     k * s * s }
    };
}

// Wrapper for hyperelastic Q4
std::pair<std::vector<double>, std::vector<double>> compute_hyperelastic_q4(
    const std::vector<double>& coords,
    const std::vector<double>& disp,
    double E, double nu, double thickness)
{
    if (coords.size() != 8 || disp.size() != 8) {
        throw std::invalid_argument("coords and disp must both contain exactly 8 elements.");
    }

    std::vector<double> f_int;
    std::vector<double> k_tan;

    fem::compute_q4_hyperelastic_element(
        coords.data(), disp.data(), E, nu, thickness, f_int, k_tan);

    return {f_int, k_tan};
}

PYBIND11_MODULE(fem_core, m) {
    m.doc() = "High-Performance C++ Computational Mechanics Core";

    m.def("compute_truss_stiffness", &compute_truss_stiffness,
          "Compute linear elastic 2D truss stiffness matrix");

    m.def("compute_hyperelastic_q4", &compute_hyperelastic_q4,
          "Compute Neo-Hookean internal force vector and consistent tangent stiffness for Q4 element",
          py::arg("coords"), py::arg("disp"), py::arg("E"), py::arg("nu"), py::arg("thickness") = 1.0);
}