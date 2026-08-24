from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "fem_core",
        [
            "src/bindings.cpp",
            "src/hyperelastic_q4.cpp",
        ],
        include_dirs=["src"],
        cxx_std=17,
    ),
]

setup(
    name="fem_software_framework",
    version="0.1.0",
    author="Abdullah Ali",
    description="High-Performance Non-Linear FEM Core and Orchestration Layer",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)