from setuptools import setup, Extension
import pybind11

functions_module = Extension(
    name='fem_core',
    sources=['src/fem_core.cpp'],
    include_dirs=[pybind11.get_include()],
    language='c++'
)

setup(
    name='fem_core',
    version='0.1.0',
    description='C++ core for FEM computations',
    ext_modules=[functions_module],
)