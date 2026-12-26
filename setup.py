# The package details are in pyproject.toml.
# This file only says how to compile the Cython integrals.
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

my_integrals = [Extension('mmd.integrals.onee',['cython/onee.pyx']),
                Extension('mmd.integrals.twoe',['cython/twoe.pyx']),
                Extension('mmd.integrals.grad',['cython/grad.pyx']),
                Extension('mmd.integrals.fock',['cython/fock.pyx'])]

setup(ext_modules=cythonize(my_integrals,language_level=3),
      include_dirs=[numpy.get_include()])
