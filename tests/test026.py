import numpy as np
import pytest
from mmd.molecule import Molecule
from mmd.postscf import PostSCF

water = """
0 1
O    0.000000      -0.075791844    0.000000
H    0.866811829    0.601435779    0.000000
H   -0.866811829    0.601435779    0.000000
"""

class InMagneticField(Molecule):
    """This is one way to add your own term to the Hamiltonian. A weak magnetic field
       along z adds (B/2) Lz, where Lz = -i (x d/dy - y d/dx). It's imaginary.
    """
    def __init__(self,B):
        self.B = B
        super().__init__(geometry=water,basis='sto-3g')

    def one_electron_integrals(self):
        super().one_electron_integrals()
        self.Core = self.Core - 0.5j*self.B*self.L[2]

def test_magnetic_field():
    energy = {}
    for B in (0.0, 0.05, -0.05, 0.1):
        mol = InMagneticField(B)
        mol.RHF()
        energy[B] = mol.energy.real - mol.nuc_energy

    # flipping the field shouldn't change the energy, and doubling a weak
    # field should give four times the response
    assert np.isclose(energy[0.05],energy[-0.05],rtol=0,atol=1e-10)
    small = energy[0.05] - energy[0.0]
    large = energy[0.1] - energy[0.0]
    assert np.isclose(large/small,4.0,atol=0.01)

    # MP2 and friends are only written for real orbitals
    with pytest.raises(ValueError,match='real orbitals'):
        PostSCF(mol)
