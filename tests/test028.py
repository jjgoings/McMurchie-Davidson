import numpy as np
from mmd.molecule import Molecule
from mmd.addons.ci import CI

def test_fci_two_electrons():
    hydrogen = """
    0 1
    H 0.0 0.0 0.0
    H 0.0 0.0 0.74
    """
    mol = Molecule(geometry=hydrogen,basis='3-21G')
    mol.RHF()

    # with only two electrons, singles and doubles are all there is
    CI(mol).CISD()
    CI(mol).FCI()
    assert np.isclose(mol.ecisd,mol.efci,rtol=0,atol=1e-10)
