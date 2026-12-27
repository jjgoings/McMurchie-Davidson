import numpy as np
from mmd.molecule import Molecule

def test_diis_heh():
    # With two basis functions, every DIIS error is a multiple of the same matrix.
    # This used to crash or stop early at about a quarter of these bond lengths.
    for r in np.arange(0.5,3.0,0.05):
        heh = f"""
        1 1
        He 0.0 0.0 0.0
        H  0.0 0.0 {r}
        """
        mol = Molecule(geometry=heh,basis='sto-3g')
        mol.RHF(DIIS=False)
        plain_energy = mol.energy

        mol.RHF()
        assert mol.is_converged
        assert np.isclose(mol.energy,plain_energy,rtol=0,atol=1e-8)
