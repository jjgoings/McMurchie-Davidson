import pytest
from mmd.molecule import Molecule
from mmd.postscf import PostSCF
from mmd.addons.forces import forces

def test_open_shells_stop():
    # these used to give an energy that was silently wrong
    with pytest.raises(ValueError,match='closed shell'):
        Molecule(geometry='0 3\nO 0.0 0.0 0.0').RHF()
    with pytest.raises(ValueError,match='closed shell'):
        Molecule(geometry='0 2\nH 0.0 0.0 0.0').RHF()
    # OH needs a charge, or it has an odd number of electrons
    with pytest.raises(ValueError,match='closed shell'):
        Molecule(geometry='0 1\nO 0.0 0.0 0.0\nH 0.0 0.0 0.96').RHF()

def test_blank_lines_are_ignored():
    # a line with only spaces used to drop every atom after it
    mol = Molecule(geometry='\n0 1\nHe 0.0 0.0 0.0\n   \nHe 0.0 0.0 2.0\n   ')
    assert len(mol.atoms) == 2

def test_geometry_mistakes():
    with pytest.raises(ValueError,match='charge and multiplicity'):
        Molecule(geometry='He 0.0 0.0 0.0')
    with pytest.raises(ValueError,match='three coordinates'):
        Molecule(geometry='0 1\nHe 0.0 0.0')
    with pytest.raises(ValueError,match="'Zz'"):
        Molecule(geometry='0 1\nZz 0.0 0.0 0.0')
    with pytest.raises(ValueError,match='argon'):
        Molecule(geometry='0 1\nFe 0.0 0.0 0.0')

def test_basis_names():
    helium = '0 1\nhe 0.0 0.0 0.0'   # lower case is fine too
    assert Molecule(geometry=helium,basis='6-31G**').nbasis \
        == Molecule(geometry=helium,basis='6-31gss').nbasis
    with pytest.raises(ValueError,match='sto-3g'):
        Molecule(geometry=helium,basis='sto3g')
    with pytest.raises(ValueError,match="doesn't include Ar"):
        Molecule(geometry='0 1\nAr 0.0 0.0 0.0',basis='dz')
    with pytest.raises(ValueError,match='only goes up to F'):
        Molecule(geometry='0 1\nNe 0.0 0.0 0.0',basis='cc-pvqz')

def test_scf_comes_first():
    mol = Molecule(geometry='0 1\nHe 0.0 0.0 0.0')
    with pytest.raises(RuntimeError,match='mol.RHF()'):
        forces(mol)
    with pytest.raises(RuntimeError,match='mol.RHF()'):
        PostSCF(mol)
    mol.RHF(direct=True)
    with pytest.raises(RuntimeError,match='direct'):
        PostSCF(mol)
