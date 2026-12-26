import numpy as np
from mmd.molecule import Molecule
from mmd.postscf import PostSCF
from mmd.addons.realtime import RealTime
from mmd.addons.spectrum import genSpectra

hydrogen = """
0 1
H 0.0 0.0 0.0
H 0.0 0.0 0.74
"""

def test_realtime_spectrum_matches_tdhf():
    mol = Molecule(geometry=hydrogen,basis='3-21G')
    mol.RHF()

    # the first four TDHF states are a triplet, then the bright singlet
    PostSCF(mol).TDHF()
    bright = mol.tdhf_omega[3]

    # kick the electrons along the bond and see what frequency they respond at
    kick = lambda t: np.exp(-50*(t**2))
    rt = RealTime(mol,numsteps=1000,stepsize=0.05,field=0.0001,pulse=kick)
    rt.Magnus2(direction='z')
    frequency, spectra = genSpectra(rt.time,rt.dipole,np.asarray(rt.shape)*rt.field)
    peak = 27.2114*frequency[np.argmax(np.abs(spectra))]

    # both in eV
    assert np.isclose(peak,bright,atol=0.05)
