# McMurchie-Davidson

This contains some simple routines to compute the one and two electron integrals
necessary for Hartree-Fock calculations using the McMurchie-Davidson algorithm.
The Hartree-Fock code can only handle closed shell molecules. It's not fast, but
it should be readable.

The integrals follow [this write-up](https://joshuagoings.com/2017/04/28/integrals/),
which goes through the equations and the code side by side.

This is educational code and is lightly maintained.

## Installation

You'll need Python 3.10 or newer and a C compiler. On a Mac, `xcode-select --install`
gets you the compiler. On Windows, install the
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
and pick "Desktop development with C++".

```
git clone https://github.com/jjgoings/McMurchie-Davidson.git
cd McMurchie-Davidson
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The last step takes about a minute, since it has to compile the integrals. The
two lines before it keep everything in this folder, separate from the rest of your
Python. In a new terminal, run the `source` line again before using the code. (On Windows,
use `python` instead of `python3`, and `.venv\Scripts\activate` instead of the `source`
line.)

To check that it worked, run

```
python sample-input.py
```

which does Hartree-Fock and MP2 on water in an STO-3G basis. You should get

```
E(SCF)    =  -74.942079898555 in 10 iterations
  Convergence:
    FPS-SPF  =  6.010661543009545e-11
    RMS(P)   =  1.54e-10
    dE(SCF)  =  7.90e-08
  Dipole X =  0.00000000
  Dipole Y =  1.53400920
  Dipole Z =  0.00000000
E(MP2) =  -74.99122954332044
```

(The last few digits may differ a little on your computer.)

## Running your own molecule

Save this as `water.py` and run it with `python water.py`:

```python
from mmd.molecule import Molecule

water = """
0 1
O    0.000000      -0.075791844    0.000000
H    0.866811829    0.601435779    0.000000
H   -0.866811829    0.601435779    0.000000
"""

# init molecule
mol = Molecule(geometry=water,basis='sto-3g')

# build the integrals and do the SCF
mol.RHF()
```

The first line of the geometry is the charge and multiplicity. Each line after that
is an atom and its Cartesian coordinates in Angstrom.

After the SCF you can look at anything you'd like. For example, `print(mol.S)` prints the
overlap matrix. These are the main ones:

| Name | What it is |
|---|---|
| `mol.S`, `mol.T`, `mol.V` | overlap, kinetic, and nuclear attraction matrices |
| `mol.TwoE` | two electron integrals, `mol.TwoE[p,q,r,s]` is (pq\|rs) |
| `mol.F`, `mol.P` | Fock and density matrices |
| `mol.C`, `mol.MO` | orbital coefficients and energies |
| `mol.energy` | total energy, in hartree |
| `mol.mu` | dipole moment, in Debye |

The density matrix is for one spin, so its trace with the overlap is half the number of
electrons. `mol.F` and `mol.P` print as complex numbers because the real-time code needs
them that way, but for an ordinary SCF the imaginary part is zero.

The SCF starts from the core Hamiltonian, which isn't a great guess, so once in a while it
converges to a solution that isn't the lowest one. For example, N2 at 1.1 Angstrom in
STO-3G gives -106.770 hartree, but `mol.RHF(DIIS=False)` finds -107.497.

The basis sets are in `mmd/basis`. You can use the usual names, like `cc-pvdz` or
`6-31g*`.

## Changing the code

| If you want to change... | look in |
|---|---|
| the SCF | `mmd/scf.py` |
| how molecules and basis sets are read | `mmd/molecule.py` |
| the integrals | `cython/onee.pyx` (one electron) and `cython/twoe.pyx` (two electron) |
| the recursions, `E` and `R` | `cython/util.pxi` |
| MP2, CIS and TDHF | `mmd/postscf.py` |
| forces, real-time dynamics, CISD and FCI | `mmd/addons` (see below) |

Changes to the `.py` files take effect the next time you run. **The files in `cython/`
are compiled, so after changing one you need to run `pip install -e .` again.** If you
forget, MMD will stop and remind you.

For example, `self.Core` in `mmd/molecule.py` is the core Hamiltonian, `self.T + self.V`. To
put the molecule in an electric field along y, change that line to

```python
self.Core = self.T + self.V + 0.01*self.M[1]
```

and the SCF will use it.

There is also a plain Python version of the integrals in `mmd/integrals/reference.py`.
It's the easiest one to read, but it's only used by the tests. Changing it won't change
your SCF.

## Addons

These are things I've explored using the Hartree-Fock code. They're in `mmd/addons`, and
the rest of the code never uses them, so you can ignore that folder until you want it.
Run `mol.RHF()` first, then:

```python
from mmd.addons.forces import forces
from mmd.addons.ci import CI
from mmd.addons.realtime import RealTime

print(forces(mol))    # forces on the nuclei, in hartree/bohr

CI(mol).FCI()         # full CI
CI(mol).CISD()

rt = RealTime(mol)    # real-time TDHF, see examples/real-time.py
```

If you want to add something of your own, this is a good place to put it. Each addon is an
ordinary Python file that takes a molecule and does something with it.

## Examples

The `examples` folder has scripts for CIS and TDHF, full CI, real-time electronic
dynamics, and Born-Oppenheimer molecular dynamics on hydrogen. Some of them make plots,
which need a couple more packages:

```
pip install -e ".[examples]"
```

The `huckel` folder has a separate program for simple Hückel calculations, with its own
README. It also needs `pip install networkx matplotlib`.

## Tests

```
pip install -e ".[test]"
pytest
```

It should take less than a minute, and everything should pass. There is an index of the
tests in `tests/README.md`.
