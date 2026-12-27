import numpy as np
import scipy
from itertools import product
from scipy.linalg import sqrtm

class PostSCF(object):
    """Class for post-scf routines"""
    def __init__(self,mol):
        self.mol = mol
        self.mol.check_converged()
        self.ao2mo()

    def ao2mo(self):
        """Routine to convert AO integrals to MO integrals"""
        
        C = self.mol.C
        if np.iscomplexobj(C):
            raise ValueError("MP2 and the other methods here assume real orbitals, but these are complex.")

        #2-electron integrals to molecular basis
        self.mol.single_bar = np.einsum('pQRS,pP->PQRS', np.einsum('pqRS,qQ->pQRS', np.einsum('pqrS,rR->pqRS', np.einsum('pqrs,sS->pqrS',  
                                         self.mol.TwoE, C, optimize=True), C, optimize=True), C, optimize=True), C, optimize=True)

        #spin orbital occupation and block for kron
        self.mol.norb = self.mol.nbasis * 2
        spin = np.eye(2)
        
        #double bar intergrals in physicist notation
        spin_block = np.kron(np.kron(self.mol.single_bar, spin).transpose(), spin).real
        self.mol.double_bar = spin_block.transpose(0,2,1,3) - spin_block.transpose(0,2,3,1)

        # create Hp, the spin basis one electron operator 
        self.mol.Hp = np.kron(np.einsum('uj,vi,uv', C, C, self.mol.Core).real,spin)

        # create fs, the spin basis fock matrix eigenvalues 
        self.mol.fs = np.kron(np.diag(self.mol.MO),spin)

    
    def MP2(self,spin_orbital=False):
        """Routine to compute MP2 energy from RHF reference"""
        if spin_orbital:
            # Use spin orbitals from RHF reference
            EMP2 = 0.0
            occupied = range(self.mol.nelec)
            virtual  = range(self.mol.nelec,self.mol.norb)
            for i,j,a,b in product(occupied,occupied,virtual,virtual):
                denom = self.mol.fs[i,i] + self.mol.fs[j,j] \
                      - self.mol.fs[a,a] - self.mol.fs[b,b]
                numer = self.mol.double_bar[i,j,a,b]**2 
                EMP2 += numer/denom

            self.mol.emp2 = 0.25*EMP2 + self.mol.energy   
        else:
            # Use spatial orbitals from RHF reference
            EMP2 = 0.0
            occupied = range(self.mol.nocc)
            virtual  = range(self.mol.nocc,self.mol.nbasis)
            for i,j,a,b in product(occupied,occupied,virtual,virtual):
                denom = self.mol.MO[i] + self.mol.MO[j] \
                      - self.mol.MO[a] - self.mol.MO[b]
                numer = self.mol.single_bar[i,a,j,b] \
                      * (2.0*self.mol.single_bar[i,a,j,b] 
                        - self.mol.single_bar[i,b,j,a])
                EMP2 += numer/denom
            self.mol.emp2 = EMP2 + self.mol.energy   

        print('E(MP2) = ', self.mol.emp2.real)

    def CIS_matrix(self):
        """  Returns the CIS Hamiltonian, relative to the RHF energy """

        nOcc = self.mol.nelec
        nVir = self.mol.norb - self.mol.nelec
        nOV = nOcc * nVir 
        occ = slice(nOcc)
        vir = slice(nOcc,self.mol.norb)

        A  = np.einsum('ab,ij->iajb',np.diag(np.diag(self.mol.fs)[vir]),np.diag(np.ones(nOcc))) # + e_a
        A -= np.einsum('ij,ab->iajb',np.diag(np.diag(self.mol.fs)[occ]),np.diag(np.ones(nVir))) # - e_i
        A += np.einsum('ajib->iajb',self.mol.double_bar[vir,occ,occ,vir]) # + <aj||ib>

        return A.reshape(nOV,nOV)

    def CIS(self):
        """  Routine to compute CIS from RHF reference """

        nOcc = self.mol.nelec
        nVir = self.mol.norb - self.mol.nelec
        nOV = nOcc * nVir 
        occ = slice(nOcc)
        vir = slice(nOcc,self.mol.norb)
 
        if nOV > 5000:
            raise ValueError(f"CIS would need {nOV} determinants, and MMD stops at 5000. "
                             "Try a smaller molecule or basis set.")

        A = self.CIS_matrix()

        print("Diagonalizing Hamiltonian...")
        transition_energies, transition_densities = scipy.linalg.eigh(A)

        # MO tx dipole integrals
        spin = np.eye(2)
        mo_basis_dipoles = np.kron(np.einsum('uj,vi,...uv', \
                self.mol.C, self.mol.C, \
                self.mol.M).real,spin)
     
        oscillator_strengths = np.zeros_like(transition_energies) 
        for state in range(len(transition_energies)):
            transition_density = transition_densities[:,state]
            transition_dipoles = np.einsum('ia,pia->p', \
                transition_density.reshape(nOcc,nVir), \
                mo_basis_dipoles[:,occ,vir])
            sum_sq_td = np.einsum('p,p',transition_dipoles,transition_dipoles)
            oscillator_strengths[state] = (2/3)*transition_energies[state]*sum_sq_td
 

        # represent as energy differences / excitation energies
        transition_energies *= 27.211399 # to eV

        self.mol.cis_omega = transition_energies
        self.mol.cis_oscil = oscillator_strengths
        
        print("\nConfiguration Interaction Singles (CIS)")
        print("------------------------------")
        print("# Determinants: ",len(A))
        print("nOcc * nVirt:   ",nOV)
        for state in range(min(len(A),30)):
            print("CIS state %2s (eV): %12.4f (f=%6.4f)" % (state+1,self.mol.cis_omega[state],self.mol.cis_oscil[state]))


    def TDHF(self,alg='hermitian'):
        """  Routine to compute TDHF from RHF reference
    
             alg: 'hermitian' (does the Hermitian reduced variant, sqrt(A-B).(A+B).sqrt(A-B))
                  'reduced' (does the non-Hermitian reduced variant, (A-B).(A+B))
                  'full' (does the non-Hermitian [[A,B],[-B.T,-A.T]]')

        """

        nOcc = self.mol.nelec
        nVir = self.mol.norb - self.mol.nelec
        nOV = nOcc * nVir 
        occ = slice(nOcc)
        vir = slice(nOcc,self.mol.norb)

        # form full A and B matrices
        A  = np.einsum('ab,ij->iajb',np.diag(np.diag(self.mol.fs)[vir]),np.diag(np.ones(nOcc))) # + e_a 
        A -= np.einsum('ij,ab->iajb',np.diag(np.diag(self.mol.fs)[occ]),np.diag(np.ones(nVir))) # - e_i
        A += np.einsum('ajib->iajb',self.mol.double_bar[vir,occ,occ,vir]) # + <aj||ib>

        B  = np.einsum('abij->iajb',self.mol.double_bar[vir,vir,occ,occ]) # + <ab||ij>

        A = A.reshape(nOV,nOV)
        B = B.reshape(nOV,nOV)

        # doing Hermitian variant
        if alg == 'hermitian':
            sqrt_term = sqrtm(A-B) 
            H = np.dot(sqrt_term,np.dot(A+B,sqrt_term))
            transition_energies,transition_densities = scipy.linalg.eigh(H)
            transition_energies = np.sqrt(transition_energies)

        elif alg == 'reduced':
            H = np.dot(A-B,A+B)
            transition_energies,transition_densities = np.linalg.eig(H)
            transition_energies = np.sqrt(transition_energies)
            idx = transition_energies.argsort()
            transition_energies = transition_energies[idx].real

        elif alg == 'full':
            H = np.block([[A,B],[-B.T,-A.T]])
            transition_energies,transition_densities = np.linalg.eig(H)
            idx = transition_energies.argsort()
            transition_energies = transition_energies[idx].real
            # take positive eigenvalues
            transition_energies = transition_energies[nOV:]

        transition_energies *= 27.211399 # to eV
        self.mol.tdhf_omega = transition_energies
        
        print("\nTime-dependent Hartree-Fock (TDHF)")
        print("------------------------------")
        print("Algorithm:        ",alg)
        print("Matrix shape:     ",len(H))
        print("2 * nOcc * nVirt: ",2*nOV)
        for state in range(min(len(A),10)):
            print("TDHF state %2s (eV): %12.4f" % (state+1,self.mol.tdhf_omega[state]))
