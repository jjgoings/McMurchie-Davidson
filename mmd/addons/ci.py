import numpy as np
import scipy
from itertools import combinations
from mmd.postscf import PostSCF
from mmd.addons.slater import common_index, get_excitation
from mmd.addons.davidson import davidson

class CI(PostSCF):
    """Configuration interaction using determinants and the Slater-Condon rules.
       It starts from the same MO integrals as the methods in PostSCF.
    """

    def occupied2determinant(self,occupied):
        ''' From list of occupied orbitals, return determinant as an integer. The
            bits of the integer that are 1 are the occupied orbitals, for example 
            orbitals 0, 1 and 3 are 0b1011, which is 11.
        '''
        return np.array([sum(2**i for i in occupied)])

    def hamiltonian_matrix_element(self,det1,det2,Nint):
        """ return general Hamiltonian matrix element <det1|H|det2> """

        exc, degree, phase = get_excitation(det1,det2,Nint)

        if degree > 2:
            return 0

        elif degree == 2:
            # sign * <hole1,hole2||particle1,particle2>
            return phase * self.mol.double_bar[exc[1,0], exc[2,0], exc[1,1], exc[2,1]]

        elif degree == 1:
            m = exc[1,0]
            p = exc[1,1]
            common = common_index(det1,det2,Nint)
            tmp = self.mol.Hp[m,p]
            for n in common:
                tmp += self.mol.double_bar[m, n, p, n]
            return phase * tmp

        elif degree == 0:
            # kind of lazy to use common_index...
            common = common_index(det1,det2,Nint)
            tmp = 0.0
            for m in common:
                tmp += self.mol.Hp[m, m]
                for n in common:
                    tmp += 0.5*self.mol.double_bar[m,n,m,n]
            return phase * tmp

    def build_full_hamiltonian(self,det_list):
        ''' Given a list of determinants, construct the full Hamiltonian matrix '''

        Nint = int(np.floor(self.mol.norb/64) + 1)
        H = np.zeros((len(det_list),len(det_list)))

        print("Building Hamiltonian...")
        for idx,det1 in enumerate(det_list):
            for jdx,det2 in enumerate(det_list[:(idx+1)]):
               value = self.hamiltonian_matrix_element(det1,det2,Nint)
               H[idx,jdx] = value
               H[jdx,idx] = value

        return H

    def residues(self,determinant):
        ''' Returns list of residues, which is all possible ways to remove two
            electrons from a given determinant with number of orbitals nOrb
        '''
        nOrb = self.mol.norb
        residue_list = []
        nonzero = bin(determinant).count('1')
        for i in range(nOrb):
            mask1 = (1 << i) 
            for j in range(i):
                mask2 = (1 << j) 
                mask = mask1 ^ mask2
                if bin(determinant & ~mask).count('1') == (nonzero - 2):
                    residue_list.append(determinant & ~mask)
        return residue_list
    
    def add_particles(self,residue_list):
        ''' Returns list of determinants, which is all possible ways to add two
            electrons from a given residue_list with number of orbitals nOrb
        '''
        nOrb = self.mol.norb
        determinants = []
        for residue in residue_list:
            determinant = residue
            for i in range(nOrb):
                mask1 = (1 << i)
                if not bool(determinant & mask1):
                    one_particle = determinant | mask1
                    for j in range(i):
                        mask2 = (1 << j)
                        if not bool(one_particle & mask2):
                            two_particle = one_particle | mask2
                            determinants.append(two_particle)
        #return [format(det,'#0'+str(n_orbitals+2)+'b') for det in list(set(determinants))]
        return list(set(determinants))
    
    def single_and_double_determinants(self,determinant):
        return [np.array([i]) for i in self.add_particles(self.residues(determinant))]

    def CISD(self):
        ''' Do CISD from RHF reference '''

        nEle = self.mol.nelec
        reference_determinant = int(2**nEle - 1) # reference determinant, lowest nEle orbitals filled 
        det_list = self.single_and_double_determinants(reference_determinant)

        num_dets = len(det_list) 
        
        if num_dets > 5000:
            raise ValueError(f"CISD would need {num_dets} determinants, and MMD stops at 5000. "
                             "Try a smaller molecule or basis set.")

        H = self.build_full_hamiltonian(det_list)

        print("Diagonalizing Hamiltonian...")
        # (this is quick compared to building H, and it can't miss the ground state)
        E,C = scipy.linalg.eigh(H)
        self.mol.ecisd = E[0] + self.mol.nuc_energy
        
        print("\nConfiguration Interaction Singles and Doubles")
        print("------------------------------")
        print("# Determinants: ",len(det_list))
        print("SCF energy:  %12.8f" % self.mol.energy.real)
        print("CISD corr:   %12.8f" % (self.mol.ecisd - self.mol.energy.real))
        print("CISD energy: %12.8f" % self.mol.ecisd)



    def FCI(self, spin_adapt=True, solver='davidson'):
        """Routine to compute FCI energy from RHF reference"""

        def is_spin_adapted(det, nmo, nocc):
            '''
            get the alpha and beta particle counts from determinant - 
            if no alpha->beta or beta->alpha then determinant is spin-adapted
            '''
            occupations = [(int(bool(det & (1 << 2*i))), int(bool(det & (2 << 2*i)))) for i in range(nmo//2)]
            nalpha, nbeta = [i.count(0) for i in zip(*occupations)]
            
            return nalpha == nbeta 

        nEle = self.mol.nelec
        nOrb = self.mol.norb
        det_list = []
        
        # FIXME: limited to 64 orbitals at the moment 
        for occlist in combinations(range(nOrb), nEle):
            det = self.occupied2determinant(occlist)
            
            if spin_adapt:
                if is_spin_adapted(det[0],nOrb,nEle):
                    det_list.append(det)
            else:
                det_list.append(det)
                
        #check if problem too big
        if len(det_list) > 5000:
            raise ValueError(f"FCI would need {len(det_list)} determinants, and MMD stops at 5000. "
                             "Try a smaller molecule or basis set.")

        H = self.build_full_hamiltonian(det_list)

        print("Diagonalizing Hamiltonian...")

        if solver.lower() == 'davidson':
            E,C = davidson(H,3)
        else:
            E,C = scipy.linalg.eigh(H)
            
        self.mol.efci = E[0] + self.mol.nuc_energy
        
        print("\nFull Configuration Interaction")
        print("------------------------------")
        print("# Determinants: ",len(det_list))
        print("SCF energy: %12.8f" % self.mol.energy.real)
        print("FCI corr:   %12.8f" % (self.mol.efci - self.mol.energy.real))
        print("FCI energy: %12.8f" % self.mol.efci)

    def CIS_matrix(self):
        """ The same matrix as in PostSCF, but built from determinants. This makes
            CI(mol).CIS() a check on the Slater-Condon rules, since it should agree 
            with PostSCF(mol).CIS().
        """
        nOcc = self.mol.nelec

        # FIXME: limited to 64 orbitals at the moment
        det_list = []
        sign = []
        for i in range(nOcc):
            for a in range(nOcc,self.mol.norb):
                # take the electron out of orbital i and put it in orbital a
                occupied = [k for k in range(nOcc) if k != i] + [a]
                det_list.append(self.occupied2determinant(occupied))
                sign.append((-1)**i)

        A = self.build_full_hamiltonian(det_list)
        # subtract reference to get true "A" matrix
        A += np.eye(len(A))*(self.mol.nuc_energy - self.mol.energy)

        # The determinants keep their orbitals in order, so they can differ by a sign
        # from the i->a excitations in PostSCF. The energies don't depend on the sign, 
        # but the oscillator strengths do. (Peter Borthwick worked this out in #25.)
        return A * np.outer(sign,sign)
