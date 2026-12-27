import numpy as np
import scipy
from numpy.linalg import multi_dot as dot
from mmd.integrals.fock import formPT

class SCF(object):
    """SCF methods and routines for molecule object"""
    def RHF(self,doPrint=True,DIIS=True,direct=False,conver=1e-8,acc2e=1e-12):
        """Routine to compute the RHF energy for a closed shell molecule"""
        if self.nelec % 2 == 1 or self.multiplicity != 1:
            raise ValueError("RHF is only for closed shell molecules, with every electron paired. "
                             f"This one has {self.nelec} electrons and multiplicity {self.multiplicity}. "
                             "Check the first line of your geometry (charge and multiplicity).")
        self.is_converged = False
        self.delta_energy = 1e20
        self.P_RMS        = 1e20
        self.P_old        = np.zeros((self.nbasis,self.nbasis),dtype='complex')
        self.maxiter = 100
        self.direct = direct
        if self.direct:
            self.incFockRst = False # restart; True shuts off incr. fock build
        self.scrTol     = acc2e # integral screening tolerance
        self.build(self.direct) # build integrals

        self.P = self.P_old
        self.F = self.Core.astype('complex')

        if DIIS:
            self.fockSet = []
            self.errorSet = []

        for step in range(self.maxiter):
            if step > 0:
                self.F_old      = self.F
                energy_old = self.energy
                # need old P for incremental Fock build
                self.buildFock()
                # now update old P
                self.P_old      = self.P

                # note that extrapolated Fock cannot be used with incrm. Fock
                # build. We make a copy to get the new density only.
                if DIIS: 
                    F_diis = self.updateDIIS(self.F,self.P)
                    self.FO = np.dot(self.X.T,np.dot(F_diis,self.X)) 
            if not DIIS or step == 0:
                self.orthoFock()

            # We store F as complex for the real-time code, but it's real unless you've
            # added something complex to it. If it's real, make sure the orbitals are
            # too, since degenerate orbitals can otherwise come out as complex mixtures.
            E,self.CO   = scipy.linalg.eigh(np.real_if_close(self.FO))

            C      = np.dot(self.X,self.CO)
            self.C      = np.dot(self.X,self.CO)
            self.MO     = E
            self.P = np.dot(C[:,:self.nocc],np.conjugate(C[:,:self.nocc]).T).astype('complex')
            self.computeEnergy()
    
            if step > 0:
                self.delta_energy = self.energy - energy_old
                self.P_RMS        = np.linalg.norm(self.P - self.P_old)
            FPS = np.dot(self.F,np.dot(self.P,self.S))
            SPF = self.adj(FPS)
            error = np.linalg.norm(FPS - SPF)
            # we're done when the density stops changing AND it commutes with F
            converged = self.P_RMS < conver and error < 100*conver
            if converged or step == (self.maxiter - 1):
                if not converged:
                    print("NOT CONVERGED")
                else:
                    self.is_converged = True
                    FPS = np.dot(self.F,np.dot(self.P,self.S))
                    SPF = self.adj(FPS) 
                    error = FPS - SPF
                    self.computeDipole()
                    if doPrint:
                        print("E(SCF)    = ", "{0:.12f}".format(self.energy.real)+ \
                              " in "+str(step)+" iterations")
                        print("  Convergence:")
                        print("    FPS-SPF  = ", np.linalg.norm(error))
                        print("    RMS(P)   = ", "{0:.2e}".format(self.P_RMS.real))
                        print("    dE(SCF)  = ", "{0:.2e}".format(self.delta_energy.real))
                        print("  Dipole X = ", "{0:.8f}".format(self.mu[0].real))
                        print("  Dipole Y = ", "{0:.8f}".format(self.mu[1].real))
                        print("  Dipole Z = ", "{0:.8f}".format(self.mu[2].real))
                    break

    def buildFock(self):
        """Routine to build the AO basis Fock matrix"""
        if self.direct:
            if self.incFockRst: # restart incremental fock build?
                self.G = formPT(self.P,np.zeros_like(self.P),self.bfs,
                                self.nbasis,self.screen,self.scrTol)
                self.G = 0.5*(self.G + self.G.T) 
                self.F = self.Core.astype('complex') + self.G
            else:
                self.G = formPT(self.P,self.P_old,self.bfs,self.nbasis,
                                self.screen,self.scrTol)
                self.G = 0.5*(self.G + self.G.T) 
                self.F = self.F_old + self.G

        else:
            self.J = np.einsum('pqrs,sr->pq', self.TwoE.astype('complex'),self.P)
            self.K = np.einsum('psqr,sr->pq', self.TwoE.astype('complex'),self.P)
            self.G = 2.*self.J - self.K
            self.F = self.Core.astype('complex') + self.G
    
    def orthoFock(self):
        """Routine to orthogonalize the AO Fock matrix to orthonormal basis"""
        self.FO = np.dot(self.X.T,np.dot(self.F,self.X))
    
    def unOrthoFock(self):
        """Routine to unorthogonalize the orthonormal Fock matrix to AO basis"""
        self.F = np.dot(self.U.T,np.dot(self.FO,self.U))
    
    def orthoDen(self):
        """Routine to orthogonalize the AO Density matrix to orthonormal basis"""
        self.PO = np.dot(self.U,np.dot(self.P,self.U.T))
    
    def unOrthoDen(self):
        """Routine to unorthogonalize the orthonormal Density matrix to AO basis"""
        self.P = np.dot(self.X,np.dot(self.PO,self.X.T))
    
    def computeEnergy(self):
        """Routine to compute the SCF energy"""
        self.el_energy = np.real_if_close(np.einsum('pq,qp',self.Core+self.F,self.P))
        self.energy    = self.el_energy + self.nuc_energy
    
    def computeDipole(self):
        """Routine to compute the SCF dipole moment, in Debye"""
        for i in range(3):
            self.mu[i] = -2*np.trace(np.dot(self.P,self.M[i])).real + sum([atom.charge*(atom.origin[i]-self.center_of_charge[i]) for atom in self.atoms])  
        # to debye
        self.mu *= 2.541765
    
    def check_converged(self):
        """Stops if we don't have a finished SCF to build on"""
        if not self.is_converged:
            raise RuntimeError("You need a converged SCF first. Run mol.RHF() and check that it converged.")
        if self.direct:
            raise RuntimeError("This needs the two electron integrals, and a direct SCF doesn't "
                               "keep them. Run mol.RHF() without direct=True first.")

    def adj(self,x):
        """Returns Hermitian adjoint of a matrix"""
        assert x.shape[0] == x.shape[1]
        return np.conjugate(x).T       
    
    def comm(self,A,B):
        """Returns commutator [A,B]"""
        return np.dot(A,B) - np.dot(B,A)

    def updateFock(self):
        """Rebuilds/updates the Fock matrix if you add external fields, etc."""
        self.unOrthoDen()
        self.buildFock()
        self.orthoFock()

    def updateDIIS(self,F,P):
        FPS =   dot([F,P,self.S])
        SPF =   self.adj(FPS) 
        # error must be in orthonormal basis
        error = dot([self.X,FPS-SPF,self.X]) 
        self.fockSet.append(self.F)
        self.errorSet.append(error) 
        numFock = len(self.fockSet)
        # limit subspace, hardcoded for now
        if numFock > 8:
            del self.fockSet[0] 
            del self.errorSet[0] 
            numFock -= 1
        B = np.zeros((numFock + 1,numFock + 1)) 
        B[-1,:] = B[:,-1] = -1.0
        B[-1,-1] = 0.0
        # B is symmetric
        for i in range(numFock):
            for j in range(i+1):
                B[i,j] = B[j,i] = \
                    np.real(np.trace(np.dot(self.adj(self.errorSet[i]),
                                                     self.errorSet[j])))
        # scale the errors so the small ones aren't lost next to the -1's. This doesn't
        # change the weights.
        largest = B[:-1,:-1].max()
        if largest > 0:
            B[:-1,:-1] /= largest

        residual = np.zeros(numFock + 1)
        residual[-1] = -1.0
        # In a small basis the errors aren't all independent, and B is singular. Least
        # squares still gives good weights, where a linear solve would give nonsense.
        weights = np.linalg.lstsq(B,residual,rcond=None)[0]

        # weights is 1 x numFock + 1, but first numFock values
        # should sum to one if we are doing DIIS correctly
        assert np.isclose(sum(weights[:-1]),1.0)

        F = np.zeros((self.nbasis,self.nbasis),dtype='complex')
        for i, Fock in enumerate(self.fockSet):
            F += weights[i] * Fock

        return F 

