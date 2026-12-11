""" LCCD for pCCD"""
from fanpy.tools import slater
from fanpy.corrections.lccd.base import BaseLCCD
from fanpy.wfn.cc.apg1ro_d import APG1roD


class APG1roDLCCD(BaseLCCD):
    """ LCCD for the pCCD wavefunction"""
    def __init__(self, wfn, ham, pspace):
        r"""Initialize the LCCD correction instance.
        
        Parameters
        ----------
        wfn : AP1roG
            Wavefunction used to compute the correction (only accepted so far).
        ham : GeneralizedMolecularHamiltonian
            Hamiltonian that defines the system under study.
        pspace : list of int
            Projection space (list of Slater determinants).

        Raises
        ------
        TypeError
            If wavefunction is not an instance (or child) of AP1roG.
        """

        if not isinstance(wfn, APG1roD):
            raise TypeError("The APG1roD class needs to be used with fanpy.wfn.cc.apg1rod class")
        if type(wfn.refwfn) != int:
            raise ValueError("The reference wavefunction needs to be an SD of type int. Not a CI wavefunction")
        self.ref_sd = wfn.refwfn
        super().__init__(wfn, ham, pspace)

    def generate_exops(self):
        r"""Generate the unique double-excitation operators.

        Parameters are indexed by unordered pairs of (occ, virt) spatial
        orbital index pairs {(i,a), (j,b)}, excluding (i,a) == (j,b) (that
        would be the forbidden pair excitation t_ii^aa). This enforces
        t_ij^ab = t_ji^ba automatically by only ever storing one of the two.
        """
        alpha_indices, _ = slater.split_spin(self.ref_sd, self.nspatial)
        occ_alpha_indices = slater.occ_indices(alpha_indices)
        vir_alpha_indices = slater.vir_indices(alpha_indices, self.nspatial)

        occ_virt_pairs = [(i, a) for i in occ_alpha_indices for a in vir_alpha_indices]

        dict_exops_ind = {}
        param_ind = 0
        for idx_p, (i, a) in enumerate(occ_virt_pairs):
            for idx_q in range(idx_p + 1, len(occ_virt_pairs)):
                j, b = occ_virt_pairs[idx_q]
                if j == i:
                    continue
                dict_exops_ind[(i, j, a, b)] = param_ind
                param_ind += 1

        self.dict_exops_ind = dict_exops_ind
        print(self.dict_exops_ind)
        self.dict_ind_exops = {ind: exop for exop, ind in dict_exops_ind.items()}
        self.nparams = len(self.dict_exops_ind)

    def _generate_sub_exops(self, mu):
        r"""Generate the spin sub-excitations of a spatial-orbital excitation
        mu = (i,j,a,b), corresponding to

        .. math::

            \hat E_{ai}\hat E_{bj} = a_a^\dagger a_i\, a_b^\dagger a_j
              + a_a^\dagger a_i\, a_{\bar b}^\dagger a_{\bar j}
              + a_{\bar a}^\dagger a_{\bar i}\, a_b^\dagger a_j
              + a_{\bar a}^\dagger a_{\bar i}\, a_{\bar b}^\dagger a_{\bar j}

        Each sub-excitation (k,l,c,d) stands for a_c^+ a_k a_d^+ a_l.
        Pair-excitation sub-terms are stripped.

        Parameters
        ----------
        mu : 4-tuple of int
            (i, j, a, b) spatial-orbital indices.

        Returns
        -------
        sub_exops : list of 4-tuple of int
            Sub-excitations in spin-orbital indices.
        """
        i, j, a, b = mu
        candidates = [
            (i, j, a, b),
            (i, j + self.nspatial, a, b + self.nspatial),
            (i + self.nspatial, j, a + self.nspatial, b),
            (i + self.nspatial, j + self.nspatial, a + self.nspatial, b + self.nspatial),
        ]
        sub_exops = []
        for k, l, c, d in candidates:
            if k == l + self.nspatial:
                continue
            if l == k + self.nspatial:
                continue
            sub_exops.append((k, l, c, d))
        return sub_exops