# LCCD implementation for AP1roG following Boguslawski & Ayers (2015): 10.1021/acs.jctc.5b00776.

import inspect
import numpy as np

from fanpy.wfn.geminal.ap1rog import AP1roG
from fanpy.tools import slater
from scipy.sparse.linalg import LinearOperator, gmres


class LCCD:
    r"""Linearized Coupled Cluster Doubles correction on top of AP1roG.

    .. math::

        \ket{AP1roG-LCCD} = e^{\hat{T}_2} \ket{AP1roG}

    .. math::

        \hat{T}_2 = \sum_{\nu} t_{\nu} \hat{\tau}_{\nu}
                  = \frac{1}{2} \sum_{i,j}^{occ} \sum_{a,b}^{virt}{}'
                    t_{ij}^{ab} \hat{E}_{ai} \hat{E}_{bj},
        \qquad t_{ij}^{ab} = t_{ji}^{ba}, \quad t_{ii}^{aa} = 0

    .. math::

        \hat{E}_{ai} = a_a^{\dagger}a_i + a_{\bar{a}}^{\dagger} a_{\bar{i}}

    Because :math:`\hat E_{ai}` and :math:`\hat E_{bj}` commute,
    :math:`\hat\tau_{(i,j,a,b)} = \hat\tau_{(j,i,b,a)}`. Parameters are therefore
    indexed by unordered pairs {(i,a),(j,b)} with (i,a) != (j,b), each stored once,
    and :math:`\hat\tau_\nu = \hat E_{ai}\hat E_{bj}` enters :math:`\hat T_2` with weight 1.

    Equations (paper eqs. 8, 11-14), with the biorthogonal bra
    :math:`\langle\tilde\mu| = \frac13\langle ij^{ab}| + \frac16\langle ij^{ba}|`:

    .. math::

        B_\mu + \sum_\nu A_{\mu\nu} t_\nu = 0, \quad
        B_\mu = \langle\tilde\mu|H|AP1roG\rangle, \quad
        A_{\mu\nu} = \langle\tilde\mu|[H,\tau_\nu]|AP1roG\rangle

    Attributes
    ----------
    wfn : AP1roG
        Wavefunction used to compute the correction. Currently only AP1roG
    ham : GeneralizedMolecularHamiltonian
        Hamiltonian used to compute the correction
    pspace : list of int
        Projection space (list of Slater determinants). Must contain every
        determinant with nonzero overlap with the AP1roG wavefunction.
    ref_sd : int
        Reference Slater determinant of the wfn instance
    nspatial : int
        Number of spatial orbitals
    nspin : int
        Number of spin orbitals (alpha and beta)
    a_matrix : np.ndarray
        Matrix A (nparams x nparams)
    b_vector : np.ndarray
        Vector B (nparams,)
    overlap_matrix : np.ndarray
        <~mu|tau_nu|Phi0> (should be the identity)
    amplitudes : np.ndarray
        Solved amplitudes t_nu
    dict_exops_ind : dictionary of 4-tuple of int to int
        Unique excitation operators (i,j,a,b) (spatial-orbital indices)
        mapped to parameter index
    dict_ind_exops : dictionary of int to 4-tuple of int
        Inverse of dict_exops_ind
    nparams : int
        Number of independent amplitudes

    Methods
    -------
    __init__(self, wfn, ham, pspace)
    generate_exops(self)
    _generate_sub_exops(self, mu)
    _excite(self, sd, k, l, c, d)
    _bra_dets(self, mu)
    calculate_b(self)
    calculate_a(self)
    compute_correction(self, tol=1e-10, maxiter=500, restart=50)
    test_biorthogonality(self, atol=1e-8)
    """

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
        if not isinstance(wfn, AP1roG):
            raise TypeError("Current LCCD implementation only supports AP1roG.")

        self.wfn = wfn
        self.ham = ham
        self.pspace = pspace

        self.ref_sd = wfn.ref_sd
        self.nspatial = wfn.nspatial
        self.nspin = wfn.nspin

        self.generate_exops()
        self.calculate_b()
        self.calculate_a()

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
                dict_exops_ind[(i, j, a, b)] = param_ind
                param_ind += 1

        self.dict_exops_ind = dict_exops_ind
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
            if k == l + self.nspatial and c == d + self.nspatial:
                continue
            if l == k + self.nspatial and d == c + self.nspatial:
                continue
            sub_exops.append((k, l, c, d))
        return sub_exops

    @staticmethod
    def _excite(sd, k, l, c, d):
        r"""Apply a_c^+ a_k a_d^+ a_l (rightmost operator first) to a Slater determinant.

        Parameters
        ----------
        sd : int
            Slater determinant (bit p set <=> spin orbital p occupied).
        k, l, c, d : int
            Spin-orbital indices (annihilate l, create d, annihilate k, create c).

        Returns
        -------
        (phase, new_sd) : (int, int) or None
            Phase (+1/-1) and resulting determinant, or None if the excitation vanishes.
        """
        phase = 1
        for orb, annihilate in ((l, True), (d, False), (k, True), (c, False)):
            occupied = (sd >> orb) & 1
            if occupied != annihilate:
                return None
            if bin(sd & ((1 << orb) - 1)).count("1") % 2:
                phase = -phase
            sd ^= 1 << orb
        return phase, sd

    def _bra_dets(self, mu):
        r"""Determinants (with phases and weights) of the biorthogonal bra

        .. math::

            \langle\tilde\mu| = \frac13\langle ij^{ab}| + \frac16\langle ij^{ba}|,
            \qquad \langle ij^{ab}| = \langle\Phi_0|\hat E_{jb}\hat E_{ia}

        Parameters
        ----------
        mu : 4-tuple of int
            (i, j, a, b) spatial-orbital indices.

        Returns
        -------
        bra : dict of int to float
            Slater determinant -> coefficient (phase and weight included).
        """
        i, j, a, b = mu
        bra = {}
        for weight, exop in ((1.0 / 3.0, (i, j, a, b)), (1.0 / 6.0, (i, j, b, a))):
            for sub_exop in self._generate_sub_exops(exop):
                res = self._excite(self.ref_sd, *sub_exop)
                if res is None:
                    continue
                phase, sd = res
                bra[sd] = bra.get(sd, 0.0) + weight * phase
        return {sd: coeff for sd, coeff in bra.items() if abs(coeff) > 1e-12}

    def calculate_b(self):
        r"""Calculate B_mu = <~mu|H|AP1roG> with the biorthogonal bra of eq. 11."""
        b = np.zeros(self.nparams)
        for ind_mu, mu in self.dict_ind_exops.items():
            b_mu = 0.0
            for sd, coeff in self._bra_dets(mu).items():
                b_mu += coeff * self.ham.integrate_sd_wfn(sd, self.wfn)
            b[ind_mu] = b_mu
        self.b_vector = b

    def calculate_a(self):
        r"""Calculate A_mu_nu.

        .. math::

            A_{\mu\nu} = \sum_{m\in S}
                \Big(\sum_{k,l} \langle \tilde\mu | \hat H | \tau_{\nu_l} m\rangle\Big)
                \langle m | AP1roG\rangle - \langle\tilde\mu|\tau_\nu|\Phi_0\rangle
                \langle\Phi_0|\hat H|AP1roG\rangle

        The second term comes from tau_nu H|AP1roG>: since tau_nu raises the
        excitation level by two, only |Phi_0> contributes. The factor 1/2 of the
        paper is absent because every unique amplitude is stored once (see class doc).
        """
        a = np.zeros((self.nparams, self.nparams))
        const = self.ham.integrate_sd_wfn(self.ref_sd, self.wfn)

        sub_exops_cache = {
            ind: self._generate_sub_exops(exop) for ind, exop in self.dict_ind_exops.items()
        }
        bra_cache = {ind: self._bra_dets(exop) for ind, exop in self.dict_ind_exops.items()}

        # <~mu|tau_nu|Phi0>
        overlap = np.zeros((self.nparams, self.nparams))
        for ind_nu, sub_nu_list in sub_exops_cache.items():
            ket = {}
            for sub_nu_exop in sub_nu_list:
                res = self._excite(self.ref_sd, *sub_nu_exop)
                if res is not None:
                    ket[res[1]] = ket.get(res[1], 0.0) + res[0]
            for ind_mu, bra in bra_cache.items():
                overlap[ind_mu, ind_nu] = sum(c * ket[sd] for sd, c in bra.items() if sd in ket)
        self.overlap_matrix = overlap

        for ind_mu in self.dict_ind_exops:
            mu_bra = list(bra_cache[ind_mu].items())
            if not mu_bra:
                continue

            for ind_nu in self.dict_ind_exops:
                sub_nu_list = sub_exops_cache[ind_nu]

                a_mu_nu = 0.0
                for m in self.pspace:
                    overlap_m = self.wfn.get_overlap(m)
                    if overlap_m == 0.0:
                        continue

                    term = 0.0
                    for sub_nu_exop in sub_nu_list:
                        res = self._excite(m, *sub_nu_exop)
                        if res is None:
                            continue
                        phase_nu, sub_exc_nu_m = res
                        for sd_mu, coeff in mu_bra:
                            term += phase_nu * coeff * self.ham.integrate_sd_sd(sd_mu, sub_exc_nu_m)

                    a_mu_nu += term * overlap_m

                a_mu_nu -= overlap[ind_mu, ind_nu] * const

                a[ind_mu, ind_nu] = a_mu_nu

        self.a_matrix = a

    def compute_correction(self, tol=1e-10, maxiter=500, restart=50):
        r"""Compute the LCCD correction to the energy.

        Solves A t = -B with Jacobi-preconditioned GMRES and evaluates

        .. math::

            E_{corr} = \sum_{ijab} t_{ij}^{ab}(2\langle ij|ab\rangle - \langle ij|ba\rangle)

        over all (unrestricted) i,j,a,b. Since each unique amplitude is stored once,
        it contributes both index orderings:

        .. math::

            E_{corr} = \sum_{\text{unique }\nu} t_\nu \big[
                (2\langle ij|ab\rangle - \langle ij|ba\rangle)
              + (2\langle ji|ba\rangle - \langle ji|ab\rangle) \big]

        Parameters
        ----------
        tol : float
            Relative residual tolerance for GMRES.
        maxiter : int
            Maximum number of GMRES restart cycles.
        restart : int
            GMRES restart (Krylov subspace) size.

        Returns
        -------
        E_corr : float
            LCCD correction to the energy.

        Raises
        ------
        RuntimeError
            If GMRES does not converge.
        """
        rhs = -self.b_vector
        size = rhs.size
        if size == 0 or np.linalg.norm(rhs) == 0.0:
            amplitudes = np.zeros(size)
        else:
            a_matrix = self.a_matrix
            diag = np.diag(a_matrix)
            safe = np.where(np.abs(diag) > 1e-8, diag, 1.0)
            kwargs = {
                "M": LinearOperator((size, size), matvec=lambda x: x / safe, dtype=float),
                "restart": restart,
                "maxiter": maxiter,
                "atol": 0.0,
            }
            kwargs["rtol" if "rtol" in inspect.signature(gmres).parameters else "tol"] = tol
            amplitudes, info = gmres(
                LinearOperator((size, size), matvec=lambda x: a_matrix @ x, dtype=float),
                rhs,
                **kwargs,
            )
            if info != 0:
                raise RuntimeError(
                    "LCCD linear solver (GMRES) did not converge (info={}).".format(info)
                )
            self.residual = np.linalg.norm(a_matrix @ amplitudes - rhs) / np.linalg.norm(rhs)

        self.amplitudes = amplitudes

        two_int = self.ham.two_int
        E_corr = 0.0
        for ind_nu, (i, j, a, b) in self.dict_ind_exops.items():
            term_ijab = 2 * two_int[i, j, a, b] - two_int[i, j, b, a]
            term_jiba = 2 * two_int[j, i, b, a] - two_int[j, i, a, b]
            E_corr += amplitudes[ind_nu] * (term_ijab + term_jiba)

        return E_corr

    def test_biorthogonality(self, atol=1e-8):
        r"""Diagnostic: checks <~mu|tau_nu|Phi0> == delta_mu_nu (paper eq. 12) for the
        bra and phases actually used, i.e. that the disconnected term in A is consistent.

        Returns
        -------
        max_off_diag : float
            Largest |<~mu|tau_nu|Phi0>| for mu != nu (should be ~0).
        max_diag_error : float
            Largest |<~mu|tau_mu|Phi0> - 1| (should be ~0).
        """
        overlap = self.overlap_matrix
        diag = np.diag(overlap)
        off_diag = overlap - np.diag(diag)
        return np.max(np.abs(off_diag)), np.max(np.abs(diag - 1))


