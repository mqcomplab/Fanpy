"""AP1roG-PTa: perturbative correction for AP1roG (Limacher et al., PCCP 16, 5061 (2014)).

``c[i, a]`` (shape ``(nocc, nvir)``) is the amplitude of the pair excitation ``i -> a``.
The geminal-independent machinery is in :mod:`fanpy.corrections.pt.base`.
"""

import numpy as np

from fanpy.corrections.pt.base import BasePT, solve_doubles
from fanpy.tools import slater
from fanpy.wfn.geminal.ap1rog import AP1roG

__all__ = ["PTaAP1roG", 
           "geminal_energy", 
           "source_terms", 
           "pta_energy", 
           "solve_pta"]


def geminal_energy(one_int, fock, two_int, c, nocc):
    r"""Return the projected AP1roG energy :math:`\langle 0|H|\psi\rangle` (no nuclear repulsion).

        Parameters
    ----------
    one_int : np.ndarray(nspatial, nspatial)
        One-electron integrals :math:`h_{pq}`.
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant (see :func:`build_fock`).
    two_int : np.ndarray(nspatial, nspatial, nspatial, nspatial)
        Two-electron integrals in physicist notation, ``<pq|rs>``.
    c : np.ndarray(nocc, nvir)
        AP1roG geminal coefficients; ``c[i, a]`` is the amplitude of the pair excitation
        ``i -> a`` (intermediate normalization, ``<0|psi> = 1``).
    nocc : int
        Number of doubly occupied spatial orbitals in the reference determinant.

    Returns
    -------
    energy : float
        :math:`\langle 0|H|\psi\rangle` without the nuclear repulsion energy.
    """
    occ, vir = slice(0, nocc), slice(nocc, nocc + c.shape[1])
    ref = np.trace(one_int[occ, occ]) + np.trace(fock[occ, occ])
    return ref + np.sum(np.einsum("iiaa->ia", two_int[occ, occ, vir, vir]) * c)


def source_terms(fock, two_int, c, nocc):
    r"""Compute the source vectors :math:`b_L = \langle L|H|\psi\rangle - \langle L|\psi\rangle E_{gem}`.

    For AP1roG, :math:`\psi = e^{T_p}|0\rangle`, so :math:`b_L` is the connected doubles residual
    of pair CCD evaluated at the geminal amplitudes. Returns ``(b_ab, b_aa)``: the
    alpha-beta block ``b_ab[i, j, a, b]`` for the determinants
    :math:`a^\dagger_{a\alpha} a^\dagger_{b\beta} a_{j\beta} a_{i\alpha}|0\rangle` (all i, j, a, b)
    and the (antisymmetric) same-spin block ``b_aa[i, j, a, b]`` for
    :math:`a^\dagger_{a\alpha} a^\dagger_{b\alpha} a_{j\alpha} a_{i\alpha}|0\rangle` (i<j, a<b).
    The beta-beta block equals the alpha-alpha one.
    

    Parameters
    ----------
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant (see :func:`build_fock`).
    two_int : np.ndarray(nspatial, nspatial, nspatial, nspatial)
        Two-electron integrals in physicist notation, ``<pq|rs>``.
    c : np.ndarray(nocc, nvir)
        AP1roG geminal coefficients; ``c[i, a]`` is the amplitude of the pair excitation
        ``i -> a``.
    nocc : int
        Number of doubly occupied spatial orbitals in the reference determinant.

    Returns
    -------
    b_ab : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta source vector. The pair-excitation elements ``b_ab[i, i, a, a]`` are the
        AP1roG residual and vanish for a converged wavefunction.
    b_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Antisymmetric same-spin source vector (only ``i < j``, ``a < b`` elements are
        independent; the rest follow from antisymmetry). Identical for alpha-alpha and
        beta-beta.
    """
    nvir = c.shape[1]
    occ, vir = slice(0, nocc), slice(nocc, nocc + nvir)
    g_oovv = two_int[occ, occ, vir, vir]
    k1 = g_oovv                                            # <ij|ab>
    k2 = two_int[occ, vir, occ, vir].transpose(0, 2, 1, 3)  # <ia|jb>
    k3 = g_oovv.transpose(0, 1, 3, 2)                      # <ij|ba>

    cc = np.einsum("ia,jb->ijab", c, c)
    c2 = cc + cc.transpose(0, 1, 3, 2)                     # c_ij^ab = c_i^a c_j^b + c_i^b c_j^a
    lin_d = c[:, None, :, None] + c[None, :, None, :]      # c_i^a + c_j^b
    lin_x = c[:, None, None, :] + c[None, :, :, None]      # c_i^b + c_j^a

    b_ab = k1 * (1 + lin_d + c2) - k2 * (lin_d + lin_x)
    b_aa = (k1 - k3) * (1 + c2) + k1 * lin_d - k3 * lin_x

    # Fock-like intermediates dressed by the geminal amplitudes.
    f_vv_dressed = fock[vir, vir] - np.einsum("ib,ibe->be", c, np.einsum("iibe->ibe", g_oovv))
    f_oo_dressed = fock[occ, occ] + np.einsum("ja,mja->mj", c, np.einsum("mjaa->mja", g_oovv))
    g_vvd = np.einsum("abdd->abd", two_int[vir, vir, vir, vir])
    g_kkij = np.einsum("kkij->kij", two_int[occ, occ, occ, occ])
    g_kkdd = np.einsum("kkdd->kd", g_oovv)

    io, iv = np.arange(nocc), np.arange(nvir)
    # i == j terms (seniority-two and pair excitations)
    b_ab[io, io] += (
        c[:, :, None] * f_vv_dressed.T[None] + c[:, None, :] * f_vv_dressed[None]
        + np.einsum("id,abd->iab", c, g_vvd)
    )
    # a == b terms
    b_ab[:, :, iv, iv] += (
        -f_oo_dressed[:, :, None] * c[:, None, :] - f_oo_dressed.T[:, :, None] * c[None]
        + np.einsum("ka,kij->ija", c, g_kkij)
    )
    # i == j and a == b terms (pair excitations)
    b_ab[io[:, None], io[:, None], iv[None, :], iv[None, :]] += np.einsum("ka,id,kd->ia", c, c, g_kkdd)
    return b_ab, b_aa


def pta_energy(t_ab, u_aa, two_int, nocc):
    r"""Compute the second-order energy :math:`\sum_K t_K \langle 0|H|K\rangle` (:math:`c_0 = 1`).

        Parameters
    ----------
    t_ab : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta doubles amplitudes (pair and broken-pair).
    u_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Antisymmetric same-spin doubles amplitudes (alpha-alpha; beta-beta is identical).
    two_int : np.ndarray(nspatial, nspatial, nspatial, nspatial)
        Two-electron integrals in physicist notation, ``<pq|rs>``.
    nocc : int
        Number of doubly occupied spatial orbitals in the reference determinant.

    Returns
    -------
    energy : float
        PTa second-order energy correction.
    """
    nvir = t_ab.shape[2]
    g_oovv = two_int[:nocc, :nocc, nocc:nocc + nvir, nocc:nocc + nvir]
    e_ab = np.sum(t_ab * g_oovv)
    e_aa = 0.5 * np.sum(u_aa * (g_oovv - g_oovv.transpose(0, 1, 3, 2)))   # alpha-alpha + beta-beta
    return e_ab + e_aa


def solve_pta(fock, two_int, c, nocc, solver="gmres", tol=1e-10, maxiter=500, restart=50):
    r"""Solve the PTa equations; return ``(t_ab, u_aa, residual_norm, b_ab, b_aa)``.

    Parameters
    ----------
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant (see :func:`build_fock`).
    two_int : np.ndarray(nspatial, nspatial, nspatial, nspatial)
        Two-electron integrals in physicist notation, ``<pq|rs>``.
    c : np.ndarray(nocc, nvir)
        AP1roG geminal coefficients; ``c[i, a]`` is the amplitude of the pair excitation
        ``i -> a``.
    nocc : int
        Number of doubly occupied spatial orbitals in the reference determinant.
    solver : {"gmres", "direct"}, optional, default: "gmres"
        Linear solver: Jacobi-preconditioned GMRES or a dense direct solve.
    tol : float, optional, default: 1e-10
        Relative residual tolerance for GMRES.
    maxiter : int, optional, default: 500
        Maximum number of GMRES outer iterations.
    restart : int, optional, default: 50
        GMRES restart length.

    Returns
    -------
    t_ab : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta doubles amplitudes.
    u_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Antisymmetric same-spin doubles amplitudes (same for alpha-alpha and beta-beta).
    residual_norm : float
        Larger of the relative residuals of the alpha-beta and same-spin linear solves.
    b_ab : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta source vector (see :func:`source_terms`).
    b_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Same-spin source vector (see :func:`source_terms`).
    """

    b_ab, b_aa = source_terms(fock, two_int, c, nocc)
    t_ab, u_aa, residual = solve_doubles(fock, b_ab, b_aa, nocc, solver, tol, maxiter, restart)
    return t_ab, u_aa, residual, b_ab, b_aa


class PTaAP1roG(BasePT):
    r"""AP1roG-PTa correction (Limacher et al., PCCP 2014, 16, 5061).

    Solves :math:`\sum_K t_K \langle L|F - E_0|K\rangle = -\langle L|H|\psi\rangle
    + \frac{\langle L|\psi\rangle}{\langle 0|\psi\rangle}\langle 0|H|\psi\rangle` over all doubly
    excited determinants (pair and broken-pair) and returns
    :math:`E_2 = \sum_K t_K \langle 0|H|K\rangle / \langle 0|\psi\rangle`.

    Everything is evaluated with spatial-orbital tensors (cost :math:`O(o^2 v^3)` per Fock
    application, :math:`O(o v^3)` memory beyond the amplitudes) so no determinant loops and no
    auxiliary Hamiltonian are needed.

    The constructor arguments, ``refresh``, ``compute_correction`` and ``get_diagnostics``
    are inherited from :class:`~fanpy.corrections.pt.base.BasePT`.

    Public methods
    --------------
    refresh()
        Re-read the geminal and Hamiltonian; recompute the energy and source vectors.
    compute_correction()
        Solve the PTa equations and return the second-order energy correction.
    get_diagnostics()
        Return sanity numbers about the solution.

    Attributes

    ----------
    wfn : AP1roG
        The AP1roG wavefunction.
    ham : RestrictedMolecularHamiltonian
        The Hamiltonian.
    nocc : int
        Number of doubly occupied spatial orbitals (``nelec // 2``).
    nvir : int
        Number of virtual spatial orbitals.
    nspatial : int
        Total number of spatial orbitals.
    c : np.ndarray(nocc, nvir)
        Geminal coefficients; ``c[i, a]`` is the amplitude of the pair excitation ``i -> a``.
    one_int : np.ndarray(nspatial, nspatial)
        One-electron integrals.
    two_int : np.ndarray(nspatial, nspatial, nspatial, nspatial)
        Two-electron integrals in physicist notation.
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant.
    h0c : float
        Projected AP1roG energy (without nuclear repulsion).
    correction : float
        PTa second-order energy (after ``compute_correction``).
    residual_norm : float
        Relative residual of the linear equations (after ``compute_correction``).
    amplitudes_ab : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta doubles amplitudes (after ``compute_correction``).
    amplitudes_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Antisymmetric same-spin doubles amplitudes (after ``compute_correction``).
    b_ab, b_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Source vectors (after ``compute_correction``).
    """

    wfn_class = AP1roG

    def _geminal_coefficients(self):
        r"""Extract the geminal coefficient matrix ``c`` from the wavefunction parameters.

        Accepts either the ``(nocc, nvir)`` layout or the full ``(nocc, nspatial)`` layout
        whose first ``nocc`` columns are the identity. If ``verify_params`` is set, a few
        coefficients are checked against ``wfn.get_overlap`` (ratio to the reference overlap).

        Returns
        -------
        coeffs : np.ndarray(nocc, nvir)
            Geminal coefficients; ``coeffs[i, a]`` is the pair excitation ``i -> a``.

        Raises
        ------
        ValueError
            If the parameter shape is unexpected, the reference determinant does not occupy
            the lowest spatial orbitals, or a coefficient does not match ``wfn.get_overlap``.
        """

        params = np.asarray(self.wfn.params, dtype=float)
        nocc, nvir = self.nocc, self.nvir
        if params.shape == (nocc, self.nspatial) and np.allclose(params[:, :nocc], np.eye(nocc)):
            params = params[:, nocc:]
        if params.size != nocc * nvir:
            raise ValueError("Unexpected AP1roG parameter shape {}.".format(params.shape))
        coeffs = params.reshape(nocc, nvir)
        if self.verify_params:
            ref_sd = self.wfn.ref_sd
            if tuple(slater.occ_indices(ref_sd)) != tuple(range(nocc)) + tuple(
                    self.nspatial + i for i in range(nocc)):
                raise ValueError("Reference determinant must occupy the lowest spatial orbitals.")
            ref_overlap = self.wfn.get_overlap(ref_sd)
            for i, a in {(0, 0), (nocc - 1, nvir - 1), (nocc // 2, nvir // 2)}:
                sd = slater.excite(ref_sd, i, i + self.nspatial, nocc + a, nocc + a + self.nspatial)
                if not np.isclose(self.wfn.get_overlap(sd) / ref_overlap, coeffs[i, a], atol=1e-8):
                    raise ValueError("Geminal coefficient c[{}, {}] does not match wfn.get_overlap; "
                                     "check parameter layout and sign convention.".format(i, a))
        return coeffs

    def _source_terms(self):
        r"""Return the AP1roG source vectors (see :func:`source_terms`)."""
        return source_terms(self.fock, self.two_int, self.c, self.nocc)

    def _reference_energy(self):
        r"""Return the projected AP1roG energy (see :func:`geminal_energy`)."""
        return geminal_energy(self.one_int, self.fock, self.two_int, self.c, self.nocc)

    def _second_order_energy(self, t_ab, u_aa, b_ab, b_aa):
        r"""Return the PTa energy (see :func:`pta_energy`); ``b_ab``, ``b_aa`` are unused."""
        return pta_energy(t_ab, u_aa, self.two_int, self.nocc)
