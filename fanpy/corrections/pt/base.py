"""PTa/PTb corrections on top of geminals (Limacher et al., PCCP 16, 5061 (2014)).

Tensor (spatial-orbital) formulation for restricted, real orbitals. This module holds: 
the Fock matrix, the action of (F - E_0) on doubles, the linear solver and the :class:`BasePT` driver. 
Subclasses supply the geminal coefficients, the source vectors, the reference energy and the 
second-order energy expression.

Conventions: ``i, j`` occupied and ``a, b`` virtual spatial orbitals; ``two_int[p, q, r, s]
= <pq|rs>``; amplitudes have shape ``(nocc, nocc, nvir, nvir)``.
"""

import inspect
from abc import ABC, abstractmethod
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from fanpy.ham.restricted_chemical import RestrictedMolecularHamiltonian


def build_fock(one_int, two_int, nocc):
    r"""Build the Fock matrix of the closed-shell reference determinant (spatial orbitals).

    .. math:: f_{pq} = h_{pq} + \sum_k^{occ} (2 \langle pk|qk \rangle - \langle pk|kq \rangle)


    Parameters
    ----------
    one_int : np.ndarray(nspatial, nspatial)
        One-electron integrals :math:`h_{pq}` (kinetic energy + nuclear attraction) in the
        spatial-orbital basis.
    two_int : np.ndarray(nspatial, nspatial, nspatial, nspatial)
        Two-electron integrals in physicist notation, ``two_int[p, q, r, s] = <pq|rs>``.
    nocc : int
        Number of doubly occupied spatial orbitals in the reference determinant.

    Returns
    -------
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix over all spatial orbitals (occupied block ``fock[:nocc, :nocc]``,
        virtual block ``fock[nocc:, nocc:]``).
    """
    coulomb = np.einsum("pkqk->pq", two_int[:, :nocc, :, :nocc])
    exchange = np.einsum("pkkq->pq", two_int[:, :nocc, :nocc, :])
    return one_int + 2 * coulomb - exchange


def apply_a_ab(t, fock, nocc):
    r"""Apply :math:`\langle L|F - E_0|K\rangle` to alpha-beta amplitudes ``t[i, j, a, b]``.

        Parameters
    ----------
    t : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta doubles amplitudes; ``t[i, j, a, b]`` belongs to the determinant with
        ``i -> a`` (alpha) and ``j -> b`` (beta).
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant (see :func:`build_fock`).
    nocc : int
        Number of doubly occupied spatial orbitals in the reference determinant.

    Returns
    -------
    out : np.ndarray(nocc, nocc, nvir, nvir)
        The Fock operator (minus the reference energy) acting on ``t``; same layout as ``t``.
    """
    f_oo, f_vv = fock[:nocc, :nocc], fock[nocc:, nocc:]
    out = np.tensordot(t, f_vv, axes=([3], [1]))                           # f_be t_ij^ae
    out += np.tensordot(f_vv, t, axes=([1], [2])).transpose(1, 2, 0, 3)    # f_ae t_ij^eb
    out -= np.tensordot(t, f_oo, axes=([1], [0])).transpose(0, 3, 1, 2)    # f_mj t_im^ab
    out -= np.tensordot(f_oo, t, axes=([0], [0]))                          # f_mi t_mj^ab
    return out


def apply_a_aa(u, fock, nocc):
    r"""Apply the same operator to antisymmetric same-spin amplitudes ``u[i, j, a, b]``.

        Parameters
    ----------
    u : np.ndarray(nocc, nocc, nvir, nvir)
        Same-spin (alpha-alpha or beta-beta) doubles amplitudes, antisymmetric under
        ``i <-> j`` and under ``a <-> b``.
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant (see :func:`build_fock`).
    nocc : int
        Number of doubly occupied spatial orbitals in the reference determinant.

    Returns
    -------
    out : np.ndarray(nocc, nocc, nvir, nvir)
        The Fock operator (minus the reference energy) acting on ``u``; antisymmetric, same
        layout as ``u``.
    """
    f_oo, f_vv = fock[:nocc, :nocc], fock[nocc:, nocc:]
    x = np.tensordot(u, f_vv, axes=([3], [1]))                              # f_be u_ij^ae
    y = np.tensordot(u, f_oo, axes=([1], [0])).transpose(0, 3, 1, 2)        # f_mj u_im^ab
    return x - x.transpose(0, 1, 3, 2) - y + y.transpose(1, 0, 2, 3)


def _pair_indices(n):
    r"""Return the strictly upper-triangular index pairs ``(p, q)`` with ``p < q``.

    Parameters
    ----------
    n : int
        Number of orbitals (occupied or virtual).

    Returns
    -------
    rows, cols : np.ndarray
        Index arrays of the ``n * (n - 1) / 2`` pairs, as from ``np.triu_indices(n, k=1)``.
    """
    return np.triu_indices(n, k=1)


def _unpack_aa(vec, nocc, nvir):
    r"""Expand a vector of independent same-spin amplitudes into a full antisymmetric tensor.

    Parameters
    ----------
    vec : np.ndarray(n_occ_pairs * n_vir_pairs)
        Amplitudes for ``i < j`` and ``a < b``, with the occupied pair as the slow index.
    nocc : int
        Number of occupied spatial orbitals.
    nvir : int
        Number of virtual spatial orbitals.

    Returns
    -------
    u : np.ndarray(nocc, nocc, nvir, nvir)
        Tensor antisymmetric under ``i <-> j`` and ``a <-> b``.
    """

    io, jo = _pair_indices(nocc)
    ia, ib = _pair_indices(nvir)
    u = np.zeros((nocc, nocc, nvir, nvir))
    block = vec.reshape(io.size, ia.size)
    i, j, a, b = io[:, None], jo[:, None], ia[None, :], ib[None, :]
    u[i, j, a, b] = block
    u[j, i, a, b] = -block
    u[i, j, b, a] = -block
    u[j, i, b, a] = block
    return u


def _pack_aa(u, nocc, nvir):
    r"""Extract the independent (``i < j``, ``a < b``) elements of an antisymmetric tensor.

    Inverse of :func:`_unpack_aa`.

    Parameters
    ----------
    u : np.ndarray(nocc, nocc, nvir, nvir)
        Tensor antisymmetric under ``i <-> j`` and ``a <-> b``.
    nocc : int
        Number of occupied spatial orbitals.
    nvir : int
        Number of virtual spatial orbitals.

    Returns
    -------
    vec : np.ndarray(n_occ_pairs * n_vir_pairs)
        Flattened independent elements.
    """
    io, jo = _pair_indices(nocc)
    ia, ib = _pair_indices(nvir)
    return u[io[:, None], jo[:, None], ia[None, :], ib[None, :]].ravel()


def _solve_linear(matvec, rhs, diag, solver, tol, maxiter, restart):
    r"""Solve ``A x = rhs`` with GMRES (Jacobi preconditioned) or a dense direct solve.

    Parameters
    ----------
    matvec : callable
        Function ``x -> A @ x`` acting on flat vectors of length ``rhs.size``.
    rhs : np.ndarray(size)
        Right-hand side vector.
    diag : np.ndarray(size)
        Approximate diagonal of ``A`` (orbital-energy denominators), used as the Jacobi
        preconditioner. Entries with magnitude below ``1e-8`` are replaced by 1.
    solver : {"gmres", "direct"}
        ``"direct"`` builds the dense matrix column by column and solves it; anything else
        uses GMRES.
    tol : float
        Relative residual tolerance for GMRES.
    maxiter : int
        Maximum number of GMRES outer iterations.
    restart : int
        GMRES restart length.

    Returns
    -------
    sol : np.ndarray(size)
        Solution vector.
    residual : float
        Relative residual ``||A sol - rhs|| / ||rhs||`` (0.0 if ``rhs`` is empty or zero).

    Raises
    ------
    RuntimeError
        If GMRES does not converge.
    """

    size = rhs.size
    rhs_norm = np.linalg.norm(rhs)
    if size == 0 or rhs_norm == 0.0:
        return np.zeros(size), 0.0
    if solver == "direct":
        dense = np.empty((size, size))
        unit = np.zeros(size)
        for k in range(size):
            unit[k] = 1.0
            dense[:, k] = matvec(unit)
            unit[k] = 0.0
        sol = np.linalg.solve(dense, rhs)
    else:
        safe = np.where(np.abs(diag) > 1e-8, diag, 1.0)
        kwargs = {"M": LinearOperator((size, size), matvec=lambda x: x / safe, dtype=float),
                  "restart": restart, "maxiter": maxiter, "atol": 0.0}
        kwargs["rtol" if "rtol" in inspect.signature(gmres).parameters else "tol"] = tol
        sol, info = gmres(LinearOperator((size, size), matvec=matvec, dtype=float), rhs, **kwargs)
        if info != 0:
            raise RuntimeError("PT linear solver (GMRES) did not converge (info={}).".format(info))
    return sol, np.linalg.norm(matvec(sol) - rhs) / rhs_norm


def solve_doubles(fock, b_ab, b_aa, nocc, solver="gmres", tol=1e-10, maxiter=500, restart=50):
    r"""Solve ``(F - E_0) t = -b`` for the alpha-beta and same-spin doubles.

    Parameters
    ----------
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant.
    b_ab, b_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta and antisymmetric same-spin source vectors.
    nocc : int
        Number of doubly occupied spatial orbitals.
    solver, tol, maxiter, restart
        See :func:`_solve_linear`.

    Returns
    -------
    t_ab, u_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta and antisymmetric same-spin amplitudes.
    residual_norm : float
        Larger of the relative residuals of the two linear solves.
    """

    nvir = b_ab.shape[2]
    eps_o, eps_v = np.diag(fock)[:nocc], np.diag(fock)[nocc:]
    denom = (eps_v[None, None, :, None] + eps_v[None, None, None, :]
             - eps_o[:, None, None, None] - eps_o[None, :, None, None])
    shape = (nocc, nocc, nvir, nvir)

    sol_ab, res_ab = _solve_linear(
        lambda x: apply_a_ab(x.reshape(shape), fock, nocc).ravel(),
        -b_ab.ravel(), denom.ravel(), solver, tol, maxiter, restart,
    )
    sol_aa, res_aa = _solve_linear(
        lambda x: _pack_aa(apply_a_aa(_unpack_aa(x, nocc, nvir), fock, nocc), nocc, nvir),
        -_pack_aa(b_aa, nocc, nvir), _pack_aa(denom, nocc, nvir), solver, tol, maxiter, restart,
    )
    return (sol_ab.reshape(shape), _unpack_aa(sol_aa, nocc, nvir), max(res_ab, res_aa))


class BasePT(ABC):
    r"""Base class of the PTa/PTb second-order corrections on top of a geminal.

    A subclass sets ``wfn_class`` and implements ``_geminal_coefficients``,
    ``_source_terms``, ``_reference_energy`` and ``_second_order_energy``. A subclass with
    other amplitude blocks also overrides ``_solve_amplitudes``.
    """

    wfn_class = None

    def __init__(self, wfn, ham, solver="gmres", tol=1e-10, maxiter=500, restart=50,
                 verify_params=True):
        r"""Initialize the PT correction and read the geminal and integrals.

        Parameters
        ----------
        wfn : wfn_class
            Converged wavefunction (reference = lowest ``nelec // 2`` spatial orbitals).
        ham : RestrictedMolecularHamiltonian
            Hamiltonian in the orbital basis of ``wfn`` (real, restricted orbitals).
        solver : {"gmres", "direct"}, optional, default: "gmres"
            Jacobi-preconditioned GMRES, or a dense solve for small systems / checks.
        tol : float, optional, default: 1e-10
            GMRES relative residual tolerance.
        maxiter : int, optional, default: 500
            GMRES maximum number of outer iterations.
        restart : int, optional, default: 50
            GMRES restart length.
        verify_params : bool, optional, default: True
            Cross-check a few geminal coefficients against ``wfn.get_overlap``.

        Raises
        ------
        TypeError
            If ``wfn`` is not a ``wfn_class`` or ``ham`` is not a ``RestrictedMolecularHamiltonian``.
        ValueError
            If ``solver`` is invalid or the number of electrons is odd.
        """

        if not isinstance(wfn, self.wfn_class):
            raise TypeError("{} requires a {} wavefunction.".format(
                type(self).__name__, self.wfn_class.__name__))
        if not isinstance(ham, RestrictedMolecularHamiltonian):
            raise TypeError("PT requires a RestrictedMolecularHamiltonian (real restricted orbitals).")
        if solver not in ("gmres", "direct"):
            raise ValueError("solver must be 'gmres' or 'direct'.")
        if wfn.nelec % 2:
            raise ValueError("PT requires an even number of electrons.")
        self.wfn, self.ham = wfn, ham
        self.solver, self.tol, self.maxiter, self.restart = solver, tol, maxiter, restart
        self.verify_params = verify_params
        self.nocc = wfn.nelec // 2
        self.nspatial = ham.one_int.shape[0]
        self.nvir = self.nspatial - self.nocc
        self.correction = None
        self.residual_norm = None
        self.amplitudes_ab = self.amplitudes_aa = None
        self.refresh()

    @abstractmethod
    def _geminal_coefficients(self):
        r"""Return the geminal coefficient matrix read from ``self.wfn``."""

    @abstractmethod
    def _source_terms(self):
        r"""Return ``(b_ab, b_aa)``, the source vectors of the doubles equations."""

    @abstractmethod
    def _reference_energy(self):
        r"""Return the zeroth-plus-first-order energy (without nuclear repulsion)."""

    @abstractmethod
    def _second_order_energy(self, t_ab, u_aa, b_ab, b_aa):
        r"""Return the second-order energy from the amplitudes and source vectors."""

    def refresh(self):
        r"""Re-read the geminal and Hamiltonian; recompute the energy and source vectors.

        Call this after changing ``wfn.params`` or the integrals in ``ham``. Resets
        ``correction`` to ``None``; updates ``c``, ``one_int``, ``two_int``, ``fock`` and
        ``h0c``.
        """
        self.c = self._geminal_coefficients()
        self.one_int = np.asarray(self.ham.one_int, dtype=float)
        self.two_int = np.asarray(self.ham.two_int, dtype=float)
        self.fock = build_fock(self.one_int, self.two_int, self.nocc)
        self.h0c = self._reference_energy()
        self.correction = None

    def compute_correction(self):
        r"""Solve the PT equations and return the second-order energy correction.

        Also stores ``amplitudes_ab``, ``amplitudes_aa``, ``b_ab``, ``b_aa``,
        ``residual_norm`` and ``correction`` on the instance.

        Returns
        -------
        correction : float
            PT second-order energy correction (to be added to ``h0c``).
        """
        sources = self._source_terms()
        amplitudes = self._solve_amplitudes(*sources)
        self.correction = self._second_order_energy(*amplitudes, *sources)
        return self.correction

    def _solve_amplitudes(self, b_ab, b_aa):
        r"""Solve the restricted doubles equations; store and return ``(t_ab, u_aa)``."""
        t_ab, u_aa, residual = solve_doubles(
            self.fock, b_ab, b_aa, self.nocc, self.solver, self.tol, self.maxiter, self.restart
        )
        self.amplitudes_ab, self.amplitudes_aa = t_ab, u_aa
        self.b_ab, self.b_aa, self.residual_norm = b_ab, b_aa, residual
        return t_ab, u_aa

    def get_diagnostics(self):
        r"""Return sanity numbers; ``pair_source_norm`` is the geminal residual (should be ~0).

        Runs ``compute_correction`` first if it has not been run yet.

        Returns
        -------
        diagnostics : dict
            - ``geminal_energy`` (float): projected AP1roG energy ``h0c``.
            - ``correction`` (float): PT second-order energy.
            - ``residual_norm`` (float): relative residual of the linear solve.
            - ``pair_source_norm`` (float): max absolute pair-excitation source element
              (the geminal residual).
            - ``n_alpha_beta`` (int): number of alpha-beta amplitudes.
            - ``n_same_spin`` (int): number of independent same-spin amplitudes.
        """
        if self.correction is None:
            self.compute_correction()
        io, iv = np.arange(self.nocc), np.arange(self.nvir)
        pair = self.b_ab[io[:, None], io[:, None], iv[None, :], iv[None, :]]
        return {
            "geminal_energy": self.h0c,
            "correction": self.correction,
            "residual_norm": self.residual_norm,
            "pair_source_norm": float(np.max(np.abs(pair), initial=0.0)),
            "n_alpha_beta": self.amplitudes_ab.size,
            "n_same_spin": int(self.nocc * (self.nocc - 1) // 2 * self.nvir * (self.nvir - 1) // 2),
        }
