"""AP1roG-PTb: perturbative correction for AP1roG (Limacher et al., PCCP 16, 5061 (2014)).

Tensor (spatial-orbital) formulation for restricted, real orbitals. The doubles
amplitudes are obtained from the same equations as :mod:`pta_tensor`; PTb uses
the AP1roG bra in its second-order energy expression.

Public objects
--------------
PTb
    Class that computes the AP1roG-PTb second-order energy correction. It reuses
    ``PTa`` (from ``pta_tensor``) and overrides ``compute_correction``.
ptb_energy
    Compute the PTb second-order energy from the amplitudes and source vectors.

Conventions used throughout this module
---------------------------------------
- ``nocc`` : number of doubly occupied spatial orbitals in the reference (``nelec // 2``).
- ``nvir`` : number of virtual spatial orbitals.
- Indices ``i, j`` run over occupied orbitals and ``a, b`` over virtual orbitals.
- ``t_ab[i, j, a, b]`` : alpha-beta doubles amplitudes, shape ``(nocc, nocc, nvir, nvir)``;
  the determinant has ``i -> a`` (alpha) and ``j -> b`` (beta).
- ``u_aa[i, j, a, b]`` : antisymmetric same-spin doubles amplitudes (alpha-alpha; the
  beta-beta block is identical), shape ``(nocc, nocc, nvir, nvir)``.
- ``b_ab``, ``b_aa`` : source vectors ``<K|H|psi>`` matching ``t_ab`` and ``u_aa``.
- ``c[i, a]`` : AP1roG geminal coefficients (amplitude of the pair excitation ``i -> a``),
  shape ``(nocc, nvir)``; stored on the instance as ``self.c``.
- ``two_int[p, q, r, s] = <pq|rs>`` : two-electron integrals in physicist notation over
  spatial orbitals.
"""

import numpy as np

from fanpy.ham.restricted_chemical import RestrictedMolecularHamiltonian
from fanpy.wfn.geminal.ap1rog import AP1roG

from .pta_tensor import PTa, solve_pta

__all__ = ["PTb", "ptb_energy"]


def ptb_energy(t_ab, u_aa, b_ab, b_aa):
    r"""Compute the PTb second-order energy over open-shell doubles.

    For an open-shell determinant, ``b`` from :func:`pta_tensor.source_terms`
    equals :math:`\langle K|H|\psi\rangle`, since its overlap with AP1roG is
    zero. The ``t_ab`` block contains alpha-beta doubles; only the pair
    excitations with both occupied and virtual indices equal are excluded.
    ``u_aa`` and ``b_aa`` store the antisymmetric alpha-alpha block, so the
    factor of one half accounts for both spin blocks without double-counting
    antisymmetric index permutations.

    Parameters
    ----------
    t_ab : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta doubles amplitudes (pair and broken-pair), as returned by
        :func:`pta_tensor.solve_pta`.
    u_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Antisymmetric same-spin doubles amplitudes (alpha-alpha; beta-beta is identical).
    b_ab : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta source vector, i.e. :math:`\langle K|H|\psi\rangle` for the
        non-pair determinants. Must have the same shape as ``t_ab``.
    b_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Antisymmetric same-spin source vector. Must have the same shape as ``u_aa``.

    Returns
    -------
    energy : float
        PTb second-order energy correction (pair doubles ``i == j``, ``a == b`` excluded
        from the alpha-beta sum).

    Raises
    ------
    ValueError
        If ``t_ab`` and ``b_ab``, or ``u_aa`` and ``b_aa``, have different shapes.
    """
    if t_ab.shape != b_ab.shape:
        raise ValueError("t_ab and b_ab must have the same shape.")
    if u_aa.shape != b_aa.shape:
        raise ValueError("u_aa and b_aa must have the same shape.")

    nocc = t_ab.shape[0]
    pair = np.einsum("ij,ab->ijab", np.eye(nocc, dtype=bool),
                     np.eye(t_ab.shape[2], dtype=bool))
    e_ab = np.sum(t_ab[~pair] * b_ab[~pair])
    e_aa = 0.5 * np.sum(u_aa * b_aa)
    return float(e_ab + e_aa)


class PTb(PTa):
    r"""AP1roG-PTb correction using the fast tensor PTa amplitude equations.

    PTb solves the same doubles equations as PTa, including pair doubles. Its
    second-order energy is

    .. math:: E_2 = \sum_{K\in D\setminus P} t_K\langle\psi|H|K\rangle,

    so pair doubles do not contribute directly to the energy. They remain in
    the linear solve and can affect the open-shell amplitudes through their
    coupling. The reference energy ``h0c`` is the projected AP1roG energy; the
    full normalized expectation value used in the formal PTb reference is not
    evaluated here.

    The behavior is mostly inherited from :class:`PTa`. ``__init__`` extends
    ``PTa.__init__`` (it adds the ``AP1roG``/``RestrictedMolecularHamiltonian`` type
    checks and then calls the parent constructor), ``compute_correction`` overrides
    ``PTa.compute_correction`` (same amplitude solve, different energy expression), and
    ``refresh`` and ``get_diagnostics`` are inherited unchanged. The constructor
    arguments are documented in ``__init__``.

    Public methods
    --------------
    compute_correction()
        Solve the doubles equations and return the PTb energy correction (overrides PTa).
    refresh()
        Re-read the geminal and Hamiltonian (inherited from PTa).
    get_diagnostics()
        Return sanity numbers about the solution (inherited from PTa).

    Notes
    -----
    Attributes are inherited from :class:`PTa` (``nocc``, ``nvir``, ``nspatial``, ``c``,
    ``one_int``, ``two_int``, ``fock``, ``h0c``, ``amplitudes_ab``, ``amplitudes_aa``,
    ``b_ab``, ``b_aa``, ``residual_norm``); here ``correction`` holds the PTb energy.
    """

    def __init__(self, wfn, ham, solver="gmres", tol=1e-10, maxiter=500, restart=50,
                 verify_params=True):
        r"""Initialize the PTb correction, extending the PTa constructor with type checks.

        Parameters
        ----------
        wfn : AP1roG
            Converged AP1roG wavefunction (reference = lowest ``nelec // 2`` spatial orbitals).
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
            If ``wfn`` is not an ``AP1roG`` or ``ham`` is not a ``RestrictedMolecularHamiltonian``.
        ValueError
            If ``solver`` is invalid or the number of electrons is odd.
        """
        if not isinstance(wfn, AP1roG):
            raise TypeError("PTb currently supports AP1roG only.")
        if not isinstance(ham, RestrictedMolecularHamiltonian):
            raise TypeError("PTb requires a RestrictedMolecularHamiltonian (real restricted orbitals).")
        super().__init__(wfn, ham, solver, tol, maxiter, restart, verify_params)

    def compute_correction(self):
        r"""Solve the doubles equations and return the PTb energy correction.

        Override ``PTa.compute_correction``: the amplitude solve is the same, but the energy
        is evaluated with :func:`ptb_energy`.

        Also stores ``amplitudes_ab``, ``amplitudes_aa``, ``b_ab``, ``b_aa``,
        ``residual_norm`` and ``correction`` on the instance.

        Returns
        -------
        correction : float
            PTb second-order energy correction (to be added to ``h0c``).
        """

        t_ab, u_aa, residual, b_ab, b_aa = solve_pta(
            self.fock, self.two_int, self.c, self.nocc,
            self.solver, self.tol, self.maxiter, self.restart,
        )
        self.amplitudes_ab, self.amplitudes_aa = t_ab, u_aa
        self.b_ab, self.b_aa, self.residual_norm = b_ab, b_aa, residual
        self.correction = ptb_energy(t_ab, u_aa, b_ab, b_aa)
        return self.correction

