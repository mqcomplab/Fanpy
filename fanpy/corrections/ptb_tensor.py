"""AP1roG-PTb: perturbative correction for AP1roG (Limacher et al., PCCP 16, 5061 (2014)).

Tensor (spatial-orbital) formulation for restricted, real orbitals. The doubles
amplitudes are obtained from the same equations as :mod:`pta_tensor`; PTb uses
the AP1roG bra in its second-order energy expression.
"""

import numpy as np

from fanpy.ham.restricted_chemical import RestrictedMolecularHamiltonian
from fanpy.wfn.geminal.ap1rog import AP1roG

from .pta_tensor import PTa, solve_pta

__all__ = ["PTb", "ptb_energy"]


def ptb_energy(t_ab, u_aa, b_ab, b_aa):
    r"""Evaluate the PTb second-order energy over open-shell doubles.

    For an open-shell determinant, ``b`` from :func:`pta_tensor.source_terms`
    equals :math:`\langle K|H|\psi\rangle`, since its overlap with AP1roG is
    zero. The ``t_ab`` block contains alpha-beta doubles; only the pair
    excitations with both occupied and virtual indices equal are excluded.
    ``u_aa`` and ``b_aa`` store the antisymmetric alpha-alpha block, so the
    factor of one half accounts for both spin blocks without double-counting
    antisymmetric index permutations.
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

    The constructor and solver options are identical to :class:`PTa`.
    """

    def __init__(self, wfn, ham, solver="gmres", tol=1e-10, maxiter=500, restart=50,
                 verify_params=True):
        if not isinstance(wfn, AP1roG):
            raise TypeError("PTb currently supports AP1roG only.")
        if not isinstance(ham, RestrictedMolecularHamiltonian):
            raise TypeError("PTb requires a RestrictedMolecularHamiltonian (real restricted orbitals).")
        super().__init__(wfn, ham, solver, tol, maxiter, restart, verify_params)

    def compute_correction(self):
        """Solve the doubles equations and return the PTb energy correction."""
        t_ab, u_aa, residual, b_ab, b_aa = solve_pta(
            self.fock, self.two_int, self.c, self.nocc,
            self.solver, self.tol, self.maxiter, self.restart,
        )
        self.amplitudes_ab, self.amplitudes_aa = t_ab, u_aa
        self.b_ab, self.b_aa, self.residual_norm = b_ab, b_aa, residual
        self.correction = ptb_energy(t_ab, u_aa, b_ab, b_aa)
        return self.correction
