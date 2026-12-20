"""AP1roG-ENPTa: Epstein-Nesbet correction over broken-pair doubles, tensor form.

The zeroth-order operator is the diagonal of H in the determinant basis, used in the
biorthogonal framework of Limacher et al. (PCCP 16, 5061 (2014)), so no linear solve is
needed:

    t_K = -b_K / (H_KK - E0),    b_K = <K|H|AP1roG>,    K a broken-pair double.

``E0 = H_00`` (default) is size consistent. ``E0 = E_gem`` is available for comparison
with the seniority-based expression. PTa contracts ``t_K`` with ``<0|H|K>``.
"""

import numpy as np

from fanpy.corrections.pt.pta_ap1rog import PTaAP1roG

__all__ = ["ENPTaAP1roG", 
           "diagonal_gaps"]


def diagonal_gaps(fock, two_int, nocc):
    r"""Return ``H_KK - H_00`` for every double excitation of the reference.

    Parameters
    ----------
    fock : np.ndarray(nspatial, nspatial)
        Fock matrix of the reference determinant.
    two_int : np.ndarray(nspatial, nspatial, nspatial, nspatial)
        Two-electron integrals ``<pq|rs>``.
    nocc : int
        Number of doubly occupied spatial orbitals.

    Returns
    -------
    gap_ab, gap_aa : np.ndarray(nocc, nocc, nvir, nvir)
        Alpha-beta (``i -> a`` alpha, ``j -> b`` beta) and same-spin gaps. Entries of
        ``gap_aa`` with ``i == j`` or ``a == b`` do not correspond to a determinant.
    """
    coulomb = np.einsum("pqpq->pq", two_int)
    anti = coulomb - np.einsum("pqqp->pq", two_int)  # same-spin <pq||pq>
    o, v = slice(0, nocc), slice(nocc, fock.shape[0])
    eps = np.diag(fock)
    base = (eps[v][None, None, :, None] + eps[v][None, None, None, :]
            - eps[o][:, None, None, None] - eps[o][None, :, None, None])

    gap_ab = (base
              + coulomb[v, v][None, None, :, :]           # ab
              + coulomb[o, o][:, :, None, None]           # ij
              - anti[o, v][:, None, :, None]              # ia, same spin
              - coulomb[o, v][:, None, None, :]           # ib
              - coulomb[o, v][None, :, :, None]           # ja
              - anti[o, v][None, :, None, :])             # jb, same spin
    gap_aa = (base
              + anti[v, v][None, None, :, :]
              + anti[o, o][:, :, None, None]
              - anti[o, v][:, None, :, None]
              - anti[o, v][:, None, None, :]
              - anti[o, v][None, :, :, None]
              - anti[o, v][None, :, None, :])
    return gap_ab, gap_aa


def _divide(b, gap, mask, tol):
    r"""Return ``-b / gap`` on ``mask`` and zero elsewhere."""
    used = mask & (b != 0.0)
    if np.any(np.abs(gap[used]) <= tol):
        raise ZeroDivisionError("ENPT denominator below tolerance.")
    t = np.zeros_like(b)
    t[used] = -b[used] / gap[used]
    return t


class ENPTaAP1roG(PTaAP1roG):
    r"""AP1roG-ENPTa correction.

    Inherits the source terms, reference energy and PTa energy contraction from
    :class:`~fanpy.corrections.pt.pta_ap1rog.PTaAP1roG`; only the amplitudes differ.

    Parameters
    ----------
    zeroth_energy : {"h00", "egem"}, optional, default: "h00"
        Energy subtracted from ``H_KK`` in the denominators.
    denominator_tol : float, optional, default: 1e-8
        Smallest allowed denominator magnitude.

    The other arguments are those of :class:`~fanpy.corrections.pt.base.BasePT`;
    ``solver``, ``tol``, ``maxiter`` and ``restart`` are not used.
    """

    def __init__(self, wfn, ham, zeroth_energy="h00", denominator_tol=1e-8, verify_params=True):
        if zeroth_energy not in ("h00", "egem"):
            raise ValueError("zeroth_energy must be 'h00' or 'egem'.")
        self.zeroth_energy = zeroth_energy
        self.denominator_tol = denominator_tol
        self.min_gap = None
        super().__init__(wfn, ham, verify_params=verify_params)

    def _solve_amplitudes(self, b_ab, b_aa):
        r"""Divide the sources by the diagonal gaps; store and return ``(t_ab, u_aa)``."""
        nocc, nvir = self.nocc, b_ab.shape[2]
        gap_ab, gap_aa = diagonal_gaps(self.fock, self.two_int, nocc)
        if self.zeroth_energy == "egem":
            io = np.arange(nocc)
            h00 = np.sum(self.one_int[io, io] + self.fock[io, io])
            gap_ab = gap_ab - (self.h0c - h00)
            gap_aa = gap_aa - (self.h0c - h00)

        same_occ = np.eye(nocc, dtype=bool)[:, :, None, None]
        same_vir = np.eye(nvir, dtype=bool)[None, None, :, :]
        open_ab = ~(same_occ & same_vir)        # drop pair doubles
        open_aa = ~(same_occ | same_vir)        # drop Pauli-forbidden entries

        t_ab = _divide(b_ab, gap_ab, open_ab, self.denominator_tol)
        u_aa = _divide(b_aa, gap_aa, open_aa, self.denominator_tol)
        self.min_gap = float(min(np.min(gap_ab[open_ab], initial=np.inf),
                                 np.min(gap_aa[open_aa], initial=np.inf)))
        self.amplitudes_ab, self.amplitudes_aa = t_ab, u_aa
        self.b_ab, self.b_aa, self.residual_norm = b_ab, b_aa, 0.0
        return t_ab, u_aa

    def get_diagnostics(self):
        r"""Add ``min_gap`` (small or negative values signal intruders) to the PT numbers."""
        diagnostics = super().get_diagnostics()
        diagnostics["min_gap"] = self.min_gap
        return diagnostics

