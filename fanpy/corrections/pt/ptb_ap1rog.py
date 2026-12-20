"""AP1roG-PTb: perturbative correction for AP1roG (Limacher et al., PCCP 16, 5061 (2014)).

PTb solves the same doubles equations as PTa and uses the AP1roG bra in the second-order
energy expression.
"""

import numpy as np

from fanpy.corrections.pt.pta_ap1rog import PTaAP1roG

__all__ = ["PTbAP1roG", 
           "ptb_energy"]


def ptb_energy(t_ab, u_aa, b_ab, b_aa):
    r"""Compute the PTb second-order energy over open-shell doubles.

    For an open-shell determinant, ``b`` from :func:`pta_ap1rog.source_terms`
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
        :func:`pta_ap1rog.solve_pta`.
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


class PTbAP1roG(PTaAP1roG):
    r"""AP1roG-PTb correction using the fast tensor PTa amplitude equations.

    PTb solves the same doubles equations as PTa, including pair doubles. Its
    second-order energy is

    .. math:: E_2 = \sum_{K\in D\setminus P} t_K\langle\psi|H|K\rangle,

    so pair doubles do not contribute directly to the energy. They remain in
    the linear solve and can affect the open-shell amplitudes through their
    coupling. The reference energy ``h0c`` is the projected AP1roG energy; the
    full normalized expectation value used in the formal PTb reference is not
    evaluated here.

    Only the energy expression differs from :class:`PTaAP1roG`; everything else,
    including the constructor, is inherited.

    Notes
    -----
    Attributes are inherited from :class:`PTaAP1roG` (``nocc``, ``nvir``, ``nspatial``, ``c``,
    ``one_int``, ``two_int``, ``fock``, ``h0c``, ``amplitudes_ab``, ``amplitudes_aa``,
    ``b_ab``, ``b_aa``, ``residual_norm``); here ``correction`` holds the PTb energy.
    """

    def _second_order_energy(self, t_ab, u_aa, b_ab, b_aa):
        r"""Return the PTb energy (see :func:`ptb_energy`)."""
        return ptb_energy(t_ab, u_aa, b_ab, b_aa)
