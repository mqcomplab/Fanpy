"""sen-o PTb correction: the amplitudes of PTa with the geminal bra in the energy."""

import numpy as np

from fanpy.corrections.pt.pta_sen_o import PTaSenO, sb_dot

__all__ = ["PTbSenO", 
           "ptb_energy"]


def ptb_energy(t, b2):
    r"""PTb energy, ``sum_{K in D minus pairs} t_K b_K`` with ``b_K = <K|H - E|psi>``."""
    total = 0.25 * sb_dot(t, b2)
    key = (0, 1, 0, 1)
    if key not in t or key not in b2:
        return total
    nocc, _, nvir, _ = t[key].shape
    io, iv = np.arange(nocc)[:, None], np.arange(nvir)[None, :]
    # each pair determinant appears four times in the 1/4 sum, so it is removed once here
    return total - float(np.sum(t[key][io, io, iv, iv] * b2[key][io, io, iv, iv]))


class PTbSenO(PTaSenO):
    r"""sen-o PTb correction. Only the energy expression differs from :class:`PTaSenO`."""

    def _second_order_energy(self, t, b2):
        r"""Return the PTb energy (see :func:`ptb_energy`)."""
        return ptb_energy(t, b2)
