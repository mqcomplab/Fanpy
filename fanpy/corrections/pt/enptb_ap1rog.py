"""AP1roG-ENPTb: the ENPTa amplitudes with the AP1roG bra in the energy."""

from fanpy.corrections.pt.enpta_ap1rog import ENPTaAP1roG
from fanpy.corrections.pt.ptb_ap1rog import ptb_energy

__all__ = ["ENPTbAP1roG"]


class ENPTbAP1roG(ENPTaAP1roG):
    r"""AP1roG-ENPTb correction, ``E2 = sum_K t_K b_K`` over broken-pair doubles."""

    def _second_order_energy(self, t_ab, u_aa, b_ab, b_aa):
        r"""Return the PTb-type energy (see :func:`ptb_energy`)."""
        return ptb_energy(t_ab, u_aa, b_ab, b_aa)

