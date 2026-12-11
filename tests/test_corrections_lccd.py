"""Tests for fanpy.corrections.lccd."""
from types import SimpleNamespace

import numpy as np
import pytest

from fanpy.corrections.lccd.lccd_pccd import LCCDpCCD
from fanpy.tools.sd_list import sd_list
from interface_utils import FakeHamiltonian, FakePCCD, FakeWavefunction


def make_lccd():
    """Make the smallest useful LCCD object, without running __init__.

    2 electrons in 3 spatial orbitals: orbital 0 is occupied, 1 and 2 are virtual.
    The only excitation is (i, j, a, b) = (0, 0, 1, 2).
    """
    lccd = LCCDpCCD.__new__(LCCDpCCD)
    lccd.ref_sd = 0b001001  # read right to left: alpha 0,1,2 then beta 0,1,2
    lccd.nspatial = 3
    lccd.generate_exops()
    return lccd


# __init__
def test_init_type_check():
    wfn = FakeWavefunction(4, 8, np.random.rand(5))
    ham = FakeHamiltonian(np.random.rand(4, 4), np.random.rand(4, 4, 4, 4))
    with pytest.raises(TypeError):
        LCCDpCCD(wfn, ham, sd_list(4, 8, spin=0))


def test_init():
    wfn = FakePCCD(4, 8)
    ham = FakeHamiltonian(np.random.rand(4, 4), np.random.rand(4, 4, 4, 4))
    lccd = LCCDpCCD(wfn, ham, sd_list(4, 8, spin=0))
    n = len(lccd.dict_ind_exops)
    assert lccd.a_matrix.shape == (n, n)
    assert len(lccd.b_vector) == n


def test_init_calls_setup_steps(monkeypatch):
    calls = []
    # replace the three methods with ones that only write down their name
    monkeypatch.setattr(LCCDpCCD, "generate_exops", lambda self: calls.append("exops"))
    monkeypatch.setattr(LCCDpCCD, "calculate_b", lambda self: calls.append("b"))
    monkeypatch.setattr(LCCDpCCD, "calculate_a", lambda self: calls.append("a"))

    LCCDpCCD(FakePCCD(4, 8), None, None)

    assert calls == ["exops", "b", "a"]


# generate_exops
def test_generate_exops():
    lccd = make_lccd()
    assert lccd.dict_exops_ind == {(0, 0, 1, 2): 0}
    assert lccd.dict_ind_exops == {0: (0, 0, 1, 2)}
    assert lccd.nparams == 1


# _generate_sub_exops
def test_sub_exops_has_four_spin_cases():
    lccd = make_lccd()
    assert len(lccd._generate_sub_exops((0, 1, 2, 3))) == 4


def test_sub_exops_removes_pair_excitations():
    lccd = make_lccd()
    # the two mixed-spin terms of (0, 0, 1, 1) move a whole pair
    assert len(lccd._generate_sub_exops((0, 0, 1, 1))) == 2


def test_swapping_virtuals_only_changes_phase():
    ref_sd = 0b00110011  # 4 spatial orbitals, orbitals 0 and 1 doubly occupied
    phase_ab, sd_ab = LCCDpCCD._excite(ref_sd, 0, 1, 2, 3)
    phase_ba, sd_ba = LCCDpCCD._excite(ref_sd, 0, 1, 3, 2)
    assert sd_ab == sd_ba
    assert phase_ab == -phase_ba


# _bra_dets
def test_bra_dets_weights():
    lccd = make_lccd()
    bra = lccd._bra_dets((0, 0, 1, 2))
    # two determinants, each collecting 1/3 + 1/6 (the sign is only a phase)
    assert len(bra) == 2
    for coeff in bra.values():
        assert abs(coeff) == pytest.approx(1 / 2)


# calculate_b
def test_calculate_b():
    lccd = make_lccd()
    lccd.wfn = None
    lccd._bra_dets = lambda mu: {10: 0.5, 20: 2.0}  # {determinant: coefficient}
    # fake integral: <sd|H|wfn> is just the number sd
    lccd.ham = SimpleNamespace(integrate_sd_wfn=lambda sd, wfn: sd)

    lccd.calculate_b()

    assert lccd.b_vector == pytest.approx([0.5 * 10 + 2.0 * 20])


def test_calculate_b_with_real_bra_dets():
    lccd = make_lccd()
    lccd.wfn = None
    bra = lccd._bra_dets((0, 0, 1, 2))
    # fake integral returns the bra coefficient, so b is the sum of squares
    lccd.ham = SimpleNamespace(integrate_sd_wfn=lambda sd, wfn: bra[sd])

    lccd.calculate_b()

    assert lccd.b_vector == pytest.approx([0.5**2 + 0.5**2])


# calculate_a
def test_calculate_a():
    lccd = make_lccd()
    lccd._bra_dets = lambda mu: {7: 1.0}
    lccd._generate_sub_exops = lambda mu: [(0, 0, 0, 0)]  # one dummy term
    lccd._excite = lambda sd, k, l, c, d: (1, 7)  # always phase +1, determinant 7
    lccd.pspace = [0]
    lccd.wfn = SimpleNamespace(get_overlap=lambda sd: 2.0)
    lccd.ham = SimpleNamespace(
        integrate_sd_sd=lambda sd1, sd2: 5.0,
        integrate_sd_wfn=lambda sd, wfn: 3.0,
    )

    lccd.calculate_a()

    # <bra|H|7> * overlap - <bra|tau|ref> * <ref|H|wfn> = 5*2 - 1*3
    assert lccd.a_matrix == pytest.approx(np.array([[7.0]]))


# compute_correction
def make_solvable_lccd():
    """LCCD object with the equation 2 * t = -4, so t = -2."""
    lccd = make_lccd()
    lccd.a_matrix = np.array([[2.0]])
    lccd.b_vector = np.array([4.0])
    two_int = np.zeros((3, 3, 3, 3))
    two_int[0, 0, 1, 2] = two_int[0, 0, 2, 1] = 1.0
    lccd.ham = SimpleNamespace(two_int=two_int)
    return lccd


def test_compute_correction():
    lccd = make_solvable_lccd()
    energy = lccd.compute_correction()
    assert lccd.amplitudes == pytest.approx([-2.0])
    assert energy == pytest.approx(-4.0)  # t * (1 + 1)


def test_compute_correction_calls_gmres_correctly(monkeypatch):
    seen = {}

    def fake_gmres(A, b, rtol=None, **kwargs):
        seen.update(b=b, rtol=rtol, maxiter=kwargs["maxiter"], restart=kwargs["restart"])
        return np.array([-2.0]), 0  # (solution, 0 means success)

    monkeypatch.setattr("fanpy.corrections.lccd.base.gmres", fake_gmres)

    make_solvable_lccd().compute_correction(tol=0.1, maxiter=3, restart=4)

    assert seen["b"] == pytest.approx([-4.0])  # right-hand side is -B
    assert (seen["rtol"], seen["maxiter"], seen["restart"]) == (0.1, 3, 4)


def test_compute_correction_raises_if_not_converged(monkeypatch):
    def failing_gmres(A, b, rtol=None, **kwargs):
        return b, 1  # non-zero means failure

    monkeypatch.setattr("fanpy.corrections.lccd.base.gmres", failing_gmres)

    with pytest.raises(RuntimeError):
        make_solvable_lccd().compute_correction()


# test_biorthogonality
def test_biorthogonality_perfect():
    lccd = make_lccd()
    lccd.overlap_matrix = np.eye(2)
    assert lccd.test_biorthogonality() == pytest.approx((0.0, 0.0))


def test_biorthogonality_reports_errors():
    lccd = make_lccd()
    lccd.overlap_matrix = np.array([[1.5, 0.2], [0.0, 1.0]])
    # (largest off-diagonal value, largest distance of the diagonal from 1)
    assert lccd.test_biorthogonality() == pytest.approx((0.2, 0.5))