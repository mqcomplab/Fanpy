"""Tests for the seniority filtering in fastPCCD (_olp, _olp_deriv, _olp_double_derivative).

Part 1 tests `_apply_seniority_filter` directly (no wavefunction needed).
Part 2 tests the class. The standard pCCD pool has doubles only, so the s_type filter is a
no-op there; `_WithSingles` adds single excitations so the sen-x rules actually act.
"""
import itertools

import numpy as np
import pytest
from fanpy.tools import slater

from fanpy.wfn.cc.pccd_ap1rog_fast import _apply_seniority_filter, fastPCCD

S_TYPES = ["free", "sen-o", "sen-v", "sen-ov"]


def _run_filter(s_type, ind_exops, nspatial, occ):
    im = {2: np.array([[0, 1, 1]])}  # one row: exops 0 and 1, sign column last
    _apply_seniority_filter(s_type, ind_exops, nspatial, im, occ)
    return len(im[2])


# ---------------------------------------------------------------- part 1: filter
@pytest.mark.parametrize("s_type", S_TYPES)
def test_filter_keeps_pair_doubles(s_type):
    assert _run_filter(s_type, [[0, 4, 1, 5], [2, 6, 3, 7]], 4, {0, 4, 2, 6}) == 1


def test_filter_invalid_s_type():
    with pytest.raises(ValueError):
        _run_filter("sen-x", [[0, 1], [2, 3]], 4, {0, 4})


@pytest.mark.parametrize("s_type", ["sen-o", "sen-ov"])
def test_sen_o_rejects_breaking_unpaired_orbital(s_type):
    # 1 -> 2 where the partner of 1 (orbital 5) is empty; second exop is harmless
    assert _run_filter(s_type, [[1, 2], [0, 3]], 4, {0, 4, 1}) == 0


@pytest.mark.parametrize("s_type", ["sen-v", "sen-ov"])
def test_sen_v_rejects_forming_pair(s_type):
    # 0 -> 2 where the partner of 2 (orbital 6) is occupied
    assert _run_filter(s_type, [[0, 2], [4, 3]], 4, {0, 4, 6}) == 0


def test_filter_occupancy_basis_is_the_reference():
    """Documents why sd2 (the determinant being excited) is the right basis.

    Row: 1 -> 2 and 0 -> 5, where 5 is the partner of 1. Acting on sd2 = {0, 4, 1}, orbital 1
    is unpaired, so the sen-o single excitation 1 -> 2 is forbidden. Using sd1 = {2, 4, 5}
    would instead see 5 as occupied and let it through.
    """
    ind_exops = [[1, 2], [0, 5]]
    sd2 = {0, 4, 1}
    sd1 = (sd2 - {1, 0}) | {2, 5}
    assert _run_filter("sen-o", ind_exops, 4, sd2) == 0
    assert _run_filter("sen-o", ind_exops, 4, sd1) == 1  # what the old derivative did


# ---------------------------------------------------------------- part 2: the class
class _WithSingles(fastPCCD):
    """fastPCCD with all alpha/beta single excitations added to the pair doubles."""

    def assign_ranks(self, ranks=None):
        self.ranks = [1, 2]

    def assign_exops(self, indices=None):
        ref = slater.ground(self.nelec, self.nspin)
        occ = slater.occ_indices(ref)
        virt = [i for i in range(self.nspin) if i not in occ]
        exops, n = {}, 0
        for i in occ[: len(occ) // 2]:
            for a in virt[: len(virt) // 2]:
                exops[(i, i + self.nspatial, a, a + self.nspatial)] = n
                n += 1
        for i in occ:
            for a in virt:
                exops[(i, a)] = n
                n += 1
        self.exops = exops


NELEC, NSPIN = 4, 12  # 2 occupied / 4 virtual spatial orbitals


def _make(s_type):
    wfn = _WithSingles(NELEC, NSPIN, s_type=s_type)
    wfn.assign_params(np.random.RandomState(0).uniform(0.1, 0.5, wfn.nparams))
    return wfn


def _dets(wfn):
    """Reference plus all determinants within two excitations of it."""
    ref = wfn.refwfn
    occ = slater.occ_indices(ref)
    virt = [i for i in range(NSPIN) if i not in occ]
    out = {ref}
    for k in (1, 2):
        for o in itertools.combinations(occ, k):
            for v in itertools.combinations(virt, k):
                out.add(slater.excite(ref, *o, *v))
    return sorted(out)


def _snapshot(wfn):
    return {k: {o: r.copy() for o, r in v.items()} for k, v in wfn.exop_combinations.items()}


@pytest.mark.parametrize("s_type", S_TYPES)
def test_derivatives_are_derivatives_of_olp(s_type):
    wfn = _make(s_type)
    p0, h = wfn.params.copy(), 1e-6
    for sd in _dets(wfn):
        grad = wfn._olp_deriv(sd)
        hess = wfn._olp_double_derivative(sd)
        for i in range(wfn.nparams):
            def shifted(f, d):
                q = p0.copy(); q[i] += d
                wfn.assign_params(q)
                return f(sd)
            fd_g = (shifted(wfn._olp, h) - shifted(wfn._olp, -h)) / (2 * h)
            fd_h = (shifted(wfn._olp_deriv, h) - shifted(wfn._olp_deriv, -h)) / (2 * h)
            wfn.assign_params(p0)
            assert np.isclose(grad[i], fd_g, atol=1e-6)
            assert np.allclose(hess[i], fd_h, atol=1e-6)


@pytest.mark.parametrize("s_type", S_TYPES)
def test_olp_unchanged_by_derivative_calls(s_type):
    """Calling the derivatives must not alter later values of `_olp`."""
    wfn = _make(s_type)
    dets = _dets(wfn)
    before = [wfn._olp(sd) for sd in dets]
    for sd in dets:
        wfn._olp_deriv(sd)
        wfn._olp_double_derivative(sd)
    wfn.assign_params(wfn.params.copy())  # clears the overlap cache, not the filter cache
    assert np.allclose([wfn._olp(sd) for sd in dets], before)


@pytest.mark.parametrize("s_type", S_TYPES)
def test_call_order_does_not_matter(s_type):
    dets = _dets(_make(s_type))
    results = []
    for order in itertools.permutations(["olp", "d1", "d2"]):
        wfn = _make(s_type)
        got = {}
        for name in order:
            f = {"olp": wfn._olp, "d1": wfn._olp_deriv, "d2": wfn._olp_double_derivative}[name]
            got[name] = [np.array(f(sd)) for sd in dets]
        results.append(got)
    for got in results[1:]:
        for name in got:
            for a, b in zip(got[name], results[0][name]):
                assert np.allclose(a, b)


@pytest.mark.parametrize("s_type", S_TYPES)
def test_exop_combinations_not_mutated(s_type):
    wfn = _make(s_type)
    for sd in _dets(wfn):
        wfn._olp(sd)
    before = _snapshot(wfn)
    for sd in _dets(wfn):
        wfn._olp_deriv(sd)
        wfn._olp_double_derivative(sd)
    after = _snapshot(wfn)
    assert before.keys() <= after.keys()
    for k in before:
        for o in before[k]:
            assert np.array_equal(before[k][o], after[k][o])


@pytest.mark.parametrize("method", ["_olp", "_olp_deriv", "_olp_double_derivative"])
def test_invalid_s_type_raises_in_every_method(method):
    wfn = _make("sen-o")
    wfn.s_type = "bad"  # bypass assign_s_type
    sd = [d for d in _dets(wfn) if d != wfn.refwfn][0]
    with pytest.raises(ValueError):
        getattr(wfn, method)(sd)


def test_s_type_changes_the_overlaps():
    """Sanity check that the singles pool makes the filter matter at all."""
    free, sen_o = _make("free"), _make("sen-o")
    sds = _dets(free)
    assert not np.allclose([free._olp(s) for s in sds], [sen_o._olp(s) for s in sds])


def test_changing_s_type_or_reference_resets_caches():
    wfn = _make("sen-o")
    sds = _dets(wfn)
    old = [wfn._olp(s) for s in sds]
    wfn.assign_s_type("free")
    assert not np.allclose([wfn._olp(s) for s in sds], old)
    wfn.assign_s_type("sen-o")
    assert np.allclose([wfn._olp(s) for s in sds], old)

