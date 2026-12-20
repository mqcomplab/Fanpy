"""sen-o PTa correction for AP1roGSDSpin and AP1roGSDGeneralized (sen-o).

The geminal of Gaikwad et al. (J. Chem. Phys. 160, 144108 (2024)),
``psi = prod_i (1 + D_i + S_i)|0>``, is the coupled-cluster state ``exp(T1 + T2)|0>`` with
``T2 = sum_i (D_i - S_i^2 / 2)``. The doubles sources are therefore

    b_L = <L|H - E|psi> = R_L + P(ij)P(ab) t_i^a R_j^b ,    E = <0|H|psi>,

with ``R`` the CCSD residuals. Tensors are dictionaries of spatial spin blocks, because the
generalized flavor has spin-flip amplitudes. Restricted, real orbitals.
"""

import numpy as np

from fanpy.corrections.pt.base import BasePT, _solve_linear

__all__ = ["PTaSenO", 
           "SpinBlockedHamiltonian", 
           "ccsd_residuals", 
           "seno_amplitudes",
           "seno_source", 
           "cc_energy", 
           "solve_seno", 
           "pta_energy"]


def sbe(spec, *tensors):
    """Spin-blocked einsum. ``spec`` is an einsum string; every index letter carries one spin label
    that must agree between all tensors sharing the letter."""
    ins, out = spec.split("->")
    ins = ins.split(",")
    result = {}

    def rec(k, assign, blocks):
        if k == len(tensors):
            key = tuple(assign[c] for c in out)
            val = np.einsum(spec, *blocks, optimize=True)
            result[key] = result[key] + val if key in result else val
            return
        for key, arr in tensors[k].items():
            new, ok = dict(assign), True
            for c, s in zip(ins[k], key):
                if new.setdefault(c, s) != s:
                    ok = False
                    break
            if ok:
                rec(k + 1, new, blocks + [arr])

    rec(0, {}, [])
    return result


def sb_add(*terms):
    """Sum of (coefficient, tensor) pairs."""
    out = {}
    for coef, tens in terms:
        for key, arr in tens.items():
            out[key] = out[key] + coef * arr if key in out else coef * arr
    return out


def sb_swap(tens, p, q):
    """Exchange index positions p and q (axes and spin labels)."""
    out = {}
    for key, arr in tens.items():
        new = list(key)
        new[p], new[q] = new[q], new[p]
        out[tuple(new)] = np.swapaxes(arr, p, q)
    return out


def sb_dot(a, b):
    """Full contraction sum_{indices} a*b (same index order)."""
    return sum(float(np.sum(arr * b[key])) for key, arr in a.items() if key in b)


def antisym(tens, p, q):
    """P(pq) X = X - X(p<->q)."""
    return sb_add((1.0, tens), (-1.0, sb_swap(tens, p, q)))


class SpinBlockedHamiltonian:
    """Fock matrix and antisymmetrized integrals <pq||rs> as spin blocks of spatial arrays.

    ``one_int`` and ``two_int`` are restricted spatial integrals (physicists' notation); the
    reference determinant occupies the lowest ``nocc`` spatial orbitals (both spins)."""

    def __init__(self, one_int, two_int, nocc):
        self.h, self.g, self.nocc = one_int, two_int, nocc
        n = one_int.shape[0]
        self.n, self.nvir = n, n - nocc
        self.occ, self.vir = slice(0, nocc), slice(nocc, n)
        coul = np.einsum("pkqk->pq", two_int[:, :nocc, :, :nocc])
        exch = np.einsum("pkkq->pq", two_int[:, :nocc, :nocc, :])
        self.fock = one_int + 2 * coul - exch
        self._cache = {}

    def sl(self, c):
        return self.occ if c == "o" else self.vir

    def f(self, kind):
        """Spin-diagonal Fock block: kind in {'oo','ov','vv'}."""
        blk = self.fock[self.sl(kind[0]), self.sl(kind[1])]
        return {(0, 0): blk, (1, 1): blk}

    def V(self, kind):
        """<pq||rs> restricted to orbital types ``kind`` (e.g. 'oovv'); all non-zero spin blocks."""
        if kind in self._cache:
            return self._cache[kind]
        s = [self.sl(c) for c in kind]
        direct = self.g[s[0], s[1], s[2], s[3]]
        exch = self.g[s[0], s[1], s[3], s[2]].transpose(0, 1, 3, 2)      # <pq|sr> as [p,q,r,s]
        out = {}
        for a in (0, 1):
            for b in (0, 1):
                if a == b:
                    out[(a, a, a, a)] = direct - exch
                else:
                    out[(a, b, a, b)] = direct
                    out[(a, b, b, a)] = -exch
        self._cache[kind] = out
        return out

    def reference_energy(self):
        o = self.occ
        return float(np.trace(self.h[o, o]) + np.trace(self.fock[o, o]))


def ccsd_residuals(ham, t1, t2):
    """Return (R1, R2, E_corr): <S|Hbar|0>, <D|Hbar|0> and the CC correlation energy.

    Uses the full Fock diagonal, so R = 0 at CC convergence (no orbital-energy denominators)."""
    V, f = ham.V, ham.f
    foo, fov, fvv = f("oo"), f("ov"), f("vv")
    t1t1 = sbe("ia,jb->ijab", t1, t1)
    pair = sb_add((1.0, t1t1), (-1.0, sb_swap(t1t1, 2, 3)))        # t_i^a t_j^b - t_i^b t_j^a
    tau_t = sb_add((1.0, t2), (0.5, pair))
    tau = sb_add((1.0, t2), (1.0, pair))
    e_corr = sb_dot(fov, t1) + 0.25 * sb_dot(t2, V("oovv")) + 0.5 * sb_dot(t1t1, V("oovv"))

    # ---- intermediates (full Fock diagonal kept)
    Fae = sb_add((1.0, fvv),
                 (-0.5, sbe("me,ma->ae", fov, t1)),
                 (1.0, sbe("mf,mafe->ae", t1, V("ovvv"))),
                 (-0.5, sbe("mnaf,mnef->ae", tau_t, V("oovv"))))
    Fmi = sb_add((1.0, foo),
                 (0.5, sbe("ie,me->mi", t1, fov)),
                 (1.0, sbe("ne,mnie->mi", t1, V("ooov"))),
                 (0.5, sbe("inef,mnef->mi", tau_t, V("oovv"))))
    Fme = sb_add((1.0, fov), (1.0, sbe("nf,mnef->me", t1, V("oovv"))))

    x = sbe("je,mnie->mnij", t1, V("ooov"))
    Wmnij = sb_add((1.0, V("oooo")), (1.0, antisym(x, 2, 3)),
                   (0.25, sbe("ijef,mnef->mnij", tau, V("oovv"))))
    Wmbej = sb_add((1.0, V("ovvo")),
                   (1.0, sbe("jf,mbef->mbej", t1, V("ovvv"))),
                   (-1.0, sbe("nb,mnej->mbej", t1, V("oovo"))),
                   (-0.5, sbe("jnfb,mnef->mbej", t2, V("oovv"))),
                   (-1.0, sbe("jf,nb,mnef->mbej", t1, t1, V("oovv"))))

    # particle-particle ladder 1/2 sum_ef tau_ij^ef W_abef, with W_abef never formed (it has 16 v^4 spin
    # blocks): only the bare <ab||ef> is contracted at v^4 cost, the T1/T2 dressings at o^3 v^3
    Z = sbe("ijef,amef->amij", tau, V("vovv"))
    Q = sbe("ijef,mnef->mnij", tau, V("oovv"))
    ladder_vv = sb_add((1.0, sbe("ijef,abef->ijab", tau, V("vvvv"))),
                       (-1.0, antisym(sbe("mb,amij->ijab", t1, Z), 2, 3)),
                       (0.25, sbe("mnab,mnij->ijab", tau, Q)))

    # ---- singles
    R1 = sb_add((1.0, fov),
                (1.0, sbe("ie,ae->ia", t1, Fae)),
                (-1.0, sbe("ma,mi->ia", t1, Fmi)),
                (1.0, sbe("imae,me->ia", t2, Fme)),
                (-1.0, sbe("nf,naif->ia", t1, V("ovov"))),
                (-0.5, sbe("imef,maef->ia", t2, V("ovvv"))),
                (-0.5, sbe("mnae,nmei->ia", t2, V("oovo"))))

    # ---- doubles
    Fbe_dressed = sb_add((1.0, Fae), (-0.5, sbe("mb,me->be", t1, Fme)))
    Fmj_dressed = sb_add((1.0, Fmi), (0.5, sbe("je,me->mj", t1, Fme)))
    ring = sb_add((1.0, sbe("imae,mbej->ijab", t2, Wmbej)),
                  (-1.0, sbe("ie,ma,mbej->ijab", t1, t1, V("ovvo"))))
    ring = antisym(antisym(ring, 2, 3), 0, 1)
    R2 = sb_add((1.0, V("oovv")),
                (1.0, antisym(sbe("ijae,be->ijab", t2, Fbe_dressed), 2, 3)),
                (-1.0, antisym(sbe("imab,mj->ijab", t2, Fmj_dressed), 0, 1)),
                (0.5, sbe("mnab,mnij->ijab", tau, Wmnij)),
                (0.5, ladder_vv),
                (1.0, ring),
                (1.0, antisym(sbe("ie,abej->ijab", t1, V("vvvo")), 0, 1)),
                (-1.0, antisym(sbe("ma,mbij->ijab", t1, V("ovoo")), 2, 3)))
    return R1, R2, e_corr


def seno_amplitudes(c, singles):
    """T1 and T2Q of  psi = prod_i (1 + P_i + sum S_i)|0> = exp(T1 + T2Q)|0>  (sen-o geminal).

    c        : (o, v) pair amplitudes  c_i^a  (a+_{a alpha} a+_{a beta} a_{i beta} a_{i alpha})
    singles  : {(sigma_hole, tau_particle): (o, v) array} single-like amplitudes
               spin-preserving flavor: keys (0,0), (1,1);  generalized: all four keys.
    Returns (t1, t2) as spin-blocked tensors. T2Q has only the same-orbital block:
    q_i(x, y) = c_ia delta(x=a_alpha, y=a_beta) - s^{alpha->x}_i s^{beta->y}_i, antisymmetrized.
    """
    nocc, nvir = c.shape
    t1 = {k: np.array(v, dtype=float) for k, v in singles.items()}
    zero = np.zeros((nocc, nvir))
    X = {}
    for tau in (0, 1):
        for tau2 in (0, 1):
            sa = t1.get((0, tau), zero)
            sb = t1.get((1, tau2), zero)
            arr = np.zeros((nocc, nocc, nvir, nvir))
            for i in range(nocc):
                arr[i, i] = -np.outer(sa[i], sb[i])                  # -s^{alpha->a tau}_i s^{beta->b tau2}_i
            if (tau, tau2) == (0, 1):
                for i in range(nocc):
                    arr[i, i] += np.diag(c[i])
            if np.any(arr):
                X[(0, 1, tau, tau2)] = arr
    return t1, antisym(antisym(X, 0, 1), 2, 3)


def apply_a(ham, t):
    """<L|F-E0|K>: P(ab) f_be t_ij^ae - P(ij) f_mj t_im^ab on a spin-blocked doubles tensor."""
    return sb_add((1.0, antisym(sbe("ijae,be->ijab", t, ham.f("vv")), 2, 3)),
                  (-1.0, antisym(sbe("imab,mj->ijab", t, ham.f("oo")), 0, 1)))


def seno_source(ham, t1, t2):
    """Sources b_L = <L|H|psi> - E<L|psi> for singles and doubles, the CC energy and residual norms.

    b2 = R2 + P(ij)P(ab) t_i^a R1_j^b  (exact identity; the second term vanishes when the singles
    projection equations hold). b1 = R1."""
    R1, R2, e_corr = ccsd_residuals(ham, t1, t2)
    corr = antisym(antisym(sbe("ia,jb->ijab", t1, R1), 2, 3), 0, 1)
    b2 = sb_add((1.0, R2), (1.0, corr))
    return R1, b2, ham.reference_energy() + e_corr


def _pack(t, keys):
    return np.concatenate([t[k].ravel() for k in keys]) if keys else np.empty(0)


def _unpack(vec, keys, shape):
    size = int(np.prod(shape))
    return {k: vec[n * size:(n + 1) * size].reshape(shape) for n, k in enumerate(keys)}


def cc_energy(ham, t1, t2):
    """Electronic CC energy <0|H|exp(T1+T2)|0> (= projected energy of the sen-o wavefunction)."""
    V = ham.V("oovv")
    t1t1 = sbe("ia,jb->ijab", t1, t1)
    return (ham.reference_energy() + sb_dot(ham.f("ov"), t1) + 0.25 * sb_dot(t2, V) + 0.5 * sb_dot(t1t1, V))


def _bit_sign(sd, p):
    return -1 if bin(sd & ((1 << p) - 1)).count("1") % 2 else 1


def _apply_ops(sd, ops):
    """Apply operators written left to right, ('c', p) or ('a', p), to a determinant (bit i = spin-orbital i,
    ascending-index ordering). Returns (sign, new_sd) or None."""
    sign = 1
    for kind, p in reversed(ops):
        occupied = (sd >> p) & 1
        if (kind == "a") != bool(occupied):
            return None
        sign *= _bit_sign(sd, p)
        sd ^= 1 << p
    return sign, sd


def solve_seno(ham, b2, solver="gmres", tol=1e-10, maxiter=500, restart=50, active_tol=1e-14):
    r"""Solve ``(F - E_0) t = -b`` on the spin-blocked doubles.

    Returns
    -------
    t : dict
        Antisymmetrized doubles amplitudes, one array per spin block.
    residual_norm : float
        Relative residual of the linear solve.
    """
    nocc, nvir = ham.nocc, ham.nvir
    keys = sorted(k for k, arr in b2.items() if np.max(np.abs(arr)) > active_tol)
    shape = (nocc, nocc, nvir, nvir)
    rhs = -_pack(b2, keys)
    eps = np.diag(ham.fock)
    denom = (eps[nocc:][None, None, :, None] + eps[nocc:][None, None, None, :]
             - eps[:nocc][:, None, None, None] - eps[:nocc][None, :, None, None])
    diag = np.concatenate([denom.ravel() for _ in keys]) if keys else np.empty(0)

    def matvec(x):
        t = _unpack(x, keys, shape)
        t = {k: 0.25 * v for k, v in antisym(antisym(t, 0, 1), 2, 3).items()}     # project on antisymmetric tensors
        out = apply_a(ham, t)
        return _pack({k: out.get(k, np.zeros(shape)) for k in keys}, keys)

    if not keys:
        return {}, 0.0
    if solver == "direct":
        # least squares: the operator is singular on the non-antisymmetric components
        dense = np.column_stack([matvec(unit) for unit in np.eye(rhs.size)])
        sol = np.linalg.lstsq(dense, rhs, rcond=None)[0]
        rel = np.linalg.norm(dense @ sol - rhs) / np.linalg.norm(rhs)
    else:
        sol, rel = _solve_linear(matvec, rhs, diag, solver, tol, maxiter, restart)
    return _unpack(sol, keys, shape), rel


def pta_energy(t, ham):
    r"""PTa energy, ``sum_{K in D} t_K <0|H|K>``."""
    return 0.25 * sb_dot(t, ham.V("oovv"))


class PTaSenO(BasePT):
    r"""sen-o PTa correction for ``AP1roGSDSpin`` / ``AP1roGSDGeneralized``.

    The wavefunction is duck-typed: it needs ``exops`` (dict: tuple -> parameter index,
    annihilated spin orbitals first), ``params``, ``refwfn`` (int), ``nelec``, ``nspin`` and
    ``get_overlap``.

    Parameters
    ----------
    amplitudes_from : {"params", "overlaps"}
        ``"overlaps"`` (default) derives every amplitude from ``wfn.get_overlap``, which defines the
        state and does not depend on how ``wfn.params`` is laid out or signed. ``"params"`` reads
        ``wfn.params`` and undoes a sign flip of a whole class of amplitudes (kept in
        ``param_signs``) relative to ``get_overlap``. Fanpy's pair parameters carry such a flip:
        ``slater.sign_excite`` annihilates ``i, ibar`` and creates ``a, abar`` in the listed order,
        i.e. the operator ``a+_abar a+_a a_ibar a_i``, which is minus the ``a+_a a+_abar a_ibar a_i``
        used here, so ``overlap = -param`` for every pair excitation (singles are unaffected).
        The other arguments are those of :class:`~fanpy.corrections.pt.base.BasePT`.
    """

    wfn_class = object

    def __init__(self, wfn, ham, solver="gmres", tol=1e-10, maxiter=500, restart=50,
                 verify_params=True, amplitudes_from="overlaps"):
        for attr in ("exops", "params", "refwfn", "nelec", "nspin", "get_overlap"):
            if not hasattr(wfn, attr):
                raise TypeError("wfn lacks the attribute '{}'; expected a sen-o wavefunction.".format(attr))
        if getattr(wfn, "s_type", "sen-o") != "sen-o":
            raise ValueError("Only s_type='sen-o' wavefunctions are supported (got {}).".format(wfn.s_type))
        if amplitudes_from not in ("params", "overlaps"):
            raise ValueError("amplitudes_from must be 'params' or 'overlaps'.")
        self.amplitudes_from = amplitudes_from
        nocc, nspatial = wfn.nelec // 2, wfn.nspin // 2
        if ham.one_int.shape[0] != nspatial:
            raise ValueError("Hamiltonian and wavefunction have different numbers of spatial orbitals.")
        ref = sum(1 << p for p in range(nocc)) | sum(1 << (nspatial + p) for p in range(nocc))
        if int(wfn.refwfn) != ref:
            raise ValueError("The reference determinant must occupy the lowest spatial orbitals (both spins).")
        self.ref_sd = ref
        super().__init__(wfn, ham, solver, tol, maxiter, restart, verify_params)

    def _excitation(self, exop):
        """Return (kind, spin/orbital data, my operator list) for one Fanpy exop."""
        ns, nocc = self.nspatial, self.nocc
        if len(exop) == 2:
            (sh, i), (sp, a) = divmod(exop[0], ns), divmod(exop[1], ns)
            if not (i < nocc <= a):
                raise ValueError("Unexpected single excitation {}.".format(exop))
            return ("single", (sh, sp, i, a - nocc),
                    [("c", exop[1]), ("a", exop[0])])
        if len(exop) == 4:
            sp_h, sp_p = sorted([exop[0] // ns, exop[1] // ns]), sorted([exop[2] // ns, exop[3] // ns])
            i, a = exop[0] % ns, exop[2] % ns
            if sp_h != [0, 1] or sp_p != [0, 1] or exop[1] % ns != i or exop[3] % ns != a or not (i < nocc <= a):
                raise ValueError("Only AP1roG-type pair doubles are supported; got {}.".format(exop))
            return ("pair", (i, a - nocc),
                    [("c", a), ("c", a + ns), ("a", i + ns), ("a", i)])      # a+_{a,alpha} a+_{a,beta} a_{i,beta} a_{i,alpha}
        raise ValueError("Unsupported excitation operator {}.".format(exop))

    def _overlap_amplitude(self, ops):
        """Amplitude in the operator basis from wfn.get_overlap of the excited determinant."""
        sign, sd = _apply_ops(self.ref_sd, ops)
        return sign * self.wfn.get_overlap(sd) / self.wfn.get_overlap(self.ref_sd)

    def _geminal_coefficients(self):
        r"""Return the pair amplitudes; also sets ``self.singles``."""
        params = np.asarray(self.wfn.params, dtype=float).ravel()
        nocc, nvir = self.nocc, self.nvir
        c, singles, samples = np.zeros((nocc, nvir)), {}, {}
        for exop, ind in self.wfn.exops.items():
            kind, data, ops = self._excitation(tuple(exop))
            if self.amplitudes_from == "overlaps":
                value = self._overlap_amplitude(ops)
            else:
                value = params[ind]
            if kind == "single":
                sh, sp, i, a = data
                singles.setdefault((sh, sp), np.zeros((nocc, nvir)))[i, a] = value
                samples.setdefault(("single", sh, sp), (ops, value))
            else:
                i, a = data
                c[i, a] = value
                samples.setdefault(("pair",), (ops, value))
                samples[("pair", "last")] = (ops, value)
        self.param_signs = {}
        if self.amplitudes_from == "params" and self.verify_params:
            # ``wfn.params`` may carry a different phase convention than ``wfn.get_overlap``
            # (the operator order of a pair excitation, for instance). A flip of a whole class
            # of amplitudes is detected and undone; any other disagreement is an error.
            flips = {}
            for key, (ops, value) in samples.items():
                check = self._overlap_amplitude(ops)
                if np.isclose(check, value, atol=1e-8):
                    flips[key] = 1.0
                elif np.isclose(check, -value, atol=1e-8):
                    flips[key] = -1.0
                else:
                    raise ValueError(
                        "Amplitude {} from wfn.params ({:.10f}) disagrees with wfn.get_overlap ({:.10f}) "
                        "beyond a sign; use amplitudes_from='overlaps'.".format(key, value, check))
            if len(set(v for k, v in flips.items() if k[0] == "pair")) > 1:
                raise ValueError("Inconsistent sign of the pair amplitudes; use amplitudes_from='overlaps'.")
            self.param_signs = flips
            c = c * flips.get(("pair",), 1.0)
            for (sh, sp), arr in singles.items():
                singles[(sh, sp)] = arr * flips.get(("single", sh, sp), 1.0)
        self.singles = singles
        return c

    def _reference_energy(self):
        r"""Build the spin-blocked tensors and return the projected sen-o energy."""
        self.t1, self.t2 = seno_amplitudes(self.c, self.singles)
        self.ham_blocks = SpinBlockedHamiltonian(self.one_int, self.two_int, self.nocc)
        return cc_energy(self.ham_blocks, self.t1, self.t2)

    def _source_terms(self):
        r"""Return ``(b2,)``; also stores the singles residual ``R1``."""
        self.R1, b2, _ = seno_source(self.ham_blocks, self.t1, self.t2)
        return (b2,)

    def _solve_amplitudes(self, b2):
        r"""Solve the spin-blocked doubles equations; store and return ``(t,)``."""
        self.amplitudes, self.residual_norm = solve_seno(
            self.ham_blocks, b2, self.solver, self.tol, self.maxiter, self.restart
        )
        self.b2 = b2
        return (self.amplitudes,)

    def _second_order_energy(self, t, b2):
        r"""Return the PTa energy (see :func:`pta_energy`)."""
        return pta_energy(t, self.ham_blocks)

    def get_diagnostics(self):
        r"""Return sanity numbers. ``pair_source_norm`` and ``singles_residual_norm`` are the
        geminal projection equations and should be ~0 for a converged wavefunction."""
        if self.correction is None:
            self.compute_correction()
        io, iv = np.arange(self.nocc), np.arange(self.nvir)
        block = self.b2.get((0, 1, 0, 1))
        pair = 0.0 if block is None else np.max(np.abs(block[io[:, None], io[:, None], iv, iv]), initial=0.0)
        return {
            "geminal_energy": self.h0c,
            "correction": self.correction,
            "residual_norm": self.residual_norm,
            "pair_source_norm": float(pair),
            "singles_residual_norm": max((float(np.max(np.abs(a))) for a in self.R1.values()), default=0.0),
        }

    def check_wavefunction(self):
        r"""Compare every doubly excited overlap of ``wfn`` with that of ``exp(T1 + T2)|0>``.

        Returns the largest absolute difference. It should be ~0; otherwise ``wfn`` is not the
        state assumed here and the corrections are not valid.
        """
        ns, nocc = self.nspatial, self.nocc
        ref = self.wfn.get_overlap(self.ref_sd)
        occ = [(s, i) for s in (0, 1) for i in range(nocc)]
        vir = [(s, a) for s in (0, 1) for a in range(self.nvir)]
        zero = np.zeros((nocc, self.nvir))
        worst = 0.0
        for x, (si, i) in enumerate(occ):
            for sj, j in occ[x + 1:]:
                for y, (sa, a) in enumerate(vir):
                    for sb, b in vir[y + 1:]:
                        key = (si, sj, sa, sb)
                        coeff = self.t2[key][i, j, a, b] if key in self.t2 else 0.0
                        coeff += (self.t1.get((si, sa), zero)[i, a] * self.t1.get((sj, sb), zero)[j, b]
                                  - self.t1.get((si, sb), zero)[i, b] * self.t1.get((sj, sa), zero)[j, a])
                        sign, sd = _apply_ops(self.ref_sd, [
                            ("c", a + nocc + sa * ns), ("c", b + nocc + sb * ns),
                            ("a", j + sj * ns), ("a", i + si * ns)])
                        worst = max(worst, abs(sign * self.wfn.get_overlap(sd) / ref - coeff))
        return worst
