"""AP1roG-PTa: perturbative correction for AP1roG (Limacher et al., PCCP 16, 5061 (2014)).

Tensor (spatial-orbital) formulation for restricted, real orbitals.
"""

import inspect

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from fanpy.ham.restricted_chemical import RestrictedMolecularHamiltonian
from fanpy.tools import slater
from fanpy.wfn.geminal.ap1rog import AP1roG

__all__ = [
    "PTa", 
    "build_fock", 
    "geminal_energy", 
    "source_terms", 
    "apply_a_ab", 
    "apply_a_aa",
    "pta_energy", 
    "solve_pta",
]


def build_fock(one_int, two_int, nocc):
    r"""Fock matrix of the closed-shell reference determinant (spatial orbitals).

    .. math:: f_{pq} = h_{pq} + \sum_k^{occ} (2 \langle pk|qk \rangle - \langle pk|kq \rangle)
    """
    coulomb = np.einsum("pkqk->pq", two_int[:, :nocc, :, :nocc])
    exchange = np.einsum("pkkq->pq", two_int[:, :nocc, :nocc, :])
    return one_int + 2 * coulomb - exchange


def geminal_energy(one_int, fock, two_int, c, nocc):
    r"""Projected AP1roG energy :math:`\langle 0|H|\psi\rangle` (no nuclear repulsion)."""
    occ, vir = slice(0, nocc), slice(nocc, nocc + c.shape[1])
    ref = np.trace(one_int[occ, occ]) + np.trace(fock[occ, occ])
    return ref + np.sum(np.einsum("iiaa->ia", two_int[occ, occ, vir, vir]) * c)


def source_terms(fock, two_int, c, nocc):
    r"""Source vectors :math:`b_L = \langle L|H|\psi\rangle - \langle L|\psi\rangle E_{gem}`.

    For AP1roG, :math:`\psi = e^{T_p}|0\rangle`, so :math:`b_L` is the connected doubles residual
    of pair CCD evaluated at the geminal amplitudes. Returns ``(b_ab, b_aa)``: the
    alpha-beta block ``b_ab[i, j, a, b]`` for the determinants
    :math:`a^\dagger_{a\alpha} a^\dagger_{b\beta} a_{j\beta} a_{i\alpha}|0\rangle` (all i, j, a, b)
    and the (antisymmetric) same-spin block ``b_aa[i, j, a, b]`` for
    :math:`a^\dagger_{a\alpha} a^\dagger_{b\alpha} a_{j\alpha} a_{i\alpha}|0\rangle` (i<j, a<b).
    The beta-beta block equals the alpha-alpha one.
    """
    nvir = c.shape[1]
    occ, vir = slice(0, nocc), slice(nocc, nocc + nvir)
    g_oovv = two_int[occ, occ, vir, vir]
    k1 = g_oovv                                            # <ij|ab>
    k2 = two_int[occ, vir, occ, vir].transpose(0, 2, 1, 3)  # <ia|jb>
    k3 = g_oovv.transpose(0, 1, 3, 2)                      # <ij|ba>

    cc = np.einsum("ia,jb->ijab", c, c)
    c2 = cc + cc.transpose(0, 1, 3, 2)                     # c_ij^ab = c_i^a c_j^b + c_i^b c_j^a
    lin_d = c[:, None, :, None] + c[None, :, None, :]      # c_i^a + c_j^b
    lin_x = c[:, None, None, :] + c[None, :, :, None]      # c_i^b + c_j^a

    b_ab = k1 * (1 + lin_d + c2) - k2 * (lin_d + lin_x)
    b_aa = (k1 - k3) * (1 + c2) + k1 * lin_d - k3 * lin_x

    # Fock-like intermediates dressed by the geminal amplitudes.
    f_vv_dressed = fock[vir, vir] - np.einsum("ib,ibe->be", c, np.einsum("iibe->ibe", g_oovv))
    f_oo_dressed = fock[occ, occ] + np.einsum("ja,mja->mj", c, np.einsum("mjaa->mja", g_oovv))
    g_vvd = np.einsum("abdd->abd", two_int[vir, vir, vir, vir])
    g_kkij = np.einsum("kkij->kij", two_int[occ, occ, occ, occ])
    g_kkdd = np.einsum("kkdd->kd", g_oovv)

    io, iv = np.arange(nocc), np.arange(nvir)
    # i == j terms (seniority-two and pair excitations)
    b_ab[io, io] += (
        c[:, :, None] * f_vv_dressed.T[None] + c[:, None, :] * f_vv_dressed[None]
        + np.einsum("id,abd->iab", c, g_vvd)
    )
    # a == b terms
    b_ab[:, :, iv, iv] += (
        -f_oo_dressed[:, :, None] * c[:, None, :] - f_oo_dressed.T[:, :, None] * c[None]
        + np.einsum("ka,kij->ija", c, g_kkij)
    )
    # i == j and a == b terms (pair excitations)
    b_ab[io[:, None], io[:, None], iv[None, :], iv[None, :]] += np.einsum("ka,id,kd->ia", c, c, g_kkdd)
    return b_ab, b_aa


def apply_a_ab(t, fock, nocc):
    r"""Apply :math:`\langle L|F - E_0|K\rangle` to alpha-beta amplitudes ``t[i, j, a, b]``."""
    f_oo, f_vv = fock[:nocc, :nocc], fock[nocc:, nocc:]
    out = np.tensordot(t, f_vv, axes=([3], [1]))                           # f_be t_ij^ae
    out += np.tensordot(f_vv, t, axes=([1], [2])).transpose(1, 2, 0, 3)    # f_ae t_ij^eb
    out -= np.tensordot(t, f_oo, axes=([1], [0])).transpose(0, 3, 1, 2)    # f_mj t_im^ab
    out -= np.tensordot(f_oo, t, axes=([0], [0]))                          # f_mi t_mj^ab
    return out


def apply_a_aa(u, fock, nocc):
    """Apply the same operator to antisymmetric same-spin amplitudes ``u[i, j, a, b]``."""
    f_oo, f_vv = fock[:nocc, :nocc], fock[nocc:, nocc:]
    x = np.tensordot(u, f_vv, axes=([3], [1]))                              # f_be u_ij^ae
    y = np.tensordot(u, f_oo, axes=([1], [0])).transpose(0, 3, 1, 2)        # f_mj u_im^ab
    return x - x.transpose(0, 1, 3, 2) - y + y.transpose(1, 0, 2, 3)


def pta_energy(t_ab, u_aa, two_int, nocc):
    r"""Second-order energy :math:`\sum_K t_K \langle 0|H|K\rangle` (:math:`c_0 = 1`)."""
    nvir = t_ab.shape[2]
    g_oovv = two_int[:nocc, :nocc, nocc:nocc + nvir, nocc:nocc + nvir]
    e_ab = np.sum(t_ab * g_oovv)
    e_aa = 0.5 * np.sum(u_aa * (g_oovv - g_oovv.transpose(0, 1, 3, 2)))   # alpha-alpha + beta-beta
    return e_ab + e_aa


def _pair_indices(n):
    return np.triu_indices(n, k=1)


def _unpack_aa(vec, nocc, nvir):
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
    io, jo = _pair_indices(nocc)
    ia, ib = _pair_indices(nvir)
    return u[io[:, None], jo[:, None], ia[None, :], ib[None, :]].ravel()


def _solve_linear(matvec, rhs, diag, solver, tol, maxiter, restart):
    """Solve ``A x = rhs`` with GMRES (Jacobi preconditioned) or a dense direct solve."""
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
            raise RuntimeError("PTa linear solver (GMRES) did not converge (info={}).".format(info))
    return sol, np.linalg.norm(matvec(sol) - rhs) / rhs_norm


def solve_pta(fock, two_int, c, nocc, solver="gmres", tol=1e-10, maxiter=500, restart=50):
    """Solve the PTa equations; return ``(t_ab, u_aa, residual_norm, b_ab, b_aa)``."""
    nvir = c.shape[1]
    b_ab, b_aa = source_terms(fock, two_int, c, nocc)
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
    return (sol_ab.reshape(shape), _unpack_aa(sol_aa, nocc, nvir), max(res_ab, res_aa), b_ab, b_aa)


class PTa:
    r"""AP1roG-PTa correction (Limacher et al., PCCP 2014, 16, 5061).

    Solves :math:`\sum_K t_K \langle L|F - E_0|K\rangle = -\langle L|H|\psi\rangle
    + \frac{\langle L|\psi\rangle}{\langle 0|\psi\rangle}\langle 0|H|\psi\rangle` over all doubly
    excited determinants (pair and broken-pair) and returns
    :math:`E_2 = \sum_K t_K \langle 0|H|K\rangle / \langle 0|\psi\rangle`.

    Everything is evaluated with spatial-orbital tensors (cost :math:`O(o^2 v^3)` per Fock
    application, :math:`O(o v^3)` memory beyond the amplitudes) so no determinant loops and no
    auxiliary Hamiltonian are needed.

    Parameters
    ----------
    wfn : AP1roG
        Converged AP1roG wavefunction (reference = lowest ``nelec // 2`` spatial orbitals).
    ham : RestrictedMolecularHamiltonian
        Hamiltonian in the orbital basis of ``wfn`` (real, restricted orbitals).
    solver : {"gmres", "direct"}
        Jacobi-preconditioned GMRES (default) or a dense solve for small systems / checks.
    tol, maxiter, restart
        GMRES controls (relative residual tolerance, outer iterations, restart length).
    verify_params : bool
        Cross-check a few geminal coefficients against ``wfn.get_overlap``.

    Attributes
    ----------
    h0c : float
        Projected AP1roG energy (without nuclear repulsion).
    correction : float
        PTa second-order energy (after ``compute_correction``).
    residual_norm : float
        Relative residual of the linear equations (after ``compute_correction``).
    """

    def __init__(self, wfn, ham, solver="gmres", tol=1e-10, maxiter=500, restart=50,
                 verify_params=True):
        if not isinstance(wfn, AP1roG):
            raise TypeError("PTa currently supports AP1roG only.")
        if not isinstance(ham, RestrictedMolecularHamiltonian):
            raise TypeError("PTa requires a RestrictedMolecularHamiltonian (real restricted orbitals).")
        if solver not in ("gmres", "direct"):
            raise ValueError("solver must be 'gmres' or 'direct'.")
        if wfn.nelec % 2:
            raise ValueError("PTa requires an even number of electrons.")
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

    def _geminal_coefficients(self):
        params = np.asarray(self.wfn.params, dtype=float)
        nocc, nvir = self.nocc, self.nvir
        if params.shape == (nocc, self.nspatial) and np.allclose(params[:, :nocc], np.eye(nocc)):
            params = params[:, nocc:]
        if params.size != nocc * nvir:
            raise ValueError("Unexpected AP1roG parameter shape {}.".format(params.shape))
        coeffs = params.reshape(nocc, nvir)
        if self.verify_params:
            ref_sd = self.wfn.ref_sd
            if tuple(slater.occ_indices(ref_sd)) != tuple(range(nocc)) + tuple(
                    self.nspatial + i for i in range(nocc)):
                raise ValueError("Reference determinant must occupy the lowest spatial orbitals.")
            ref_overlap = self.wfn.get_overlap(ref_sd)
            for i, a in {(0, 0), (nocc - 1, nvir - 1), (nocc // 2, nvir // 2)}:
                sd = slater.excite(ref_sd, i, i + self.nspatial, nocc + a, nocc + a + self.nspatial)
                if not np.isclose(self.wfn.get_overlap(sd) / ref_overlap, coeffs[i, a], atol=1e-8):
                    raise ValueError("Geminal coefficient c[{}, {}] does not match wfn.get_overlap; "
                                     "check parameter layout and sign convention.".format(i, a))
        return coeffs

    def refresh(self):
        """Re-read the geminal and Hamiltonian; recompute the energy and source vectors."""
        self.c = self._geminal_coefficients()
        self.one_int = np.asarray(self.ham.one_int, dtype=float)
        self.two_int = np.asarray(self.ham.two_int, dtype=float)
        self.fock = build_fock(self.one_int, self.two_int, self.nocc)
        self.h0c = geminal_energy(self.one_int, self.fock, self.two_int, self.c, self.nocc)
        self.correction = None

    def compute_correction(self):
        """Solve the PTa equations and return the second-order energy correction."""
        t_ab, u_aa, residual, b_ab, b_aa = solve_pta(
            self.fock, self.two_int, self.c, self.nocc, self.solver, self.tol, self.maxiter, self.restart
        )
        self.amplitudes_ab, self.amplitudes_aa = t_ab, u_aa
        self.b_ab, self.b_aa, self.residual_norm = b_ab, b_aa, residual
        self.correction = pta_energy(t_ab, u_aa, self.two_int, self.nocc)
        return self.correction

    def get_diagnostics(self):
        """Return sanity numbers; ``pair_source_norm`` is the AP1roG residual (should be ~0)."""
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
