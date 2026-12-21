"""3D Bayesian belief map: linear regression on fixed compact basis functions, information form.

    f(z) = w^T psi(z),  w ~ N(0, sigma_p^2 I),  y_n = f(z_n) + eps,  eps ~ N(0, sigma_n^2)
    Lambda = sigma_p^-2 I + sigma_n^-2 sum psi psi^T,   eta = sigma_n^-2 sum psi y
    mu(z) = psi^T Lambda^-1 eta,  sigma^2(z) = psi^T Lambda^-1 psi,  h(z) = -(mu + beta sigma)

Differences from UNISON's 2D map, all forced by 3D:
  * Sparse storage of the data part A (scipy CSR); a dense K x K matrix is infeasible.
  * Scan increments (dA, db) are computed once per scan and added by every agent that
    receives the scan (equivalently, agents broadcast increments instead of raw points;
    each scan still enters each map once).
  * Kernels: 'gauss' (UNISON: exp(-rho^2 / 2 l^2), cut at 3l) or 'wendland'
    (C2 compactly supported, (1 - t)^4 (4t + 1), t = rho / R; smooth at the cut-off).
  * Local window solve with a configurable margin (accuracy vs. cost: margin 1x support).

Forgetting (before each step's updates): Lambda <- lam Lambda + (1 - lam) sigma_p^-2 I,
eta <- lam eta, done in O(1) by storing Lambda = sigma_p^-2 I + c A, eta = c b.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, solve_triangular


@dataclass
class MapParams:
    lo: tuple = (-0.4, -0.4, -0.4)     # lattice lower corner (arena plus a margin)
    hi: tuple = (2.4, 2.4, 2.4)
    s: float = 0.1                     # lattice spacing
    kernel: str = "wendland"           # 'wendland' (default) or 'gauss'
    ell: float = 0.1                   # gauss width
    cut: float = 0.3                   # gauss cut-off radius (support)
    R: float = 0.3                     # wendland support radius
    sigma_p2: float = 1.0
    sigma_n2: float = 0.3
    tau: float = 1.0                   # memory time (s)
    dt: float = 0.03
    beta: float = 2.0
    q_reach: float = 0.1               # farthest query distance from the window centre
    margin_mult: float = 1.0           # window half-width = q_reach + margin_mult * support

    @property
    def support(self) -> float:
        return self.cut if self.kernel == "gauss" else self.R

    @property
    def lam(self) -> float:
        return float(np.exp(-self.dt / self.tau))


class Lattice:
    def __init__(self, mp: MapParams):
        self.mp = mp
        self.lo = np.asarray(mp.lo, float)
        self.n3 = np.floor((np.asarray(mp.hi) - self.lo) / mp.s + 1e-9).astype(int) + 1
        self.K = int(np.prod(self.n3))
        rad = int(np.ceil(mp.support / mp.s)) + 1
        g = np.arange(-rad, rad + 1)
        self.offsets = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)

    def flat(self, idx3: np.ndarray) -> np.ndarray:
        return (idx3[..., 0] * self.n3[1] + idx3[..., 1]) * self.n3[2] + idx3[..., 2]

    def centre(self, idx3: np.ndarray) -> np.ndarray:
        return self.lo + idx3 * self.mp.s

    def features(self, Z: np.ndarray, grad: bool = False):
        """Sparse features of points Z (P, 3): rows, global cols, values (and gradients)."""
        mp = self.mp
        base = np.rint((Z - self.lo) / mp.s).astype(int)                  # (P, 3)
        idx3 = base[:, None, :] + self.offsets[None, :, :]                 # (P, O, 3)
        inb = np.all((idx3 >= 0) & (idx3 < self.n3), axis=-1)
        diff = Z[:, None, :] - self.centre(idx3)                           # (P, O, 3)
        rho = np.sqrt((diff ** 2).sum(-1))
        if mp.kernel == "gauss":
            keep = inb & (rho < mp.cut)
            val = np.exp(-rho ** 2 / (2 * mp.ell ** 2))
            gfac = -val / mp.ell ** 2                                      # grad = gfac * diff
        else:
            t = rho / mp.R
            keep = inb & (t < 1.0)
            one = np.clip(1.0 - t, 0.0, None)
            val = one ** 4 * (4 * t + 1)
            gfac = -20.0 * one ** 3 / mp.R ** 2
        rows, oi = np.nonzero(keep)
        cols = self.flat(idx3[rows, oi])
        vals = val[rows, oi]
        if not grad:
            return rows, cols, vals
        grads = gfac[rows, oi, None] * diff[rows, oi]
        return rows, cols, vals, grads

    def window(self, p: np.ndarray, half: float) -> np.ndarray:
        """Flat indices of lattice centres with |c - p|_inf <= half."""
        lo_i = np.maximum(np.ceil((p - half - self.lo) / self.mp.s - 1e-9).astype(int), 0)
        hi_i = np.minimum(np.floor((p + half - self.lo) / self.mp.s + 1e-9).astype(int), self.n3 - 1)
        ax = [np.arange(lo_i[d], hi_i[d] + 1) for d in range(3)]
        idx3 = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        return self.flat(idx3)


@dataclass
class ScanIncrement:
    dA: sp.csr_matrix
    db_idx: np.ndarray
    db_val: np.ndarray
    n_points: int


def scan_increment(lat: Lattice, pts: np.ndarray, y: np.ndarray, chunk: int = 4000) -> ScanIncrement:
    """(sigma_n^-2 Psi^T Psi, sigma_n^-2 Psi^T y) for one labelled scan (chunked for memory)."""
    mp = lat.mp
    dA = sp.csr_matrix((lat.K, lat.K))
    db = np.zeros(lat.K)
    for a in range(0, pts.shape[0], chunk):
        P = pts[a:a + chunk]
        rows, cols, vals = lat.features(P)
        Psi = sp.csr_matrix((vals, (rows, cols)), shape=(P.shape[0], lat.K))
        dA = dA + (Psi.T @ Psi).tocsr()
        db += np.asarray(Psi.T @ y[a:a + chunk]).ravel()
    dA = dA / mp.sigma_n2
    db = db / mp.sigma_n2
    nz = np.nonzero(db)[0]
    return ScanIncrement(dA, nz, db[nz], pts.shape[0])


class BeliefMap:
    """One agent's map."""

    def __init__(self, lat: Lattice):
        self.lat = lat
        self.mp = lat.mp
        self.A = sp.csr_matrix((lat.K, lat.K))
        self.b = np.zeros(lat.K)
        self.c = 1.0
        self._sol = None
        self.m_glob = np.zeros(lat.K)      # running estimate of the posterior mean (all weights)

    # -------------------------------------------------------------- updates
    def forget(self):
        self.c *= self.mp.lam

    def add(self, incs: list[ScanIncrement]):
        if not incs:
            return
        dA = incs[0].dA
        for inc in incs[1:]:
            dA = dA + inc.dA
        self.A = self.A + dA * (1.0 / self.c)
        for inc in incs:
            self.b[inc.db_idx] += inc.db_val / self.c
        if self.c < 1e-8:
            self.A = self.A * self.c
            self.b *= self.c
            self.c = 1.0

    def prune(self, tol: float = 1e-6):
        """Drop data entries whose current (forgotten) value is below tol."""
        A = self.A
        A.data[np.abs(A.data) * self.c < tol] = 0.0
        A.eliminate_zeros()
        self.b[np.abs(self.b) * self.c < tol] = 0.0

    # ---------------------------------------------------------------- solve
    def relax(self, iters: int = 3):
        """A few warm-started conjugate-gradient iterations on the full system Lambda m = eta.

        Weights untouched by data stay at 0 (their exact mean). Keeps
        m_glob close to the true posterior mean, so that the local window can fix its
        outer weights at m_glob instead of at the prior mean (the dominant window error).
        """
        if iters <= 0:
            return
        A = self.A
        ip = 1.0 / self.mp.sigma_p2
        c = self.c

        def mv(x):
            return ip * x + c * (A @ x)

        diag = ip + c * A.diagonal()
        x = self.m_glob
        r = c * self.b - mv(x)
        z = r / diag
        pdir = z.copy()
        rz = r @ z
        for _ in range(iters):
            Ap = mv(pdir)
            alpha = rz / max(pdir @ Ap, 1e-300)
            x += alpha * pdir
            r -= alpha * Ap
            z = r / diag
            rz_new = r @ z
            pdir = z + (rz_new / max(rz, 1e-300)) * pdir
            rz = rz_new

    def solve(self, p: np.ndarray, margin_mult: float | None = None, q_reach: float | None = None,
              boundary: str = "glob"):
        """Factorise the window around p.

        Weights outside the window are fixed: at m_glob (boundary='glob', default; set by
        relax()) or at the prior mean 0 (boundary='zero', UNISON's choice). Either way the
        window posterior is conditional, so sigma is slightly under-estimated.
        """
        mp = self.mp
        mm = mp.margin_mult if margin_mult is None else margin_mult
        qr = mp.q_reach if q_reach is None else q_reach
        w = self.lat.window(p, qr + mm * mp.support)
        Arows = self.A[w]
        Aw = Arows[:, w].toarray()
        Lam = self.c * Aw
        Lam[np.diag_indices_from(Lam)] += 1.0 / mp.sigma_p2
        L = cholesky(Lam, lower=True, check_finite=False)
        eta = self.c * self.b[w]
        if boundary == "glob":
            mo = self.m_glob.copy()
            mo[w] = 0.0
            eta = eta - self.c * (Arows @ mo)
        m = solve_triangular(L, solve_triangular(L, eta, lower=True, check_finite=False),
                             lower=True, trans="T", check_finite=False)
        pos = np.full(self.lat.K, -1, dtype=np.int64)
        pos[w] = np.arange(w.size)
        self._sol = (w, L, m, pos)
        return w.size

    def query(self, Z: np.ndarray, beta: float | None = None):
        """mu, sigma, h, grad h at points Z (Q, 3); requires solve() first.

        Returns a dict; 'outside' counts feature entries that fell outside the window
        (those are treated as fixed at the prior mean, i.e. dropped).
        """
        beta = self.mp.beta if beta is None else beta
        w, L, m, pos = self._sol
        n = w.size
        Q = Z.shape[0]
        rows, cols, vals, grads = self.lat.features(Z, grad=True)
        wp = pos[cols]
        ok = wp >= 0
        Psi = np.zeros((n, Q))
        Psi[wp[ok], rows[ok]] = vals[ok]
        V = solve_triangular(L, Psi, lower=True, check_finite=False)       # L^-1 psi
        U = solve_triangular(L, V, lower=True, trans="T", check_finite=False)  # Lambda^-1 psi
        mu = Psi.T @ m
        sig = np.sqrt(np.maximum((V ** 2).sum(0), 1e-30))
        gmu = np.zeros((Q, 3))
        gsg = np.zeros((Q, 3))
        np.add.at(gmu, rows[ok], grads[ok] * m[wp[ok], None])
        np.add.at(gsg, rows[ok], grads[ok] * U[wp[ok], rows[ok], None])
        gsg /= sig[:, None]
        h = -(mu + beta * sig)
        gh = -(gmu + beta * gsg)
        return {"mu": mu, "sigma": sig, "h": h, "grad_h": gh, "grad_mu": gmu,
                "grad_sigma": gsg, "outside": int((~ok).sum())}

    def prior_sigma(self, Z: np.ndarray) -> np.ndarray:
        rows, _, vals = self.lat.features(Z)
        s2 = np.zeros(Z.shape[0])
        np.add.at(s2, rows, vals ** 2)
        return np.sqrt(self.mp.sigma_p2 * s2)
