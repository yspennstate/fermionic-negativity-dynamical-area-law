"""Exact finite checks and figure data for the paper.  NumPy and Matplotlib only.
python checks.py          writes checks.txt and figures/*.pdf
"""
import itertools, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
OUT = open(os.path.join(HERE, "checks.txt"), "w")
rng = np.random.default_rng(20261230)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")


def nuc(m):
    return np.linalg.svd(m, compute_uv=False).sum()


# ---------- Fock space ----------
def majoranas(n):
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1.0, -1.0]).astype(complex)
    g = []
    for k in range(n):
        for P in (X, Y):
            m = np.eye(1, dtype=complex)
            for j in range(n):
                m = np.kron(m, Z if j < k else (P if j == k else np.eye(2)))
            g.append(m)
    return g


class Twist:
    """R multiplies a monomial in distinct Majoranas by i^(number of letters in A)."""

    def __init__(self, n, na):
        self.g = majoranas(n)
        self.dim = 2 ** n
        self.na = na
        mons, ph = [], []
        for S in itertools.product((0, 1), repeat=2 * n):
            m = np.eye(self.dim, dtype=complex)
            for j, b in enumerate(S):
                if b:
                    m = m @ self.g[j]
            mons.append(m.ravel())
            ph.append(1j ** sum(S[:2 * na]))
        self.M = np.array(mons)
        self.ph = np.array(ph)

    def R(self, W):
        c = self.M.conj() @ W.ravel() / self.dim
        return ((c * self.ph) @ self.M).reshape(self.dim, self.dim)

    def E(self, rho):
        return np.log(nuc(self.R(rho)))


def generator(g, h, ell):
    H = sum(0.5j * h[i, j] * g[i] @ g[j] for i in range(len(g)) for j in range(len(g)))
    Ls = [sum(row[j] * g[j] for j in range(len(g))) for row in ell]
    LL = sum(L.conj().T @ L for L in Ls)

    def f(r):
        return -1j * (H @ r - r @ H) + sum(L @ r @ L.conj().T for L in Ls) - 0.5 * (LL @ r + r @ LL)
    return f


def rate_checks():
    n, na = 4, 2
    T = Twist(n, na)
    par = np.diag([(-1.0) ** bin(k).count("1") for k in range(T.dim)])
    pts = []
    for trial in range(240):
        rk = int(rng.integers(1, 6))
        psi = rng.normal(size=(T.dim, rk)) + 1j * rng.normal(size=(T.dim, rk))
        rho = psi @ psi.conj().T
        rho = rho + par @ rho @ par
        rho /= np.trace(rho).real
        h = rng.normal(size=(2 * n, 2 * n)) * rng.choice([0, 1])
        h = h - h.T
        nc = int(rng.integers(1, 5))
        ell = (rng.normal(size=(nc, 2 * n)) + 1j * rng.normal(size=(nc, 2 * n))) * rng.choice([0, 0.5, 1])
        a = 2 * na
        bound = 2 * nuc(h[:a, a:]) + 8 * nuc(ell[:, :a].conj().T @ ell[:, a:])
        f = generator(T.g, h, ell)
        eps = 1e-6
        r1 = f(rho)
        rho2 = rho + eps * r1 + 0.5 * eps ** 2 * f(r1)
        pts.append((bound, (T.E(rho2) - T.E(rho)) / eps))
    pts = np.array(pts)
    say("rate bound: trials", len(pts), "violations", int((pts[:, 1] > pts[:, 0] + 1e-4).sum()),
        "largest ratio %.4f" % np.max(pts[:, 1] / np.maximum(pts[:, 0], 1e-9)))
    # two mode formulas
    T2 = Twist(2, 1)
    g = T2.g
    a, b = (g[0] + 1j * g[1]) / 2, (g[2] + 1j * g[3]) / 2
    vac = np.eye(4) - 0
    Pvac = (a @ a.conj().T) @ (b @ b.conj().T)
    worst = 0
    for u, v in [(1.0, .3), (.7, 2.0), (1.0, .05), (.2, 5.0)]:
        L = u * a + v * b
        LL = L.conj().T @ L
        rho = a.conj().T @ Pvac @ a      # mode a filled
        f = lambda r: L @ r @ L.conj().T - 0.5 * (LL @ r + r @ LL)
        eps = 1e-6
        num = (T2.E(rho + eps * f(rho) + eps ** 2 / 2 * f(f(rho))) - T2.E(rho)) / eps
        worst = max(worst, abs(num - (np.sqrt(u ** 4 + u ** 2 * v ** 2) - u ** 2)))
        r, dt = rho.copy(), 1e-3
        for _ in range(1000):
            k1 = f(r); k2 = f(r + dt / 2 * k1); k3 = f(r + dt / 2 * k2); k4 = f(r + dt * k3)
            r = r + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        worst = max(worst, abs(T2.E(r) - pair_E(u, v, 1.0)))
    say("two mode loss formula against the 4 by 4 density matrix: largest error %.2e" % worst)
    return pts


def pair_E(u, v, t):
    """jump u a + v b, mode a (in A) filled, b (in B) empty."""
    g2 = u * u + v * v
    k = (1 - np.exp(-g2 * t / 2)) / g2
    x, y = 1 - u * u * k, -u * v * k
    p0 = 1 - x * x - y * y
    return np.log(x * x + y * y + np.sqrt(p0 ** 2 + 4 * (x * y) ** 2))


def shells_E(d, alpha, K, ts, c0=1.0):
    """one filled site, K dyadic shells of r^d jumps c0 r^-alpha (a + sum b_j)."""
    G = np.zeros((K + 1, K + 1))
    for k in range(1, K + 1):
        r = 2.0 ** k
        nn = r ** d
        w = np.zeros(K + 1)
        w[0], w[k] = 1, np.sqrt(nn)
        G += nn * c0 ** 2 * r ** (-2 * alpha) * np.outer(w, w)
    e, U = np.linalg.eigh(G)
    e = np.maximum(e, 0)
    out = []
    for t in ts:
        psi = U @ (np.exp(-e * t / 2) * U[0])
        x2, y2 = psi[0] ** 2, (psi[1:] ** 2).sum()
        p0 = max(0.0, 1 - x2 - y2)
        out.append(np.log(x2 + y2 + np.sqrt(p0 ** 2 + 4 * x2 * y2)))
    r0 = np.sqrt(G[0, 0] ** 2 + (G[1:, 0] ** 2).sum()) - G[0, 0]
    return np.array(out), r0


def hadamard(n):
    H = np.ones((1, 1))
    while len(H) < n:
        H = np.block([[H, H], [H, -H]])
    return H


def planar_blocks():
    """nuclear norm of the crossing block in one dimension, half chain cut"""
    Ls = [2 ** k for k in range(3, 11)]
    res = {}
    for alpha in (1.25, 1.5, 2.0):
        uni, ran, had = [], [], []
        for N in Ls:
            i = np.arange(1, N // 2 + 1)
            dist = i[:, None] + i[None, :] - 1.0
            K = dist ** (-alpha)
            uni.append(nuc(K))
            ran.append(np.mean([nuc(K * rng.choice([-1, 1], size=K.shape)) for _ in range(3)]))
            H = np.zeros_like(K)
            r = 1
            while 2 * r - 1 <= N // 2:
                H[r - 1:2 * r - 1, r - 1:2 * r - 1] = hadamard(r) * (4.0 * r) ** (-alpha)
                r *= 2
            had.append(nuc(H))
            assert abs(uni[-1] - np.sum((2 * i - 1.0) ** (-alpha))) < 1e-8
        res[alpha] = (uni, ran, had)
        say("d=1 alpha", alpha, "uniform %.3f -> %.3f" % (uni[0], uni[-1]), "random signs %.3f -> %.3f" % (ran[0], ran[-1]),
            "Hadamard %.3f -> %.3f" % (had[0], had[-1]))
    return Ls, res


def main():
    pts = rate_checks()
    # figure: thresholds
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    d = np.linspace(1, 10, 200)
    ax[0].plot(d, d + 1, "k:", label=r"$d+1$")
    ax[0].plot(d, d / 2 + 1, "k--", label=r"$d/2+1$ (plane cut)")
    ax[0].plot(d, np.maximum(d / 2 + 1, 3 * d / 4), "k-", label=r"$\max(d/2+1,\,3d/4)$ (all cuts)")
    ax[0].plot(d, d / 2, color="0.6", lw=1, label=r"$d/2$")
    ax[0].set_xlabel(r"dimension $d$"); ax[0].set_ylabel(r"decay exponent $\alpha$")
    ax[0].legend(fontsize=7, loc="upper left")
    for dd, ls in ((2, ":"), (4, "--"), (8, "-")):
        al = np.linspace(dd / 2, dd + 1, 300)
        e = np.maximum(0, np.maximum(dd / 2 + 1 - al, 1.5 * dd - 2 * al))
        ax[1].plot(al / dd, e, "k" + ls, label=r"$d=%d$" % dd)
    ax[1].set_xlabel(r"$\alpha/d$"); ax[1].set_ylabel(r"growth exponent $\max(e(\alpha),0)$"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "thresholds.pdf")); plt.close(fig)
    # figure: bound scatter
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.plot(pts[:, 0], pts[:, 1], "k.", ms=3)
    m = pts[:, 0].max()
    ax.plot([0, m], [0, m], "k-", lw=.8); ax.axhline(0, color="0.7", lw=.6)
    ax.set_xlabel(r"$2\|h_{AB}\|_1+8\|C\|_1$"); ax.set_ylabel(r"$d\mathcal{E}/dt$")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "bound.pdf")); plt.close(fig)
    # figure: blocks
    Ls, res = planar_blocks()
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4))
    for ax, al in zip(axs, (1.25, 1.5, 2.0)):
        for y, st, lb in zip(res[al], ("k:", "k-", "k--"), ("equal signs", "random signs", "Hadamard blocks")):
            ax.semilogx(Ls, y, st, marker="o", ms=2.5, base=2, label=lb)
        ax.set_title(r"$\alpha=%g$" % al, fontsize=9); ax.set_xlabel(r"$L$")
    axs[0].set_ylabel(r"$\|h_{AB}\|_1$"); axs[0].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "blocks.pdf")); plt.close(fig)
    # figure: burst, d=6, alpha between d/2+1=4 and 3d/4=4.5
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ts = np.concatenate([[0], np.logspace(-9, 0.5, 400)])
    dd, al = 6, 4.2
    late, init = [], []
    Ks = list(range(2, 15))
    for K in Ks:
        E, r0 = shells_E(dd, al, K, ts)
        init.append(r0)
        e2, _ = shells_E(dd, al, K, np.array([1.0, 1.0001]))
        late.append((e2[1] - e2[0]) / 1e-4)
        if K in (3, 6, 10):
            ax[0].semilogx(ts[1:], E[1:], {3: "k:", 6: "k--", 10: "k-"}[K], label=r"$r\leq 2^{%d}$" % K)
    ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel(r"$\mathcal{E}(t)$"); ax[0].legend(fontsize=7)
    ax[1].semilogy(Ks, init, "ko-", ms=3, label=r"rate at $t=0$")
    ax[1].semilogy(Ks, np.maximum(np.abs(late), 1e-6), "k^--", ms=3, label=r"$|$rate$|$ at $t=1$")
    ax[1].set_xlabel(r"$\log_2$ of the largest scale"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "burst.pdf")); plt.close(fig)
    say("burst d=6 alpha=4.2: rate at 0", ["%.2f" % x for x in init], "rate at 1", ["%.4f" % x for x in late])
    sl = np.log2(init[-1] / init[-2])
    say("last doubling exponent %.4f, predicted 3d/2-2alpha = %.4f" % (sl, 1.5 * dd - 2 * al))


main()
OUT.close()
