import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# config
K = 16            # highest input frequency
K_MIN = 9         # lowest input frequency
N_FINE = 1024     # reference grid
S_TRAIN = 32      # train grid: represents frequencies up to S_TRAIN/2 = K
S_TEST = 128      # test grid: represents up to 64 > 2K, sees all target energy
N_TRAIN = 1000
N_TEST = 100
EPS_LIST = [0.0, 0.25, 0.5, 1.0]
SEED = 0

rng = np.random.default_rng(SEED)
x_fine = np.linspace(0.0, 2.0 * np.pi, N_FINE, endpoint=False)


def sample_inputs(n: int) -> np.ndarray:
    """Random periodic inputs a(x) = sum_{k=9..16} a_k cos(kx) + b_k sin(kx),
    a_k, b_k ~ N(0, 1), normalized to unit standard deviation so that eps has the
    same meaning for every sample."""
    a = np.zeros((n, N_FINE))
    for k in range(K_MIN, K + 1):
        ak = rng.normal(0.0, 1.0, size=(n, 1))
        bk = rng.normal(0.0, 1.0, size=(n, 1))
        a += ak * np.cos(k * x_fine) + bk * np.sin(k * x_fine)
    return a / a.std(axis=1, keepdims=True)


def apply_operator(a: np.ndarray, eps: float) -> np.ndarray:
    """u = a + eps a^2, computed exactly on the fine grid (pointwise)."""
    return a + eps * a ** 2


def subsample(f: np.ndarray, s: int) -> np.ndarray:
    """Coarse data = fine solution sampled on every (N_FINE//s)-th point,
    the same protocol Kovachki et al. use to create their coarse resolutions."""
    return f[:, :: N_FINE // s]


def energy_spectrum(u: np.ndarray) -> np.ndarray:
    """Mean energy per frequency |u_hat(k)|^2, k = 0..N_FINE//2."""
    u_hat = np.fft.rfft(u, axis=1) / N_FINE
    return (np.abs(u_hat) ** 2).mean(axis=0)


def unseen_energy(u: np.ndarray, k_limit: int) -> float:
    """Fraction of target energy at frequencies above the train-grid limit."""
    spec = energy_spectrum(u)
    return spec[k_limit + 1 :].sum() / spec[1:].sum()  # k=0 (mean) excluded


if __name__ == "__main__":
    a_train = sample_inputs(N_TRAIN)
    a_test = sample_inputs(N_TEST)
    fractions = {}
    for eps in EPS_LIST:
        u_train = apply_operator(a_train, eps)
        u_test = apply_operator(a_test, eps)
        fractions[eps] = unseen_energy(u_test, K)
        np.savez_compressed(
            f"controlset_eps{eps:.2f}.npz",
            train_a=subsample(a_train, S_TRAIN),
            train_u=subsample(u_train, S_TRAIN),
            test_a=subsample(a_test, S_TEST),
            test_u=subsample(u_test, S_TEST),
            test_a_fine=a_test,
            test_u_fine=u_test,
            x_fine=x_fine,
        )
        print(f"eps={eps:4.2f}  unseen energy = {100*fractions[eps]:5.2f}%")

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    idx = 3  # one fixed test sample

    ax = axes[0]
    ax.plot(x_fine, a_test[idx], "k-", lw=1)
    ax.set_title("Input $a$: frequencies 9..16 only")
    ax.set_xlabel("$x$")

    ax = axes[1]
    for eps, c in zip([0.0, 1.0], ["tab:blue", "tab:red"]):
        u = apply_operator(a_test[idx : idx + 1], eps)
        ax.plot(x_fine, u[0], c=c, lw=1, label=f"target $u$, $\\epsilon$={eps:g}")
    xc = x_fine[:: N_FINE // S_TRAIN]
    uc = apply_operator(a_test[idx : idx + 1], 1.0)[0, :: N_FINE // S_TRAIN]
    ax.plot(xc, uc, "r.", ms=5, label="train grid (32 pts)")
    ax.set_title("Targets, with coarse train samples")
    ax.set_xlabel("$x$")
    ax.legend(fontsize=7)

    ax = axes[2]
    ks = np.arange(0, 65)
    for eps in EPS_LIST:
        spec = energy_spectrum(apply_operator(a_test, eps))
        ax.semilogy(ks[1:], spec[1:65] + 1e-18, lw=1,
                    label=f"$\\epsilon$={eps:g} ({100*fractions[eps]:.0f}% unseen)")
    ax.axvline(K, color="k", ls="--", lw=1)
    ax.text(K + 0.5, 1e-7, "train-grid limit", fontsize=7, rotation=90)
    ax.set_xlim(1, 36)
    ax.set_title("Target energy per frequency")
    ax.set_xlabel("frequency $k$")
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig("examples.png", dpi=200)
    print("wrote examples.png")
