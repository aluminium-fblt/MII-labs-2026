"""Ансамбли B=A+A.T; одно центральное расстояние с каждой матрицы."""
import itertools

import matplotlib.pyplot as plt
import numpy as np

from shared import ROOT, csv_table

OUT = ROOT / "lab2"
COUNT = 5000


def central_gaps(a):
    values = np.linalg.eigvalsh(a + a.swapaxes(-1, -2))
    right = values.shape[-1] // 2
    return values[..., right] - values[..., right - 1]


def wigner_cdf(x):
    return -np.expm1(-np.pi * x**2 / 4)


def main():
    rng = np.random.default_rng(202612)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), sharex=True)
    stats = []
    for row, law in enumerate(("Гаусс", "Бернулли")):
        for col, n in enumerate((2, 4, 16)):
            shape = (COUNT, n, n)
            source = rng.normal(size=shape) if row == 0 else rng.choice([-1., 1.], size=shape)
            gap = central_gaps(source)
            gap[np.abs(gap) < 1e-12] = 0
            s = np.sort(gap / gap.mean())
            theory = wigner_cdf(s)
            k = np.arange(len(s))
            distance = max(np.max((k + 1) / COUNT - theory), np.max(theory - k / COUNT))
            stats.append([law, n, COUNT, gap.mean(), s.mean(), np.mean(s == 0), distance])
            ax = axes[row, col]
            bins = np.arange(0, max(4.5, s.max() + .15), .12)
            ax.hist(s, bins=bins, density=True, color="#447a95", alpha=.8, label="Опыт")
            grid = np.linspace(0, 4.5, 400)
            ax.plot(grid, np.pi * grid / 2 * np.exp(-np.pi * grid**2 / 4), color="#b44327", label="Вигнер")
            ax.set(title=f"{law}, {n} × {n}", xlim=(0, 4.5), xlabel="Нормированное расстояние")
            if col == 0:
                ax.set_ylabel("Плотность")
            ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "spacing.png", dpi=150)
    plt.close(fig)
    csv_table(OUT / "summary.csv", ["ensemble","n","count","raw_mean","scaled_mean","p_zero","cdf_distance"], stats)
    cases = np.array(list(itertools.product([-1., 1.], repeat=4))).reshape(-1, 2, 2)
    raw = central_gaps(cases)
    values, counts = np.unique(np.round(raw, 12), return_counts=True)
    assert np.array_equal(counts, [4, 8, 4])
    csv_table(OUT / "exact.csv", ["gap","scaled_gap","probability"], zip(values, values/raw.mean(), counts/16))


if __name__ == "__main__":
    main()
