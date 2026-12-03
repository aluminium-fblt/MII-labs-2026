"""Ансамбли B=A+A.T; одно центральное расстояние с каждой матрицы."""

import csv
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
COUNT = 5000


def csv_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def central_gaps(values):
    right = values.shape[-1] // 2
    return values[..., right] - values[..., right - 1]


def wigner_cdf(x):
    return -np.expm1(-np.pi * x**2 / 4)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(202612)
    stats = []
    samples = {}
    for key_prefix, law in (("gaussian", "Гаусс"), ("rademacher", "Бернулли")):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True)
        for col, n in enumerate((2, 4, 16)):
            shape = (COUNT, n, n)
            source = (
                rng.normal(size=shape)
                if key_prefix == "gaussian"
                else rng.choice([-1.0, 1.0], size=shape)
            )
            values = np.linalg.eigvalsh(source + source.swapaxes(-1, -2))
            gap = central_gaps(values)
            coincident = np.abs(gap) < 1e-12
            scaled = gap / gap.mean()
            key = f"{key_prefix}_{n}"
            samples[f"{key}_eigenvalues"] = values
            samples[f"{key}_gaps"] = gap
            samples[f"{key}_normalized"] = scaled
            s = np.sort(scaled)
            theory = wigner_cdf(s)
            k = np.arange(len(s))
            distance = max(np.max((k + 1) / COUNT - theory), np.max(theory - k / COUNT))
            stats.append(
                [
                    law,
                    n,
                    COUNT,
                    gap.mean(),
                    s.mean(),
                    coincident.mean(),
                    distance,
                    np.count_nonzero(s < 0.1),
                ]
            )
            ax = axes[col]
            bins = np.arange(0, max(4.5, s.max() + 0.15), 0.12)
            ax.hist(s, bins=bins, density=True, color="#447a95", alpha=0.8, label="Опыт")
            grid = np.linspace(0, 4.5, 400)
            ax.plot(
                grid,
                np.pi * grid / 2 * np.exp(-np.pi * grid**2 / 4),
                color="#b44327",
                label="Вигнер",
            )
            ax.set(title=f"{law}, {n} × {n}", xlim=(0, 4.5), xlabel="Нормированное расстояние")
            if col == 0:
                ax.set_ylabel("Плотность")
            ax.legend()
        fig.tight_layout()
        filename = f"{key_prefix}_spacing.png"
        fig.savefig(FIGURES / filename, dpi=150)
        plt.close(fig)
    csv_table(
        RESULTS / "summary.csv",
        [
            "ensemble",
            "n",
            "count",
            "raw_mean",
            "scaled_mean",
            "p_zero",
            "cdf_distance",
            "count_s_below_0.1",
        ],
        stats,
    )
    np.savez_compressed(RESULTS / "spectra.npz", **samples)
    cases = np.array(list(itertools.product((-1, 1), repeat=4))).reshape(-1, 2, 2)
    symmetric = cases + cases.swapaxes(-1, -2)
    # Для симметричной матрицы 2 × 2 квадрат расстояния равен дискриминанту.
    squared_gaps = (symmetric[:, 0, 0] - symmetric[:, 1, 1]) ** 2 + 4 * symmetric[:, 0, 1] ** 2
    squared_values, counts = np.unique(squared_gaps, return_counts=True)
    values = np.sqrt(squared_values)
    probabilities = counts / len(cases)
    mean_gap = values @ probabilities
    csv_table(
        RESULTS / "exact.csv",
        ["gap", "scaled_gap", "probability"],
        zip(values, values / mean_gap, probabilities),
    )


if __name__ == "__main__":
    main()
