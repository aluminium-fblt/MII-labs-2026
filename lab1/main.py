"""Разложение симметричной матрицы и сходимость вращений Якоби."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mii import eigh


def convergence():
    folder = Path(__file__).resolve().parent
    results = folder / "results"
    figures = folder / "figures"
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    indices = np.arange(5)
    matrix = 1 + 3 * (indices[:, None] + indices[None, :])
    tolerances = (1e-4, 1e-12, 1e-22)
    norms = []
    eigh(matrix, epsilon=min(tolerances), off_norm_history=norms)
    squared = np.square(norms)
    steps = np.arange(len(squared))
    with (results / "jacobi_convergence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["rotations", "off_diagonal_sum_squares"])
        writer.writerows(zip(steps, squared))
    fig, ax = plt.subplots(figsize=(7.3, 4.5), layout="constrained")
    ax.semilogy(steps, squared, ".-", color="#263f52", label="Сумма квадратов S")
    for tol, color in zip(tolerances, ("#b45624", "#22756a", "#805596")):
        stop = np.flatnonzero(squared < tol)[0]
        ax.axhline(tol, color=color, ls=":", lw=1.2)
        ax.scatter(
            stop, squared[stop], color=color, zorder=3, label=f"ε = {tol:.0e}, поворотов: {stop}"
        )
    ax.set(xlabel="Число поворотов", ylabel="Сумма квадратов вне диагонали", xticks=steps[::2])
    ax.legend()
    fig.savefig(figures / "jacobi_convergence.png", dpi=150)
    plt.close(fig)


def main():
    matrix = np.array([[2.0, 1.0], [1.0, 2.0]])
    values, vectors = eigh(matrix, epsilon=1e-12)
    residual = np.linalg.norm(matrix @ vectors - vectors * values)
    print("Собственные значения:", values)
    print("Собственные векторы (столбцы):\n", vectors)
    print(f"Норма невязки: {residual:.3e}")
    convergence()


if __name__ == "__main__":
    main()
