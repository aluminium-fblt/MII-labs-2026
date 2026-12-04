"""Якобиан softmax с защитой от потери значимости и проверка Sa(XP)."""

import csv
from decimal import Decimal, localcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def csv_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def softmax_columns(scores):
    exp = np.exp(scores - scores.max(axis=0))
    return exp / exp.sum(axis=0)


def attention(x, weights, biases):
    q, k, v = [w @ x + b for w, b in zip(weights, biases)]
    return v @ softmax_columns(k.T @ q)


def decimal_softmax(z):
    peak = max(z)
    exp = [(v - peak).exp() for v in z]
    total = sum(exp)
    return [v / total for v in exp]


def saturation(z):
    fixed_sum = sum(v.exp() for i, v in enumerate(z) if i != 2)
    midpoint = fixed_sum.ln()
    grid = sorted({Decimal(i) / 4 for i in range(-20, 401)} | {midpoint})
    rows = []
    for z3 in grid:
        y3 = decimal_softmax([*z[:2], z3, *z[3:]])[2]
        rows.append((z3, y3, y3 * (1 - y3)))
    csv_table(
        RESULTS / "softmax_saturation.csv",
        ["z3", "y3", "dy3_dz3"],
        [(z3, f"{prob:.55g}", f"{deriv:.20g}") for z3, prob, deriv in rows],
    )
    inputs, probabilities, derivatives = np.array(rows, dtype=float).T
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    left.plot(inputs, probabilities, color="#286c80")
    left.scatter(float(midpoint), 0.5, color="#ab502c", zorder=3)
    left.annotate(
        "Вероятность ½", (float(midpoint), 0.5), xytext=(12, -6), textcoords="offset points"
    )
    left.set(xlabel="Третий вход z₃", ylabel="Вероятность y₃")
    right.semilogy(inputs, derivatives, color="#286c80")
    right.scatter([float(midpoint), inputs[-1]], [0.25, derivatives[-1]], color="#ab502c", zorder=3)
    right.annotate(
        "Максимум ¼", (float(midpoint), 0.25), xytext=(17, -8), textcoords="offset points"
    )
    right.annotate(
        "z₃ = 100",
        (inputs[-1], derivatives[-1]),
        xytext=(-15, -3),
        textcoords="offset points",
        ha="right",
    )
    right.set(xlabel="Третий вход z₃", ylabel="Производная ∂y₃/∂z₃")
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "softmax_saturation.png", dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    with localcontext() as ctx:
        ctx.prec = 115
        z = [Decimal(a) for a in (-3, 1, 100, 5, -1)]
        probs = decimal_softmax(z)
        jac = [
            [a * (Decimal(i == j) - b) for j, b in enumerate(probs)] for i, a in enumerate(probs)
        ]
        assert all(abs(sum(row)) < Decimal("1e-110") for row in jac)
        csv_table(
            RESULTS / "jacobian.csv",
            ["i/j", 1, 2, 3, 4, 5],
            [[i + 1, *[f"{a:.12E}" for a in row]] for i, row in enumerate(jac)],
        )
        saturation(z)
    rng = np.random.default_rng(16)
    d, n = 4, 7
    x = rng.normal(size=(d, n))
    weights = rng.normal(size=(3, d, d))
    biases = rng.normal(size=(3, d, 1))
    seq = rng.permutation(n)
    expected = attention(x, weights, biases)[:, seq]
    actual = attention(x[:, seq], weights, biases)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)
    print("Максимальная невязка при перестановке:", np.max(abs(actual - expected)))


if __name__ == "__main__":
    main()
