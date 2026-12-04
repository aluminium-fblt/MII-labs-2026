"""Численные градиенты для трёх моделей; сравнение методов на одной выборке."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
X = np.array([0.03, 0.19, 0.34, 0.46, 0.78, 0.81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([0.67, 0.85, 1.05, 1.0, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])
INITIAL = {
    "line": [0.2, 0.5],
    "quadratic": [-0.1, 0.4, 0.5],
    "relu": [1.0, -0.3, -1.0, 0.85, 0.3, -0.4, 1.0],
}
# Для ReLU порядок: w11,b11,w12,b12,w21,w22,b21.
WEIGHTS = {"line": [0], "quadratic": [0, 1], "relu": [0, 2, 4, 5]}
EPOCHS = 700


def csv_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def landscape(z):
    return 1 - 0.5 * np.exp(-10 * (z - 0.65) ** 2) - 0.45 * np.exp(-50 * (z - 0.35) ** 2)


def golden(f, a, b, tol=1e-11):
    if not (math.isfinite(a) and math.isfinite(b) and a < b and math.isfinite(tol) and tol > 0):
        raise ValueError("Нужны конечные границы a < b и положительный конечный допуск.")
    ratio = (math.sqrt(5) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol and a < c < d < b:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = f(d)
    return (a + b) / 2


def predict(model, theta, x):
    # Каждая строка задаёт набор весов. Последняя ось служит для значений x.
    coefficients = np.atleast_2d(theta).T[:, :, None]
    if model == "line":
        slope, intercept = coefficients
        return slope * x + intercept
    if model == "quadratic":
        a, b, c = coefficients
        return (a * x + b) * x + c
    if model != "relu":
        raise ValueError(f"Неизвестная модель: {model}")
    w11, b11, w12, b12, w21, w22, b21 = coefficients
    h1 = np.maximum(0, w11 * x + b11)
    h2 = np.maximum(0, w12 * x + b12)
    return np.maximum(0, w21 * h1 + w22 * h2 + b21)


def objective(model, theta, indices, penalty):
    theta = np.atleast_2d(theta)
    error = predict(model, theta, X[indices]) - Y[indices]
    # Умножаем средний квадрат ошибки батча на число точек в полной выборке.
    return len(X) * np.mean(error**2, axis=1) + penalty * (theta[:, WEIGHTS[model]] ** 2).sum(
        axis=1
    )


def gradient(model, theta, indices, penalty):
    h = 1e-5 * np.maximum(1.0, abs(theta))
    offset = np.diag(h)
    both = np.concatenate((theta + offset, theta - offset))
    plus, minus = np.split(objective(model, both, indices, penalty), 2)
    return (plus - minus) / (2 * h)


def epoch_batches(order, size):
    for start in range(0, len(order), size):
        yield order[start : start + size]


def train(model, method, batch, penalty):
    if method not in ("GD", "SGD", "Nesterov", "Adam"):
        raise ValueError(f"Неизвестный метод: {method}")
    if not 1 <= batch <= len(X) or (method == "GD" and batch != len(X)):
        raise ValueError(
            "Размер минибатча должен быть от 1 до N. Полный GD использует все N точек."
        )
    rng = np.random.default_rng(467)
    theta = np.array(INITIAL[model])
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    all_rows = np.arange(len(X))
    history = []
    steps = 0
    for epoch in range(EPOCHS):
        order = all_rows if method == "GD" else rng.permutation(len(X))
        eta = 0.012 if method == "Adam" else 0.006
        if method != "GD":
            eta /= 1 + epoch / 120
        for indices in epoch_batches(order, batch):
            steps += 1
            lookahead = theta - eta * 0.9 * m if method == "Nesterov" else theta
            g = gradient(model, lookahead, indices, penalty)
            if method == "Adam":
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                theta -= eta * (m / (1 - 0.9**steps)) / (np.sqrt(v / (1 - 0.999**steps)) + 1e-8)
            elif method == "Nesterov":
                m = 0.9 * m + 0.1 * g
                theta -= eta * m
            else:
                theta -= eta * g
        history.append(objective(model, theta, all_rows, penalty)[0])
    return theta, steps, history


def minimize_landscape():
    # В отчёте показана унимодальность на этом интервале и монотонность на хвостах.
    minimum = golden(landscape, 0.35, 0.65)
    csv_table(RESULTS / "minima.csv", ["z", "f"], [(minimum, landscape(minimum))])
    fig, ax = plt.subplots(figsize=(7, 4))
    z = np.linspace(0, 1, 500)
    ax.plot(z, landscape(z))
    ax.scatter(minimum, landscape(minimum), c="#ae412e")
    ax.set(xlabel="z", ylabel="f(z)", title="Минимум целевой функции")
    fig.tight_layout()
    fig.savefig(FIGURES / "minima.png", dpi=140)
    plt.close(fig)


def compare_optimizers():
    # У прямой и параболы минимум той же SSE можно независимо найти методом МНК.
    for model, degree in (("Прямая", 1), ("Парабола", 2)):
        design = np.vander(X, degree + 1)
        coefficients = np.linalg.lstsq(design, Y, rcond=None)[0]
        residuals = Y - design @ coefficients
        print(f"{model}, минимум SSE по МНК: {residuals @ residuals:.8f}")
    rows, curves = [], []
    labels = {"line": "Прямая", "quadratic": "Парабола", "relu": "Сеть ReLU"}
    batches = (1, 4, 8)
    batch_figure, batch_axes = plt.subplots(1, 3, figsize=(11, 3.8))
    configurations = [("GD", len(X))] + [
        (method, b) for method in ("SGD", "Nesterov", "Adam") for b in batches
    ]
    snapshot_indices = [*range(0, EPOCHS - 1, 10), EPOCHS - 1]
    gx = np.linspace(0, 2, 160)
    for penalty in (0.0, 0.1):
        fig, axes = plt.subplots(4, 3, figsize=(12, 13))
        for col, model in enumerate(INITIAL):
            for row, batch in enumerate(batches):
                ax = axes[row, col]
                ax.scatter(X, Y, c="black", s=18, label="Данные", zorder=3)
                ax.set(title=f"{labels[model]} · батч {batch}", xlabel="x", ylabel="Прогноз")
            batch_errors = {"SGD": [], "Nesterov": [], "Adam": []}
            for method, b in configurations:
                theta, steps, history = train(model, method, b, penalty)
                sse = np.sum((predict(model, theta, X)[0] - Y) ** 2)
                if penalty == 0 and method in batch_errors:
                    batch_errors[method].append(sse)
                rows.append(
                    [
                        model,
                        method,
                        b,
                        penalty,
                        EPOCHS,
                        steps,
                        sse,
                        history[-1],
                        np.linalg.norm(theta[WEIGHTS[model]]),
                        " ".join(f"{p:.10g}" for p in theta),
                    ]
                )
                curves.extend(
                    [model, method, b, penalty, e + 1, history[e]] for e in snapshot_indices
                )
                prediction = predict(model, theta, gx)[0]
                for row in range(len(batches)) if method == "GD" else (batches.index(b),):
                    axes[row, col].plot(gx, prediction, label=method)
                if method == "GD" or b == 4:
                    axes[-1, col].semilogy(np.arange(1, EPOCHS + 1), history, label=method)
            axes[-1, col].set(
                title="GD и минибатч 4", xlabel="Эпохи", ylabel="SSE + штраф" if penalty else "SSE"
            )
            if penalty == 0:
                ax = batch_axes[col]
                for method, errors in batch_errors.items():
                    ax.plot(batches, errors, "o-", label=method)
                ax.set(
                    title=labels[model],
                    xlabel="Размер батча",
                    ylabel="SSE после 700 эпох",
                    xticks=batches,
                )
                ax.ticklabel_format(axis="y", useOffset=False)
                ax.legend()
        for ax in axes.flat:
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / ("models_l2.png" if penalty else "models.png"), dpi=140)
        plt.close(fig)
    batch_figure.tight_layout()
    batch_figure.savefig(FIGURES / "batch_sizes.png", dpi=140)
    plt.close(batch_figure)
    csv_table(
        RESULTS / "training.csv",
        [
            "model",
            "method",
            "batch",
            "lambda",
            "epochs",
            "updates",
            "sse",
            "objective",
            "weight_norm",
            "parameters",
        ],
        rows,
    )
    csv_table(
        RESULTS / "curves.csv", ["model", "method", "batch", "lambda", "epoch", "objective"], curves
    )


def compare_equal_updates():
    budget = 1400
    design = np.vander(X, 3)
    least_squares = np.linalg.lstsq(design, Y, rcond=None)[0]
    minimum = np.sum((design @ least_squares - Y) ** 2)
    all_rows = np.arange(len(X))
    curves, endpoints = [], []
    fig, (full, tail) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for batch in (1, 4, 8):
        rng = np.random.default_rng(467)
        theta = np.array(INITIAL["quadratic"])
        seen = updates = 0
        history = [objective("quadratic", theta, all_rows, 0)[0]]
        curves.append((batch, updates, seen, history[0]))
        while updates < budget:
            for indices in epoch_batches(rng.permutation(len(X)), batch):
                eta = 0.006 / (1 + updates / 360)
                theta -= eta * gradient("quadratic", theta, indices, 0)
                updates += 1
                seen += len(indices)
                sse = objective("quadratic", theta, all_rows, 0)[0]
                curves.append((batch, updates, seen, sse))
                history.append(sse)
                if updates == budget:
                    break
        endpoints.append((batch, updates, seen, history[-1], minimum, *theta))
        full.semilogy(range(budget + 1), history, lw=1, label=f"Батч {batch}")
        start = 3 * budget // 4
        tail.plot(range(start, budget + 1), history[start:], lw=1, label=f"Батч {batch}")
    for ax in (full, tail):
        ax.axhline(minimum, color="#303030", ls="--", lw=1, label="Минимум МНК")
        ax.set(xlabel="Число обновлений", ylabel="SSE на 12 точках")
        ax.legend(fontsize=8)
    full.set_title("Весь ход обучения")
    tail.set_title("Последние 350 обновлений")
    tail.ticklabel_format(axis="y", useOffset=False)
    fig.savefig(FIGURES / "equal_updates.png", dpi=150)
    plt.close(fig)
    csv_table(
        RESULTS / "equal_updates.csv",
        ["batch", "updates", "observations_seen", "sse", "ols_sse", "a", "b", "c"],
        endpoints,
    )
    csv_table(
        RESULTS / "equal_updates_curves.csv",
        ["batch", "updates", "observations_seen", "sse"],
        curves,
    )


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    minimize_landscape()
    compare_optimizers()
    compare_equal_updates()


if __name__ == "__main__":
    main()
