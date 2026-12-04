"""Двухслойная сеть: прямой проход, обратное распространение и пакетный GD."""

import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
WIDTHS = (2, 4, 8, 16, 32)
ETA, DELTA, LIMIT, SEED = 0.00015, 1e-6, 12000, 41
EXTENDED_LIMIT = 24_000


def lipophilicity():
    with (HERE / "lipo.csv").open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    numbers = np.array([r[1:] for r in rows], dtype=float)
    return [r[0] for r in rows], header[2:], numbers[:, 1:], numbers[:, 0]


def splits(n):
    return KFold(5, shuffle=True, random_state=713).split(np.arange(n))


def design(x):
    return np.column_stack((np.ones(len(x)), x))


def ols_predict(train_x, train_y, test_x):
    beta = np.linalg.lstsq(design(train_x), train_y, rcond=None)[0]
    return design(test_x) @ beta


def rmse(actual, fitted):
    return float(np.sqrt(np.mean((actual - fitted) ** 2)))


def csv_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def initialize(d, h):
    # Инициализация Glorot, в том же порядке, что у MLPRegressor.
    rng = np.random.RandomState(SEED)
    values = []
    for fan_in, fan_out in ((d, h), (h, 1)):
        bound = np.sqrt(6 / (fan_in + fan_out))
        values += [
            rng.uniform(-bound, bound, (fan_in, fan_out)),
            rng.uniform(-bound, bound, fan_out),
        ]
    return values


def forward(x, params):
    w, b, v, c = params
    preactivation = x @ w + b
    hidden = np.maximum(0.0, preactivation)
    return (hidden @ v + c).ravel(), hidden, preactivation


def sse_gradient(x, y, params):
    prediction, hidden, preactivation = forward(x, params)
    residual = prediction - y
    output_grad = 2 * residual[:, None]
    hidden_grad = (output_grad @ params[2].T) * (preactivation >= 0)
    grads = (x.T @ hidden_grad, hidden_grad.sum(0), hidden.T @ output_grad, output_grad.sum(0))
    return residual @ residual, grads


def gradient_descent(x, y, initial_params, start, stop, decay=False):
    """Шаги с номерами от start до stop − 1. Начальные веса остаются без изменений."""
    params = [value.copy() for value in initial_params]
    losses, norms = [], []
    for updates in range(start, stop + 1):
        loss, gradients = sse_gradient(x, y, params)
        norm = np.sqrt(sum(np.vdot(g, g) for g in gradients))
        losses.append(loss)
        norms.append(norm)
        if norm < DELTA or updates == stop:
            return params, losses, norms
        step = ETA / (1 + updates / 1000) if decay else ETA
        for value, gradient in zip(params, gradients):
            value -= step * gradient


def fit(x, y, h, decay=False):
    return gradient_descent(x, y, initialize(x.shape[1], h), 0, LIMIT, decay)


def feature_scaling(train):
    mean, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1
    return mean, sd


def train_full_sample(x, y):
    mean, sd = feature_scaling(x)
    z = (x - mean) / sd
    rows = []
    checkpoints = {}
    weights = {"feature_mean": mean, "feature_scale": sd}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey="row")
    for column, decay in enumerate((False, True)):
        for h in WIDTHS:
            params, loss, norms = fit(z, y, h, decay)
            fitted = forward(z, params)[0]
            schedule = "decreasing" if decay else "constant"
            for key, value in zip(("W1", "b1", "W2", "b2"), params):
                weights[f"{schedule}_{h}_{key}"] = value
            library_rmse = discrepancy = ""
            if not decay:
                updates = len(loss) - 1
                checkpoints[h, LIMIT] = (updates, rmse(y, fitted), norms[-1])
                _, extended_loss, extended_norms = gradient_descent(
                    z, y, params, updates, EXTENDED_LIMIT
                )
                checkpoints[h, EXTENDED_LIMIT] = (
                    updates + len(extended_loss) - 1,
                    np.sqrt(extended_loss[-1] / len(y)),
                    extended_norms[-1],
                )
                model = MLPRegressor(
                    hidden_layer_sizes=(h,),
                    activation="relu",
                    solver="sgd",
                    alpha=0.0,
                    batch_size=len(x),
                    learning_rate_init=2 * len(x) * ETA,
                    momentum=0.0,
                    nesterovs_momentum=False,
                    shuffle=False,
                    max_iter=len(loss) - 1,
                    n_iter_no_change=LIMIT + 2,
                    random_state=SEED,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(z, y)
                library = model.predict(z)
                library_rmse = rmse(y, library)
                discrepancy = np.max(abs(library - fitted))
            rows.append(
                [
                    h,
                    schedule,
                    len(loss) - 1,
                    norms[-1] < DELTA,
                    loss[-1],
                    norms[-1],
                    rmse(y, fitted),
                    library_rmse,
                    discrepancy,
                ]
            )
            axes[0, column].semilogy(loss, label=str(h))
            axes[1, column].semilogy(norms, label=str(h), alpha=0.8)
        axes[0, column].set_title("Убывающий шаг" if decay else "Постоянный шаг")
        axes[0, column].legend(title="Нейронов")
        axes[1, column].axhline(DELTA, color="black", ls="--", label="Порог δ")
        axes[1, column].set_xlabel("Обновления весов")
        axes[1, column].legend(title="Нейронов", fontsize=8)
    axes[0, 0].set_ylabel("Сумма квадратов ошибок")
    axes[1, 0].set_ylabel("Норма градиента")
    fig.tight_layout()
    fig.savefig(FIGURES / "training.png", dpi=145)
    plt.close(fig)
    np.savez_compressed(RESULTS / "weights.npz", **weights)
    csv_table(
        RESULTS / "training.csv",
        [
            "width",
            "schedule",
            "updates",
            "converged",
            "sse",
            "gradient_norm",
            "train_rmse",
            "sklearn_rmse",
            "max_abs_prediction_diff",
        ],
        rows,
    )
    return checkpoints


def cross_validate(names, features, x, y):
    rng = np.random.default_rng(77)
    folds, predictions = [], []
    error_increases = {feature: [] for feature in features}
    names = np.asarray(names)
    held_out = {(h, limit): np.empty_like(y) for h in WIDTHS for limit in (LIMIT, EXTENDED_LIMIT)}
    ols_held_out = np.empty_like(y)
    for fold, (tr, te) in enumerate(splits(len(y)), 1):
        mean, sd = feature_scaling(x[tr])
        train, test = (x[tr] - mean) / sd, (x[te] - mean) / sd
        baseline = ols_predict(x[tr], y[tr], x[te])
        ols_held_out[te] = baseline
        for h in WIDTHS:
            params, loss, norms = fit(train, y[tr], h)
            pred = forward(test, params)[0]
            updates = len(loss) - 1
            extended_params, extended_loss, extended_norms = gradient_descent(
                train, y[tr], params, updates, EXTENDED_LIMIT
            )
            extended_pred = forward(test, extended_params)[0]
            held_out[h, LIMIT][te] = pred
            held_out[h, EXTENDED_LIMIT][te] = extended_pred
            folds.append(
                [
                    fold,
                    h,
                    len(te),
                    rmse(y[te], pred),
                    rmse(y[te], baseline),
                    updates,
                    norms[-1],
                    norms[-1] < DELTA,
                    rmse(y[te], extended_pred),
                    updates + len(extended_loss) - 1,
                    extended_norms[-1],
                    extended_norms[-1] < DELTA,
                ]
            )
            predictions.extend(
                zip(
                    [fold] * len(te), [h] * len(te), names[te], y[te], pred, baseline, extended_pred
                )
            )
            if h == 8:
                sq_error = (pred - y[te]) ** 2
                for j, name in enumerate(features):
                    for _ in range(20):
                        perm = test.copy()
                        perm[:, j] = rng.permutation(perm[:, j])
                        changed = forward(perm, params)[0]
                        error_increases[name].append(np.mean((changed - y[te]) ** 2 - sq_error))
    csv_table(
        RESULTS / "folds.csv",
        [
            "fold",
            "width",
            "n",
            "mlp_rmse",
            "ols_rmse",
            "updates",
            "gradient_norm",
            "converged",
            "mlp_rmse_24000",
            "updates_24000",
            "gradient_norm_24000",
            "converged_24000",
        ],
        folds,
    )
    csv_table(
        RESULTS / "predictions.csv",
        ["fold", "width", "molecule", "observed", "mlp", "ols", "mlp_24000"],
        predictions,
    )
    csv_table(
        RESULTS / "importance.csv",
        ["feature", "mean_delta_mse"],
        [(feature, np.mean(values)) for feature, values in error_increases.items()],
    )
    return {key: rmse(y, prediction) for key, prediction in held_out.items()}, rmse(y, ols_held_out)


def plot_step_comparison(train_rmse, held_out_rmse, ols_rmse):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    positions = np.arange(len(WIDTHS))
    for ax, errors, title in zip(
        axes, (train_rmse, held_out_rmse), ("На обучении", "На отложенных веществах")
    ):
        for limit, offset, color in ((LIMIT, -0.18, "#216879"), (EXTENDED_LIMIT, 0.18, "#AD502D")):
            values = [errors[h, limit] for h in WIDTHS]
            bars = ax.barh(
                positions + offset,
                values,
                height=0.31,
                color=color,
                label=f"{limit:,} шагов".replace(",", " "),
            )
            ax.bar_label(
                bars, labels=[f"{v:.3f}".replace(".", ",") for v in values], padding=3, fontsize=9
            )
        ax.set_title(title, fontsize=13)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_yticks(positions, labels=WIDTHS)
    axes[0].set_ylabel("Нейронов в скрытом слое")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.15 * max(*train_rmse.values(), *held_out_rmse.values(), ols_rmse))
    axes[0].xaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
    axes[1].axvline(
        ols_rmse,
        color="#3E4146",
        linestyle="--",
        linewidth=1.3,
        label=f"МНК на отложенных веществах ({ols_rmse:.3f})".replace(".", ","),
    )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False)
    fig.supxlabel("RMSE (logP)", y=0.04, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.15, wspace=0.12)
    fig.savefig(FIGURES / "step_comparison.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    names, features, x, y = lipophilicity()
    training = train_full_sample(x, y)
    held_out_rmse, ols_rmse = cross_validate(names, features, x, y)
    csv_table(
        RESULTS / "step_comparison.csv",
        [
            "width",
            "limit",
            "full_updates",
            "train_rmse",
            "full_gradient_norm",
            "out_of_fold_rmse",
            "ols_out_of_fold_rmse",
        ],
        [
            (h, limit, *training[h, limit], held_out_rmse[h, limit], ols_rmse)
            for h in WIDTHS
            for limit in (LIMIT, EXTENDED_LIMIT)
        ],
    )
    train_rmse = {key: error for key, (_, error, _) in training.items()}
    plot_step_comparison(train_rmse, held_out_rmse, ols_rmse)


if __name__ == "__main__":
    main()
