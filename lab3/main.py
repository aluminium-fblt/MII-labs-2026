"""МНК, t-интервалы, диагностика и независимые от обучения прогнозы."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.model_selection import GroupKFold, KFold

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"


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


def cross_validate(x, y, partitions):
    predictions = np.empty(len(y))
    folds = np.empty(len(y), dtype=int)
    for i, (train, test) in enumerate(partitions, 1):
        predictions[test] = ols_predict(x[train], y[train], x[test])
        folds[test] = i
    return predictions, folds


def compare_partitions(y, protocols):
    scores = []
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9, 4.5), layout="constrained")
    bounds = [
        min(y.min(), *(pred.min() for _, _, pred, _ in protocols)),
        max(y.max(), *(pred.max() for _, _, pred, _ in protocols)),
    ]
    for ax, (key, title, pred, fold) in zip(axes, protocols):
        for i in np.unique(fold):
            mask = fold == i
            scores.append((key, i, mask.sum(), rmse(y[mask], pred[mask])))
        pooled = rmse(y, pred)
        scores.append((key, "all", len(y), pooled))
        ax.plot(bounds, bounds, "--", color="#777777", linewidth=1)
        ax.scatter(y, pred, s=22, alpha=0.76, color="#286c80")
        ax.set(
            title=f"{title}\nRMSE = {pooled:.3f}".replace(".", ","),
            xlabel="Измеренный log P",
            aspect="equal",
        )
    axes[0].set_ylabel("Прогноз на отложенных веществах")
    fig.savefig(FIGURES / "grouped_cv.png", dpi=150)
    plt.close(fig)
    csv_table(RESULTS / "cv_by_fold.csv", ["split", "fold", "n_test", "rmse"], scores)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    names, features, x, y = lipophilicity()
    a = design(x)
    n, p = a.shape
    u, singular, vt = np.linalg.svd(a, full_matrices=False)
    if n <= p or np.linalg.matrix_rank(a) < p:
        raise ValueError("Для t-интервалов нужны полный ранг и положительные степени свободы.")
    beta = vt.T @ ((u.T @ y) / singular)
    fitted = a @ beta
    residual = y - fitted
    df = n - p
    sse = residual @ residual
    variance = sse / df
    se = np.sqrt(variance * ((vt.T / singular) ** 2).sum(axis=1))
    half = stats.t.ppf(0.975, df) * se
    r2 = 1 - sse / np.sum((y - y.mean()) ** 2)
    f = (r2 / (p - 1)) / ((1 - r2) / df)
    std_beta = beta[1:] * x.std(axis=0) / y.std()
    csv_table(
        RESULTS / "coefficients.csv",
        ["term", "estimate", "std_error", "ci95_low", "ci95_high", "std_beta", "p_t"],
        zip(
            ["intercept", *features],
            beta,
            se,
            beta - half,
            beta + half,
            [None, *std_beta],
            2 * stats.t.sf(abs(beta / se), df),
        ),
    )
    _, profile, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    cv, fold = cross_validate(x, y, splits(n))
    grouped = GroupKFold(n_splits=5, shuffle=True, random_state=713)
    group_cv, group_fold = cross_validate(x, y, grouped.split(x, y, groups=profile))
    compare_partitions(
        y,
        [
            ("molecule", "По веществам", cv, fold),
            ("profile", "По наборам дескрипторов", group_cv, group_fold),
        ],
    )
    csv_table(
        RESULTS / "grouped_cv.csv",
        ["molecule", "profile", "observed", "fold", "prediction", "group_fold", "group_prediction"],
        zip(names, profile, y, fold, cv, group_fold, group_cv),
    )
    leverage = (u**2).sum(axis=1)
    # При h_ii=1 удаление строки снижает ранг. Формула Кука даёт 0/0.
    # Уточняем ранг только для строк, попавших в окрестность единицы.
    estimable = np.ones(n, dtype=bool)
    for i in np.flatnonzero(np.isclose(leverage, 1.0, atol=1e-12, rtol=0)):
        estimable[i] = np.linalg.matrix_rank(np.delete(a, i, axis=0)) == p
    cook = np.full(n, np.nan)
    cook[estimable] = (
        residual[estimable] ** 2
        * leverage[estimable]
        / (p * variance * (1 - leverage[estimable]) ** 2)
    )
    csv_table(
        RESULTS / "residuals.csv",
        ["molecule", "observed", "fitted", "residual", "fold", "out_of_fold", "leverage", "cook_D"],
        zip(
            names,
            y,
            fitted,
            residual,
            fold,
            cv,
            np.clip(leverage, 0, 1),
            [d if ok else "" for d, ok in zip(cook, estimable)],
        ),
    )
    square = residual**2
    single = counts[profile] == 1
    bp = n * (
        1
        - np.sum((square - ols_predict(x, square, x)) ** 2) / np.sum((square - square.mean()) ** 2)
    )
    info = dict(
        n=n,
        rank=p,
        df=df,
        sse=sse,
        s2=variance,
        s=np.sqrt(variance),
        R2=r2,
        adjusted_R2=1 - (1 - r2) * (n - 1) / df,
        F=f,
        F_p=stats.f.sf(f, p - 1, df),
        train_rmse=rmse(y, fitted),
        cv_rmse=rmse(y, cv),
        grouped_cv_rmse=rmse(y, group_cv),
        shapiro_p=stats.shapiro(residual).pvalue,
        distinct_profiles=len(counts),
        substances_with_unique_profile=int(single.sum()),
        cv_rmse_unique_profiles=rmse(y[single], cv[single]),
        bp_p=stats.chi2.sf(bp, p - 1),
        condition_standardized=np.linalg.cond(design((x - x.mean(0)) / x.std(0))),
        max_defined_cook_molecule=names[np.nanargmax(cook)],
        max_defined_cook=float(np.nanmax(cook)),
        undefined_cook_molecules=[name for name, ok in zip(names, estimable) if not ok],
    )
    (RESULTS / "metrics.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.scatter(fitted, residual, s=20, color="#236c84")
    a1.axhline(0, color="black", lw=1)
    a1.set(xlabel="Прогноз log P", ylabel="Остаток", title="Остатки МНК")
    stats.probplot(residual, plot=a2)
    a2.set(xlabel="Квантили N(0, 1)", ylabel="Выборочные квантили", title="Нормальный Q–Q график")
    fig.tight_layout()
    fig.savefig(FIGURES / "diagnostics.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
