"""МНК, t-интервалы, диагностика и независимые от обучения прогнозы."""
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from shared import ROOT, csv_table, design, lipophilicity, ols_predict, rmse, splits

OUT = ROOT / "lab3"


def main():
    names, features, x, y = lipophilicity()
    a = design(x)
    n, p = a.shape
    u, singular, vt = np.linalg.svd(a, full_matrices=False)
    assert np.linalg.matrix_rank(a) == p
    beta = vt.T @ ((u.T @ y) / singular)
    fitted = a @ beta
    residual = y - fitted
    df = n - p
    sse = residual @ residual
    variance = sse / df
    se = np.sqrt(variance * ((vt.T / singular) ** 2).sum(axis=1))
    half = stats.t.ppf(.975, df) * se
    r2 = 1 - sse / np.sum((y-y.mean())**2)
    f = (r2 / (p - 1)) / ((1-r2) / df)
    std_beta = beta[1:] * x.std(axis=0) / y.std()
    csv_table(OUT/"coefficients.csv", ["term","estimate","std_error","ci95_low","ci95_high","std_beta","p_t"],
              zip(["intercept", *features], beta, se, beta-half, beta+half, [0, *std_beta], 2*stats.t.sf(abs(beta/se), df)))
    cv = np.empty(n)
    fold = np.empty(n, dtype=int)
    for i, (tr, te) in enumerate(splits(n), 1):
        cv[te] = ols_predict(x[tr], y[tr], x[te])
        fold[te] = i
    leverage = (u ** 2).sum(axis=1)
    cook = residual**2 * leverage / (p * variance * (1-leverage)**2)
    csv_table(OUT/"residuals.csv", ["molecule","observed","fitted","residual","fold","out_of_fold","leverage","cook_D"],
              zip(names, y, fitted, residual, fold, cv, leverage, cook))
    square = residual**2
    bp = n * (1 - np.sum((square - ols_predict(x, square, x))**2) / np.sum((square-square.mean())**2))
    info = dict(n=n, rank=p, df=df, sse=sse, s2=variance, s=np.sqrt(variance), R2=r2,
                adjusted_R2=1-(1-r2)*(n-1)/df, F=f, F_p=stats.f.sf(f,p-1,df),
                train_rmse=rmse(y,fitted), cv_rmse=rmse(y,cv), shapiro_p=stats.shapiro(residual).pvalue,
                bp_p=stats.chi2.sf(bp,p-1), condition_standardized=np.linalg.cond(design((x-x.mean(0))/x.std(0))),
                max_cook_molecule=names[np.argmax(cook)], max_cook=float(max(cook)))
    (OUT/"metrics.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    fig, (a1, a2) = plt.subplots(1,2,figsize=(10,4))
    a1.scatter(fitted, residual, s=20, color="#236c84")
    a1.axhline(0,color="black",lw=1)
    a1.set(xlabel="Прогноз log P",ylabel="Остаток",title="Остатки МНК")
    stats.probplot(residual, plot=a2)
    a2.set(xlabel="Квантили N(0, 1)",ylabel="Выборочные квантили",title="Нормальный Q–Q график")
    fig.tight_layout()
    fig.savefig(OUT/"diagnostics.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
