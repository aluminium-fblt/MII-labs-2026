"""Двухслойная сеть: прямой проход, обратное распространение и пакетный GD."""
import csv
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
WIDTHS = (2, 4, 8, 16, 32)
ETA, DELTA, LIMIT, SEED = .025, 1e-6, 12000, 41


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
        bound = np.sqrt(6/(fan_in + fan_out))
        values += [rng.uniform(-bound, bound, (fan_in, fan_out)), rng.uniform(-bound, bound, fan_out)]
    return values


def forward(x, params):
    w, b, v, c = params
    hidden = np.maximum(0., x @ w + b)
    return (hidden @ v + c).ravel(), hidden


def fit(x, y, h, decay=False):
    params = initialize(x.shape[1], h)
    w, b, v, c = params
    trace = []
    prev = np.inf
    for updates in range(LIMIT + 1):
        output, hidden = forward(x, params)
        error = (output-y)[:, None] / len(y)
        loss = .5 * np.mean((output-y)**2)
        trace.append(loss)
        if abs(prev-loss) <= DELTA or updates == LIMIT:
            return params, np.asarray(trace), abs(prev-loss) <= DELTA
        prev = loss
        step = ETA / (1 + updates/1000) if decay else ETA
        dh = (error @ v.T) * (hidden > 0)
        w -= step * (x.T @ dh)
        b -= step * dh.sum(0)
        v -= step * (hidden.T @ error)
        c -= step * error.sum(0)


def scale(train, test):
    mean, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1
    return (train-mean)/sd, (test-mean)/sd


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    names, features, x, y = lipophilicity()
    z, _ = scale(x, x)
    rows, folds, importances, predictions = [], [], [], []
    weights = {"feature_mean": x.mean(0), "feature_scale": x.std(0)}
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    for decay, ax in zip((False, True), axes):
        for h in WIDTHS:
            params, loss, converged = fit(z,y,h,decay)
            fitted, _ = forward(z,params)
            schedule = "decreasing" if decay else "constant"
            for key, value in zip(("W1","b1","W2","b2"), params):
                weights[f"{schedule}_{h}_{key}"] = value
            library_rmse = discrepancy = ""
            if not decay:
                model = MLPRegressor(hidden_layer_sizes=(h,), activation="relu", solver="sgd",
                    alpha=0., batch_size=len(x), learning_rate_init=ETA, momentum=0.,
                    nesterovs_momentum=False, shuffle=False, max_iter=len(loss)-1,
                    n_iter_no_change=LIMIT+2, random_state=SEED)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(z,y)
                library = model.predict(z)
                library_rmse = rmse(y,library)
                discrepancy = np.max(abs(library-fitted))
            rows.append([h,schedule,len(loss)-1,converged,loss[-1],rmse(y,fitted),library_rmse,discrepancy])
            ax.semilogy(loss,label=str(h))
        ax.set(title="Убывающий шаг" if decay else "Постоянный шаг", xlabel="Обновления весов")
        ax.legend(title="Нейронов")
    axes[0].set_ylabel("½ MSE")
    fig.tight_layout()
    fig.savefig(FIGURES / "training.png",dpi=145)
    plt.close(fig)
    np.savez_compressed(RESULTS / "weights.npz",**weights)
    csv_table(RESULTS / "training.csv",["width","schedule","updates","converged","half_mse","train_rmse","sklearn_rmse","max_abs_prediction_diff"],rows)
    # Отложенные объекты не участвуют ни в нормировке, ни в остановке обучения.
    rng = np.random.default_rng(77)
    for fold,(tr,te) in enumerate(splits(len(y)),1):
        train, test = scale(x[tr],x[te])
        baseline = ols_predict(x[tr],y[tr],x[te])
        for h in WIDTHS:
            params, loss, converged = fit(train,y[tr],h)
            pred, _ = forward(test,params)
            folds.append([fold,h,len(te),rmse(y[te],pred),rmse(y[te],baseline)])
            predictions.extend(zip([fold]*len(te),[h]*len(te),np.asarray(names)[te],y[te],pred,baseline))
            if h == 8:
                for j, name in enumerate(features):
                    for rep in range(20):
                        perm = test.copy()
                        perm[:,j] = rng.permutation(perm[:,j])
                        changed, _ = forward(perm,params)
                        importances.append([name,fold,rep, np.mean((changed-y[te])**2-(pred-y[te])**2)])
    csv_table(RESULTS / "folds.csv",["fold","width","n","mlp_rmse","ols_rmse"],folds)
    csv_table(RESULTS / "predictions.csv",["fold","width","molecule","observed","mlp","ols"],predictions)
    csv_table(RESULTS / "importance.csv",["feature","mean_delta_mse"],[
        [name,np.mean([r[3] for r in importances if r[0]==name])] for name in features])


if __name__ == "__main__":
    main()
