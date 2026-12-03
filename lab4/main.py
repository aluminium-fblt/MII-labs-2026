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
ETA, DELTA, LIMIT, SEED = .00015, 1e-6, 12000, 41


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
    preactivation = x @ w + b
    hidden = np.maximum(0., preactivation)
    return (hidden @ v + c).ravel(), hidden, preactivation


def sse_gradient(x, y, params):
    prediction, hidden, preactivation = forward(x, params)
    residual = prediction - y
    output_grad = 2 * residual[:, None]
    hidden_grad = (output_grad @ params[2].T) * (preactivation >= 0)
    grads = (x.T @ hidden_grad, hidden_grad.sum(0), hidden.T @ output_grad, output_grad.sum(0))
    return residual @ residual, grads


def fit(x, y, h, decay=False):
    params = initialize(x.shape[1], h)
    losses, norms = [], []
    for updates in range(LIMIT + 1):
        loss, gradients = sse_gradient(x, y, params)
        norm = np.sqrt(sum(np.vdot(g, g) for g in gradients))
        losses.append(loss)
        norms.append(norm)
        if norm < DELTA or updates == LIMIT:
            return params, losses, norms
        step = ETA / (1 + updates/1000) if decay else ETA
        for value, gradient in zip(params, gradients):
            value -= step * gradient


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
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey="row")
    for column, decay in enumerate((False, True)):
        for h in WIDTHS:
            params, loss, norms = fit(z,y,h,decay)
            fitted = forward(z,params)[0]
            schedule = "decreasing" if decay else "constant"
            for key, value in zip(("W1","b1","W2","b2"), params):
                weights[f"{schedule}_{h}_{key}"] = value
            library_rmse = discrepancy = ""
            if not decay:
                model = MLPRegressor(hidden_layer_sizes=(h,), activation="relu", solver="sgd",
                    alpha=0., batch_size=len(x), learning_rate_init=2*len(x)*ETA, momentum=0.,
                    nesterovs_momentum=False, shuffle=False, max_iter=len(loss)-1,
                    n_iter_no_change=LIMIT+2, random_state=SEED)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(z,y)
                library = model.predict(z)
                library_rmse = rmse(y,library)
                discrepancy = np.max(abs(library-fitted))
            rows.append([h,schedule,len(loss)-1,norms[-1]<DELTA,loss[-1],norms[-1],rmse(y,fitted),library_rmse,discrepancy])
            axes[0,column].semilogy(loss,label=str(h))
            axes[1,column].semilogy(norms,alpha=.8)
        axes[0,column].set_title("Убывающий шаг" if decay else "Постоянный шаг")
        axes[0,column].legend(title="Нейронов")
        axes[1,column].axhline(DELTA,color="black",ls="--",label="Порог δ")
        axes[1,column].set_xlabel("Обновления весов")
        axes[1,column].legend()
    axes[0,0].set_ylabel("Сумма квадратов ошибок")
    axes[1,0].set_ylabel("Норма градиента")
    fig.tight_layout()
    fig.savefig(FIGURES / "training.png",dpi=145)
    plt.close(fig)
    np.savez_compressed(RESULTS / "weights.npz",**weights)
    csv_table(RESULTS / "training.csv",["width","schedule","updates","converged","sse","gradient_norm","train_rmse","sklearn_rmse","max_abs_prediction_diff"],rows)
    # Отложенные объекты не участвуют ни в нормировке, ни в остановке обучения.
    rng = np.random.default_rng(77)
    for fold,(tr,te) in enumerate(splits(len(y)),1):
        train, test = scale(x[tr],x[te])
        baseline = ols_predict(x[tr],y[tr],x[te])
        for h in WIDTHS:
            params, loss, norms = fit(train,y[tr],h)
            pred = forward(test,params)[0]
            folds.append([fold,h,len(te),rmse(y[te],pred),rmse(y[te],baseline),len(loss)-1,norms[-1],norms[-1]<DELTA])
            predictions.extend(zip([fold]*len(te),[h]*len(te),np.asarray(names)[te],y[te],pred,baseline))
            if h == 8:
                for j, name in enumerate(features):
                    for rep in range(20):
                        perm = test.copy()
                        perm[:,j] = rng.permutation(perm[:,j])
                        changed = forward(perm,params)[0]
                        importances.append([name,fold,rep, np.mean((changed-y[te])**2-(pred-y[te])**2)])
    csv_table(RESULTS / "folds.csv",["fold","width","n","mlp_rmse","ols_rmse","updates","gradient_norm","converged"],folds)
    csv_table(RESULTS / "predictions.csv",["fold","width","molecule","observed","mlp","ols"],predictions)
    csv_table(RESULTS / "importance.csv",["feature","mean_delta_mse"],[
        [name,np.mean([r[3] for r in importances if r[0]==name])] for name in features])


if __name__ == "__main__":
    main()
