"""Численные градиенты для трёх моделей; сравнение методов на одной выборке."""
import csv
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
X = np.array([.03,.19,.34,.46,.78,.81,1.08,1.18,1.39,1.60,1.65,1.90])
Y = np.array([.67,.85,1.05,1.,1.40,1.50,1.30,1.54,1.55,1.68,1.73,1.60])
INITIAL = {"line": [.2,.5], "quadratic": [-.1,.4,.5],
           "relu": [1.,-.3, -1.,.85, .3,-.4,1.]}
# Для ReLU порядок: w11,b11,w12,b12,w21,w22,b21.
WEIGHTS = {"line":[0], "quadratic":[0,1], "relu":[0,2,4,5]}
EPOCHS = 700


def csv_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def landscape(z):
    return 1 - .5*np.exp(-10*(z-.65)**2) - .45*np.exp(-50*(z-.35)**2)


def golden(f, a, b, tol=1e-11):
    ratio = (math.sqrt(5)-1)/2
    c, d = b-ratio*(b-a), a+ratio*(b-a)
    fc, fd = f(c), f(d)
    while b-a > tol:
        if fc <= fd:
            b,d,fd = d,c,fc
            c = b-ratio*(b-a)
            fc = f(c)
        else:
            a,c,fc = c,d,fd
            d = a+ratio*(b-a)
            fd = f(d)
    return (a+b)/2


def predict(model, theta, x):
    # Строка параметров соответствует одной модели; это позволяет вычислить
    # сразу все правые и левые приращения для центральных разностей.
    t = np.atleast_2d(theta).T[:,:,None]
    if model == "line":
        return t[0]*x + t[1]
    if model == "quadratic":
        return (t[0]*x + t[1])*x + t[2]
    h1 = np.maximum(0,t[0]*x+t[1])
    h2 = np.maximum(0,t[2]*x+t[3])
    return np.maximum(0,t[4]*h1+t[5]*h2+t[6])


def objective(model, theta, indices, penalty):
    theta = np.atleast_2d(theta)
    error = predict(model,theta,X[indices])-Y[indices]
    # Масштаб минибатча даёт несмещённую оценку полной SSE.
    return len(X)*np.mean(error**2,axis=1) + penalty*(theta[:,WEIGHTS[model]]**2).sum(axis=1)


def gradient(model, theta, indices, penalty):
    h = 1e-5 * np.maximum(1.,abs(theta))
    offset = np.diag(h)
    both = np.concatenate((theta+offset,theta-offset))
    plus, minus = np.split(objective(model,both,indices,penalty),2)
    return (plus-minus)/(2*h)


def train(model, method, batch, penalty):
    rng = np.random.default_rng(467)
    theta = np.array(INITIAL[model])
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    all_rows = np.arange(len(X))
    history = []
    steps = 0
    for epoch in range(EPOCHS):
        order = all_rows if method=="GD" else rng.permutation(len(X))
        eta = .006 if method=="GD" else (.012 if method=="Adam" else .006)/(1+epoch/120)
        for start in range(0,len(X),batch):
            steps += 1
            lookahead = theta-eta*.9*m if method=="Nesterov" else theta
            g = gradient(model,lookahead,order[start:start+batch],penalty)
            if method == "Adam":
                m = .9*m+.1*g
                v = .999*v+.001*g*g
                theta -= eta*(m/(1-.9**steps))/(np.sqrt(v/(1-.999**steps))+1e-8)
            elif method == "Nesterov":
                m = .9*m+.1*g
                theta -= eta*m
            else:
                theta -= eta*g
        history.append(objective(model,theta,all_rows,penalty)[0])
    return theta, steps, history


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    # У прямой и параболы минимум той же SSE можно независимо найти методом МНК.
    for model, degree in (("Прямая", 1), ("Парабола", 2)):
        design = np.vander(X, degree+1)
        coefficients = np.linalg.lstsq(design, Y, rcond=None)[0]
        residuals = Y - design @ coefficients
        print(f"{model}, минимум SSE по МНК: {residuals @ residuals:.8f}")
    # В отчёте показана унимодальность на этом интервале и монотонность на хвостах.
    minima = [golden(landscape,.35,.65)]
    csv_table(RESULTS / "minima.csv",["z","f"],[(z,landscape(z)) for z in minima])
    fig,ax = plt.subplots(figsize=(7,4))
    z = np.linspace(0,1,500)
    ax.plot(z,landscape(z))
    ax.scatter(minima,landscape(np.array(minima)),c="#ae412e")
    ax.set(xlabel="z",ylabel="f(z)",title="Минимум целевой функции")
    fig.tight_layout()
    fig.savefig(FIGURES / "minima.png",dpi=140)
    plt.close(fig)
    rows, curves = [], []
    labels = {"line":"Прямая","quadratic":"Парабола","relu":"Сеть ReLU"}
    batches = (1, 4, 8)
    batch_figure, batch_axes = plt.subplots(1, 3, figsize=(11, 3.8))
    configurations = [("GD",12)] + [(method,b) for method in ("SGD","Nesterov","Adam") for b in (1,4,8)]
    gx = np.linspace(0,2,160)
    for penalty in (0., .1):
        fig,axes = plt.subplots(4,3,figsize=(12,13))
        for col, model in enumerate(INITIAL):
            for row, batch in enumerate(batches):
                ax = axes[row,col]
                ax.scatter(X,Y,c="black",s=18,label="Данные",zorder=3)
                ax.set(title=f"{labels[model]} · батч {batch}", xlabel="x", ylabel="Прогноз")
            batch_errors = {"SGD": [], "Nesterov": [], "Adam": []}
            for method,b in configurations:
                theta,steps,history = train(model,method,b,penalty)
                sse = np.sum((predict(model,theta,X)[0]-Y)**2)
                if penalty == 0 and method in batch_errors:
                    batch_errors[method].append(sse)
                rows.append([model,method,b,penalty,EPOCHS,steps,sse,history[-1],np.linalg.norm(theta[WEIGHTS[model]]),
                             " ".join(f"{p:.10g}" for p in theta)])
                curves.extend([model,method,b,penalty,e+1,history[e]]
                              for e in sorted(set(range(0,EPOCHS,10)) | {EPOCHS-1}))
                prediction = predict(model,theta,gx)[0]
                for row in (range(len(batches)) if method=="GD" else (batches.index(b),)):
                    axes[row,col].plot(gx,prediction,label=method)
                if b in (4,12):
                    axes[-1,col].semilogy(np.arange(1,EPOCHS+1),history,label=method)
            axes[-1,col].set(title="GD и минибатч 4",xlabel="Эпохи",ylabel="SSE + штраф" if penalty else "SSE")
            if penalty == 0:
                ax = batch_axes[col]
                for method, errors in batch_errors.items():
                    ax.plot(batches, errors, "o-", label=method)
                ax.set(title=labels[model], xlabel="Размер батча", ylabel="SSE после 700 эпох", xticks=batches)
                ax.ticklabel_format(axis="y", useOffset=False)
                ax.legend()
        for ax in axes.flat:
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / ("models_l2.png" if penalty else "models.png"),dpi=140)
        plt.close(fig)
    batch_figure.tight_layout()
    batch_figure.savefig(FIGURES / "batch_sizes.png", dpi=140)
    plt.close(batch_figure)
    csv_table(RESULTS / "training.csv",["model","method","batch","lambda","epochs","updates","sse","objective","weight_norm","parameters"],rows)
    csv_table(RESULTS / "curves.csv",["model","method","batch","lambda","epoch","objective"],curves)


if __name__ == "__main__":
    main()
