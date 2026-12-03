"""Якобиан softmax с защитой от потери значимости и проверка Sa(XP)."""
import csv
from pathlib import Path
from decimal import Decimal, localcontext

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def csv_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def softmax_columns(scores):
    exp = np.exp(scores-scores.max(axis=0))
    return exp / exp.sum(axis=0)


def attention(x, weights, biases):
    q, k, v = [w @ x + b for w,b in zip(weights,biases)]
    return v @ softmax_columns(k.T @ q)


def main():
    RESULTS.mkdir(exist_ok=True)
    with localcontext() as ctx:
        ctx.prec = 115
        z = [Decimal(a) for a in (-3,1,100,5,-1)]
        exp = [(v-max(z)).exp() for v in z]
        probs = [v/sum(exp) for v in exp]
        jac = [[a*(Decimal(i==j)-b) for j,b in enumerate(probs)] for i,a in enumerate(probs)]
        assert all(abs(sum(row)) < Decimal("1e-110") for row in jac)
        csv_table(RESULTS / "jacobian.csv",["i/j",1,2,3,4,5],[[i+1, *[f"{a:.12E}" for a in row]] for i,row in enumerate(jac)])
    rng = np.random.default_rng(16)
    d, n = 4, 7
    x = rng.normal(size=(d,n))
    weights = rng.normal(size=(3,d,d))
    biases = rng.normal(size=(3,d,1))
    seq = rng.permutation(n)
    expected = attention(x,weights,biases)[:, seq]
    actual = attention(x[:,seq],weights,biases)
    np.testing.assert_allclose(actual, expected, rtol=0,atol=2e-14)
    print("Permutation residual:", np.max(abs(actual-expected)))


if __name__ == "__main__":
    main()
