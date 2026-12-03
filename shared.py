"""Общие операции ввода, вывода и сравнения моделей."""
import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent


def lipophilicity():
    with (ROOT / "data/lipo.csv").open(encoding="utf-8-sig", newline="") as stream:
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
