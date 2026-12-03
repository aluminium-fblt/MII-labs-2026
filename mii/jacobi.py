"""Вращения Якоби для симметричных матриц в арифметике float64."""
import math
from numbers import Integral, Real

import numpy as np


class JacobiError(ValueError):
    """Нарушение входного контракта, предела итераций или диапазона float64."""


def eigh(matrix, *, rtol=1e-12, max_rotations=None):
    """Вернуть возрастающие собственные числа и ортонормированные столбцы V.

    Останов: норма Фробениуса внедиагональной части <= rtol * ||A||_F.
    Исходный массив не меняется. При недостижении точности возбуждается JacobiError.
    """
    try:
        raw = np.asarray(matrix)
        if raw.dtype.kind not in "iuf":
            raise JacobiError("Нужны действительные числа.")
        with np.errstate(over="raise", invalid="raise"):
            a = raw.astype(np.float64, copy=True)
    except (ValueError, OverflowError, TypeError, FloatingPointError) as exc:
        raise JacobiError("Нужна прямоугольная числовая матрица в диапазоне float64.") from exc
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size:
        raise JacobiError("Нужна непустая квадратная матрица.")
    if not np.isfinite(a).all() or not np.array_equal(a, a.T):
        raise JacobiError("Матрица должна быть конечной и симметричной.")
    if isinstance(rtol, bool) or not isinstance(rtol, Real) or not 0 < rtol < 1:
        raise JacobiError("Требуется 0 < rtol < 1.")
    n = len(a)
    if max_rotations is None:
        max_rotations = 50 * n * n
    if isinstance(max_rotations, bool) or not isinstance(max_rotations, Integral) or max_rotations < 0:
        raise JacobiError("Лимит вращений должен быть неотрицательным целым.")
    vectors = np.eye(n)
    upper = np.triu_indices(n, 1)
    if not np.any(a[upper]):
        order = np.argsort(a.diagonal())
        return a.diagonal()[order], vectors[:, order]
    scale = np.abs(a).max()
    a /= scale
    cutoff = rtol * np.linalg.norm(a) / math.sqrt(2)
    for step in range(int(max_rotations) + 1):
        above = a[upper]
        # hypot.reduce сохраняет малые нормы, когда квадраты уже округляются в ноль.
        if np.hypot.reduce(above, initial=0.) <= cutoff:
            order = np.argsort(a.diagonal())
            with np.errstate(over="ignore"):
                values = a.diagonal()[order] * scale
            if not np.isfinite(values).all():
                raise JacobiError("Собственное число вне диапазона float64.")
            return values, vectors[:, order]
        if step == max_rotations:
            break
        k = np.argmax(np.abs(above))
        p, q = upper[0][k], upper[1][k]
        pivot = a[p, q]
        delta = (a[q, q] - a[p, p]) / 2
        # Рационализованный корень; при равных диагоналях допустим поворот на π/4.
        t = 1. if delta == 0 else pivot / (delta + math.copysign(math.hypot(delta, pivot), delta))
        c = 1 / math.hypot(1, t)
        s = t * c
        rows = (np.arange(n) != p) & (np.arange(n) != q)
        ap, aq = a[rows, p], a[rows, q]
        a[rows, p] = a[p, rows] = c * ap - s * aq
        a[rows, q] = a[q, rows] = s * ap + c * aq
        a[p, p] -= pivot * t
        a[q, q] += pivot * t
        a[p, q] = a[q, p] = 0.
        vp, vq = vectors[:, p].copy(), vectors[:, q].copy()
        vectors[:, p], vectors[:, q] = c * vp - s * vq, s * vp + c * vq
    raise JacobiError("Исчерпан лимит вращений до достижения заданной точности.")
