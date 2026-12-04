"""Вращения Якоби для симметричных матриц в арифметике float64."""

import math
from fractions import Fraction
from numbers import Integral, Real

import numpy as np


class JacobiError(ValueError):
    """Нарушение входного контракта, предела итераций или диапазона float64."""


def _positive_tolerance(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise JacobiError(f"{name} должно быть действительным числом.")
    try:
        value = float(value)
    except OverflowError as exc:
        raise JacobiError(f"{name} вне диапазона float64.") from exc
    if not math.isfinite(value) or value <= 0:
        raise JacobiError(f"{name} должно быть конечным положительным числом float64.")
    return value


def _below_absolute_tolerance(above, norm, cutoff, scale, epsilon):
    if norm == 0:
        return True
    # У границы округление sqrt(epsilon) может превратить строгое неравенство в равенство.
    if not math.isclose(
        norm, cutoff, rel_tol=above.size * np.finfo(float).eps, abs_tol=math.ulp(0.0)
    ):
        return norm < cutoff
    squared_sum = sum(Fraction(float(value)) ** 2 for value in above)
    return 2 * squared_sum * Fraction(scale) ** 2 < Fraction(epsilon)


def _rescale_norm(norm, exponent):
    try:
        return math.ldexp(norm, exponent)
    except OverflowError:
        return math.inf


def _record_norm(history, norm):
    try:
        history.append(norm)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise JacobiError("off_norm_history должен принимать числа методом append.") from exc


def eigh(matrix, *, rtol=None, epsilon=None, max_rotations=None, off_norm_history=None):
    """Вернуть возрастающие собственные числа и ортонормированные столбцы V.

    epsilon задаёт S < epsilon для суммы квадратов обеих внедиагональных
    половин матрицы. Вместо него можно задать относительный rtol (по умолчанию 1e-12).
    Исходный массив не меняется. При недостижении точности возбуждается JacobiError.
    В переданный список off_norm_history записывается внедиагональная норма
    Фробениуса исходной матрицы и каждой следующей итерации. Если сама
    норма выходит за диапазон float64, в списке она представлена как inf.
    """
    try:
        raw = np.asarray(matrix)
        if raw.dtype.kind not in "iuf":
            raise JacobiError("Нужны действительные числа.")
        if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or not raw.size:
            raise JacobiError("Нужна непустая квадратная матрица.")
        if not np.array_equal(raw, raw.T):
            raise JacobiError("Матрица должна быть симметричной.")
        with np.errstate(over="raise", invalid="raise"):
            a = raw.astype(np.float64, copy=True)
    except JacobiError:
        raise
    except (ValueError, OverflowError, TypeError, FloatingPointError) as exc:
        raise JacobiError("Нужна прямоугольная числовая матрица в диапазоне float64.") from exc
    if not np.isfinite(a).all():
        raise JacobiError("Элементы матрицы должны быть конечными.")
    if epsilon is not None:
        if rtol is not None:
            raise JacobiError("Выберите либо epsilon, либо rtol.")
        epsilon = _positive_tolerance(epsilon, "epsilon")
    else:
        rtol = 1e-12 if rtol is None else _positive_tolerance(rtol, "rtol")
        if rtol >= 1:
            raise JacobiError("Требуется 0 < rtol < 1.")
    n = len(a)
    if max_rotations is None:
        max_rotations = 50 * n * n
    if (
        isinstance(max_rotations, bool)
        or not isinstance(max_rotations, Integral)
        or max_rotations < 0
    ):
        raise JacobiError("Лимит вращений должен быть неотрицательным целым.")
    vectors = np.eye(n)
    upper = np.triu_indices(n, 1)
    initial_upper = a[upper]
    if off_norm_history is not None:
        _record_norm(off_norm_history, math.hypot(*initial_upper, *initial_upper))
    if not np.any(initial_upper):
        order = np.argsort(a.diagonal())
        return a.diagonal()[order], vectors[:, order]
    # Деление на степень двойки сохраняет мантиссу нормальных чисел.
    _, exponent = math.frexp(float(np.abs(a).max()))
    scale_exponent = exponent - 1
    scale = math.ldexp(1.0, scale_exponent)
    with np.errstate(under="ignore"):
        scaled = a / scale
        if (epsilon is not None or rtol < np.finfo(float).tiny) and not np.array_equal(
            scaled * scale, a
        ):
            raise JacobiError("Масштабирование теряет точность элементов при заданном допуске.")
    a = scaled
    if epsilon is None:
        reference_norm = np.linalg.norm(a) / math.sqrt(2)
    else:
        cutoff = math.sqrt(epsilon) / math.sqrt(2)
    for step in range(int(max_rotations) + 1):
        above = a[upper]
        k = np.argmax(np.abs(above))
        pivot = above[k]
        # У малых внедиагональных элементов свой масштаб, отличный от диагонали.
        _, off_exponent = math.frexp(pivot)
        with np.errstate(under="ignore"):
            off_norm = math.hypot(*np.ldexp(above, -off_exponent))
        physical_exponent = off_exponent + scale_exponent
        if off_norm_history is not None and step:
            _record_norm(
                off_norm_history, _rescale_norm(off_norm * math.sqrt(2), physical_exponent)
            )
        if epsilon is None:
            reached = off_norm <= _rescale_norm(rtol, -off_exponent) * reference_norm
        else:
            upper_norm = _rescale_norm(off_norm, physical_exponent)
            reached = _below_absolute_tolerance(above, upper_norm, cutoff, scale, epsilon)
        if reached:
            order = np.argsort(a.diagonal())
            with np.errstate(over="ignore"):
                values = a.diagonal()[order] * scale
            if not np.isfinite(values).all():
                raise JacobiError("Собственное число вне диапазона float64.")
            return values, vectors[:, order]
        if step == max_rotations:
            break
        p, q = upper[0][k], upper[1][k]
        delta = (a[q, q] - a[p, p]) / 2
        # Рационализованный корень; при равных диагоналях допустим поворот на π/4.
        t = 1.0 if delta == 0 else pivot / (delta + math.copysign(math.hypot(delta, pivot), delta))
        c = 1 / math.hypot(1, t)
        s = t * c
        rows = (np.arange(n) != p) & (np.arange(n) != q)
        ap, aq = a[rows, p], a[rows, q]
        a[rows, p] = a[p, rows] = c * ap - s * aq
        a[rows, q] = a[q, rows] = s * ap + c * aq
        a[p, p] -= pivot * t
        a[q, q] += pivot * t
        a[p, q] = a[q, p] = 0.0
        vp, vq = vectors[:, p].copy(), vectors[:, q].copy()
        vectors[:, p], vectors[:, q] = c * vp - s * vq, s * vp + c * vq
    raise JacobiError("Исчерпан лимит вращений до достижения заданной точности.")
