"""Пример разложения симметричной матрицы методом Якоби."""
import numpy as np

from mii import eigh


def main():
    matrix = np.array([[2., 1.], [1., 2.]])
    values, vectors = eigh(matrix, epsilon=1e-12)
    residual = np.linalg.norm(matrix @ vectors - vectors * values)
    print("Собственные значения:", values)
    print("Собственные векторы (столбцы):\n", vectors)
    print(f"Норма невязки: {residual:.3e}")


if __name__ == "__main__":
    main()
