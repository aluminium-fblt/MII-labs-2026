# 1. Метод Якоби

Пакет `mii` находит собственные числа и векторы действительной симметричной матрицы. Пример в `main.py` выводит разложение матрицы порядка 2 и норму невязки. Чтобы импортировать функцию `eigh` в другой проект, установите пакет из этой папки командой `python -m pip install .`.

[Отчёт и параметры функции](report.md) · [Алгоритм](mii/jacobi.py) · [Тесты](tests/test_jacobi.py).

## Запуск из папки `lab1`

~~~console
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
~~~
