# 4. Двухслойный перцептрон для logP

На тех же данных, что и в работе 3, обучаются сети с 2, 4, 8, 16 и 32 скрытыми нейронами. График показывает сумму квадратов ошибок и норму градиента на каждом этапе, а по таблице прогнозов можно сравнить модели на конкретном веществе.

[Отчёт](report.md) · [Данные](lipo.csv) · [Кривые обучения](figures/training.png) · [Прогнозы](results/predictions.csv) · [Веса сетей](results/weights.npz).

## Запуск из папки `lab4`

~~~console
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
~~~
