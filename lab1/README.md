# 1 · Собственные пары методом Якоби

[Метод и контракт API](report.md) · [Реализация Якоби](mii/jacobi.py) · [Тесты](tests/test_jacobi.py)

Команды из этой папки в окружении Python 3.12:

```console
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

Пример в [main.py](main.py) печатает собственные значения, векторы и невязку. Для установки пакета выполните `python -m pip install .`.
