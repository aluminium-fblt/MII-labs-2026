"""Запуск экспериментов: python run.py all или python run.py lab3."""
import argparse
from pathlib import Path
import runpy

LABS = ("lab2", "lab3", "lab4", "lab6a", "lab6b")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=("all", *LABS))
    choice = parser.parse_args().lab
    for lab in LABS if choice == "all" else (choice,):
        print(lab, flush=True)
        runpy.run_path(str(Path(__file__).parent / lab / "experiment.py"), run_name="__main__")
