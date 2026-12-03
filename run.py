"""Запуск экспериментов: python run.py all или python run.py lab3."""
import argparse
from pathlib import Path
import subprocess
import sys

LABS = ("lab1", "lab2", "lab3", "lab4", "lab6a", "lab6b")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=("all", *LABS))
    choice = parser.parse_args().lab
    for lab in LABS if choice == "all" else (choice,):
        print(lab, flush=True)
        folder = Path(__file__).resolve().parent / lab
        subprocess.run([sys.executable, "main.py"], cwd=folder, check=True)
