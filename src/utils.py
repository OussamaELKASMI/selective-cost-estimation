"""Shared tabular output routines."""

import csv


def writer(file, row):
    w = csv.DictWriter(file, fieldnames=list(row))
    w.writeheader()
    return w


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer(stream, rows[0]).writerows(rows)
