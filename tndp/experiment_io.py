"""CSV I/O and case-directory utilities for the robustness experiment."""
import csv
import math
from pathlib import Path

def num(v):
    try: return float(v)
    except (TypeError, ValueError): return math.nan


def truth(v):
    return str(v).lower() in ('true', '1', '1.0')


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def tag(h):
    return 'h' + format(float(h), '.15g').replace('.', 'p')


def case_dir(out, network, h):
    return Path(out)/network/tag(h)
