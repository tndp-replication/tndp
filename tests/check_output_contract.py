"""Check CSV headers and integrity against the supplied result manifest.

By default, existing CSV counterparts are checked, including gzip files.
With --historical, the distributed files and logical CSV contents are verified.
Text files may differ only in CRLF/LF line endings. Independent reruns are not expected to have identical bytes.
"""
import argparse
import csv
import gzip
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def signature(path, opener=open):
    size, crc = 0, 0
    with opener(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            size += len(chunk)
            crc = zlib.crc32(chunk, crc)
    return size, f'{crc:08x}'


def lf_signature(path):
    """Compute a checksum with CRLF line endings normalized to LF."""
    size, crc = 0, 0
    with path.open("rb") as handle:
        for line in handle:
            line = line.replace(b"\r\n", b"\n")
            size += len(line)
            crc = zlib.crc32(line, crc)
    return size, f"{crc:08x}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--historical', action='store_true')
    args = parser.parse_args()
    contract = json.loads((ROOT / 'output_contract.json').read_text(encoding='utf-8'))
    errors, checked, verified = [], 0, 0
    for name, spec in contract.items():
        plain = args.runs / Path(name).relative_to('runs')
        stored = args.runs / Path(spec.get('stored_path', name)).relative_to('runs')
        path = stored if args.historical or not plain.is_file() else plain
        if not path.is_file():
            if args.historical:
                errors.append(f'Missing: {path}')
            continue
        opener = gzip.open if path.suffix.lower() == '.gz' else open
        try:
            if 'columns' in spec:
                with opener(path, 'rt', encoding='utf-8-sig', newline='') as handle:
                    header = next(csv.reader(handle), [])
                checked += 1
                if header != spec['columns']:
                    errors.append(f'CSV header mismatch: {path}')
            if args.historical:
                if 'stored_path' in spec and signature(path) != (spec['stored_size_bytes'], spec['stored_crc32']):
                    errors.append(f'Stored archive mismatch: {path}')
                matched = signature(path, opener) == (spec['size_bytes'], spec['crc32'])
                if not matched and 'lf_crc32' in spec:
                    matched = lf_signature(path) == (spec['lf_size_bytes'], spec['lf_crc32'])
                if not matched:
                    errors.append(f'Reference content mismatch: {path}')
                else:
                    verified += 1
        except (OSError, EOFError, UnicodeError, csv.Error, zlib.error) as exc:
            errors.append(f'Unable to read {path}: {exc}')
    if not checked:
        errors.append('No reference CSV counterparts were found.')
    print(f'{checked} CSV headers checked; {len(errors)} errors.')
    if args.historical:
        print(f'{verified}/{len(contract)} reference contents matched.')
    for error in errors:
        print(error)
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
