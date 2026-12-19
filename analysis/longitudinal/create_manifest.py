"""Hash only explicitly approved calibration metrics; never infer inclusion."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--approved-sessions', type=Path, required=True,
                        help='CSV with session and a boolean inclusion column')
    parser.add_argument('--include-column', default='Longitudinal_EEG')
    parser.add_argument('--expected-count', type=int, default=88)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.approved_sessions.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'session', args.include_column}.issubset(reader.fieldnames or []):
            raise ValueError('Required CSV columns are missing')
        selected = []
        for row in reader:
            value = row[args.include_column].strip().lower()
            if value not in {'true', 'false', '1', '0'}:
                raise ValueError('Inclusion must be explicit true/false or 1/0')
            if value in {'true', '1'}:
                selected.append(row['session'])
    if len(set(selected)) != len(selected) or len(selected) != args.expected_count:
        raise ValueError('Session count/uniqueness differs from the reviewed manifest')
    output = args.output.resolve()
    records = []
    for session in sorted(selected):
        # Keep a CSV value from being interpreted as a path.
        if any(char in session for char in '/\\') or '..' in session:
            raise ValueError('session must be a filename stem, not a path')
        path = (args.cache_dir / f'{session}_Train-metrics.npz').resolve()
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        try:
            portable_path = os.path.relpath(path, output.parent)
        except ValueError:  # Different volumes on Windows.
            portable_path = str(path)
        records.append(dict(path=portable_path, sha256=digest))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(f'Wrote {len(records)} approved metric inputs to {output}')


if __name__ == '__main__':
    main()
