"""Verify handoff provenance without importing audio or UI dependencies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'codex-voice-handoff-v1':
        print('FAIL: unknown manifest schema')
        return 1
    failures = []
    files = manifest['program_files']
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            failures.append(f'Unsafe manifest path: {name}')
            continue
        path = root / relative
        if not path.is_file():
            failures.append(f'Missing: {name}')
            continue
        data = path.read_bytes()
        if len(data) != expected['size_bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
            failures.append(f'Changed: {name}')
    baseline = manifest['baseline_archive']
    baseline_path = root / baseline['relative_path']
    if not baseline_path.is_file() or hashlib.sha256(baseline_path.read_bytes()).hexdigest() != baseline['sha256']:
        failures.append('Missing or changed baseline archive')
    if failures:
        print('\n'.join(f'FAIL: {message}' for message in failures))
        print('This may be an intentional development change; document the diff rather than hiding it.')
        return 1
    print(f'PASS: {len(files)} original program files and baseline archive match the handoff manifest.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
