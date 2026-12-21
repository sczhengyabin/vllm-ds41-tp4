"""Prepare exactly the files in the TP4 manifest, with no host configuration."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def stage(archive=None):
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    files = manifest['files']
    dockerfile = (ROOT / 'Dockerfile').read_text()
    if manifest['image'] not in dockerfile:
        raise ValueError('Unexpected base image')
    for key, value in manifest['env'].items():
        if f'{key}={value}' not in dockerfile:
            raise ValueError(f'Mismatched setting: {key}')

    native = {}
    if archive:
        with tarfile.open(archive, 'r:gz') as bundle:
            for member in bundle:
                if (member.name not in files or not member.name.endswith('.so')
                        or not member.isfile() or member.name in native):
                    raise ValueError(f'Unexpected archive entry: {member.name}')
                native[member.name] = bundle.extractfile(member).read()

    runtime = ROOT / '.build/runtime'
    if runtime.exists():
        shutil.rmtree(runtime)
    for name, entry in files.items():
        if archive and name.endswith('.so'):
            data = native[name]
        else:
            data = (ROOT / entry['source']).read_bytes()
        if name.endswith('.so') and not data.startswith(b'\x7fELF'):
            raise ValueError(f'Invalid shared library: {name}')
        if archive or name.endswith('.py'):
            if hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError(f'Release hash mismatch: {name}')
        output = runtime / name
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_bytes(data)
        output.chmod(0o644)
    print(f'Staged {len(files)} files in {runtime}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Use the verified release instead of local builds')
    stage(parser.parse_args().archive)
