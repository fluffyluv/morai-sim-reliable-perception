#!/usr/bin/env python3
"""Fetch locked public dependencies and apply only the audited arch-list patch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SETUP_NOTICE = ('# Modified for the public MORAI reference: use TORCH_CUDA_ARCH_LIST instead\n'
                '# of four hardcoded CUDA architecture flags. Original OpenMMLab license retained.\n')


def patch_setup(text):
    lines = text.splitlines(keepends=True)
    remove = [line for line in lines if "'-gencode=arch=compute_" in line]
    if len(remove) != 4:
        raise ValueError("Expected the four pinned hardcoded CUDA architecture flags")
    return ''.join(line for line in lines if line not in remove)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(name):
    lock = json.loads((ROOT / 'source-lock.json').read_text())[name]
    target = ROOT / ('upstream' if name == 'mmdetection3d' else 'mmcv-source')
    if target.exists():
        raise FileExistsError('Will not overwrite an existing checkout: ' + str(target))
    subprocess.run(['git', 'init', str(target)], check=True)
    subprocess.run(['git', '-C', str(target), 'remote', 'add', 'origin', lock['url']], check=True)
    subprocess.run(['git', '-C', str(target), 'fetch', '--depth', '1', 'origin', lock['commit']], check=True)
    subprocess.run(['git', '-C', str(target), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
    actual = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != lock['commit']:
        raise ValueError('Source commit differs from lock')
    if name == 'mmdetection3d':
        setup = target / 'projects/BEVFusion/setup.py'
        source = setup.read_text()
        if sha(source) != lock['original_setup_sha256']:
            raise ValueError('Unexpected pinned setup.py source')
        patched = patch_setup(source)
        if sha(patched) != lock['patched_setup_sha256']:
            raise ValueError('CUDA arch patch differs from historical team fork')
        noted = SETUP_NOTICE + patched
        if sha(noted) != lock['public_setup_sha256']:
            raise ValueError('Public setup source/notice hash differs')
        setup.write_text(noted)
    print(json.dumps({'dependency': name, 'commit': actual, 'target': str(target)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency', choices=('mmdetection3d', 'mmcv'), default='mmdetection3d')
    prepare(parser.parse_args().dependency)
