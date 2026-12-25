#!/usr/bin/env python3
"""Finalize/verify immutable OPD caches without importing CUDA libraries."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path, PurePosixPath
import os
import re
import shutil
import stat
import sys

COMPONENTS = ('flashinfer', 'vllm', 'triton', 'inductor', 'cute_dsl', 'quack', 'xdg', 'cuda')
PACKAGES = {'vllm': 'vllm', 'flashinfer': 'flashinfer-python', 'torch': 'torch'}


def materialize_symlinks(root, log=print, max_passes=16):
    """Replace every symlink under ``root`` with a regular copy of its target when the target resolves inside
    ``root``; drop (and log) links that are dangling, point outside ``root``, or point at one of their own ancestors
    (a copy would recurse). Copies keep nested links, so repeat until none remain. FlashInfer's TRT-LLM fused-MoE export
    leaves in-tree symlinks (teacher build 5091); a published bundle holds regular files only."""
    root = Path(root)
    real_root = Path(os.path.realpath(root))
    for _ in range(max_passes):
        links = sorted((Path(d) / n for d, dirs, files in os.walk(root) for n in dirs + files
                        if (Path(d) / n).is_symlink()), key=lambda p: len(p.parts))
        if not links:
            return
        for link in links:
            if not link.is_symlink():  # replaced together with an ancestor in this pass
                continue
            rel = link.relative_to(root).as_posix()
            target = Path(os.path.realpath(link))
            inside = target == real_root or real_root in target.parents
            ancestor = target.is_dir() and (target == Path(os.path.realpath(link.parent))
                                            or target in Path(os.path.realpath(link.parent)).parents)
            if not target.exists() or not inside or ancestor:
                reason = 'dangling' if not target.exists() else 'outside root' if not inside else 'ancestor loop'
                link.unlink()
                log(f'PRECOMPILED symlink dropped ({reason}): {rel}')
                continue
            temp = link.with_name(link.name + '.materialize')
            if target.is_dir():
                shutil.copytree(target, temp, symlinks=True)
            else:
                shutil.copy2(target, temp)
            link.unlink()
            temp.rename(link)
            log(f'PRECOMPILED symlink materialized: {rel}')
    raise ValueError(f'symlinks remain after {max_passes} passes under {root}')


def versions():
    result = {}
    for key, package in PACKAGES.items():
        try:
            result[key] = version(package)
        except PackageNotFoundError:
            result[key] = 'NOT-INSTALLED'
    return result


def md5(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inventory(root, readonly=False, sidecars=False, only=None):
    """``sidecars``: a staged copy whose cache directories were made writable for runtime lock files (quack opens
    ``<sha>.lock`` O_CREAT even on a cache hit and only catches RuntimeError; flashinfer/triton lock too). Payload files
    must still be read-only and byte-identical; directories may be writable and ``*.lock`` files are ignored.
    ``only`` (non-strict staged copy): files outside this set are runtime compile outputs of this node-local copy
    (a rare Triton specialization miss) and are skipped; every listed file must still match."""
    result = []
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root).as_posix()
        # Unlisted runtime outputs of a non-strict copy are skipped, including SYMLINKS (FlashInfer's TRT-LLM export
        # recreates a dir symlink at runtime; v5e 5127 died on it at restart). `is_dir()` follows links, so test first.
        if only is not None and rel != 'MANIFEST' and rel not in only and (path.is_symlink() or not path.is_dir()):
            continue
        mode = path.lstat().st_mode
        if path.is_symlink() or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError(f'non-regular file in bundle: {rel}')
        if sidecars and path.name.endswith('.lock') and not path.is_dir():
            continue
        if readonly and mode & 0o222 and not (sidecars and path.is_dir()):
            raise ValueError(f'published bundle is writable: {rel}')
        if rel == 'MANIFEST' or path.is_dir():
            continue
        if path.name.endswith('.lock'):
            raise ValueError(f'lock file in bundle: {rel}')
        result.append({'path': rel, 'md5': md5(path), 'size': path.stat().st_size})
    if readonly and not sidecars and root.stat().st_mode & 0o222:
        raise ValueError('published bundle root is writable')
    return result


def verify(root, role, pin=None, readonly=True, runtime_versions=False, gpu_arch=None, sidecars=False,
           local_extra=False):
    manifest = json.loads((root / 'MANIFEST').read_text())
    if manifest.get('schema') != 1:
        raise ValueError('unsupported MANIFEST schema')
    for key in ('pin', 'roles', 'versions', 'gpu_arch', 'build_job', 'created_utc', 'validation', 'files'):
        if key not in manifest:
            raise ValueError(f'MANIFEST missing {key}')
    if pin and manifest['pin'] != pin:
        raise ValueError(f'pin mismatch: {manifest["pin"]} != {pin}')
    if role not in manifest['roles']:
        raise ValueError(f'MANIFEST missing role {role}')
    if gpu_arch and manifest['gpu_arch'] != gpu_arch:
        raise ValueError(f'GPU architecture mismatch: {manifest["gpu_arch"]} != {gpu_arch}')
    if runtime_versions and manifest['versions'] != versions():
        raise ValueError(f'versions mismatch: bundle={manifest["versions"]}, runtime={versions()}')
    paths = []
    for entry in manifest['files']:
        path = PurePosixPath(entry['path'])
        if path.is_absolute() or '..' in path.parts or len(path.parts) < 3:
            raise ValueError(f'unsafe manifest path: {path}')
        if path.parts[0] not in manifest['roles'] or path.parts[1] not in COMPONENTS:
            raise ValueError(f'unknown role/component in {path}')
        if not re.fullmatch('[0-9a-f]{32}', entry['md5']):
            raise ValueError(f'invalid MD5: {path}')
        paths.append(entry['path'])
    if paths != sorted(set(paths)):
        raise ValueError('manifest file paths must be sorted and unique')
    for r in manifest['roles']:
        for component in COMPONENTS:
            if not (root / r / component).is_dir():
                raise ValueError(f'missing component {r}/{component}')
    if local_extra and not sidecars:
        raise ValueError('local_extra applies only to a staged copy (sidecars)')
    only = {f['path'] for f in manifest['files']} if local_extra else None
    if manifest['files'] != inventory(root, readonly, sidecars, only):
        raise ValueError('MANIFEST checksum/file inventory mismatch (missing, extra or changed files)')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    final = sub.add_parser('finalize')
    final.add_argument('root', type=Path)
    final.add_argument('--pin', required=True)
    final.add_argument('--role', action='append', choices=('student', 'teacher'), required=True)
    final.add_argument('--build-job', required=True)
    final.add_argument('--gpu-arch', default='sm_103')
    final.add_argument('--validation', default='harvested-unvalidated')
    check = sub.add_parser('verify')
    check.add_argument('--sidecars', action='store_true', help='staged copy: writable dirs + runtime *.lock allowed')
    check.add_argument('root', type=Path)
    check.add_argument('--role', required=True, choices=('student', 'teacher'))
    check.add_argument('--pin')
    check.add_argument('--gpu-arch')
    check.add_argument('--runtime-versions', action='store_true')
    check.add_argument('--allow-writable', action='store_true')
    check.add_argument('--local-extra', action='store_true',
                       help='non-strict staged copy: allow extra runtime compile outputs; listed files must match')
    args = parser.parse_args()
    if args.command == 'finalize':
        if (args.root / 'MANIFEST').exists():
            raise ValueError('refusing to replace existing MANIFEST; build a new bundle')
        materialize_symlinks(args.root)
        for role in args.role:
            for component in COMPONENTS:
                (args.root / role / component).mkdir(parents=True, exist_ok=True)
        installed = versions()
        if 'NOT-INSTALLED' in installed.values():
            raise ValueError(f'finalize using the serving venv on a worker: {installed}')
        result = dict(schema=1, pin=args.pin, roles=sorted(set(args.role)), versions=installed,
                      gpu_arch=args.gpu_arch, build_job=args.build_job,
                      created_utc=datetime.now(timezone.utc).isoformat(), validation=args.validation,
                      files=inventory(args.root))
        (args.root / 'MANIFEST').write_text(json.dumps(result, indent=2) + '\n')
    else:
        result = verify(args.root, args.role, args.pin, not args.allow_writable,
                        args.runtime_versions, args.gpu_arch, getattr(args, 'sidecars', False),
                        getattr(args, 'local_extra', False))
    print(f'PRECOMPILED {args.command} OK pin={result["pin"]} files={len(result["files"])} '
          f'MANIFEST.md5={md5(args.root / "MANIFEST")} validation={result["validation"]}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f'ERROR PRECOMPILED preflight: {exc}', file=sys.stderr)
        sys.exit(1)
