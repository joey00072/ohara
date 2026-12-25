"""Relocate Triton group paths and publish complete cache entries without replacement.

Run on workers only. The shell wrapper bounds total runtime, including NFS I/O.
"""

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile


def rebase(entry, target):
    for group in entry.glob("__grp__*.json"):
        data = json.loads(group.read_text())
        children = data["child_paths"]
        if not isinstance(children, dict) or not children:
            raise ValueError(f"invalid group: {group}")
        for name in children:
            if Path(name).name != name or not (entry / name).is_file():
                raise ValueError(f"incomplete group: {group}")
        data["child_paths"] = {name: str(target / name) for name in children}
        group.write_text(json.dumps(data))


def snapshot(entry):
    files = {}
    for path in entry.iterdir():
        if path.name == "lock" or path.name.startswith(("tmp.", ".")):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"non-regular entry: {path}")
        stat = path.stat()
        files[path.name] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return files


def rename_noreplace(source, dest):
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(dest), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(dest))


def publish(source, dest):
    """Publish a complete entry atomically, without replacing even an empty dir.

    NFS rejects renameat2(RENAME_NOREPLACE). An atomic exclusive symlink to the
    complete hidden payload provides the same visibility and no-replacement
    guarantee there. Seeding dereferences these links into ordinary local dirs.
    """
    try:
        rename_noreplace(source, dest)
    except OSError as exc:
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
            return False
        if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise
        try:
            os.symlink(source.name, dest, target_is_directory=True)
        except FileExistsError:
            return False
    return True


def harvest(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    added = skipped = 0
    for entry in source.iterdir():
        if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
            continue
        target = dest / entry.name
        if target.exists():
            continue
        temp = Path(tempfile.mkdtemp(prefix=".trainer-triton-", dir=dest))
        try:
            before = snapshot(entry)
            # A group is Triton's completion marker; launcher entries contain a .so.
            if not any(n.startswith("__grp__") or n.endswith(".so") for n in before):
                skipped += 1
                continue
            for name in before:
                shutil.copyfile(entry / name, temp / name)
            if snapshot(entry) != before:
                skipped += 1
                continue
            rebase(temp, target)
            if publish(temp, target):
                added += 1
                temp = None  # NFS symlink publications retain this immutable payload.
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"trainer Triton harvest skipped {entry.name}: {exc}", flush=True)
            skipped += 1
        finally:
            if temp is not None and temp.exists():
                shutil.rmtree(temp)
    print(f"trainer Triton harvest: added={added} skipped={skipped} dest={dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rebase", "harvest"))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if args.action == "harvest":
        harvest(args.source, args.dest)
    else:
        for entry in args.source.iterdir():
            if entry.is_dir() and not entry.is_symlink() and not entry.name.startswith("."):
                try:
                    rebase(entry, args.dest / entry.name)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    # Seeding may race a compiler on NFS. Discard only this private
                    # copied entry; Triton can compile the miss locally instead.
                    print(f"trainer Triton seed skipped {entry.name}: {exc}", flush=True)
                    shutil.rmtree(entry)


if __name__ == "__main__":
    main()
