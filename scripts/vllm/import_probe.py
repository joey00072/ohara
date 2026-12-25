"""Startup-import probe for a vLLM venv (run by import_probe.sbatch).

    python import_probe.py evict <dir>...   drop the dirs' files from this node's page cache (posix_fadvise DONTNEED)
    python import_probe.py pyc <verbose-log> <venv>  summarize `python -v`: site-packages modules loaded from .pyc vs source
"""

import os
import re
import sys


def evict(dirs):
    n = size = 0
    for root in dirs:
        for base, _, files in os.walk(root):
            for name in files:
                path = os.path.join(base, name)
                try:
                    fd = os.open(path, os.O_RDONLY)
                except OSError:
                    continue
                try:
                    st = os.fstat(fd)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    n += 1
                    size += st.st_size
                finally:
                    os.close(fd)
    print(f"evicted {n} files, {size / 2**30:.1f} GiB")


def pyc(log, venv):
    text = open(log, errors="replace").read()
    sp = re.escape(os.path.join(venv, "lib"))
    from_pyc = len(re.findall(rf"# code object from '{sp}[^']*\.pyc'", text))
    from_src = re.findall(rf"# code object from '({sp}[^']*\.py)'", text)
    stale = len(re.findall(r"# bytecode is stale", text))
    cant_write = len(re.findall(r"# could not create|# can't create", text))
    print(f"site-packages modules: from .pyc {from_pyc}, compiled from source {len(from_src)}, stale-bytecode lines {stale}, "
          f"pyc write failures {cant_write}")
    for p in from_src[:5]:
        print("  from source:", p)


if __name__ == "__main__":
    {"evict": lambda: evict(sys.argv[2:]), "pyc": lambda: pyc(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
