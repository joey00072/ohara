import json
from pathlib import Path
from ohara.pretrain.data import _Part
T = Path("/data/users/shubham/ohara-ar/data/tokens")
for c in ("qa", "math", "code", "reason", "web"):
    for p in ("d1-000", "d2-000"):
        d = T / f"dolmino_{c}" / p
        part = _Part(d, 8192)
        meta = json.loads(part.files[0].with_suffix(".json").read_text())
        w = part.read(part.windows // 2)
        print(c, p, len(part.files), "windows", part.windows, "CLOSED", (d / "CLOSED").exists(), meta["symlink_of"], part.files[0].resolve().parent, w.shape, int(w.max()))
for s in ("arxiv_dedup", "wiki_dedup", "pdfs_dedup"):
    part = _Part(T / s / "part-000", 8192)
    print(s, len(part.files), "windows", part.windows, "CLOSED", (T / s / "part-000" / "CLOSED").exists())
