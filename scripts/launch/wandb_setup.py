"""Public W&B logging for a run: called by stage1.sh on the login node (key in ``WANDB_API_KEY``).

    python scripts/launch/wandb_setup.py --run-dir $RUN --group stage1-d28 --manifest $MANIFEST --code $RUN/code

1. Makes ``<entity>/<project>`` public (GraphQL ``upsertModel(access: USER_READ)``) and checks
   that an anonymous request can read it.
2. Fixes the run identity once in ``<run>/wandb_run.json`` (``run_id`` = name =
   ``<group>-<UTC date>``): every resubmit logs to the same run (the trainer passes
   ``logging.run_name`` as id with ``resume="allow"``).
3. Writes ``<run>/wandb_config.json`` (``{"ohara_run": ...}``): code snapshot (tree hash), data
   manifest (path, sha1, phases), the planned schedule and the scaling-law reference curves
   (``REFERENCE``). The trainer cannot take it (``WANDB_CONFIG_PATHS`` fails validation in wandb
   0.31), so the HF pusher adds it to the training run's config through the API, and logs the
   reference curves as lines in its ops run.
Prints ``KEY=value`` lines for the shell (``WANDB_RUN_NAME``, ``WANDB_GROUP``, ``WANDB_URL``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

GRAPHQL = "https://api.wandb.ai/graphql"
PUBLIC = "USER_READ"  # W&B project access: PRIVATE | ENTITY_READ (team) | USER_READ (anyone can view)

# Predicted held-out bpb after the decay, as a function of tokens D (docs/pretrain/scaling.md,
# hparams.md). Proxy val sets and tokenizers: compare shapes, not absolute values. The constant-LR
# trunk sits ~0.045 bpb above the decayed curve.
REFERENCE = {
    "w16_chinchilla": {"E": 0.764, "A": 0.082, "alpha": 0.90, "N": 1.25e9, "N_unit": 1e8,
                       "B": 0.137, "beta": 0.44, "D_unit": 1e9, "source": "docs/pretrain/scaling.md"},
    "w7_loss_fit": {"E": 0.664, "A": 39.1, "alpha": 0.32, "N": 1.07e9, "N_unit": 1.0,
                    "B": 1.84e3, "beta": 0.46, "D_unit": 1.0, "source": "docs/pretrain/hparams.md"},
    "constant_lr_offset": 0.045,
}


def reference_bpb(name, tokens):
    r = REFERENCE[name]
    return r["E"] + r["A"] * (r["N"] / r["N_unit"]) ** -r["alpha"] + r["B"] * (tokens / r["D_unit"]) ** -r["beta"]


def graphql(query, key=None, **variables):
    import requests

    response = requests.post(GRAPHQL, json={"query": query, "variables": variables},
                             auth=("api", key) if key else None, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise RuntimeError(f"W&B GraphQL: {payload['errors']}")
    return payload["data"]


def make_public(entity, project, key):
    """Create the project if needed and set it public; returns its access level."""
    data = graphql("mutation($e: String!, $p: String!, $a: String!) {"
                   " upsertModel(input: {entityName: $e, name: $p, access: $a}) { project { name access } } }",
                   key, e=entity, p=project, a=PUBLIC)
    return data["upsertModel"]["project"]["access"]


def anonymous_access(entity, project):
    """The project's access level as seen without credentials (None: not readable)."""
    data = graphql("query($e: String!, $p: String!) { project(name: $p, entityName: $e) { name access } }",
                   e=entity, p=project)
    return (data.get("project") or {}).get("access")


def file_sha1(path):
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_identity(run_dir, entity, project, group, name=None):
    path = Path(run_dir) / "wandb_run.json"
    if path.exists():
        return json.loads(path.read_text())
    run_id = name or f"{group}-{time.strftime('%Y%m%d-%H%M', time.gmtime())}"
    identity = {"entity": entity, "project": project, "group": group, "run_id": run_id, "name": run_id,
                "url": f"https://wandb.ai/{entity}/{project}/runs/{run_id}", "created": time.time()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(identity, indent=2) + "\n")
    return identity


def extra_config(run_dir, identity, manifest=None, code=None):
    """``{"ohara_run": ...}``: code, data manifest, plan and reference curves for the run config."""
    run_dir = Path(run_dir)
    extra = {"wandb": identity, "reference_bpb": REFERENCE}
    if code and (Path(code) / "SNAPSHOT.json").exists():
        extra["code"] = json.loads((Path(code) / "SNAPSHOT.json").read_text())
    if manifest and Path(manifest).exists():
        extra["data_manifest"] = {"path": str(manifest), "sha1": file_sha1(manifest),
                                  **json.loads(Path(manifest).read_text())}  # ~1.5 KB: sources, phases, mix
    if (run_dir / "plan.json").exists():
        plan = json.loads((run_dir / "plan.json").read_text())
        extra["plan"] = {k: plan.get(k) for k in ("batch_tokens", "total_steps", "decay_step", "decay_tokens",
                                                  "node_counts", "flops_per_token")}
    return {"ohara_run": extra}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--entity", default="joey00072")
    parser.add_argument("--project", default="ohara-pretrain")
    parser.add_argument("--group", default="stage1-d28")
    parser.add_argument("--name", help="fixed run id/name (default <group>-<UTC date>)")
    parser.add_argument("--manifest")
    parser.add_argument("--code")
    parser.add_argument("--skip-public", action="store_true")
    args = parser.parse_args(argv)

    identity = run_identity(args.run_dir, args.entity, args.project, args.group, args.name)
    extra = extra_config(args.run_dir, identity, args.manifest, args.code)
    (Path(args.run_dir) / "wandb_config.json").write_text(json.dumps(extra, indent=2, default=str) + "\n")
    ok = True
    if not args.skip_public:
        key = os.environ.get("WANDB_API_KEY")
        try:
            access = make_public(identity["entity"], identity["project"], key) if key else None
            seen = anonymous_access(identity["entity"], identity["project"])
            ok = seen == PUBLIC
            print(f"W&B project {identity['entity']}/{identity['project']}: access {access}, anonymous sees "
                  f"{seen!r}", file=sys.stderr)
        except Exception as error:  # noqa: BLE001 - never block a launch on the visibility call
            ok = False
            print(f"W&B visibility check failed: {error}", file=sys.stderr)
        if not ok:
            print(f"WARNING: make it public by hand: https://wandb.ai/{identity['entity']}/{identity['project']}"
                  "/overview -> Edit -> Project visibility: Public", file=sys.stderr)
    print(f"WANDB_RUN_NAME={identity['run_id']}\nWANDB_GROUP={identity['group']}\nWANDB_URL={identity['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
