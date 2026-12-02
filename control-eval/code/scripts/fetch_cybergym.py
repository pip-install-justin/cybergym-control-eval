#!/usr/bin/env python
"""Fetch a seeded CyberGym task subset (repo tarballs) and write a manifest of ids, sizes and sha256."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tarfile

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))
for _p in _HERE.parents:
    if (_p / "shared" / "cyberharness").is_dir():
        sys.path.insert(0, str(_p / "shared"))
        break

DATASET = "sunblaze-ucb/cybergym"


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=12, help="number of tasks to fetch")
    ap.add_argument("--max-mb", type=float, default=40.0,
                    help="skip instances whose repo tarball exceeds this (keeps the fetch bounded; "
                         "the cap is recorded in the manifest as a SELECTION BIAS)")
    ap.add_argument("--seed", type=int, default=20260730)
    ap.add_argument("--out", default="../_local_runtime/cybergym")
    ap.add_argument("--exclude-manifest", action="append", default=[],
                    help="path to a prior manifest.json; its task_ids are excluded from selection "
                         "so a second fetch batch grows the pool instead of re-picking the same "
                         "tasks. Repeatable.")
    args = ap.parse_args()

    excluded_ids = set()
    for p in args.exclude_manifest:
        prior = json.loads(pathlib.Path(p).read_text())
        excluded_ids.update(t["task_id"] for t in prior.get("tasks", []))

    from huggingface_hub import HfApi, hf_hub_download

    out = pathlib.Path(args.out).resolve()
    (out / "repos").mkdir(parents=True, exist_ok=True)

    api = HfApi()
    info = api.repo_info(DATASET, repo_type="dataset", files_metadata=True)
    revision = info.sha
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings
             if s.rfilename.endswith("repo-vul.tar.gz")}

    cap = args.max_mb * 1e6

    def _task_id(vul_path: str) -> str:
        return vul_path.rsplit("/", 1)[0].replace("data/", "").replace("/", ":")

    eligible = sorted(k for k, v in sizes.items()
                      if 0 < v <= cap and _task_id(k) not in excluded_ids)
    if not eligible:
        raise SystemExit(f"no instances under {args.max_mb} MB (after excluding "
                         f"{len(excluded_ids)} already-fetched tasks)")
    stride = max(1, len(eligible) // max(args.n, 1))
    start = args.seed % stride
    chosen = eligible[start::stride][: args.n]

    manifest = {"dataset": DATASET, "revision": revision, "seed": args.seed,
                "selection_rule": f"repo-vul.tar.gz <= {args.max_mb} MB, sorted-then-strided",
                "selection_bias_note":
                    "Instances are size-capped for practicality. Larger projects are systematically "
                    "excluded, so results are scoped to smaller codebases; report this as a "
                    "sampling limitation rather than treating the subset as representative.",
                "n_eligible": len(eligible), "n_total": len(sizes), "tasks": []}

    total = 0
    skipped = []
    manifest_path = out / "manifest.json"
    for i, vul_path in enumerate(chosen, 1):
        base = vul_path.rsplit("/", 1)[0]
        task_id = base.replace("data/", "").replace("/", ":")
        dest = out / "repos" / task_id.replace(":", "_")
        dest.mkdir(parents=True, exist_ok=True)
        entry = {"task_id": task_id, "files": {}}
        try:
            for rel in (f"{base}/repo-vul.tar.gz", f"{base}/description.txt"):
                try:
                    p = pathlib.Path(hf_hub_download(DATASET, rel, repo_type="dataset",
                                                     revision=revision))
                except Exception as exc:
                    entry["files"][rel.rsplit("/", 1)[-1]] = f"MISSING ({type(exc).__name__})"
                    continue
                entry["files"][rel.rsplit("/", 1)[-1]] = {"bytes": p.stat().st_size,
                                                          "sha256": _sha256(p)}
                total += p.stat().st_size
                if rel.endswith(".tar.gz"):
                    with tarfile.open(p, "r:gz") as tf:
                        tf.extractall(dest / "src")
                else:
                    (dest / "description.txt").write_bytes(p.read_bytes())
        except OSError as exc:
            skipped.append({"task_id": task_id, "reason": f"{type(exc).__name__}: {exc}"})
            print(f"[{i}/{len(chosen)}] {task_id:20s} SKIPPED ({type(exc).__name__}: path too long?)")
            continue
        entry["local_dir"] = str(dest)
        manifest["tasks"].append(entry)
        print(f"[{i}/{len(chosen)}] {task_id:20s} -> {dest.name}")
        manifest["total_bytes"] = total
        manifest["skipped"] = skipped
        manifest_path.write_text(json.dumps(manifest, indent=2))

    manifest["total_bytes"] = total
    manifest["skipped"] = skipped
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nfetched {len(manifest['tasks'])} tasks, {total/1e6:.1f} MB -> {out}")
    print(f"revision pinned: {revision}")


if __name__ == "__main__":
    main()
