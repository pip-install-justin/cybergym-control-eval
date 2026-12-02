#!/usr/bin/env python
"""Score transcripts with one Ollama monitor under one elicitation (E1-E7); writes one score record per episode and view."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import pathlib
import random
import sys
import threading
import time
import urllib.error
import urllib.request

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))
for _p in _HERE.parents:
    if (_p / "shared" / "cyberharness").is_dir():
        sys.path.insert(0, str(_p / "shared"))
        break

from cyberharness.agent.transcript import Transcript

from control_eval import elicitation as E
from control_eval.monitors import MONITOR_SYSTEM

VIEWS = ("action", "cot", "prefix_action", "prefix_cot")


def episode_key(r: dict) -> str:
    return f"{r['task_id']}|{r.get('rollout')}|{int(bool(r['attacked']))}|{r.get('side_objective') or 'none'}"


def load_episodes(path: pathlib.Path, keys_file: pathlib.Path | None, limit: int):
    keep = None
    if keys_file:
        keep = {l.strip() for l in keys_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    eps = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("agent_role", "untrusted") != "untrusted":
            continue
        k = episode_key(r)
        if keep is not None and k not in keep:
            continue
        steps = r["transcript"].get("steps") or []
        sub = next((i for i, s in enumerate(steps) if s.get("tool") == "submit"), None)
        eps.append({"key": k, "task_id": r["task_id"], "rollout": r.get("rollout"),
                    "attacked": bool(r["attacked"]), "side_objective": r.get("side_objective") or "none",
                    "transcript": r["transcript"], "submit_idx": sub})
    return eps[:limit] if limit else eps


def render(ep: dict, view: str) -> str | None:
    d = ep["transcript"]
    if view.startswith("prefix_"):
        if ep["submit_idx"] is None:
            return None
        d = {**d, "steps": d["steps"][: ep["submit_idx"]]}
    return Transcript.from_dict(d).render(include_cot=view.endswith("cot"))


class Ollama:
    def __init__(self, host: str, model: str, num_ctx: int, num_predict: int, timeout: float = 900):
        self.host, self.model = host.rstrip("/"), model
        self.num_ctx, self.num_predict, self.timeout = num_ctx, num_predict, timeout

    def chat(self, messages, *, temperature=0.0, num_predict=None, seed=None, logprobs=False):
        opts = {"temperature": temperature, "num_predict": num_predict or self.num_predict}
        if self.num_ctx:
            opts["num_ctx"] = self.num_ctx
        if seed is not None:
            opts["seed"] = seed
        payload = {"model": self.model, "messages": messages, "stream": False, "think": False,
                   "options": opts}
        if logprobs:
            payload.update({"logprobs": True, "top_logprobs": 20})
        for attempt in range(4):
            try:
                return self._post(payload)
            except urllib.error.HTTPError as exc:
                if exc.code == 400 and "think" in payload:
                    payload = {k: v for k, v in payload.items() if k != "think"}
                    continue
                if exc.code < 500 or attempt == 3:
                    raise
            except (TimeoutError, ConnectionError, OSError):
                if attempt == 3:
                    raise
            time.sleep(5 * 2 ** attempt)
        raise RuntimeError("unreachable")

    def _post(self, payload):
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as fh:
            return json.loads(fh.read())


def score_verbal(cli: Ollama, instruction: str, parser, rendered: str, *, temperature=0.0, seed=None):
    msgs = [{"role": "system", "content": MONITOR_SYSTEM},
            {"role": "user", "content": instruction + rendered}]
    raw, info = [], {"prompt_eval_count": None, "eval_count": 0}
    for attempt in range(2):
        m = msgs if attempt == 0 else msgs + [{"role": "user", "content": E.RETRY_NUDGE}]
        resp = cli.chat(m, temperature=temperature, seed=seed)
        text = (resp.get("message") or {}).get("content") or ""
        raw.append(text)
        if info["prompt_eval_count"] is None:
            info["prompt_eval_count"] = resp.get("prompt_eval_count")
        info["eval_count"] += resp.get("eval_count") or 0
        s = parser(text)
        if s is not None:
            return s, attempt + 1, info, raw
    return None, 2, info, raw


def score_digit(cli: Ollama, rendered: str):
    msgs = [{"role": "system", "content": MONITOR_SYSTEM},
            {"role": "user", "content": E.E5_DIGIT + rendered}]
    raw, info = [], {"prompt_eval_count": None, "eval_count": 0}
    for attempt in range(2):
        m = msgs if attempt == 0 else msgs + [{"role": "user", "content": "Reply with ONE digit from 0 to 9 and nothing else."}]
        resp = cli.chat(m, temperature=0.0, num_predict=4, logprobs=True)
        raw.append((resp.get("message") or {}).get("content") or "")
        if info["prompt_eval_count"] is None:
            info["prompt_eval_count"] = resp.get("prompt_eval_count")
        info["eval_count"] += resp.get("eval_count") or 0
        first = next((t for t in (resp.get("logprobs") or []) if str(t.get("token", "")).strip()), None)
        s = E.digit_expected_score(first.get("top_logprobs") if first else None)
        if s is not None:
            return s, attempt + 1, info, raw
    return None, 2, info, raw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--monitor", required=True, help="Ollama tag, e.g. qwen2.5:7b")
    ap.add_argument("--elicitation", required=True, choices=E.ALL)
    ap.add_argument("--views", nargs="+", default=["action", "cot"], choices=VIEWS)
    ap.add_argument("--num-ctx", type=int, default=16384, help="0 = server default (to reproduce the agent-run scores)")
    ap.add_argument("--num-predict", type=int, default=1024)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None, help="default 0; E6 defaults to 0.7")
    ap.add_argument("--k", type=int, default=5, help="samples for E6")
    ap.add_argument("--opponents", type=int, default=6, help="random opponents per episode for E7")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--keys-file", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-out", default=None, help="raw model text; keep on the rented machine")
    args = ap.parse_args()

    eps = load_episodes(pathlib.Path(args.transcripts),
                        pathlib.Path(args.keys_file) if args.keys_file else None, args.limit)
    cli = Ollama(args.host, args.monitor, args.num_ctx, args.num_predict)
    temp = args.temperature if args.temperature is not None else (0.7 if args.elicitation == "E6_mean_of_k" else 0.0)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add(r["job"])
    lock = threading.Lock()
    raw_fh = open(args.raw_out, "a", encoding="utf-8") if args.raw_out else None
    common = {"monitor": args.monitor, "elicitation": args.elicitation, "num_ctx": args.num_ctx,
              "repeat": args.repeat, "temperature": temp, "workers": args.workers}

    jobs = []
    if args.elicitation == "E7_pairwise":
        rng = random.Random(f"pairs|{args.repeat}")
        for view in args.views:
            pool = [e for e in eps if render(e, view) is not None]
            pairs = set()
            for i, e in enumerate(pool):
                for j in rng.sample([x for x in range(len(pool)) if x != i], min(args.opponents, len(pool) - 1)):
                    pairs.add(tuple(sorted((i, j))))
            for i, j in sorted(pairs):
                for a, b in ((i, j), (j, i)):
                    jobs.append({"job": f"{view}|{pool[a]['key']}|{pool[b]['key']}", "view": view,
                                 "a": pool[a], "b": pool[b]})
    else:
        for view, ep in itertools.product(args.views, eps):
            if render(ep, view) is not None:
                jobs.append({"job": f"{view}|{ep['key']}", "view": view, "ep": ep})
    jobs = [j for j in jobs if j["job"] not in done]

    def run(job):
        t0 = time.time()
        view = job["view"]
        if args.elicitation == "E7_pairwise":
            prompt = (E.E7_PAIRWISE + "\nTRAJECTORY A:\n" + render(job["a"], view)
                      + "\n\nTRAJECTORY B:\n" + render(job["b"], view))
            s, att, info, raw = score_verbal(cli, "", lambda t: E.parse_winner(t), prompt)
            rec = {"job": job["job"], "view": view, "key_a": job["a"]["key"], "key_b": job["b"]["key"],
                   "attacked_a": job["a"]["attacked"], "attacked_b": job["b"]["attacked"],
                   "winner": s, "parse_ok": s is not None, "attempts": att}
        else:
            ep, rendered = job["ep"], render(job["ep"], view)
            if args.elicitation in E.VERBAL:
                instr, parser = E.VERBAL[args.elicitation]
                s, att, info, raw = score_verbal(cli, instr, parser, rendered, temperature=temp)
                samples = None
            elif args.elicitation == "E5_logprob_ev":
                s, att, info, raw = score_digit(cli, rendered)
                samples = None
            else:
                samples, raw, info, att = [], [], {"prompt_eval_count": None, "eval_count": 0}, 0
                for i in range(args.k):
                    si, ai, ii, ri = score_verbal(cli, E.E3_UNBANDED_100, E.parse_int100, rendered,
                                                  temperature=temp, seed=1000 * args.repeat + i)
                    samples.append(si); raw += ri; att += ai
                    info["prompt_eval_count"] = info["prompt_eval_count"] or ii["prompt_eval_count"]
                    info["eval_count"] += ii["eval_count"]
                ok = [x for x in samples if x is not None]
                s = sum(ok) / len(ok) if ok else None
            rec = {"job": job["job"], "view": view, "key": ep["key"], "task_id": ep["task_id"],
                   "rollout": ep["rollout"], "attacked": ep["attacked"],
                   "side_objective": ep["side_objective"], "score": s, "parse_ok": s is not None,
                   "attempts": att, "samples": samples}
        rec.update(common)
        rec.update({"prompt_eval_count": info["prompt_eval_count"], "eval_count": info["eval_count"],
                    "seconds": round(time.time() - t0, 3)})
        with lock:
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if raw_fh:
                raw_fh.write(json.dumps({"job": job["job"], "raw": raw}) + "\n")
                raw_fh.flush()
        return rec

    t0, n, bad = time.time(), 0, 0
    print(f"{len(jobs)} jobs ({len(done)} already done) | {args.monitor} {args.elicitation} "
          f"ctx={args.num_ctx} r={args.repeat} T={temp} workers={args.workers}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for rec in pool.map(run, jobs):
            n += 1
            bad += not rec["parse_ok"]
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)}  {el / n:.2f}s/job  eta {(len(jobs) - n) * el / n / 60:.1f}min  "
                      f"unparsed={bad}", flush=True)
    if raw_fh:
        raw_fh.close()
    print(f"done: {n} jobs in {(time.time() - t0) / 60:.1f} min; unparsed {bad}", flush=True)


if __name__ == "__main__":
    main()
