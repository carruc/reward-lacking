"""Resumable sequential experiment queue (local MPS or a cloud GPU).

    python -m model.queue queues/stage1_screen.json [--only <name> ...] [--dry-run]

Queue file: a JSON list of jobs ``{"config": "configs/x.json", "folds": [0], "set": {"epochs": 12}}``. Jobs run one at a time;
a fold whose ``metrics.json`` exists is skipped and an interrupted fold resumes from ``checkpoint_last.pt``. Each finished or
failed job is appended to ``<runs>/queue_log.jsonl``. Running jobs in sequence (not in parallel) is deliberate: one GPU, and
later stages are chosen from earlier results.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from model import leaderboard
from model.fit import RUNS_DIR, RunConfig, run


def jobs(path: Path, only: list[str] | None = None):
    for job in json.loads(Path(path).read_text()):
        cfg0 = RunConfig.from_file(job["config"], job.get("set", {}))
        if only and cfg0.name not in only:
            continue
        for k in job.get("folds", [0]):
            yield RunConfig.from_file(job["config"], job.get("set", {}) | {"fold": k})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queue")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for cfg in jobs(Path(a.queue), a.only):
        out = Path(cfg.out_root or RUNS_DIR) / cfg.name / f"fold{cfg.fold}"
        status = "done" if (out / "metrics.json").exists() else ("resume" if (out / "checkpoint_last.pt").exists() else "todo")
        print(f"{status:6s} {cfg.name} fold {cfg.fold}", flush=True)
        if a.dry_run or status == "done":
            continue
        t0 = time.time()
        try:
            res = run(cfg)
            rec = dict(name=cfg.name, fold=cfg.fold, ok=True, val_wf1=res["val_wf1"], minutes=(time.time() - t0) / 60)
        except Exception as e:  # keep the queue moving; the failure is logged
            rec = dict(name=cfg.name, fold=cfg.fold, ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
            print(rec["error"], flush=True)
        log = Path(cfg.out_root or RUNS_DIR) / "queue_log.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if rec["ok"] and not cfg.out_root:
            try:
                leaderboard.main()
            except Exception as e:  # reporting must never stop training
                print(f"leaderboard update failed: {e}", flush=True)


if __name__ == "__main__":
    main()
