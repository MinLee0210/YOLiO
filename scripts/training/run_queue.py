"""Run a TSV training queue with fixed concurrency.

Each line is ``run_name<TAB>config<TAB>seed``. A job is skipped only when
``<ckpt_dir>/<run_name>/done.json`` records the same config; leftovers of an
unfinished or different run stop the queue before anything is launched.

    uv run python scripts/training/run_queue.py \
        --list configs/queues/audioset_strong.tsv --jobs 3 --num-workers 12
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.config import load_training_config

# Settings that cannot change a run's numbers.
IGNORED_KEYS = {
    "num_workers",
    "persistent_workers",
    "prefetch_factor",
    "pin_memory",
    "log_every",
}
STATUS_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_jobs(path: Path) -> List[dict]:
    jobs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) != 3:
            raise ValueError(f"bad queue line: {line!r}")
        jobs.append({"name": parts[0], "config": parts[1], "seed": int(parts[2])})
    return jobs


def write_status(path: Path, status: Dict[str, dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def mark(status: Dict[str, dict], path: Path, name: str, **fields) -> None:
    with STATUS_LOCK:
        status.setdefault(name, {}).update(fields)
        status[name]["updated"] = _now()
        write_status(path, status)


def run_job(job: dict, args, status: Dict[str, dict]) -> dict:
    name = job["name"]
    log = args.log_dir / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/training/train.py",
        "--config",
        job["config"],
        "--seed",
        str(job["seed"]),
        "--num_workers",
        str(args.num_workers),
        "--run_name",
        name,
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # Three jobs on one host must not each spawn 256 BLAS threads.
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["YOLIO_LOG_FILE"] = str(log)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    mark(status, args.status, name, state="running", started=_now(), command=cmd)
    t0 = time.time()
    with open(log, "wb") as f:
        code = subprocess.run(
            cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT
        ).returncode
    elapsed = round(time.time() - t0, 1)
    state = "done" if code == 0 else "failed"
    mark(
        status,
        args.status,
        name,
        state=state,
        returncode=code,
        elapsed_s=elapsed,
        finished=_now(),
        log=str(log),
    )
    return {"name": name, "state": state, "returncode": code, "elapsed_s": elapsed}


def check_existing(job: dict, num_workers: int) -> str:
    """'run' for a fresh job, 'skip' for the same finished run, else raises."""
    cfg = load_training_config(
        ROOT / job["config"],
        seed=job["seed"],
        run_name=job["name"],
        num_workers=num_workers,
    )
    ckpt_dir = ROOT / cfg.ckpt_dir / job["name"]
    done = ckpt_dir / "done.json"
    if done.exists():
        saved = json.loads(done.read_text())
        wanted = json.loads(json.dumps(asdict(cfg)))
        changed = sorted(
            k
            for k in set(saved) | set(wanted)
            if k not in IGNORED_KEYS and saved.get(k) != wanted.get(k)
        )
        if changed:
            raise ValueError(
                f"{job['name']}: {ckpt_dir} finished with a different config "
                f"({changed}); rename the run or delete the directory"
            )
        return "skip"
    patterns = ("best.pt", "train_log.json", "epoch_*.pt")
    if any(p for pattern in patterns for p in ckpt_dir.glob(pattern)):
        raise ValueError(
            f"{job['name']}: {ckpt_dir} has no done.json (unfinished, or from "
            "before configs were recorded); delete it or drop the job"
        )
    return "run"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--status", type=Path, default=ROOT / "queue_status.json")
    p.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    jobs = parse_jobs(args.list)
    names = [job["name"] for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate run names in {args.list}")
    # Check every job before launching any of them.
    actions = [check_existing(job, args.num_workers) for job in jobs]
    status: Dict[str, dict] = {}
    pending = []
    for job, action in zip(jobs, actions):
        if action == "skip":
            status[job["name"]] = {
                "state": "skipped",
                "updated": _now(),
                "config": job["config"],
                "seed": job["seed"],
            }
            continue
        status[job["name"]] = {
            "state": "pending",
            "updated": _now(),
            "config": job["config"],
            "seed": job["seed"],
        }
        pending.append(job)
    write_status(args.status, status)
    print(f"{len(pending)} pending, {len(jobs) - len(pending)} skipped", flush=True)
    if args.dry_run:
        for job in pending:
            print(f"  {job['name']:<28s} {job['config']} seed={job['seed']}")
        return

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futures = [ex.submit(run_job, job, args, status) for job in pending]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"[{result['state']}] {result['name']} "
                f"({result['elapsed_s']}s, code {result['returncode']})",
                flush=True,
            )
    failed = [r for r in results if r["state"] != "done"]
    print(f"queue finished: {len(results) - len(failed)} ok, {len(failed)} failed")
    if failed:
        print("failed:", ", ".join(r["name"] for r in failed))
        sys.exit(1)  # so `set -e` chains stop before evaluating stale weights


if __name__ == "__main__":
    main()
