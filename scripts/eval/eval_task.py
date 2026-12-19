#!/usr/bin/env python3
"""Evaluate a run's checkpoints on its task's benchmarks (configs/tasks.yaml).

Per checkpoint step, on one GPU of --gpus (steps run in parallel, one vLLM server per GPU):
merge the thinker into a full Qwen2.5-Omni model (scripts/merge_thinker_to_full.py), serve
it with vLLM, answer every benchmark (generate_answers_vllm.py), score it and stop the
server. With --spans the student first predicts each item's rubric spans with f_Q
(predict_rubric_spans.py) and is evaluated on what they keep, as in training.

Writes <run_dir>/eval/step-<N>/<benchmark>.jsonl (predictions) and <run_dir>/eval/step-<N>.json:
    {"step": N, "benchmarks": {name: {"acc", "n", "errors"}}, "score": mean accuracy}
Finished steps are skipped on a rerun; an interrupted benchmark resumes from its predictions.
v11: step 0 is the base model itself (--model_path, served as it is): --steps 0 with an empty
--run_dir gives the Base row of the comparison (scripts/comparison/compare_runs.py --base).

    python scripts/eval/eval_task.py --task_json <run_dir>/task.json --run_dir <run_dir> \\
        --model_path /models/Qwen2.5-Omni-7B --vllm_py /envs/vllm/bin/python --train_py /envs/train/bin/python
"""
import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

# The merged checkpoint carries the thinker config class the preview transformers registers.
REG = ("from transformers import AutoConfig; "
       "from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniThinkerConfig; "
       "AutoConfig.register('qwen2_5_omni_thinker', Qwen2_5OmniThinkerConfig)")


def load_task(args) -> dict:
    if args.task_json:
        return json.loads(Path(args.task_json).read_text())
    sys.path.insert(0, str(ROOT / "scripts"))
    from sweep_lib import load_tasks   # scripts/sweep_lib.py

    return load_tasks(args.tasks_yaml, dict(os.environ), [args.task])[args.task]


def score_predictions(path: Path, answer_type: str) -> dict:
    """{"acc", "n", "errors"} of a predictions file of generate_answers_vllm.py."""
    from evaluation import extract_answer

    n = right = errors = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            pred = str(r.get("answer_prediction", ""))
            if pred.startswith("[ERROR"):
                errors += 1
                continue
            if answer_type == "numerical":
                right += bool(r.get("correct"))
            else:
                right += bool(extract_answer(pred, r.get("choices") or [], str(r.get("answer_text", "")))[1])
    return {"acc": round(100.0 * right / n, 2) if n else 0.0, "n": n, "errors": errors}


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for x in f if x.strip())


def wait_server(url: str, proc: subprocess.Popen, timeout: int = 1800) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/models", timeout=5):
                return True
        except Exception:
            time.sleep(5)
    return False


def stop(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def log(msg: str) -> None:
    print(f"[eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_eval_reader(run_dir: Path, step: int, default_reader: str) -> str:
    """v13: pick the newest online-distilled f_Q_step<M>.pt (M <= step) in run_dir/readers/ if present."""
    rdir = Path(run_dir) / "readers"
    if rdir.is_dir():
        candidates = []
        for f in rdir.glob("f_Q_step*.pt"):
            tail = f.stem.replace("f_Q_step", "", 1)
            if tail.isdigit() and int(tail) <= int(step):
                candidates.append((int(tail), str(f)))
        if candidates:
            return max(candidates)[1]
    return default_reader


def eval_step(step: int, gpu: str, slot: int, task: dict, args) -> None:
    run_dir = Path(args.run_dir)
    out_dir = run_dir / "eval" / f"step-{step}"
    metrics_path = run_dir / "eval" / f"step-{step}.json"
    if metrics_path.exists():
        log(f"step {step}: done before, skipped")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    base = step == 0   # v11: the base model itself
    ckpt = run_dir / f"checkpoint-{step}"
    full = Path(args.model_path) if base else run_dir / f"checkpoint-{step}-full"
    step_log = open(out_dir / "eval.log", "a")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    if not base and not (full / "model.safetensors.index.json").exists():
        log(f"step {step}: merging the thinker into {full.name}")
        subprocess.run([args.train_py, str(ROOT / "scripts/merge_thinker_to_full.py"), "--ckpt_dir", str(ckpt),
                        "--orig_dir", args.model_path, "--out_dir", str(full)],
                       env={**env, "CUDA_VISIBLE_DEVICES": ""}, stdout=step_log, stderr=subprocess.STDOUT, check=True)
    benches = task["eval"]
    spans = {}
    if args.spans and not base and task.get("pool") and task["modality"] != "text":
        reader_path = resolve_eval_reader(run_dir, step, args.reader)
        for b in benches:
            sp = out_dir / f"{b['name']}.spans.jsonl"
            subprocess.run([args.train_py, str(ROOT / "scripts/eval/predict_rubric_spans.py"), "--model", str(ckpt),
                            "--processor", args.model_path, "--reader", reader_path, "--input", b["input"],
                            "--media_dir", b.get("media_dir", ""), "--modality", task["modality"],
                            "--output", str(sp), "--keep", str(args.keep), "--sigma_t", str(args.sigma_t),
                            "--sigma_xy", str(args.sigma_xy), "--grid", str(args.grid),
                            "--qk_layer", str(args.qk_layer), "--qk_norm", args.qk_norm],
                           env=env, stdout=step_log, stderr=subprocess.STDOUT, check=False)
            spans[b["name"]] = sp
    port = args.port + slot
    url = f"http://127.0.0.1:{port}/v1"
    cmd = [args.vllm_py, "-c", f"{REG}; import vllm.entrypoints.cli.main; vllm.entrypoints.cli.main.main()",
           "serve", str(full), "--port", str(port), "--trust-remote-code", "--tensor-parallel-size", "1",
           "--gpu-memory-utilization", "0.85", "--served-model-name", "omni",
           "--limit-mm-per-prompt", json.dumps({"audio": 1, "image": 1, "video": 1})]
    cmd += shlex.split(task.get("vllm_args", "--max-model-len 8192"))
    log(f"step {step}: vLLM on GPU {gpu}, port {port}")
    server = subprocess.Popen(cmd, env=env, stdout=step_log, stderr=subprocess.STDOUT, start_new_session=True)
    results = {}
    try:
        if not wait_server(url, server):
            raise RuntimeError(f"vLLM did not come up for step {step}, see {out_dir / 'eval.log'}")
        for b in benches:
            preds = out_dir / f"{b['name']}.jsonl"
            answer_type = b.get("answer_type", "mc")
            total = count_lines(Path(b["input"]))
            if args.limit:
                total = min(total, args.limit)
            if count_lines(preds) < total:
                cmd = [args.vllm_py, str(HERE / "generate_answers_vllm.py"), "--base_url", url, "--model", "omni",
                       "--input", b["input"], "--media_dir", b.get("media_dir", "") or ".",
                       "--modality", task["modality"], "--answer_type", answer_type, "--output", str(preds),
                       "--max_workers", str(args.workers), "--max_new_tokens", str(args.max_new_tokens)]
                if args.limit:
                    cmd += ["--limit", str(args.limit)]
                if b["name"] in spans and spans[b["name"]].exists():
                    cmd += ["--keep_spans", str(spans[b["name"]])]
                subprocess.run(cmd, env=env, stdout=step_log, stderr=subprocess.STDOUT, check=False)
            results[b["name"]] = score_predictions(preds, answer_type)
            log(f"step {step} {b['name']}: {results[b['name']]}")
    finally:
        stop(server)
    score = round(sum(r["acc"] for r in results.values()) / len(results), 2) if results else 0.0
    metrics_path.write_text(json.dumps({"step": step, "benchmarks": results, "score": score,
                                        "spans": bool(spans)}, indent=1))
    log(f"step {step}: score {score}")
    if not args.keep_merged and not base:
        shutil.rmtree(full, ignore_errors=True)


def prune_checkpoints(run_dir: Path, summary: dict, keep: str) -> list:
    """Remove the training checkpoints of scored steps: all but the best-scoring one ("best"),
    or every one ("none"). Unscored checkpoints stay, so a failed evaluation can be redone."""
    import shutil

    summary = {s: m for s, m in summary.items() if s != 0}   # step 0 is the base model: no checkpoint
    if keep == "all" or not summary:
        return []
    best = max(summary, key=lambda s: summary[s]["score"]) if keep == "best" else None
    removed = []
    for step in sorted(summary):
        ckpt = Path(run_dir) / f"checkpoint-{step}"
        if step != best and ckpt.is_dir():
            shutil.rmtree(ckpt, ignore_errors=True)
            removed.append(step)
    return removed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task_json", default="", help="the resolved task (the sweep writes <run_dir>/task.json)")
    p.add_argument("--tasks_yaml", default=str(ROOT / "configs/tasks.yaml"))
    p.add_argument("--task", default="", help="with --tasks_yaml: the task name")
    p.add_argument("--run_dir", required=True, help="the training output dir with checkpoint-<step>/")
    p.add_argument("--model_path", required=True, help="the original Qwen2.5-Omni weights (merge target)")
    p.add_argument("--steps", default="all", help="'all' (every checkpoint-<step>) or e.g. 200,400,600")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--vllm_py", default=sys.executable)
    p.add_argument("--train_py", default=sys.executable)
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--workers", type=int, default=16, help="concurrent requests per server")
    p.add_argument("--max_new_tokens", type=int, default=768)
    p.add_argument("--limit", type=int, default=0, help="first N items per benchmark (0: all)")
    p.add_argument("--keep_merged", action="store_true", help="keep checkpoint-<step>-full after scoring")
    p.add_argument("--keep_ckpt", default="all", choices=["all", "best", "none"],
                   help="after scoring: keep every training checkpoint, only the best-scoring one, or none "
                        "(only checkpoints whose step was scored are removed)")
    p.add_argument("--spans", action="store_true", help="also predict f_Q spans and evaluate on them")
    p.add_argument("--reader", default="", help="with --spans: readers/f_Q.pt")
    p.add_argument("--keep", type=float, default=0.5)
    p.add_argument("--sigma_t", type=float, default=0.25)
    p.add_argument("--sigma_xy", type=float, default=0.1)
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--qk_layer", type=int, default=0, help="with --spans: the student's QK layer (STUDENT_QK_LAYER)")
    p.add_argument("--qk_norm", default="block")
    args = p.parse_args()
    task = load_task(args)
    run_dir = Path(args.run_dir)
    found = sorted(int(d.name.split("-")[1]) for d in run_dir.glob("checkpoint-*")
                   if d.is_dir() and d.name.split("-")[1].isdigit() and not d.name.endswith("-full"))
    steps = found if args.steps == "all" else [int(s) for s in args.steps.replace(",", " ").split()]
    missing = [s for s in steps if s not in found and s != 0]
    if missing:
        log(f"no checkpoint for steps {missing}: skipped")
    steps = [s for s in steps if s in found or s == 0]   # 0: the base model (--model_path)
    gpus = [g for g in args.gpus.split(",") if g]
    queue, lock, failures = list(steps), threading.Lock(), []

    def worker(slot: int, gpu: str):
        while True:
            with lock:
                if not queue:
                    return
                step = queue.pop(0)
            try:
                eval_step(step, gpu, slot, task, args)
            except Exception as e:
                failures.append((step, f"{type(e).__name__}: {e}"))
                log(f"step {step} failed: {type(e).__name__}: {e}")

    threads = [threading.Thread(target=worker, args=(i, g)) for i, g in enumerate(gpus[: max(1, len(steps))])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = {}
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    for f in sorted((run_dir / "eval").glob("step-*.json"), key=lambda x: int(x.stem.split("-")[1])):
        m = json.loads(f.read_text())
        summary[m["step"]] = m
    (run_dir / "eval" / "metrics.json").write_text(json.dumps(summary, indent=1))
    log(f"{len(summary)} steps scored -> {run_dir / 'eval' / 'metrics.json'}")
    for step in prune_checkpoints(run_dir, summary, args.keep_ckpt):
        log(f"removed checkpoint-{step} (--keep_ckpt {args.keep_ckpt})")
    if failures:
        log(f"failed steps: {failures}")
        sys.exit(1)


if __name__ == "__main__":
    main()
