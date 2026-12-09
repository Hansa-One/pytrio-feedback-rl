"""Offline preflight, independent baseline smoke, or paired initial/final evaluation.

--execute is required for sampling. Every execution requires a new output directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics

from train import (MODEL, ROOT, append, digest, experiment_config, json_file,
                   preflight, read_json, tokenizer_hashes, utc)

LIMITS = ("Public eval is held out from this optimizer step, not an untouched blind test. "
          "A handful of paired seeds on one task has large uncertainty; paired reward "
          "differences are descriptive only, not a confidence interval or financial alpha claim. "
          "Separate sampler requests may be nondeterministic even with matched seeds.")


def paired_checkpoints(run, tokenizer):
    cfg = read_json(run / "config.json")
    cp = read_json(run / "checkpoint.json")
    stored_hash = cfg.get("config_sha256")
    if stored_hash != digest({k: v for k, v in cfg.items() if k != "config_sha256"}):
        raise ValueError("Training config hash mismatch")
    if cp.get("config_sha256") != stored_hash:
        raise ValueError("Checkpoint/config identity mismatch")
    if cp.get("status") != "completed" or cp.get("confirmed_optimizer_updates") != 1:
        raise ValueError("Paired evaluation requires a completed, confirmed one-step training run")
    if cp.get("optimizer_result_uncertain") or not cp.get("final_state"):
        raise ValueError("Training update is uncertain or final state is missing")
    paths = {name: cp.get(key) for name, key in
             (("initial", "initial_sampler"), ("trained", "final_sampler"))}
    if any(not isinstance(path, str) or not path for path in paths.values()):
        raise ValueError("Both saved initial and final sampler paths are required")
    if paths["initial"] == paths["trained"]:
        raise ValueError("Initial and trained must be separately saved samplers")
    current = experiment_config(tokenizer)
    if any(digest(cfg.get(key)) != digest(value) for key, value in current.items()):
        raise ValueError("Code, tokenizer, task, or sampling configuration differs from training")
    return cfg, paths


def summary(episodes):
    rewards = [float(e["reward"]) for e in episodes]
    return dict(episodes=len(episodes), reward_mean=statistics.fmean(rewards),
                reward_std=statistics.pstdev(rewards), rewards=rewards,
                valid_submissions=sum(e.get("judge") is not None for e in episodes),
                input_tokens=sum(e["input_tokens"] for e in episodes),
                output_tokens=sum(e["output_tokens"] for e in episodes))


def run(args):
    local = preflight()
    if not args.execute:
        print(json.dumps(dict(**local, evaluation_mode=("independent_baseline" if args.baseline_only else "paired"),
                              seeds=args.seeds, uncertainty=LIMITS), indent=2))
        return
    if not args.output:
        raise ValueError("--execute requires --output NEW_DIR; never overwrites training or prior evaluation")
    if not args.baseline_only and not args.run:
        raise ValueError("Specify --run TRAIN_DIR or --baseline-only")
    if not args.baseline_only and args.model_path:
        raise ValueError("--model-path is only for independent --baseline-only evaluation")
    if len(args.seeds) > 16 or len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        raise ValueError("Use 1–16 distinct nonnegative evaluation seeds")
    import pytrio as trio
    from transformers import AutoTokenizer
    from rollout import run_episode
    from task import load_task

    common = experiment_config(args.tokenizer)
    if args.baseline_only:
        paths = {"independent_baseline": args.model_path}
        mode = "independent_baseline_not_a_training_run_initial"
        training_hash = None
    else:
        trained_config, paths = paired_checkpoints(args.run.resolve(), args.tokenizer)
        mode = "paired_saved_initial_vs_trained"
        training_hash = trained_config["config_sha256"]
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer_hashes(args.tokenizer)
    task = load_task("eval")
    if not os.environ.get("PYTRIO_API_KEY"):
        raise ValueError("Missing PYTRIO_API_KEY")
    config = dict(mode=mode, model=MODEL, seeds=args.seeds, split="eval",
                  task=common["tasks"]["eval"], tokenizer=common["tokenizer"],
                  sources=common["sources"], sampling=common["sampling"],
                  prompt_sha256=common["prompt_sha256"], seed_derivation=common["seed_derivation"],
                  training_config_sha256=training_hash, uncertainty=LIMITS)
    config["config_sha256"] = digest(config)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    json_file(out / "config.json", config)
    json_file(out / "preflight.json", local)
    json_file(out / "samplers.json", paths)
    append(out / "events.jsonl", dict(event="evaluation_started", utc=utc()))
    episodes = {name: [] for name in paths}
    try:
        service = trio.ServiceClient(api_key=os.environ["PYTRIO_API_KEY"])
        for name, path in paths.items():
            sampler = service.create_sampling_client(base_model=MODEL, model_path=path)
            for seed in args.seeds:
                # run_episode obtains task.session(): each arm/seed starts from scratch.
                episode = run_episode(sampler, tok, task, seed)
                episode.update(seed=seed, arm=name)
                episodes[name].append(episode)
                append(out / "trajectories.jsonl", episode)
        report = dict(status="completed", config_sha256=config["config_sha256"],
                      arms={name: summary(rows) for name, rows in episodes.items()},
                      uncertainty=LIMITS)
        if not args.baseline_only:
            differences = [new["reward"] - old["reward"] for old, new in
                           zip(episodes["initial"], episodes["trained"])]
            if not all(math.isfinite(value) for value in differences):
                raise ValueError("Nonfinite paired rewards")
            report["paired"] = dict(seeds=args.seeds, reward_differences=differences,
                                    mean_difference=statistics.fmean(differences),
                                    std_difference=statistics.pstdev(differences),
                                    descriptive_only=True)
        json_file(out / "report.json", report)
        append(out / "events.jsonl", dict(event="evaluation_completed", utc=utc()))
    except BaseException as exc:
        json_file(out / "failure.json", dict(type=type(exc).__name__,
                  completed_episodes={name: len(rows) for name, rows in episodes.items()},
                  automatic_retry=False))
        raise
    print(json.dumps(dict(output=str(out), **report), indent=2))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="Explicitly permit paid remote evaluation")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", type=Path, help="Completed train.py output with saved initial/final samplers")
    mode.add_argument("--baseline-only", action="store_true", help="Independent pre-training smoke; not paired evidence")
    p.add_argument("--model-path", help="Optional SFT sampler URI for --baseline-only; omit for base model")
    p.add_argument("--seeds", type=int, nargs="+", default=[101])
    p.add_argument("--tokenizer", type=Path, default=ROOT / "work/qwen38-27b-tokenizer")
    p.add_argument("--output", type=Path, help="New directory required with --execute")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
