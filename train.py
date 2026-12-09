"""One local preflight, or explicitly one on-policy group-relative optimizer step.

No service, experiment, or output directory is created without --execute.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import time
import uuid

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.8-27B"
SDK_VERSION = "0.2.9"
SEEDS = (17, 18, 19, 20)
LORA = dict(rank=16, train_mlp=True, train_attn=True, train_unembed=False)
LOSS = "importance_sampling"
ADAM = dict(learning_rate=1e-5, beta1=0.9, beta2=0.95, eps=1e-8,
            weight_decay=0.0, grad_clip_norm=1.0)
UNCERTAINTY = ("One task, four correlated trajectories, at most one optimizer update; "
               "not evidence of generalization or improved investment performance. "
               "Token-summed importance_sampling, centered rewards, no PPO clipping, "
               "no KL/reference model, no reward-std normalization or length normalization.")


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_file(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def append(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def utc():
    return datetime.now(timezone.utc).isoformat()


def require_sdk():
    actual = version("pytrio")
    if actual != SDK_VERSION:
        raise ValueError(f"Requires pytrio=={SDK_VERSION}, found {actual}")


def centered_rewards(rewards):
    if len(rewards) != 4 or not all(math.isfinite(r) for r in rewards):
        raise ValueError("A group requires four finite rewards")
    mean = statistics.fmean(rewards)
    return [r - mean for r in rewards]


def group_datums(episodes):
    from rollout import build_datum

    if len(episodes) != 4:
        raise ValueError("Never update a partial group")
    advantages = centered_rewards([float(e["reward"]) for e in episodes])
    if all(a == 0.0 for a in advantages):
        return [], advantages, "degenerate_equal_rewards"
    if any(not e["turns"] or not any(t["tokens"] for t in e["turns"]) for e in episodes):
        return [], advantages, "empty_action_trajectory"
    return [build_datum(e, a) for e, a in zip(episodes, advantages)], advantages, None


def inspect_datum(episode, advantage):
    """Independently check shifted assistant targets and prompt/observation masks."""
    from rollout import build_datum

    datum = build_datum(episode, advantage)
    inputs = datum.model_input.to_ints()
    fields = {k: v.tolist() for k, v in datum.loss_fn_inputs.items()}
    full = list(episode["initial_prompt_ids"])
    expected = []
    for index, turn in enumerate(episode["turns"]):
        if len(turn["tokens"]) != len(turn["logprobs"]):
            raise ValueError("Archived token/logprob cardinality mismatch")
        if turn["input_tokens"] != len(full):
            raise ValueError("Archived context prefix mismatch")
        for token, lp in zip(turn["tokens"], turn["logprobs"]):
            expected.append((len(full) - 1, token, lp))
            full.append(token)
        if index + 1 < len(episode["turns"]):
            full.extend(turn["next_suffix_ids"])
    if inputs != full[:-1] or any(len(v) != len(inputs) for v in fields.values()):
        raise ValueError("Datum input/shift alignment mismatch")
    positions = {i for i, _, _ in expected}
    for i in range(len(inputs)):
        if i not in positions and any(fields[key][i] != 0 for key in ("target_tokens", "logprobs", "advantages")):
            raise ValueError("Prompt/observation tokens must be zero masked")
    for i, token, lp in expected:
        if fields["target_tokens"][i] != token or not math.isclose(fields["logprobs"][i], lp, abs_tol=1e-6):
            raise ValueError("Assistant target/old-logprob mismatch")
        if not math.isclose(fields["advantages"][i], advantage, abs_tol=1e-6):
            raise ValueError("Assistant advantage mismatch")
    return dict(input_tokens=len(inputs), assistant_tokens=len(expected),
                masked_tokens=len(inputs) - len(expected))


def preflight():
    require_sdk()
    cfg = read_json(ROOT / "archive/config.json")
    turns = [json.loads(line) for line in (ROOT / "archive/turns.jsonl").read_text().splitlines() if line]
    episode = dict(initial_prompt_ids=cfg["initial_prompt_ids"], turns=turns, reward=0.0)
    mask = inspect_datum(episode, 0.25)
    # Explicit diagnostic rewards, NOT measured training rewards or fake rollouts.
    diagnostic_rewards = [-1.0, -0.2, 0.1, 0.5]
    examples = [dict(episode, reward=r) for r in diagnostic_rewards]
    datums, advantages, reason = group_datums(examples)
    if len(datums) != 4 or reason or abs(sum(advantages)) > 1e-12:
        raise ValueError("Centered group diagnostic failed")
    skipped, zeros, reason = group_datums([episode] * 4)
    if skipped or any(zeros) or reason != "degenerate_equal_rewards":
        raise ValueError("Degenerate group diagnostic failed")
    return dict(mode="offline_preflight", remote_operations=0, optimizer_updates=0,
                loss=LOSS, sdk=SDK_VERSION, archived_turns=len(turns), mask=mask,
                diagnostic_rewards=diagnostic_rewards, diagnostic_advantages=advantages,
                degenerate_group="skipped", archive_sha256={name: sha(ROOT / "archive" / name)
                    for name in ("config.json", "turns.jsonl", "report.json")})


def tokenizer_hashes(path):
    expected = read_json(ROOT / "archive/config.json")["tokenizer_files"]
    actual = {name: sha(Path(path) / name) for name in expected}
    if actual != expected:
        raise ValueError("Tokenizer files differ from the pinned native tokenizer")
    return actual


def source_hashes():
    names = ["train.py", "evaluate.py", "rollout.py", "task.py"]
    names += [f"core/{name}.py" for name in ("data", "factors", "scoring", "environment")]
    return {name: sha(ROOT / name) for name in names}


def experiment_config(tokenizer):
    from task import SPECS
    from rollout import CHAT_TEMPLATE_KWARGS, SAMPLING, SEED_DERIVATION, SYSTEM, TASK_TEXT

    return dict(model=MODEL, sdk=SDK_VERSION, lora=LORA, optimizer=ADAM,
                optimizer_state="fresh; create_training_client_from_state restores weights without optimizer",
                loss=LOSS, loss_fn_config=None, auto_shift=False, group_size=4,
                seeds=list(SEEDS), max_optimizer_steps=1, advantage="reward - group mean",
                sources=source_hashes(), tokenizer=tokenizer_hashes(tokenizer),
                tasks={key: asdict(SPECS[key]) for key in ("train", "eval")},
                sampling={**SAMPLING, "stop": read_json(ROOT / "archive/config.json")["sampling"]["stop"]},
                seed_derivation=SEED_DERIVATION,
                prompt_sha256=digest(dict(system=SYSTEM, user=TASK_TEXT, template=CHAT_TEMPLATE_KWARGS)),
                versions={name: version(name) for name in ("pytrio", "numpy", "transformers", "swanlab")},
                uncertainty=UNCERTAINTY)


def validate_state(args):
    if args.from_base:
        if args.state_config:
            raise ValueError("--state-config is only for --state")
        return {"initialization": "independent_from_base"}
    if not args.state:
        raise ValueError("Execution requires --state URI or explicit --from-base")
    if not args.state_config:
        raise ValueError("--state requires the original PART1 --state-config config.json")
    cfg = read_json(args.state_config)
    if cfg.get("model") != MODEL or any(cfg.get(k) != v for k, v in LORA.items()):
        raise ValueError("PART1 state config must match model, rank=16, MLP/attention on, unembed off")
    return dict(initialization="part1_full_state_weights_fresh_optimizer",
                state_config_sha256=sha(args.state_config), state_uri_sha256=digest(args.state))


def online_logger(out, config):
    """The known train_epoch.py API; cloud must return the metric before training."""
    import swanlab

    project = os.environ["SWANLAB_PROJ_NAME"]
    api = swanlab.Api(api_key=os.environ["SWANLAB_API_KEY"])
    sw = swanlab.init(project=project, name=out.name, mode="online", on_online_error="raise",
                      public=False, log_dir=str(out / "swanlab"), config=config,
                      settings={"terminal": {"proxy_type": "none"}, "probe": {
                          "hardware": False, "runtime": False, "git": False,
                          "requirements": False, "monitor": False, "swanlab": False}})
    try:
        path = sw.path.strip("/")
        if api.run(path).name != out.name:
            raise RuntimeError("Cloud experiment identity mismatch")
        json_file(out / "swanlab.json", dict(path=path, url=sw.url, id=sw.id, project=project))
        append(out / "events.jsonl", dict(event="local_preflight", metric=1, utc=utc()))
        sw.log({"run/preflight": 1}, step=0)
        for _ in range(30):
            try:
                points = [point for series in api.run(path).metrics(["run/preflight"])["list"]
                          for point in series.get("metrics", [])]
                if any(p.get("data") == 1 and p.get("index") == 0 for p in points):
                    return sw
            except (KeyError, ValueError, TypeError):
                pass
            time.sleep(2)
        raise RuntimeError("Preflight metric not readable on SwanLab; no trainer created")
    except BaseException as exc:
        sw.finish(state="crashed", error=type(exc).__name__)
        raise


def safe_metrics(result, prefix):
    allowed = {"loss_sum", "loss_mean", "token_count", "grad_norm", "learning_rate"}
    return {f"{prefix}/{key}": float(value)
            for key, value in (getattr(result, "metrics", None) or {}).items()
            if key in allowed and isinstance(value, (int, float)) and math.isfinite(value)}


def run(args):
    local = preflight()
    if not args.execute:
        print(json.dumps(local, indent=2))
        return
    import pytrio as trio
    from transformers import AutoTokenizer
    from rollout import run_episode
    from task import load_task

    origin = validate_state(args)
    config = {**experiment_config(args.tokenizer), **origin}
    config["config_sha256"] = digest(config)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    task = load_task("train")
    # Validate all local prerequisites before allocating an output or remote client.
    for key in ("PYTRIO_API_KEY", "SWANLAB_PROJ_NAME", "SWANLAB_API_KEY"):
        if not os.environ.get(key):
            raise ValueError(f"Missing {key}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    json_file(out / "config.json", config)
    json_file(out / "preflight.json", local)
    checkpoint = dict(config_sha256=config["config_sha256"], confirmed_optimizer_updates=0,
                      optimizer_requested=False, optimizer_result_uncertain=False,
                      initial_sampler=None, final_sampler=None, final_state=None, status="starting")
    if args.state:
        # Private checkpoint references stay local and are never sent to SwanLab.
        checkpoint["source_state"] = args.state
    json_file(out / "checkpoint.json", checkpoint)
    sw = None
    try:
        sw = online_logger(out, config)
        service = trio.ServiceClient(api_key=os.environ["PYTRIO_API_KEY"])
        trainer = (service.create_training_client_from_state(args.state) if args.state else
                   service.create_lora_training_client(base_model=MODEL, seed=SEEDS[0], **LORA))
        label = "feedback-" + uuid.uuid4().hex[:16]
        checkpoint["initial_sampler"] = trainer.save_weights_for_sampler(name=label + "-initial").result().path
        checkpoint["status"] = "initial_saved"
        json_file(out / "checkpoint.json", checkpoint)
        sampler = service.create_sampling_client(base_model=MODEL, model_path=checkpoint["initial_sampler"])
        episodes = []
        for seed in SEEDS:
            episode = run_episode(sampler, tok, task, seed)
            episode["seed"] = seed
            episodes.append(episode)
            append(out / "trajectories.jsonl", episode)
        datums, advantages, reason = group_datums(episodes)
        stats = {"train/reward_mean": statistics.fmean(e["reward"] for e in episodes),
                 "train/reward_std": statistics.pstdev(e["reward"] for e in episodes),
                 "train/valid_submissions": sum(e["judge"] is not None for e in episodes),
                 "train/input_tokens": sum(e["input_tokens"] for e in episodes),
                 "train/output_tokens": sum(e["output_tokens"] for e in episodes),
                 "train/group_size": 4, "train/degenerate_group": int(reason == "degenerate_equal_rewards"),
                 "train/effective_optimizer_updates": 0}
        json_file(out / "group.json", dict(seeds=SEEDS, rewards=[e["reward"] for e in episodes],
                  advantages=advantages, skip_reason=reason, usage={k: v for k, v in stats.items() if "tokens" in k},
                  uncertainty=UNCERTAINTY))
        if reason:
            checkpoint.update(status="skipped", skip_reason=reason)
            append(out / "events.jsonl", dict(event="group_skipped", reason=reason, metrics=stats))
            sw.log(stats, step=0)
        else:
            for episode, advantage in zip(episodes, advantages):
                inspect_datum(episode, advantage)
            append(out / "events.jsonl", dict(event="forward_backward_requested", loss=LOSS, utc=utc()))
            fw = trainer.forward_backward(datums, loss_fn=LOSS, auto_shift=False).result()
            stats.update(safe_metrics(fw, "forward"))
            if any(not math.isfinite(float(v)) for v in (getattr(fw, "metrics", None) or {}).values()
                   if isinstance(v, (int, float))):
                raise ValueError("Nonfinite forward metrics; optimizer not requested")
            checkpoint["optimizer_requested"] = True
            checkpoint["optimizer_result_uncertain"] = True
            json_file(out / "checkpoint.json", checkpoint)
            append(out / "events.jsonl", dict(event="optimizer_requested", utc=utc()))
            op = trainer.optim_step(trio.AdamParams(**ADAM)).result()
            checkpoint.update(confirmed_optimizer_updates=1, optimizer_result_uncertain=False, status="updated")
            json_file(out / "checkpoint.json", checkpoint)
            stats.update(safe_metrics(op, "optimizer"))
            stats["train/effective_optimizer_updates"] = 1
            append(out / "events.jsonl", dict(event="optimizer_confirmed", metrics=stats, utc=utc()))
            sw.log(stats, step=1)
            checkpoint["final_state"] = trainer.save_state(name=label + "-final-state").result().path
            json_file(out / "checkpoint.json", checkpoint)
            checkpoint["final_sampler"] = trainer.save_weights_for_sampler(name=label + "-final").result().path
            sw.config.update({"initial_sampler_sha256": digest(checkpoint['initial_sampler']),
                              "final_sampler_sha256": digest(checkpoint['final_sampler']),
                              "final_state_sha256": digest(checkpoint['final_state'])})
            checkpoint["status"] = "completed"
        json_file(out / "checkpoint.json", checkpoint)
        json_file(out / "report.json", dict(**checkpoint, metrics=stats, uncertainty=UNCERTAINTY))
        sw.finish()
    except BaseException as exc:
        checkpoint["status"] = "failed"
        json_file(out / "checkpoint.json", checkpoint)
        json_file(out / "failure.json", dict(type=type(exc).__name__,
                  confirmed_optimizer_updates=checkpoint["confirmed_optimizer_updates"],
                  optimizer_result_uncertain=checkpoint["optimizer_result_uncertain"],
                  instruction="Do not automatically retry: inspect remote state first."))
        if sw is not None:
            sw.finish(state="crashed", error=type(exc).__name__)
        raise
    # A logging/readback failure is not a training failure and must never trigger another update.
    import swanlab
    cloud = swanlab.Api(api_key=os.environ['SWANLAB_API_KEY']).run(read_json(out/'swanlab.json')['path'])
    key = 'train/effective_optimizer_updates'
    series = cloud.metrics([key])['list']
    expected = checkpoint['confirmed_optimizer_updates']
    verified = any(p.get('data') == expected and p.get('index') == expected
                   for metric in series if metric.get('key') == key for p in metric.get('metrics', []))
    json_file(out/'cloud_check.json', dict(state=cloud.state, step=expected, metric_verified=verified))
    if not verified:
        raise RuntimeError('Check SwanLab synchronization manually; do not rerun training')
    print(json.dumps(dict(output=str(out), **checkpoint), indent=2))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="Permit services and at most one optimizer step")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--state", help="Full PART1 save_state URI, not sampler-only weights")
    mode.add_argument("--from-base", action="store_true", help="Explicit independent base-model baseline")
    p.add_argument("--state-config", type=Path, help="Original PART1 training config with matching LoRA flags")
    p.add_argument("--tokenizer", type=Path, default=ROOT / "work/qwen38-27b-tokenizer")
    p.add_argument("--output", type=Path, default=ROOT / "work/train-one-step")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
