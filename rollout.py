"""Native-token multi-turn rollouts and assistant-only importance-sampling data.

Algorithm: PyTRIO skill's Search-R1 observation mask, with one outcome advantage
for every sampled assistant token (including the final submit/invalid action).
No clients, tokenizers, data, or credentials are created at import time.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytrio as trio

MODEL = "Qwen/Qwen3.8-27B"
EVALUATION_BUDGET = 3
MAX_TURNS = EVALUATION_BUDGET + 1
MAX_RESPONSE_TOKENS = 384
TEMPERATURE = 0.4
SAMPLING = {"temperature": TEMPERATURE, "max_tokens": MAX_RESPONSE_TOKENS, "top_p": 1.0, "top_k": -1}
SEED_DERIVATION = "episode_seed + zero_based_turn"
CHAT_TEMPLATE_KWARGS = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
TRACE_VERSION = 1
SYSTEM = (
    "You are an A-share factor researcher. Output exactly one JSON request, no prose or markdown. "
    'Evaluate a formula with {"action":"evaluate","expression":"..."}. '
    'Submit an issued candidate ID with {"action":"submit","id":"E1"}. '
    "These are the only permitted keys, and both values must be strings. "
    "Maximize feedback net_active: top 5 of 30 versus equal weight, net of 10 bps per traded notional. "
    "Fields: open, close, volume, amount. Arithmetic: + - * /, parentheses and finite constants. "
    "Functions: delay(x,n), ts_mean(x,n), ts_std_dev(x,n), rank(x). "
    "delay is a historical lag; means and population standard deviations are trailing; "
    "n is a literal integer from 1 to 252 trading sessions; rank is same-day cross-sectional percentile. "
    "You have at most three evaluation attempts; invalid actions and duplicates consume attempts. "
    "After the third attempt there is at most one final submit-only turn. "
    "Try at least two evaluations, revising after feedback, before submitting an issued ID. "
    "You may submit earlier if necessary. Never invent an ID or write feedback, scores, reasoning, "
    "errors or tool responses. End your turn after the JSON object and wait for the environment."
)
TASK_TEXT = "Evaluate a factor, use the observed feedback to improve it, then submit your best tested candidate ID."


def compact_observation(observation: dict) -> dict:
    """Allowlist only actionable protocol state and aggregate feedback, never judge/periods."""
    keys = ("remaining_evaluations", "done", "error", "code", "id", "submitted", "status", "phase")
    visible = {key: observation[key] for key in keys if key in observation}
    if "eligible_ids" in observation:
        visible["eligible_ids"] = list(observation["eligible_ids"])
    if "feedback" in observation:
        score = observation["feedback"]
        visible["feedback"] = {
            key: score[key] for key in ("net_active", "coverage", "turnover", "valid", "errors") if key in score
        }
    if "eligible" in observation:
        visible["eligible"] = [
            {key: row[key] for key in ("id", "feedback_net_active") if key in row}
            for row in observation["eligible"]
        ]
    # Reject non-JSON/nonfinite feedback before it can enter either a prompt or archive.
    json.dumps(visible, allow_nan=False)
    return visible


def _messages() -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK_TEXT}]


def _render(tok: Any, messages: list[dict[str, str]]) -> str:
    return tok.apply_chat_template(messages, **CHAT_TEMPLATE_KWARGS)


def initial_prompt(tok: Any) -> list[int]:
    return list(tok.encode(_render(tok, _messages()), add_special_tokens=False))


def continuation_suffix(tok: Any, observation: dict, ended: bool) -> list[int]:
    """Derive only the template suffix: never decode/re-encode sampled assistant history.

    Qwen emits its own thinking-disabled preamble in the generation prompt. Rendering
    real assistant history anew would remove that preamble and change the policy prefix.
    A sampled terminal EOS already closes the assistant message; add that boundary
    only when the sampler did not emit it. Never remove any sampled token.
    """
    marker = "__FEEDBACK_RL_ASSISTANT_BOUNDARY__"
    text = json.dumps(observation, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    rendered = _render(tok, _messages() + [
        {"role": "assistant", "content": marker}, {"role": "user", "content": text}
    ])
    if rendered.count(marker) != 1:
        raise ValueError("chat template lost the unique assistant boundary")
    suffix = rendered.split(marker, 1)[1]
    if not tok.eos_token or not suffix.startswith(tok.eos_token):
        raise ValueError("expected native Qwen assistant EOS boundary")
    if ended:
        suffix = suffix[len(tok.eos_token):]
    return list(tok.encode(suffix, add_special_tokens=False))


def _validate_sample(tokens: list[int], logprobs: list[float], input_tokens: int, expected: int) -> None:
    if input_tokens != expected:
        raise ValueError("sampler input_tokens does not match the exact token prompt")
    if not tokens or len(tokens) > MAX_RESPONSE_TOKENS:
        raise ValueError("sampler returned an empty or over-budget response")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("sampled token IDs must be nonnegative integers")
    if len(tokens) != len(logprobs) or not all(math.isfinite(value) for value in logprobs):
        raise ValueError("sampled token/logprob alignment failed")


def run_episode(sampler: Any, tok: Any, task: Any, seed: int) -> dict:
    """Sample real evaluate/submit actions; Session.step is the sole action parser.

    A fresh environment is created for every call. Rewards/judge are obtained only
    after termination and are never fed back to the sampler. Trace fields are JSON
    values, so the exact rollout and training masks can be replayed offline.
    """
    session = task.session()
    if session.budget != EVALUATION_BUDGET or session.done or session.attempts:
        raise ValueError("rollout requires a fresh three-evaluation session")
    if not isinstance(tok.eos_token_id, int) or not tok.eos_token:
        raise ValueError("native tokenizer must define a single EOS token")
    if list(tok.encode(tok.eos_token, add_special_tokens=False)) != [tok.eos_token_id]:
        raise ValueError("native EOS text/token ID mismatch")
    prompt = initial_prompt(tok)
    if not prompt:
        raise ValueError("empty initial prompt")
    episode = {
        "trace_version": TRACE_VERSION, "model": MODEL, "seed": seed,
        "system": SYSTEM, "user": TASK_TEXT, "initial_prompt_ids": prompt.copy(),
        "eos_token_id": tok.eos_token_id, "turns": [], "input_tokens": 0, "output_tokens": 0,
        "sampling": {**SAMPLING, "stop": [tok.eos_token_id]},
        "seed_derivation": SEED_DERIVATION, "chat_template_kwargs": CHAT_TEMPLATE_KWARGS.copy(),
    }
    for index in range(MAX_TURNS):
        if session.done:
            break
        turn_seed = seed + index
        params = trio.SamplingParams(**episode["sampling"], seed=turn_seed)
        response = sampler.sample(
            prompt=trio.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params
        ).result()
        if len(response.sequences) != 1:
            raise ValueError("expected exactly one sampled sequence")
        sequence = response.sequences[0]
        tokens, logprobs = list(sequence.tokens), list(sequence.logprobs)
        _validate_sample(tokens, logprobs, response.input_tokens, len(prompt))
        if response.output_tokens != len(tokens):
            raise ValueError("sampler output_tokens does not match the sampled sequence")
        ended = tokens[-1] == tok.eos_token_id
        # Strip precisely one *terminal* EOS for the action parser. An extra EOS,
        # internal special token, prose, or fenced JSON remains invalid naturally.
        action = tok.decode(
            tokens[:-1] if ended else tokens,
            skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        observation = compact_observation(session.step(action))
        suffix = [] if session.done else continuation_suffix(tok, observation, ended)
        episode["turns"].append({
            "turn": index + 1, "seed": turn_seed, "input_tokens": len(prompt),
            "output_tokens": len(tokens), "tokens": tokens, "logprobs": logprobs,
            "raw_text": sequence.text, "stop_reason": sequence.stop_reason,
            "action": action, "ended_with_eos": ended,
            "observation": observation, "next_suffix_ids": suffix,
        })
        episode["input_tokens"] += len(prompt)
        episode["output_tokens"] += len(tokens)
        prompt.extend(tokens)
        prompt.extend(suffix)
    if not session.done:
        raise RuntimeError("environment did not terminate within three attempts plus final submit")
    reward, judge = task.reward(session)
    if not math.isfinite(reward):
        raise ValueError("nonfinite outcome reward")
    episode.update(
        reward=float(reward), judge=judge, attempts=session.attempts,
        submitted_id=session.submitted_id, done=True,
    )
    return episode


def training_arrays(episode: dict, advantage: float) -> dict[str, np.ndarray]:
    """Reconstruct a raw trace and right-shift once, masking every nonsampled token.

    With full positions [prompt, action, suffix, action], position i-1 predicts i.
    Synthetic suffix EOS and observation/preamble tokens are never loss targets.
    Sampled EOS, invalid actions, and final submit tokens *are* loss targets.
    """
    if not math.isfinite(advantage):
        raise ValueError("nonfinite trajectory advantage")
    tokens = list(episode["initial_prompt_ids"])
    if not tokens:
        raise ValueError("trace has no initial prompt")
    mask = [False] * len(tokens)
    old_logprobs = [0.0] * len(tokens)
    turns = episode["turns"]
    if not turns or len(turns) > MAX_TURNS:
        raise ValueError("trace must have between one and four sampled turns")
    inputs = outputs = 0
    for index, turn in enumerate(turns):
        sampled, logprobs = list(turn["tokens"]), list(turn["logprobs"])
        _validate_sample(sampled, logprobs, turn["input_tokens"], len(tokens))
        if turn.get("output_tokens", len(sampled)) != len(sampled):
            raise ValueError("trace output_tokens mismatch")
        inputs += len(tokens)
        outputs += len(sampled)
        tokens.extend(sampled)
        mask.extend([True] * len(sampled))
        old_logprobs.extend(logprobs)
        suffix = list(turn["next_suffix_ids"])
        if (index == len(turns) - 1 and suffix) or (index < len(turns) - 1 and not suffix):
            raise ValueError("trace continuation/terminal boundary mismatch")
        tokens.extend(suffix)
        mask.extend([False] * len(suffix))
        old_logprobs.extend([0.0] * len(suffix))
    if episode.get("input_tokens", inputs) != inputs or episode.get("output_tokens", outputs) != outputs:
        raise ValueError("trace aggregate token accounting mismatch")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("trace token IDs must be nonnegative integers")
    sampled_mask = np.asarray(mask[1:], dtype=np.bool_)
    shifted = np.asarray(tokens[1:], dtype=np.int64)
    return {
        "input_ids": np.asarray(tokens[:-1], dtype=np.int64),
        "target_tokens": np.where(sampled_mask, shifted, 0),
        "logprobs": np.asarray(old_logprobs[1:], dtype=np.float32),
        "advantages": np.where(sampled_mask, advantage, 0.0).astype(np.float32),
        "sampled_mask": sampled_mask,
    }


def build_datum(episode: dict, advantage: float) -> trio.Datum:
    arrays = training_arrays(episode, advantage)
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(arrays["input_ids"].tolist()),
        loss_fn_inputs={key: arrays[key] for key in ("target_tokens", "logprobs", "advantages")},
    )
