"""Offline fixed-token tests; never instantiate a remote client or load market data."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from core.environment import Session
from rollout import (
    CHAT_TEMPLATE_KWARGS, MAX_RESPONSE_TOKENS, compact_observation,
    continuation_suffix, initial_prompt, run_episode, training_arrays, build_datum,
)


class FixtureTokenizer:
    """Lossless character fixture with Qwen's EOS/template boundary structure.

    This is not a substitute tokenizer for production. Alignment tests use these
    tiny fixed IDs; a separate test consumes the archived native Qwen token IDs.
    """
    eos_token = "<|im_end|>"
    eos_token_id = 1000

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        result = []
        while text:
            if text.startswith(self.eos_token):
                result.append(self.eos_token_id)
                text = text[len(self.eos_token):]
            else:
                result.append(ord(text[0]) + 1)
                text = text[1:]
        return result

    def decode(self, tokens, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return "".join(self.eos_token if token == self.eos_token_id else chr(token - 1) for token in tokens)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == CHAT_TEMPLATE_KWARGS
        rendered = "".join(
            "<|im_start|>" + message["role"] + "\n" + message["content"] + self.eos_token + "\n"
            for message in messages
        )
        return rendered + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class FixtureFuture:
    def __init__(self, response):
        self.response = response

    def result(self):
        return self.response


class FixedSampler:
    """Replay fixed sampled token/logprob responses, recording exact received prefixes."""
    def __init__(self, sequences, *, input_delta=0, output_delta=0):
        self.sequences = sequences
        self.prompts = []
        self.params = []
        self.input_delta = input_delta
        self.output_delta = output_delta

    def sample(self, *, prompt, num_samples, sampling_params):
        assert num_samples == 1
        ids = list(prompt.to_ints())
        index = len(self.prompts)
        self.prompts.append(ids)
        self.params.append(sampling_params)
        tokens, logprobs = self.sequences[index]
        return FixtureFuture(SimpleNamespace(
            sequences=[SimpleNamespace(tokens=tokens, logprobs=logprobs, text="not used for parsing", stop_reason="stop")],
            input_tokens=len(ids) + self.input_delta,
            output_tokens=len(tokens) + self.output_delta,
        ))


class FixtureTask:
    def __init__(self):
        self.sessions = []
        self.reward_calls = 0

    def session(self):
        def score(_factor):
            return {"net_active": 0.02, "coverage": 1.0, "turnover": 2.0, "valid": True,
                    "errors": [], "periods": [{"date": "2099-01-01", "secret": "not visible"}]}
        session = Session(score, alpha=True)
        session.budget = 3
        self.sessions.append(session)
        return session

    def reward(self, session):
        assert session.done, "judge must not run on an open session"
        self.reward_calls += 1
        return ((0.5, {"net_active": 0.03, "judge_secret": "terminal only"})
                if session.submission is not None else (-1.0, None))


def fixed_sequence(tok, action, eos=1):
    tokens = tok.encode(action, add_special_tokens=False) + [tok.eos_token_id] * eos
    return tokens, [-0.125 - index / 10000 for index in range(len(tokens))]


def fixed_episode():
    # Full positions: prompt(11,12), action(21,99), observation(31,32), final(41,99).
    return {
        "initial_prompt_ids": [11, 12], "input_tokens": 8, "output_tokens": 4,
        "turns": [
            {"input_tokens": 2, "tokens": [21, 99], "logprobs": [-0.1, -0.2], "next_suffix_ids": [31, 32]},
            {"input_tokens": 6, "tokens": [41, 99], "logprobs": [-0.3, -0.4], "next_suffix_ids": []},
        ],
    }


class TrainingAlignmentTests(unittest.TestCase):
    def test_exact_right_shift_and_final_submit_mask(self):
        arrays = training_arrays(fixed_episode(), 2.5)
        np.testing.assert_array_equal(arrays["input_ids"], [11, 12, 21, 99, 31, 32, 41])
        np.testing.assert_array_equal(arrays["target_tokens"], [0, 21, 99, 0, 0, 41, 99])
        np.testing.assert_allclose(arrays["logprobs"], [0, -0.1, -0.2, 0, 0, -0.3, -0.4])
        np.testing.assert_allclose(arrays["advantages"], [0, 2.5, 2.5, 0, 0, 2.5, 2.5])
        np.testing.assert_array_equal(arrays["sampled_mask"], [False, True, True, False, False, True, True])
        datum = build_datum(fixed_episode(), 2.5)
        self.assertEqual(datum.model_input.to_ints(), arrays["input_ids"].tolist())
        for key in ("target_tokens", "logprobs", "advantages"):
            np.testing.assert_allclose(datum.loss_fn_inputs[key].data, arrays[key])

    def test_zero_advantage_does_not_erase_actual_token_mask(self):
        arrays = training_arrays(fixed_episode(), 0.0)
        self.assertEqual(int(arrays["sampled_mask"].sum()), 4)
        self.assertEqual(int(np.count_nonzero(arrays["advantages"])), 0)
        self.assertEqual(arrays["target_tokens"][-1], 99)

    def test_one_token_final_response_is_not_lost(self):
        episode = {"initial_prompt_ids": [1], "turns": [
            {"input_tokens": 1, "tokens": [99], "logprobs": [-0.7], "next_suffix_ids": []}
        ]}
        arrays = training_arrays(episode, -2.0)
        np.testing.assert_array_equal(arrays["input_ids"], [1])
        np.testing.assert_array_equal(arrays["target_tokens"], [99])
        np.testing.assert_allclose(arrays["advantages"], [-2.0])

    def test_archived_native_qwen_tokens_and_old_logprobs(self):
        archive = Path(__file__).resolve().parents[1] / "archive"
        config = json.loads((archive / "config.json").read_text())
        rows = [json.loads(line) for line in (archive / "turns.jsonl").read_text().splitlines()]
        # Splice the first action and real final submit, retaining native raw IDs
        # and logprobs. Recompute prefix lengths because middle turns are omitted.
        first, final = copy.deepcopy(rows[0]), copy.deepcopy(rows[-1])
        prompt = config["initial_prompt_ids"]
        first["input_tokens"] = len(prompt)
        final["input_tokens"] = len(prompt) + len(first["tokens"]) + len(first["next_suffix_ids"])
        final["next_suffix_ids"] = []
        episode = {"initial_prompt_ids": prompt, "turns": [first, final]}
        arrays = training_arrays(episode, 0.75)
        expected = first["tokens"] + final["tokens"]
        np.testing.assert_array_equal(arrays["target_tokens"][arrays["sampled_mask"]], expected)
        np.testing.assert_allclose(arrays["logprobs"][arrays["sampled_mask"]], first["logprobs"] + final["logprobs"])
        self.assertEqual(arrays["target_tokens"][len(prompt) - 1], first["tokens"][0])
        self.assertEqual(arrays["target_tokens"][-1], final["tokens"][-1])
        self.assertTrue(arrays["sampled_mask"][-1])
        self.assertTrue(np.all(arrays["target_tokens"][~arrays["sampled_mask"]] == 0))
        self.assertTrue(np.all(arrays["logprobs"][~arrays["sampled_mask"]] == 0))
        self.assertTrue(np.all(arrays["advantages"][~arrays["sampled_mask"]] == 0))

    def test_reject_misaligned_or_nonfinite_archives(self):
        mutations = [
            lambda e: e["turns"][1].update(input_tokens=7),
            lambda e: e["turns"][0].update(logprobs=[-0.1]),
            lambda e: e["turns"][0].update(logprobs=[-0.1, math.nan]),
            lambda e: e["turns"][-1].update(next_suffix_ids=[50]),
            lambda e: e.update(output_tokens=99),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                episode = fixed_episode()
                mutate(episode)
                with self.assertRaises(ValueError):
                    training_arrays(episode, 1.0)


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.tok = FixtureTokenizer()
        self.task = FixtureTask()

    def run_actions(self, actions):
        sampler = FixedSampler([fixed_sequence(self.tok, action) for action in actions])
        return run_episode(sampler, self.tok, self.task, seed=17), sampler

    def test_three_evaluations_then_model_submit_with_exact_prefixes(self):
        actions = [
            '{"action":"evaluate","expression":"rank(close)"}',
            '{"action":"evaluate","expression":"rank(volume)"}',
            '{"action":"evaluate","expression":"rank(amount)"}',
            '{"action":"submit","id":"E2"}',
        ]
        episode, sampler = self.run_actions(actions)
        self.assertEqual([turn["action"] for turn in episode["turns"]], actions)
        self.assertEqual(episode["attempts"], 3)
        self.assertEqual(episode["submitted_id"], "E2")
        self.assertEqual(episode["reward"], 0.5)
        self.assertEqual(self.task.reward_calls, 1)
        prefix = initial_prompt(self.tok)
        for index, turn in enumerate(episode["turns"]):
            self.assertEqual(sampler.prompts[index], prefix)
            self.assertEqual(sampler.params[index].seed, 17 + index)
            self.assertEqual(sampler.params[index].max_tokens, MAX_RESPONSE_TOKENS)
            self.assertEqual(sampler.params[index].stop, [self.tok.eos_token_id])
            prefix += turn["tokens"] + turn["next_suffix_ids"]
            if index < 3:
                # Sampled EOS stays in the trace; suffix starts AFTER the closure.
                self.assertEqual(turn["tokens"][-1], self.tok.eos_token_id)
                self.assertNotEqual(turn["next_suffix_ids"][0], self.tok.eos_token_id)
        self.assertEqual(episode["turns"][-1]["next_suffix_ids"], [])
        self.assertEqual(episode["turns"][2]["observation"]["phase"], "submit_only")
        self.assertEqual(episode["input_tokens"], sum(map(len, sampler.prompts)))
        self.assertEqual(episode["output_tokens"], sum(len(t["tokens"]) for t in episode["turns"]))
        arrays = training_arrays(episode, 1.0)
        self.assertEqual(int(arrays["sampled_mask"].sum()), episode["output_tokens"])
        self.assertTrue(np.all(arrays["advantages"][arrays["sampled_mask"]] == 1.0))
        rendered_inputs = "".join(self.tok.decode(p) for p in sampler.prompts)
        self.assertNotIn("2099-01-01", rendered_inputs)
        self.assertNotIn("judge_secret", rendered_inputs)
        self.assertNotIn("periods", rendered_inputs)

    def test_early_submit_is_sampled_not_a_local_selector(self):
        episode, _ = self.run_actions([
            '{"action":"evaluate","expression":"rank(close)"}', '{"action":"submit","id":"E1"}'
        ])
        self.assertEqual(len(episode["turns"]), 2)
        self.assertEqual(episode["submitted_id"], "E1")

    def test_invalid_actions_are_not_salvaged_and_terminate_without_submission(self):
        actions = [
            '```json\n{"action":"evaluate","expression":"rank(close)"}\n```',
            '{"action":"evaluate","expression":"rank(close)","expression":"rank(volume)"}',
            '{"action":"submit","id":"invented"}',
        ]
        episode, _ = self.run_actions(actions)
        self.assertEqual(len(episode["turns"]), 3)
        self.assertEqual([row["action"] for row in self.task.sessions[0].trace], actions)
        self.assertEqual(episode["turns"][-1]["observation"]["status"], "no_valid_candidate")
        self.assertEqual(episode["reward"], -1.0)
        self.assertIsNone(episode["judge"])
        self.assertIsNone(episode["submitted_id"])
        self.assertEqual(int(training_arrays(episode, -1.0)["sampled_mask"].sum()), episode["output_tokens"])

    def test_invalid_final_turn_is_not_replaced_with_best_candidate(self):
        episode, _ = self.run_actions([
            '{"action":"evaluate","expression":"rank(close)"}',
            '{"action":"evaluate","expression":"rank(volume)"}',
            '{"action":"evaluate","expression":"rank(amount)"}',
            '{"action":"evaluate","expression":"close"}',
        ])
        self.assertEqual(len(episode["turns"]), 4)
        self.assertEqual(episode["turns"][-1]["observation"]["status"], "invalid_final_action")
        self.assertEqual(episode["reward"], -1.0)
        self.assertIsNone(episode["submitted_id"])
        arrays = training_arrays(episode, -0.5)
        self.assertEqual(arrays["advantages"][-1], -0.5)
        self.assertTrue(arrays["sampled_mask"][-1])

    def test_duplicate_eos_is_preserved_and_not_silently_salvaged(self):
        action = '{"action":"evaluate","expression":"rank(close)"}'
        sampler = FixedSampler([fixed_sequence(self.tok, action, eos=2)] * 3)
        episode = run_episode(sampler, self.tok, self.task, seed=0)
        for turn in episode["turns"]:
            self.assertEqual(turn["tokens"][-2:], [self.tok.eos_token_id] * 2)
            self.assertEqual(turn["action"], action + self.tok.eos_token)
            self.assertEqual(turn["observation"]["error"], "invalid_action")
        self.assertEqual(episode["reward"], -1.0)
        self.assertEqual(int(training_arrays(episode, 1.0)["sampled_mask"].sum()), episode["output_tokens"])

    def test_missing_sampled_eos_gets_one_masked_template_closure(self):
        action = '{"action":"evaluate","expression":"rank(close)"}'
        sampler = FixedSampler([
            fixed_sequence(self.tok, action, eos=0),
            fixed_sequence(self.tok, '{"action":"submit","id":"E1"}'),
        ])
        episode = run_episode(sampler, self.tok, self.task, seed=0)
        first = episode["turns"][0]
        self.assertFalse(first["ended_with_eos"])
        self.assertEqual(first["next_suffix_ids"][0], self.tok.eos_token_id)
        arrays = training_arrays(episode, 1.0)
        closure_target_position = first["input_tokens"] + len(first["tokens"]) - 1
        self.assertFalse(arrays["sampled_mask"][closure_target_position])
        self.assertEqual(arrays["target_tokens"][closure_target_position], 0)

    def test_suffix_has_exactly_one_eos_boundary_when_joined(self):
        observation = {"done": False, "remaining_evaluations": 2}
        without_eos = continuation_suffix(self.tok, observation, ended=False)
        with_eos = continuation_suffix(self.tok, observation, ended=True)
        self.assertEqual(without_eos, [self.tok.eos_token_id] + with_eos)

    def test_each_episode_uses_a_fresh_environment(self):
        actions = ['{"action":"evaluate","expression":"rank(close)"}', '{"action":"submit","id":"E1"}']
        self.run_actions(actions)
        self.run_actions(actions)
        self.assertEqual(len(self.task.sessions), 2)
        self.assertIsNot(self.task.sessions[0], self.task.sessions[1])
        self.assertEqual(self.task.reward_calls, 2)

    def test_response_accounting_and_budget_errors_stop_before_environment_step(self):
        valid = fixed_sequence(self.tok, '{"action":"evaluate","expression":"rank(close)"}')
        cases = [
            FixedSampler([valid], input_delta=1),
            FixedSampler([valid], output_delta=1),
            FixedSampler([([], [])]),
            FixedSampler([([42] * (MAX_RESPONSE_TOKENS + 1), [-0.1] * (MAX_RESPONSE_TOKENS + 1))]),
            FixedSampler([([42], [math.nan])]),
        ]
        for sampler in cases:
            with self.subTest(sampler=sampler):
                task = FixtureTask()
                with self.assertRaises(ValueError):
                    run_episode(sampler, self.tok, task, seed=0)
                self.assertEqual(task.sessions[0].trace, [])
                self.assertEqual(task.reward_calls, 0)

    def test_compact_observation_excludes_judge_dates_and_period_payloads(self):
        result = compact_observation({
            "done": False, "remaining_evaluations": 1, "id": "E2", "judge": {"net_active": 99},
            "date": "2099-01-01", "hint": "2099-01-01", "feedback": {
                "net_active": 0.02, "coverage": 1.0, "turnover": 2.0, "valid": True, "errors": [],
                "periods": [{"date": "2099-01-01"}], "judge": {"net_active": 99},
            }, "eligible": [{"id": "E2", "feedback_net_active": 0.02, "expression": "close", "judge": 99}],
        })
        self.assertNotIn("2099", json.dumps(result))
        self.assertNotIn("judge", json.dumps(result))
        self.assertNotIn("periods", json.dumps(result))
        self.assertEqual(result["eligible"], [{"id": "E2", "feedback_net_active": 0.02}])


if __name__ == "__main__":
    unittest.main()
