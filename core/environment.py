"""A six-probe feedback tool. The held-out scorer is never passed to this class."""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

from .factors import CompiledFactor, FactorError, RankSignatureError, compile_factor


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


class Session:
    budget = 6
    protocol = "v2.2"

    def __init__(self, feedback: Callable[[CompiledFactor], dict], *, chinese: bool = False, alpha: bool = False):
        self.alpha = alpha
        self.chinese = chinese
        self._feedback = feedback
        self.attempts = 0
        self.done = False
        self.submission: CompiledFactor | None = None
        self.trace: list[dict] = []
        self._seen: set[str] = set()
        self._eligible: dict[str, tuple[CompiledFactor, str, float]] = {}
        self.submitted_id: str | None = None

    def outcome(self, judge: dict | None) -> dict:
        if not self.done:
            raise RuntimeError("session still open")
        status = self.trace[-1]["observation"]["status"]
        if self.submitted_id is not None:
            status = "submitted_scored" if judge and judge["net_active"] is not None else "submitted_unscorable"
        return {"submission_protocol": self.protocol, "status": status, "submitted_id": self.submitted_id,
                "submitted_expression": self._eligible[self.submitted_id][1] if self.submitted_id else None,
                "valid_submission": self.submitted_id is not None, "judge": judge}

    def step(self, raw: str) -> dict[str, Any]:
        """At exhaustion there is exactly one final, submit-only turn."""
        if self.done:
            raise RuntimeError("session closed")
        final = self.attempts == self.budget
        hint = "Send one JSON object, no prose, duplicate keys, or tool response."
        try:
            if len(raw) > 8192:
                raise ValueError
            action = json.loads(raw, object_pairs_hook=_unique_object)
            if not isinstance(action, dict):
                raise ValueError
            kind = action.get("action")
            field = "id" if kind == "submit" else "expression"
            if kind in ("evaluate", "submit"):
                expected = {"action", field}
                extras = sorted(action.keys() - expected)
                hint = f"{kind} accepts only action and {field}, both strings."
                if extras:
                    hint += " Unexpected field(s): " + ", ".join(k[:40] for k in extras[:4]) + "."
            else:
                hint = "action must be evaluate or submit."
            if kind not in ("evaluate", "submit") or set(action) != {"action", field} or not isinstance(action[field], str):
                raise ValueError
            expr = action[field]
        except (ValueError, RecursionError):
            kind, expr = "invalid", ""

        if final and kind != "submit":
            reply = {"error": "submit_only", "hint": "Only action=submit with an issued id is allowed."}
        elif kind == "invalid":
            reply = {"error": "invalid_action", "hint": hint}
        elif kind == "submit":
            if expr not in self._eligible:
                reply = {"error": "unknown_candidate", "eligible_ids": list(self._eligible),
                         "hint": "Use an issued ID, not a formula or invented name. If none, evaluate first."}
            else:
                self.submitted_id, self.submission = expr, self._eligible[expr][0]
                reply = {"submitted": expr}
        else:
            try:
                factor = compile_factor(expr, chinese=self.chinese, alpha=self.alpha)
                if factor.key in self._seen:
                    reply = {"error": "duplicate"}
                else:
                    self._seen.add(factor.key)
                    score = self._feedback(factor)
                    reply = {"feedback": score}
                    value = score["net_active"]
                    if value is not None and math.isfinite(value):
                        candidate = f"E{self.attempts + 1}"
                        self._eligible[candidate] = (factor, expr, value)
                        reply["id"] = candidate
            except RankSignatureError as exc:
                reply = {"error": "invalid_factor", "code": "rank_signature", "hint": str(exc)}
            except FactorError:
                reply = {"error": "invalid_factor"}

        if not final and self.submission is None:
            self.attempts += 1
        remaining = self.budget - self.attempts
        self.done = final or self.submission is not None or (remaining == 0 and not self._eligible)
        reply.update(remaining_evaluations=remaining, done=self.done)
        if self.done:
            reply["status"] = "submitted" if self.submission else ("invalid_final_action" if final else "no_valid_candidate")
        elif remaining == 0:
            reply.update(phase="submit_only", eligible=[
                {"id": key, "expression": expression, "feedback_net_active": value}
                for key, (_, expression, value) in self._eligible.items()],
                instruction="Evaluation is closed. Submit one listed ID. Output one JSON object only.",
                submit_format={"action": "submit", "id": "<candidate ID>"})
        self.trace.append({"action": raw, "attempts": self.attempts, "observation": reply})
        return reply
