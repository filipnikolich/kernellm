"""TypeSafe AI Jev Decision Model provider."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from .base import (
    ChoiceResult,
    ChoiceSpec,
    DecisionProvider,
    DecisionResult,
    NoulResult,
    NoulSpec,
    QuestionSpec,
)

_DEFAULT_API = "https://api.typesafe.ai/v1/systemone"


class JevProvider(DecisionProvider):
    """System-1 decision provider backed by TypeSafe AI Jev."""

    def __init__(
        self,
        model: str = "jev-1.13.0",
        api_key: str | None = None,
        api_url: str = _DEFAULT_API,
        timeout_seconds: float = 60.0,
    ) -> None:
        resolved_key = api_key or os.environ.get("TYPESAFE_API_KEY")
        if not resolved_key:
            raise ValueError("JevProvider requires TYPESAFE_API_KEY to be set.")
        self.model = model
        self.api_key = resolved_key
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds
        self.name = f"jev:{model}"
        self.total_calls = 0
        self.total_questions = 0
        self.total_latency_ms = 0.0

    def evaluate(
        self,
        shared_input: str,
        questions: dict[str, QuestionSpec],
    ) -> dict[str, DecisionResult]:
        if not questions:
            return {}

        payload = {
            "model": self.model,
            "state": {"context": shared_input},
            "questions": {qid: self._encode_question(spec) for qid, spec in questions.items()},
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        t0 = time.perf_counter()
        raw_resp: dict[str, Any] | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw_resp = json.load(resp)
                break
            except urllib.error.HTTPError as err:
                if err.code in (429, 529) and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise RuntimeError(f"Jev API returned HTTP {err.code}") from err
        if raw_resp is None:
            raise RuntimeError("Jev API did not return a response")

        self.total_calls += 1
        self.total_questions += len(questions)
        self.total_latency_ms += (time.perf_counter() - t0) * 1000.0

        answers = raw_resp.get("answers", {})
        results: dict[str, DecisionResult] = {}
        for qid, spec in questions.items():
            ans = answers.get(qid)
            if not isinstance(ans, dict):
                raise RuntimeError(f"Jev response missing answer for '{qid}'")
            if isinstance(spec, NoulSpec):
                prob = float(ans["noul"])
                conf = float(ans.get("confidence", max(prob, 1.0 - prob)))
                results[qid] = NoulResult(probability=prob, confidence=conf)
            elif isinstance(spec, ChoiceSpec):
                choice = str(ans["choice"])
                probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
                conf = float(ans.get("confidence", probs.get(choice, 1.0)))
                results[qid] = ChoiceResult(choice=choice, probabilities=probs, confidence=conf)
        return results

    @staticmethod
    def _encode_question(spec: QuestionSpec) -> dict[str, Any]:
        if isinstance(spec, NoulSpec):
            q: dict[str, Any] = {
                "type": "noul",
                "instructions": {"question": spec.instructions},
            }
            if spec.true_criteria or spec.false_criteria:
                q["criteria"] = {
                    "true": spec.true_criteria or "True",
                    "false": spec.false_criteria or "False",
                }
            return q
        if isinstance(spec, ChoiceSpec):
            return {
                "type": "choice",
                "instructions": {"question": spec.instructions},
                "criteria": dict(spec.criteria),
            }
        raise TypeError(f"Unsupported question spec: {type(spec)}")
