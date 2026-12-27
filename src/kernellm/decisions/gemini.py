"""Google Gemini Decisions API provider (`gemini-decision-2` / `gemini-decision-1`)."""

from __future__ import annotations

import os
import sys
import time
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

# Gemini Decisions API evaluates up to 1,000 independent questions per single prefill pass.
_MAX_QUESTIONS_PER_BATCH = 900


class GeminiDecisionsProvider(DecisionProvider):
    """System-1 decision provider backed by Google's Gemini Decisions API (`v1beta`)."""

    def __init__(
        self,
        model: str = "gemini-decision-2",
        api_key: str | None = None,
        timeout_seconds: float = 25.0,
        max_retries: int = 3,
        min_interval_seconds: float = 0.0,
    ) -> None:
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GeminiDecisionsProvider requires GEMINI_API_KEY (or GOOGLE_API_KEY) to be set."
            )
        self.model = model
        self.name = f"gemini:{model}"
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.min_interval_seconds = min_interval_seconds
        self._last_call_ts = 0.0
        try:
            from google import genai
        except ImportError as err:
            raise RuntimeError(
                "GeminiDecisionsProvider requires `google-genai`. "
                "Install it with: pip install kernellm[gemini]"
            ) from err
        self.client = genai.Client(
            api_key=resolved_key,
            http_options={"api_version": "v1beta"},
        )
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

        items = list(questions.items())
        results: dict[str, DecisionResult] = {}

        for start in range(0, len(items), _MAX_QUESTIONS_PER_BATCH):
            batch = dict(items[start : start + _MAX_QUESTIONS_PER_BATCH])
            payload_questions = {qid: self._encode_question(spec) for qid, spec in batch.items()}

            response = None
            last_err: Exception | None = None
            for attempt in range(self.max_retries):
                if self.min_interval_seconds > 0 and self._last_call_ts > 0:
                    elapsed = time.perf_counter() - self._last_call_ts
                    if elapsed < self.min_interval_seconds:
                        time.sleep(self.min_interval_seconds - elapsed)
                t0 = time.perf_counter()
                self._last_call_ts = t0
                try:
                    response = self.client.decisions.create(
                        model=self.model,
                        input=shared_input,
                        questions=payload_questions,
                        timeout=self.timeout_seconds,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.total_calls += 1
                    self.total_questions += len(batch)
                    self.total_latency_ms += dt_ms
                    break
                except Exception as err:  # noqa: BLE001
                    last_err = err
                    wait_s = min(12.0, 1.5 * (2**attempt))
                    print(
                        f"[gemini-decisions] attempt {attempt + 1}/{self.max_retries} failed "
                        f"({type(err).__name__}: {str(err)[:120]}), retrying in {wait_s:.1f}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    if attempt + 1 < self.max_retries:
                        time.sleep(wait_s)
            if response is None:
                raise RuntimeError(f"Gemini Decisions failed after {self.max_retries} attempts") from last_err

            answers = response.answers or {}
            for qid, spec in batch.items():
                raw = answers.get(qid)
                if raw is None:
                    raise RuntimeError(f"Gemini Decisions response missing answer for '{qid}'")
                results[qid] = self._decode_answer(spec, raw)

        return results

    @staticmethod
    def _encode_question(spec: QuestionSpec) -> dict[str, Any]:
        if isinstance(spec, NoulSpec):
            q: dict[str, Any] = {
                "type": "noul",
                "instructions": spec.instructions,
            }
            if spec.true_criteria or spec.false_criteria:
                crit: dict[str, str] = {}
                if spec.true_criteria:
                    crit["true_description"] = spec.true_criteria
                if spec.false_criteria:
                    crit["false_description"] = spec.false_criteria
                q["criteria"] = crit
            return q
        if isinstance(spec, ChoiceSpec):
            return {
                "type": "choice",
                "instructions": spec.instructions,
                "criteria": dict(spec.criteria),
            }
        raise TypeError(f"Unsupported question spec: {type(spec)}")

    @staticmethod
    def _decode_answer(spec: QuestionSpec, raw: Any) -> DecisionResult:
        if isinstance(spec, NoulSpec):
            prob = float(raw.noul)
            conf = float(getattr(raw, "confidence", max(prob, 1.0 - prob)))
            return NoulResult(probability=prob, confidence=conf)
        if isinstance(spec, ChoiceSpec):
            choice = str(raw.choice)
            probs = {str(k): float(v) for k, v in (getattr(raw, "probabilities", None) or {}).items()}
            conf = float(getattr(raw, "confidence", probs.get(choice, 1.0)))
            return ChoiceResult(choice=choice, probabilities=probs, confidence=conf)
        raise TypeError(f"Unsupported question spec: {type(spec)}")
