"""OpenRouter Decisions, Chat Completions, and Embeddings API clients with USD cost accounting."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .base import (
    ChoiceResult,
    ChoiceSpec,
    DecisionProvider,
    DecisionResult,
    NoulResult,
    NoulSpec,
    QuestionSpec,
)

_MAX_QUESTIONS_PER_BATCH = 900
_OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
_OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
_OPENROUTER_EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_SAFE_DOTENV_KEYS = frozenset(
    {
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "TYPESAFE_API_KEY",
    }
)

_THREAD_LOCAL = threading.local()
_CLIENT_CACHE_LOCK = threading.Lock()
_DECISION_PROVIDER_CACHE: dict[tuple[str, str], OpenRouterDecisionsProvider] = {}
_CHAT_CLIENT_CACHE: dict[str, OpenRouterChatClient] = {}


def get_thread_cost_usd() -> float:
    """Return cumulative OpenRouter Decisions USD cost accrued on the current thread."""
    return float(getattr(_THREAD_LOCAL, "cost_usd", 0.0))


def get_thread_embed_cost_usd() -> float:
    """Return cumulative OpenRouter Embeddings USD cost accrued on the current thread."""
    return float(getattr(_THREAD_LOCAL, "embed_cost_usd", 0.0))


def get_thread_input_tokens() -> int:
    """Return cumulative OpenRouter Decisions input tokens billed on the current thread."""
    return int(getattr(_THREAD_LOCAL, "input_tokens", 0))


def _post_json_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int,
    label: str,
    max_backoff: float = 25.0,
    log_retries: bool = True,
) -> tuple[dict[str, Any], float]:
    """POST JSON payload with exponential backoff on transient HTTP/network failures."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in _RETRYABLE_STATUS_CODES:
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}: {resp.text[:220]}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"{label} error: {str(data['error'])[:200]}")
            return data, (time.perf_counter() - t0) * 1000.0
        except httpx.HTTPStatusError as err:
            if (
                err.response is not None
                and 400 <= err.response.status_code < 500
                and err.response.status_code != 429
            ):
                raise
            last_err = err
        except Exception as err:  # noqa: BLE001
            last_err = err

        wait_s = min(max_backoff, 1.5 * (2**attempt))
        if isinstance(last_err, httpx.HTTPStatusError) and last_err.response is not None:
            ra = last_err.response.headers.get("retry-after")
            if ra:
                try:
                    wait_s = min(max(max_backoff, 60.0), max(0.0, float(ra)))
                except ValueError:
                    pass
        if log_retries:
            print(
                f"[{label}] attempt {attempt + 1}/{max_retries} failed "
                f"({type(last_err).__name__}: {str(last_err)[:140]}), retrying in {wait_s:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
        if attempt + 1 < max_retries:
            time.sleep(wait_s)
    raise RuntimeError(f"{label} failed after {max_retries} attempts") from last_err


_COMPACT_16K_32K_TOKENS = (
    "clef-flash", "elephant-1", "joey-1", "mammoth-1", "kev-4b",
    "prism", "microsoft-decision", "lingdt", "sage2", "decisions-fast", "d1-ultra",
)
_COMPACT_65K_TOKENS = ("clef", "d1.2", "d1.3", "reflex", "clairic", "groundhog", "nemotron")


class OpenRouterDecisionsProvider(DecisionProvider):
    """Thread-safe System-1 decision provider backed by OpenRouter `/api/v1/decisions`."""

    def __init__(
        self,
        model: str = "google/gemini-decision-2",
        api_key: str | None = None,
        timeout_seconds: float = 45.0,
        max_retries: int = 5,
        base_url: str = _OPENROUTER_DECISIONS_URL,
        context_length: int | None = None,
    ) -> None:
        resolved_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not resolved_key:
            raise ValueError("OpenRouterDecisionsProvider requires OPENROUTER_API_KEY to be set.")
        self.model = model
        self.name = f"openrouter:{model}"
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        low = model.lower()
        if context_length is not None:
            ctx_tier = "small" if context_length <= 32_768 else ("medium" if context_length <= 65_536 else "large")
        elif any(tok in low for tok in _COMPACT_16K_32K_TOKENS):
            ctx_tier = "small"
        elif any(tok in low for tok in _COMPACT_65K_TOKENS):
            ctx_tier = "medium"
        else:
            ctx_tier = "large"

        if ctx_tier == "small":
            self.max_questions_per_batch = 60
            self.max_batch_events = 20
            self.max_batch_tokens = 10_000
            self.max_dir_items = 32
            self.max_dir_tokens = 12_500
        elif ctx_tier == "medium":
            self.max_questions_per_batch = 180
            self.max_batch_events = 45
            self.max_batch_tokens = 24_000
            self.max_dir_items = 64
            self.max_dir_tokens = 28_000
        else:
            self.max_questions_per_batch = _MAX_QUESTIONS_PER_BATCH
            self.max_batch_events = 90
            self.max_batch_tokens = 55_000
            self.max_dir_items = 120
            self.max_dir_tokens = 55_000
        self._headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/filipnikolich/kernellm",
            "X-Title": "KerneLLM",
        }
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds, connect=15.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        self._lock = threading.Lock()
        self.total_calls = 0
        self.total_questions = 0
        self.total_input_tokens = 0
        self.total_cost_usd = 0.0
        self.total_latency_ms = 0.0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenRouterDecisionsProvider:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def snapshot_stats(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "calls": self.total_calls,
                "questions": self.total_questions,
                "input_tokens": self.total_input_tokens,
                "cost_usd": self.total_cost_usd,
                "latency_ms": self.total_latency_ms,
            }

    def evaluate(
        self,
        shared_input: str,
        questions: dict[str, QuestionSpec],
    ) -> dict[str, DecisionResult]:
        if not questions:
            return {}
        items = list(questions.items())
        results: dict[str, DecisionResult] = {}
        for start in range(0, len(items), self.max_questions_per_batch):
            self._eval_batch(shared_input, items[start : start + self.max_questions_per_batch], results)
        return results

    def _eval_batch(
        self,
        shared_input: str,
        batch_items: list[tuple[str, QuestionSpec]],
        results: dict[str, DecisionResult],
    ) -> None:
        payload = {
            "model": self.model,
            "state": shared_input,
            "questions": {qid: self._encode_question(spec) for qid, spec in batch_items},
        }
        try:
            data, dt_ms = _post_json_with_retry(
                self._client,
                self.base_url,
                headers=self._headers,
                payload=payload,
                max_retries=self.max_retries,
                label="openrouter-decisions",
                max_backoff=20.0,
            )
        except httpx.HTTPStatusError as err:
            if err.response is not None and err.response.status_code in {413, 422} and len(batch_items) > 1:
                mid = len(batch_items) // 2
                self._eval_batch(shared_input, batch_items[:mid], results)
                self._eval_batch(shared_input, batch_items[mid:], results)
                return
            raise

        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        cost = float(usage.get("cost") or 0.0)
        _THREAD_LOCAL.cost_usd = get_thread_cost_usd() + cost
        _THREAD_LOCAL.input_tokens = get_thread_input_tokens() + in_tok
        with self._lock:
            self.total_calls += 1
            self.total_questions += len(batch_items)
            self.total_input_tokens += in_tok
            self.total_cost_usd += cost
            self.total_latency_ms += dt_ms

        answers = data.get("answers") or {}
        for qid, spec in batch_items:
            raw = answers.get(qid)
            if raw is None:
                raise RuntimeError(f"OpenRouter Decisions response missing answer for '{qid}'")
            results[qid] = self._decode_answer(spec, raw)

    @staticmethod
    def _encode_question(spec: QuestionSpec) -> dict[str, Any]:
        if isinstance(spec, NoulSpec):
            q: dict[str, Any] = {"type": "noul", "instructions": spec.instructions}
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
    def _decode_answer(spec: QuestionSpec, raw: dict[str, Any]) -> DecisionResult:
        def _clamp(v: float) -> float:
            if not math.isfinite(v):
                return 0.0
            return max(0.0, min(1.0, v))

        if isinstance(spec, NoulSpec):
            if "noul" not in raw:
                raise RuntimeError(f"Malformed NoulSpec answer missing 'noul' key: {raw!r}")
            prob = _clamp(float(raw["noul"]))
            conf = _clamp(float(raw.get("confidence", max(prob, 1.0 - prob))))
            return NoulResult(probability=prob, confidence=conf)
        if isinstance(spec, ChoiceSpec):
            if "choice" not in raw:
                raise RuntimeError(f"Malformed ChoiceSpec answer missing 'choice' key: {raw!r}")
            choice = str(raw["choice"])
            probs = {str(k): _clamp(float(v)) for k, v in (raw.get("probabilities") or {}).items()}
            conf = _clamp(float(raw.get("confidence", probs.get(choice, 1.0))))
            return ChoiceResult(choice=choice, probabilities=probs, confidence=conf)
        raise TypeError(f"Unsupported question spec: {type(spec)}")


def autoload_dotenv(workspace: Path | None = None) -> None:
    """Load allowlisted API keys from workspace, cwd, or enclosing project `.env` if unset."""
    candidates: list[Path] = []
    if workspace is not None:
        candidates.append(Path(workspace).expanduser().resolve() / ".env")
    cwd = Path.cwd()
    candidates.append(cwd / ".env")
    for parent in cwd.parents:
        candidates.append(parent / ".env")
        if (parent / ".git").exists() or (parent / "pyproject.toml").is_file():
            break

    seen: set[Path] = set()
    for p in candidates:
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in {"'", '"'}:
                v = v[1:-1]
            else:
                v = v.split("#", 1)[0].strip()
            if k in _SAFE_DOTENV_KEYS and k not in os.environ:
                os.environ[k] = v


def resolve_openrouter_api_key(workspace: Path | None = None) -> str | None:
    """Return `OPENROUTER_API_KEY` from env or auto-loaded `.env`, respecting explicit empty env."""
    if "OPENROUTER_API_KEY" in os.environ:
        val = os.environ["OPENROUTER_API_KEY"].strip()
        return val or None
    autoload_dotenv(workspace=workspace)
    val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    return val or None


def get_openrouter_clients(
    decision_model: str = "google/gemini-decision-2",
    api_key: str | None = None,
) -> tuple[OpenRouterDecisionsProvider, OpenRouterChatClient]:
    """Return process-wide thread-safe OpenRouter Decisions + Chat/Embed clients with keepalive reuse."""
    resolved_key = (api_key or resolve_openrouter_api_key() or "").strip()
    if not resolved_key:
        raise ValueError("OPENROUTER_API_KEY is required.")
    with _CLIENT_CACHE_LOCK:
        dkey = (decision_model, resolved_key)
        provider = _DECISION_PROVIDER_CACHE.get(dkey)
        if provider is None:
            provider = OpenRouterDecisionsProvider(model=decision_model, api_key=resolved_key)
            _DECISION_PROVIDER_CACHE[dkey] = provider
        chat_client = _CHAT_CLIENT_CACHE.get(resolved_key)
        if chat_client is None:
            chat_client = OpenRouterChatClient(api_key=resolved_key, timeout_seconds=60.0)
            _CHAT_CLIENT_CACHE[resolved_key] = chat_client
        return provider, chat_client


def close_cached_openrouter_clients() -> None:
    """Close and clear any cached OpenRouter HTTP clients."""
    with _CLIENT_CACHE_LOCK:
        for p in _DECISION_PROVIDER_CACHE.values():
            try:
                p.close()
            except Exception:  # noqa: BLE001
                pass
        _DECISION_PROVIDER_CACHE.clear()
        for c in _CHAT_CLIENT_CACHE.values():
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        _CHAT_CLIENT_CACHE.clear()


class OpenRouterChatClient:
    """Thread-safe OpenRouter Chat Completions and Embeddings client with exact USD cost tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 5,
    ) -> None:
        resolved_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not resolved_key:
            raise ValueError("OPENROUTER_API_KEY is required.")
        self._headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/filipnikolich/kernellm",
            "X-Title": "KerneLLM",
        }
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds, connect=15.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        self.max_retries = max_retries

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenRouterChatClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[dict[str, Any], float, int, int]:
        """Returns `(message_dict, cost_usd, prompt_tokens, completion_tokens)`."""
        payload: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        data, _dt = _post_json_with_retry(
            self._client,
            _OPENROUTER_CHAT_URL,
            headers=self._headers,
            payload=payload,
            max_retries=self.max_retries,
            label=f"openrouter-chat:{model}",
        )
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices from {model}: {str(data)[:200]}")
        msg = dict(choices[0].get("message") or {})
        msg["_finish_reason"] = choices[0].get("finish_reason")
        usage = data.get("usage") or {}
        return (
            msg,
            float(usage.get("cost") or 0.0),
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )

    def embed(
        self,
        texts: list[str],
        *,
        model: str = "openai/text-embedding-3-small",
    ) -> tuple[list[list[float]], float, int]:
        """Returns `(vectors, cost_usd, prompt_tokens)` via OpenRouter Embeddings API."""
        if not texts:
            return [], 0.0, 0
        data, _dt = _post_json_with_retry(
            self._client,
            _OPENROUTER_EMBED_URL,
            headers=self._headers,
            payload={"model": model, "input": texts},
            max_retries=self.max_retries,
            label=f"openrouter-embed:{model}",
            log_retries=False,
        )
        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        vecs = [list(map(float, it["embedding"])) for it in items]
        if len(vecs) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vecs)}")
        usage = data.get("usage") or {}
        cost = float(usage.get("cost") or 0.0)
        ptok = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        _THREAD_LOCAL.embed_cost_usd = get_thread_embed_cost_usd() + cost
        return vecs, cost, ptok
