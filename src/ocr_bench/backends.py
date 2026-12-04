"""Judge backends — API-based (HF Inference Providers, OpenAI-compatible)."""

from __future__ import annotations

import abc
import hashlib
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest
from typing import Any
from urllib.parse import urlsplit

import stamina
import structlog
from huggingface_hub import InferenceClient
from openai import APIConnectionError, OpenAI

from ocr_bench.elo import VALID_WINNERS
from ocr_bench.judge import JUDGE_SCHEMA, Comparison, parse_judge_output

logger = structlog.get_logger()

# Number of attempts for a transient judge call (connection/timeout/429/5xx).
_RETRY_ATTEMPTS = 5

# Per-request HTTP timeout (seconds). Applied to both InferenceClient and OpenAI
# clients; stamina's wall-clock timeout is disabled so a slow VLM call isn't
# denied retries after stamina's 45s default.
DEFAULT_TIMEOUT: float = 120.0

# Transport-level failures worth retrying — no HTTP status (connection reset,
# DNS failure, read timeout, server hang-up mid-response). `APIConnectionError`
# also covers the openai client's `APITimeoutError` (a subclass). HTTP errors are
# handled by status code below.
_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (APIConnectionError,)
try:  # requests is always present via huggingface_hub; guard defensively
    from requests.exceptions import ConnectionError as _ReqConnectionError
    from requests.exceptions import Timeout as _ReqTimeout

    _TRANSPORT_ERRORS += (_ReqConnectionError, _ReqTimeout)
except Exception:  # pragma: no cover
    pass
try:  # httpx backs huggingface_hub's InferenceClient — the default judge path.
    # Providers (e.g. Novita) disconnect on long runs, raising httpx
    # TransportError subclasses (RemoteProtocolError, ConnectError, timeouts).
    from httpx import TransportError as _HttpxTransportError

    _TRANSPORT_ERRORS += (_HttpxTransportError,)
except Exception:  # pragma: no cover
    pass


# HTTP status codes that guarantee every comparison on this backend will fail
# (bad/expired credentials, exhausted provider credits, or nonexistent
# model/endpoint). Per-page errors such as 400 (context length), 413 (image too
# large), or 422 (content filter) fail only that comparison so the run does not
# lose un-checkpointed progress.
_FATAL_HTTP_STATUSES = frozenset({401, 402, 403, 404})


class FatalJudgeError(RuntimeError):
    """Raised on non-retryable judge configuration/billing/auth errors (401/402/403/404).

    Bad/expired tokens (401/403), exhausted credits (402), or unknown
    models/endpoints (404) will fail on every comparison, so the run aborts
    immediately instead of burning retries or publishing an empty board.
    """


def _http_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _is_retryable(exc: Exception) -> bool:
    """Retry only *transient* judge failures.

    Retries connection/timeout errors and HTTP 408 (request timeout), 429
    (rate limit), or 5xx (server) responses. Auth/billing/missing-model errors
    (401/402/403/404) and per-request client errors (400/413/422) are NOT retried.
    """
    status = _http_status(exc)
    if status is not None:
        return status in (408, 429) or status >= 500
    return isinstance(exc, _TRANSPORT_ERRORS)


def _is_fatal(exc: BaseException) -> bool:
    """True for run-wide non-retryable API errors (401/403 auth, 402 billing, 404 not found)."""
    if isinstance(exc, FatalJudgeError):
        return True
    return _http_status(exc) in _FATAL_HTTP_STATUSES


def _extract_content(response: Any) -> str:
    """Safely extract stripped text content from a chat-completion response."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    return content.strip() if isinstance(content, str) else ""


class JudgeBackend(abc.ABC):
    """Base class for judge backends."""

    name: str
    concurrency: int = 1

    @abc.abstractmethod
    def _call_single(self, comp: Comparison) -> dict[str, str]:
        """Run the judge on a single comparison."""

    def judge(self, comparisons: list[Comparison]) -> list[dict[str, str]]:
        """Run the judge on a list of comparisons (concurrently if supported).

        Returns a list of parsed results (one per comparison). Each result is a
        dict with ``winner`` and ``reason`` keys, or an empty dict on transient,
        per-comparison request (e.g. 400/413/422), or parse failure. Raises
        :class:`FatalJudgeError` immediately on run-wide auth/billing/endpoint
        errors (401/402/403/404).
        """
        if self.concurrency <= 1 or len(comparisons) <= 1:
            results = []
            for i, comp in enumerate(comparisons):
                try:
                    results.append(self._call_single(comp))
                except Exception as exc:
                    if _is_fatal(exc):
                        if isinstance(exc, FatalJudgeError):
                            raise
                        raise FatalJudgeError(f"{self.name}: {exc}") from exc
                    logger.warning(
                        "judge_call_failed",
                        idx=i,
                        status=_http_status(exc),
                        error=str(exc),
                    )
                    results.append({})
            return results

        # Concurrent execution preserving order; cancel remaining futures on fatal errors.
        results: list[dict[str, str]] = [{}] * len(comparisons)
        pool = ThreadPoolExecutor(max_workers=self.concurrency)
        try:
            future_to_idx = {
                pool.submit(self._call_single, comp): i for i, comp in enumerate(comparisons)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    if _is_fatal(exc):
                        for pending in future_to_idx:
                            pending.cancel()
                        if isinstance(exc, FatalJudgeError):
                            raise
                        raise FatalJudgeError(f"{self.name}: {exc}") from exc
                    logger.warning(
                        "judge_call_failed",
                        idx=idx,
                        status=_http_status(exc),
                        error=str(exc),
                    )
                    results[idx] = {}
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return results


# The verdict JSON needs only ~154 tokens, but reasoning models spend the rest
# of the budget thinking before emitting it — at 1024 the reasoning consumed the
# whole budget and the JSON was cut off, causing parse failures. 4096 measured
# clean on 18k-token comparisons (2026-07-09 scout). This is a ceiling, not
# spend: non-reasoning judges still stop at the ~154-token verdict.
DEFAULT_MAX_TOKENS = 4096


class InferenceProviderJudge(JudgeBackend):
    """HF Inference Providers backend (Novita, Together, etc.)."""

    def __init__(
        self,
        model: str,
        provider: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        concurrency: int = 1,
        extra_body: dict[str, Any] | None = None,
    ):
        self.name = f"{provider + ':' if provider else ''}{model}"
        self.model = model
        self.provider = provider
        self.max_tokens = max_tokens
        self.concurrency = concurrency
        # Disable thinking by default for Qwen models on HF Inference Providers.
        # Non-Qwen providers may reject unknown extra_body keys with HTTP 400.
        if extra_body is not None:
            self.extra_body: dict[str, Any] | None = extra_body
        elif provider == "novita" and "qwen" in model.lower():
            self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        elif "qwen" in model.lower():
            self.extra_body = {"reasoning_effort": "none"}
        else:
            self.extra_body = None
        self.client = InferenceClient(model=model, provider=provider, timeout=DEFAULT_TIMEOUT)  # ty: ignore[invalid-argument-type]

    @stamina.retry(on=_is_retryable, attempts=_RETRY_ATTEMPTS, timeout=None)
    def _call_single(self, comp: Comparison) -> dict[str, str]:
        kwargs: dict[str, Any] = {
            "messages": comp.messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body
        response = self.client.chat_completion(**kwargs)
        raw = _extract_content(response)
        if not raw:
            logger.warning("empty_response", backend=self.name, sample=comp.sample_idx)
            return {}
        result = parse_judge_output(raw)
        if not result:
            logger.warning("empty_parse", backend=self.name, sample=comp.sample_idx)
        return result


class OpenAICompatibleJudge(JudgeBackend):
    """OpenAI-compatible endpoint (OpenAI, local vLLM, Ollama, SGLang, HF IE/Jobs)."""

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        api_key: str = "not-needed",
        extra_body: dict[str, Any] | None = None,
        temperature: float = 0.0,
        concurrency: int = 1,
    ):
        # The name is published in results metadata, and a URL can be private.
        url_digest = hashlib.sha256(base_url.encode()).hexdigest()[:12]
        self.name = model if model != "default" else f"openai-endpoint-{url_digest}"
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body
        self.concurrency = concurrency
        # Disable OpenAI SDK retries so stamina owns the retry budget cleanly.
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            max_retries=0,
            timeout=DEFAULT_TIMEOUT,
        )

    @stamina.retry(on=_is_retryable, attempts=_RETRY_ATTEMPTS, timeout=None)
    def _call_single(self, comp: Comparison) -> dict[str, str]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": comp.messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if not (self.extra_body and "guided_json" in self.extra_body):
            kwargs["response_format"] = {"type": "json_object"}
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body
        response = self.client.chat.completions.create(**kwargs)
        raw = _extract_content(response)
        if not raw:
            logger.warning("empty_response", backend=self.name, sample=comp.sample_idx)
            return {}
        result = parse_judge_output(raw)
        if not result:
            logger.warning("empty_parse", backend=self.name, sample=comp.sample_idx)
        return result


# ---------------------------------------------------------------------------
# Spec parsing
# ---------------------------------------------------------------------------

# Routed through HF Inference Providers without pinning a single provider so
# provider churn does not break the default. Pass ``provider:org/model`` or an
# HF Jobs / Endpoint URL to pin a specific backend.
DEFAULT_JUDGE = "Qwen/Qwen3.8-27B"


def default_judge_spec() -> str:
    """Return the active default judge spec (``OCR_BENCH_JUDGE`` or ``DEFAULT_JUDGE``)."""
    return os.environ.get("OCR_BENCH_JUDGE", "").strip() or DEFAULT_JUDGE


def parse_judge_spec(
    spec: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    concurrency: int = 1,
) -> JudgeBackend:
    """Parse a judge specification string into a backend.

    Formats:
      - ``"https://xxx.endpoints.huggingface.cloud"`` → :class:`OpenAICompatibleJudge`
        (HF Inference Endpoints, OpenAI-compatible with HF token auth)
      - ``"https://job--8000.hf.jobs/v1/:model"`` → :class:`OpenAICompatibleJudge`
        (HF Jobs serving, OpenAI-compatible with HF token auth)
      - ``"http://..."`` or ``"https://..."`` (other) → :class:`OpenAICompatibleJudge`
        (uses ``OPENAI_API_KEY`` if set, else ``"not-needed"``)
      - ``"provider:org/model"`` (colon before first ``/``) → :class:`InferenceProviderJudge`
      - anything else → :class:`InferenceProviderJudge` (no provider)
    """
    if spec.startswith("http://") or spec.startswith("https://"):
        # Check for url:model format (e.g. https://...cloud/v1/:org/model)
        url_part = spec
        model_name = "default"
        # Split on /v1/: to separate URL from model name
        if "/v1/:" in spec:
            url_part, model_name = spec.split("/v1/:", 1)
            url_part += "/v1"

        # Authenticate only actual HTTPS HF serving hosts, never substring matches
        # in a path, query, or lookalike hostname.
        parsed_url = urlsplit(url_part)
        hostname = (parsed_url.hostname or "").lower()
        is_https = parsed_url.scheme == "https"
        if is_https and hostname.endswith(".endpoints.huggingface.cloud"):
            from huggingface_hub import get_token

            base_url = url_part.rstrip("/")
            if not base_url.endswith("/v1"):
                base_url += "/v1"
            return OpenAICompatibleJudge(
                base_url=base_url,
                model=model_name,
                api_key=get_token() or "not-needed",
                max_tokens=max_tokens,
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                concurrency=concurrency,
            )
        if is_https and hostname.endswith(".hf.jobs"):
            # Jobs serving runs vLLM, so enforce the structured JSON schema.
            from huggingface_hub import get_token

            base_url = url_part.rstrip("/")
            if not base_url.endswith("/v1"):
                base_url += "/v1"
            return OpenAICompatibleJudge(
                base_url=base_url,
                model=model_name,
                api_key=get_token() or "not-needed",
                max_tokens=max_tokens,
                extra_body={"guided_json": JUDGE_SCHEMA},
                concurrency=concurrency,
            )
        return OpenAICompatibleJudge(
            base_url=url_part,
            model=model_name,
            api_key=os.environ.get("OPENAI_API_KEY") or "not-needed",
            max_tokens=max_tokens,
            concurrency=concurrency,
        )

    if ":" in spec:
        # provider:model format — colon must come before first slash
        colon_idx = spec.index(":")
        slash_idx = spec.find("/")
        if slash_idx == -1 or colon_idx < slash_idx:
            provider, model = spec.split(":", 1)
            return InferenceProviderJudge(
                model=model,
                provider=provider,
                max_tokens=max_tokens,
                concurrency=concurrency,
            )

    return InferenceProviderJudge(model=spec, max_tokens=max_tokens, concurrency=concurrency)


# ---------------------------------------------------------------------------
# Jury aggregation
# ---------------------------------------------------------------------------


def aggregate_jury_votes(
    all_results: list[list[dict[str, str]]],
    judge_names: list[str],
) -> list[dict[str, Any]]:
    """Aggregate votes from multiple judges using strict-majority voting.

    Requires a strict majority of *valid* votes (``> len(votes) / 2``); splits
    (e.g. A/B with one failed judge) and mere pluralities (e.g. 2-1-1) resolve
    to ``"tie"``. ``agreement`` is always reported as
    ``"<verdict_votes>/<total_judges>"`` so failed judges stay visible in the
    denominator (for example ``"0/3"`` on an A/B split with one failed judge,
    or ``"1/3"`` when only one of three judges returned a valid verdict).

    Args:
        all_results: List of result lists, one per judge. Each inner list
            has one dict per comparison.
        judge_names: Names of the judges (same order as *all_results*).

    Returns:
        One dict per comparison with ``winner``, ``reason``, and ``agreement``,
        or ``{}`` if no judge produced a valid verdict.
    """
    if not all_results:
        return []

    n_judges = len(judge_names)
    aggregated: list[dict[str, Any]] = []

    # Transpose judge-major results to comparison-major; a judge that
    # returned a short list pads out with failures.
    for judge_results in zip_longest(*all_results, fillvalue={}):
        votes: list[str] = []
        reasons: list[str] = []
        for name, result in zip(judge_names, judge_results, strict=True):
            winner = result.get("winner", "")
            if winner in VALID_WINNERS:
                votes.append(winner)
                reasons.append(f"{name}: {result.get('reason', '')}")

        if not votes:
            aggregated.append({})
            continue

        counter = Counter(votes)
        top_winner, top_count = counter.most_common(1)[0]
        # Require a strict majority of valid votes (> 50%); splits and mere
        # pluralities (e.g. 2-1-1) resolve to "tie".
        verdict = top_winner if top_count > len(votes) / 2 else "tie"
        verdict_votes = counter.get(verdict, 0)
        agreement = f"{verdict_votes}/{n_judges}"

        aggregated.append(
            {
                "winner": verdict,
                "reason": "; ".join(reasons),
                "agreement": agreement,
            }
        )

    return aggregated
