"""Judge backends — API-based (HF Inference Providers, OpenAI-compatible)."""

from __future__ import annotations

import abc
import copy
import hashlib
import os
import re
from collections import Counter
from collections.abc import Callable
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


# Valid values for --reasoning-effort passed to judge backends.
REASONING_EFFORT_CHOICES: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh")

# Explicit signals that the endpoint rejects structured json_schema output
# run-wide. Checked before _PAGE_SPECIFIC_ERROR_RE so a provider message like
# "policy does not support response_format=json_schema" still caches fallback.
_SCHEMA_REJECTION_RE = re.compile(
    r"response_format|json_schema|structured.{0,12}output|guided.{0,12}json|additionalProperties",
    re.IGNORECASE,
)

# Heuristic for per-page 400/422 errors (context length, content filter,
# oversized image) where a smaller json_object fallback might still succeed
# without proving the endpoint rejects json_schema run-wide.
_PAGE_SPECIFIC_ERROR_RE = re.compile(
    r"(?:context|prompt|input).{0,20}(?:length|window|too long|exceed)"
    r"|too many tokens|maximum number of tokens|token (?:count|limit)"
    r"|max(?:imum)?[_ ]?(?:new_)?tokens.{0,25}(?:exceed|must be|<=|limit|allowed)"
    r"|content[_ ]?(?:filter|policy)|safety[_ ]?(?:filter|policy)|moderation|filtered"
    r"|image.{0,20}(?:too large|invalid|size)|payload too large",
    re.IGNORECASE,
)


def _is_page_specific_error(exc: BaseException) -> bool:
    """True when an HTTP 400/422 message indicates a page-specific rejection."""
    msg = str(exc)
    if _SCHEMA_REJECTION_RE.search(msg):
        return False
    return bool(_PAGE_SPECIFIC_ERROR_RE.search(msg))


def _fatal_judge_error(backend_name: str, exc: BaseException) -> FatalJudgeError:
    """Build a FatalJudgeError without echoing raw provider response bodies."""
    status = _http_status(exc)
    detail = f"HTTP {status} ({type(exc).__name__})" if status is not None else type(exc).__name__
    return FatalJudgeError(f"{backend_name}: {detail}")


# OpenAI-standard structured output format enforcing JUDGE_SCHEMA. Supported by
# vLLM (HF Jobs / self-hosted), OpenAI, and most HF Inference Providers. When an
# endpoint rejects json_schema with HTTP 400/422, the backend falls back to
# _JSON_OBJECT_RESPONSE_FORMAT and caches that decision on the instance.
_JSON_SCHEMA_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "ocr_judge_verdict",
        "schema": JUDGE_SCHEMA,
        "strict": True,
    },
}
_JSON_OBJECT_RESPONSE_FORMAT: dict[str, Any] = {"type": "json_object"}


def _fresh_response_format(using_json_schema: bool) -> dict[str, Any]:
    """Return a fresh response_format dict so provider SDKs cannot mutate shared state."""
    return (
        copy.deepcopy(_JSON_SCHEMA_RESPONSE_FORMAT)
        if using_json_schema
        else dict(_JSON_OBJECT_RESPONSE_FORMAT)
    )


def _extract_content(response: Any) -> str:
    """Safely extract stripped text content from a chat-completion response."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    return content.strip() if isinstance(content, str) else ""


def _extract_finish_reason(response: Any) -> str:
    """Safely extract ``finish_reason`` from a chat-completion response."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    reason = getattr(choices[0], "finish_reason", None)
    return reason if isinstance(reason, str) else ""


class _TransientJudgeError(Exception):
    def __init__(self, status: int | None):
        super().__init__(status)
        self.status_code = status


def _request_with_retries(request_fn: Callable[[], Any]) -> Any:
    # Stamina logs both call arguments and the exception repr. Give its hooks
    # neither the comparison nor a provider exception (which may echo the request).
    for attempt in stamina.retry_context(
        on=_TransientJudgeError, attempts=_RETRY_ATTEMPTS, timeout=None
    ):
        with attempt:
            try:
                return request_fn()
            except Exception as exc:
                if not _is_retryable(exc):
                    raise
                status = _http_status(exc)
            raise _TransientJudgeError(status)


def _parse_with_one_retry(
    *,
    backend_name: str,
    max_tokens: int,
    comp: Comparison,
    request_fn: Callable[[], Any],
) -> dict[str, str]:
    """Run ``request_fn`` and parse the verdict, retrying once on empty/unparseable output.

    Transport/transient retries live inside ``request_fn`` (via stamina); this
    adds at most one additional attempt when the model returns HTTP 200 with
    empty or unparseable text. Logs a structured warning whenever
    ``finish_reason == "length"`` (e.g. thinking consumed ``max_tokens``).

    Returns a verdict dict with ``winner``, ``reason``, and ``finish_reason``
    on success. On final parse failure returns ``{"finish_reason": "length"}``
    if truncation occurred so callers can count truncated calls, or ``{}``
    otherwise.
    """
    for attempt in range(2):
        response = _request_with_retries(request_fn)
        finish_reason = _extract_finish_reason(response)
        if finish_reason == "length":
            logger.warning(
                "judge_response_truncated",
                backend=backend_name,
                sample=comp.sample_idx,
                finish_reason=finish_reason,
                max_tokens=max_tokens,
                attempt=attempt + 1,
            )
        raw = _extract_content(response)
        if not raw:
            logger.warning(
                "empty_response",
                backend=backend_name,
                sample=comp.sample_idx,
                finish_reason=finish_reason,
                attempt=attempt + 1,
            )
            result: dict[str, str] = {}
        else:
            try:
                result = parse_judge_output(raw)
            except (ValueError, RecursionError):
                result = {}
            if not result:
                logger.warning(
                    "empty_parse",
                    backend=backend_name,
                    sample=comp.sample_idx,
                    finish_reason=finish_reason,
                    attempt=attempt + 1,
                )
        if result:
            result["finish_reason"] = finish_reason
            return result
        # Do not retry length-truncated outputs: at temperature 0 a second call
        # will almost certainly hit the same max_tokens ceiling and double spend.
        if finish_reason == "length":
            return {"finish_reason": "length"}
        if attempt == 0:
            logger.info(
                "judge_parse_retry",
                backend=backend_name,
                sample=comp.sample_idx,
                finish_reason=finish_reason,
            )
    return {}


class JudgeBackend(abc.ABC):
    """Base class for judge backends."""

    name: str
    concurrency: int = 1
    _use_json_schema: bool = True

    def _send_with_schema_fallback(
        self,
        send_fn: Callable[..., Any],
        kwargs: dict[str, Any],
        *,
        using_json_schema: bool,
    ) -> Any:
        """Send a completion request, falling back from ``json_schema`` to ``json_object``.

        If the endpoint rejects ``json_schema`` with HTTP 400/422 and accepts
        ``json_object``, cache the fallback on this backend instance so
        subsequent calls go straight to ``json_object`` — unless the original
        error clearly signals a page-specific limit (e.g. context length or
        content filter), in which case only this call uses ``json_object``.
        If ``json_object`` also fails, leave ``_use_json_schema`` intact and
        re-raise.
        """
        try:
            return send_fn(**kwargs)
        except Exception as exc:
            if using_json_schema and _http_status(exc) in (400, 422):
                fallback_kwargs: dict[str, Any] = {
                    **kwargs,
                    "response_format": _fresh_response_format(False),
                }
                # Only cache _use_json_schema = False when json_object actually
                # succeeds AND the error does not look page-specific: a
                # transient 429/503 or near-limit context error on one page does
                # not prove json_schema is unsupported run-wide.
                response = send_fn(**fallback_kwargs)
                cache_fallback = not _is_page_specific_error(exc)
                if cache_fallback:
                    self._use_json_schema = False
                # Log status and exception type only — provider 400/422 bodies
                # can echo private request content.
                logger.warning(
                    "json_schema_fallback",
                    backend=self.name,
                    status=_http_status(exc),
                    error_type=type(exc).__name__,
                    cached=cache_fallback,
                )
                return response
            raise

    @abc.abstractmethod
    def _call_single(self, comp: Comparison) -> dict[str, str]:
        """Run the judge on a single comparison."""

    def judge(self, comparisons: list[Comparison]) -> list[dict[str, str]]:
        """Run the judge on a list of comparisons (concurrently if supported).

        Returns a list of parsed results (one per comparison). Each valid result
        has ``winner`` and ``reason`` keys; parse or request failures return
        ``{}`` or ``{"finish_reason": "length"}`` when truncated at
        ``max_tokens`` (callers should check ``winner``, not dict truthiness).
        Raises :class:`FatalJudgeError` immediately on run-wide auth/billing/
        endpoint errors (401/402/403/404).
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
                        raise _fatal_judge_error(self.name, exc) from exc
                    logger.warning(
                        "judge_call_failed",
                        idx=i,
                        status=_http_status(exc),
                        error_type=type(exc).__name__,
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
                        raise _fatal_judge_error(self.name, exc) from exc
                    logger.warning(
                        "judge_call_failed",
                        idx=idx,
                        status=_http_status(exc),
                        error_type=type(exc).__name__,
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
        reasoning_effort: str | None = None,
    ):
        self.name = f"{provider + ':' if provider else ''}{model}"
        self.model = model
        self.provider = provider
        self.max_tokens = max_tokens
        self.concurrency = concurrency
        self.reasoning_effort = reasoning_effort
        self._use_json_schema = True
        # Disable thinking by default for Qwen models on HF Inference Providers.
        # Non-Qwen providers may reject unknown extra_body keys with HTTP 400.
        # When reasoning_effort is explicitly requested, honor it directly
        # instead of overriding with enable_thinking: False.
        if extra_body is not None:
            merged = dict(extra_body)
            if reasoning_effort is not None:
                merged["reasoning_effort"] = reasoning_effort
            self.extra_body: dict[str, Any] | None = merged
        elif reasoning_effort is not None:
            body: dict[str, Any] = {"reasoning_effort": reasoning_effort}
            if reasoning_effort == "none" and provider == "novita" and "qwen" in model.lower():
                body["chat_template_kwargs"] = {"enable_thinking": False}
            self.extra_body = body
        elif provider == "novita" and "qwen" in model.lower():
            self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        elif "qwen" in model.lower():
            self.extra_body = {"reasoning_effort": "none"}
        else:
            self.extra_body = None
        self.client = InferenceClient(model=model, provider=provider, timeout=DEFAULT_TIMEOUT)  # ty: ignore[invalid-argument-type]

    def _request_completion(self, comp: Comparison) -> Any:
        using_json_schema = self._use_json_schema
        kwargs: dict[str, Any] = {
            "messages": comp.messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "response_format": _fresh_response_format(using_json_schema),
        }
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body
        return self._send_with_schema_fallback(
            self.client.chat_completion,
            kwargs,
            using_json_schema=using_json_schema,
        )

    def _call_single(self, comp: Comparison) -> dict[str, str]:
        return _parse_with_one_retry(
            backend_name=self.name,
            max_tokens=self.max_tokens,
            comp=comp,
            request_fn=lambda: self._request_completion(comp),
        )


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
        reasoning_effort: str | None = None,
    ):
        # The name is published in results metadata, and a URL can be private.
        url_digest = hashlib.sha256(base_url.encode()).hexdigest()[:12]
        self.name = model if model != "default" else f"openai-endpoint-{url_digest}"
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self._use_json_schema = True
        if reasoning_effort is not None:
            merged = dict(extra_body) if extra_body is not None else {}
            merged["reasoning_effort"] = reasoning_effort
            self.extra_body: dict[str, Any] | None = merged
        else:
            self.extra_body = dict(extra_body) if extra_body is not None else None
        self.concurrency = concurrency
        # Disable OpenAI SDK retries so stamina owns the retry budget cleanly.
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            max_retries=0,
            timeout=DEFAULT_TIMEOUT,
        )

    def _request_completion(self, comp: Comparison) -> Any:
        has_guided_json = bool(self.extra_body and "guided_json" in self.extra_body)
        using_json_schema = not has_guided_json and self._use_json_schema
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": comp.messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if not has_guided_json:
            kwargs["response_format"] = _fresh_response_format(using_json_schema)
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body
        return self._send_with_schema_fallback(
            self.client.chat.completions.create,
            kwargs,
            using_json_schema=using_json_schema,
        )

    def _call_single(self, comp: Comparison) -> dict[str, str]:
        return _parse_with_one_retry(
            backend_name=self.name,
            max_tokens=self.max_tokens,
            comp=comp,
            request_fn=lambda: self._request_completion(comp),
        )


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


_ENDPOINT_OR_CREDENTIAL = re.compile(
    r"https?:/|://|hf_[a-z0-9]{6,}|[?&](?:token|access[-_]?token|api[-_]?key|secret|password|auth)="
    r"|(?:api[-_]?key|access[-_]?token|authorization)=|bearer\s"
    r"|(?<=[^\s:/@]):[^\s/:@]+@",
    re.IGNORECASE,
)


def has_endpoint_or_credentials(text: str) -> bool:
    """Model labels may be published verbatim, unlike the private endpoint URL."""
    return _ENDPOINT_OR_CREDENTIAL.search(text) is not None


def unsafe_model_label(text: str) -> bool:
    return "?" in text or "#" in text or has_endpoint_or_credentials(text)


def parse_judge_spec(
    spec: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    concurrency: int = 1,
    reasoning_effort: str | None = None,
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

        if not model_name.strip() or unsafe_model_label(model_name):
            raise ValueError("Expected a judge model name without endpoint URLs or credentials.")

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
            ie_extra_body = (
                {"chat_template_kwargs": {"enable_thinking": False}}
                if reasoning_effort in (None, "none")
                else None
            )
            return OpenAICompatibleJudge(
                base_url=base_url,
                model=model_name,
                api_key=get_token() or "not-needed",
                max_tokens=max_tokens,
                temperature=0.0,
                extra_body=ie_extra_body,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
            )
        if is_https and hostname.endswith(".hf.jobs"):
            # Jobs serving uses OpenAI-standard response_format: json_schema by default.
            from huggingface_hub import get_token

            base_url = url_part.rstrip("/")
            if not base_url.endswith("/v1"):
                base_url += "/v1"
            return OpenAICompatibleJudge(
                base_url=base_url,
                model=model_name,
                api_key=get_token() or "not-needed",
                max_tokens=max_tokens,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
            )
        return OpenAICompatibleJudge(
            base_url=url_part,
            model=model_name,
            api_key=os.environ.get("OPENAI_API_KEY") or "not-needed",
            max_tokens=max_tokens,
            concurrency=concurrency,
            reasoning_effort=reasoning_effort,
        )

    if unsafe_model_label(spec):
        raise ValueError("Expected a judge model name without endpoint URLs or credentials.")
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
                reasoning_effort=reasoning_effort,
            )

    return InferenceProviderJudge(
        model=spec,
        max_tokens=max_tokens,
        concurrency=concurrency,
        reasoning_effort=reasoning_effort,
    )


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
