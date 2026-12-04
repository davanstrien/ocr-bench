"""Tests for judge backends."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from ocr_bench.backends import (
    DEFAULT_TIMEOUT,
    FatalJudgeError,
    InferenceProviderJudge,
    JudgeBackend,
    OpenAICompatibleJudge,
    _is_retryable,
    aggregate_jury_votes,
    default_judge_spec,
    parse_judge_spec,
)
from ocr_bench.judge import JUDGE_SCHEMA, Comparison


class _StatusError(Exception):
    """Stand-in for an openai HTTP error exposing ``status_code``."""

    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class _ResponseError(Exception):
    """Stand-in for a requests/hf error exposing ``response.status_code``."""

    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.response = type("_Resp", (), {"status_code": status_code})()


def _make_comparison(idx: int = 0) -> Comparison:
    return Comparison(
        sample_idx=idx,
        model_a="model-a",
        model_b="model-b",
        col_a="col_a",
        col_b="col_b",
        swapped=False,
        messages=[{"role": "user", "content": "test"}],
    )


@pytest.mark.parametrize("spec", ["novita:Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.5-35B-A3B"])
def test_provider_spec_preserves_requested_concurrency(spec):
    with patch("ocr_bench.backends.InferenceClient"):
        backend = parse_judge_spec(spec, concurrency=8)
    assert isinstance(backend, InferenceProviderJudge)
    assert backend.concurrency == 8


# ---------------------------------------------------------------------------
# _is_retryable
# ---------------------------------------------------------------------------


class TestIsRetryable:
    def test_rate_limit_is_retried(self):
        assert _is_retryable(_StatusError(429)) is True

    def test_request_timeout_is_retried(self):
        assert _is_retryable(_StatusError(408)) is True

    def test_server_error_is_retried(self):
        assert _is_retryable(_StatusError(500)) is True
        assert _is_retryable(_StatusError(503)) is True

    def test_auth_error_is_not_retried(self):
        # Bad/expired token (401) and forbidden (403) should fail fast.
        assert _is_retryable(_StatusError(401)) is False
        assert _is_retryable(_StatusError(403)) is False

    def test_not_found_is_not_retried(self):
        # Typo'd model id → 404 → no point retrying.
        assert _is_retryable(_StatusError(404)) is False

    def test_bad_request_is_not_retried(self):
        assert _is_retryable(_StatusError(400)) is False

    def test_response_status_code_path(self):
        # requests/hf-style errors expose status via .response.status_code.
        assert _is_retryable(_ResponseError(502)) is True
        assert _is_retryable(_ResponseError(403)) is False

    def test_connection_error_is_retried(self):
        assert _is_retryable(requests.exceptions.ConnectionError("boom")) is True
        assert _is_retryable(requests.exceptions.Timeout("slow")) is True

    def test_httpx_transport_error_is_retried(self):
        # InferenceClient raises httpx errors; a provider disconnect mid-run
        # (RemoteProtocolError) or a connect failure must be retried, not fatal.
        import httpx

        assert _is_retryable(httpx.RemoteProtocolError("server disconnected")) is True
        assert _is_retryable(httpx.ConnectError("no route")) is True
        assert _is_retryable(httpx.ReadTimeout("slow")) is True

    def test_unknown_error_is_not_retried(self):
        # A programming bug (no status, not transport) must not be retried.
        assert _is_retryable(ValueError("bug")) is False


# ---------------------------------------------------------------------------
# parse_judge_spec
# ---------------------------------------------------------------------------


class TestParseJudgeSpec:
    def test_bare_model(self):
        backend = parse_judge_spec("org/model-name")
        assert isinstance(backend, InferenceProviderJudge)
        assert backend.model == "org/model-name"
        assert backend.name == "org/model-name"

    def test_provider_model(self):
        backend = parse_judge_spec("novita:org/model-name")
        assert isinstance(backend, InferenceProviderJudge)
        assert backend.model == "org/model-name"
        assert "novita" in backend.name

    def test_http_url(self):
        backend = parse_judge_spec("http://localhost:8000/v1")
        assert isinstance(backend, OpenAICompatibleJudge)
        assert backend.name.startswith("openai-endpoint-")
        assert "localhost" not in backend.name

    def test_https_url(self):
        backend = parse_judge_spec("https://api.example.com/v1")
        assert isinstance(backend, OpenAICompatibleJudge)

    @patch("huggingface_hub.get_token", return_value="hf_test_token")
    def test_hf_endpoint_url(self, mock_get_token):
        """HF Inference Endpoint URLs route to OpenAICompatibleJudge with /v1 suffix."""
        url = "https://wv8ln6va8cfzxkde.us-east-1.aws.endpoints.huggingface.cloud"
        backend = parse_judge_spec(url)
        assert isinstance(backend, OpenAICompatibleJudge)
        assert backend.name.startswith("openai-endpoint-")
        assert backend.temperature == 0.0
        assert backend.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

    def test_non_hf_url_still_openai(self):
        """Non-HF URLs still route to OpenAICompatibleJudge."""
        backend = parse_judge_spec("https://my-vllm-server.example.com/v1")
        assert isinstance(backend, OpenAICompatibleJudge)
        assert backend.extra_body is None

    @patch("ocr_bench.backends.OpenAI")
    @patch("huggingface_hub.get_token", return_value="hf_test_token")
    @pytest.mark.parametrize("suffix", ["", "/v1", "/v1/:judge"])
    def test_hf_jobs_auth_and_model(self, mock_get_token, mock_openai, suffix):
        backend = parse_judge_spec("https://abc--8000.hf.jobs" + suffix)
        mock_openai.assert_called_once_with(
            base_url="https://abc--8000.hf.jobs/v1",
            api_key="hf_test_token",
            max_retries=0,
            timeout=DEFAULT_TIMEOUT,
        )
        assert backend.model == ("judge" if suffix.endswith(":judge") else "default")
        assert backend.extra_body == {"guided_json": JUDGE_SCHEMA}

    @patch("ocr_bench.backends.OpenAI")
    @patch("huggingface_hub.get_token", return_value="hf_test_token")
    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/path.endpoints.huggingface.cloud/v1",
            "https://abc.endpoints.huggingface.cloud.example.com/v1",
            "https://abc.hf.jobs.example.com/v1",
            "https://example.com/?host=abc.hf.jobs",
            "http://abc--8000.hf.jobs/v1",
        ],
    )
    def test_other_urls_never_receive_hf_token(self, mock_get_token, mock_openai, url, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        parse_judge_spec(url)
        mock_get_token.assert_not_called()
        assert mock_openai.call_args.kwargs["api_key"] == "not-needed"

    @patch("ocr_bench.backends.OpenAI")
    def test_generic_url_uses_openai_api_key_when_set(self, mock_openai, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
        parse_judge_spec("https://api.openai.com/v1")
        assert mock_openai.call_args.kwargs["api_key"] == "sk-test-123"

    def test_default_judge_spec_env_override(self, monkeypatch):
        monkeypatch.setenv("OCR_BENCH_JUDGE", "together:org/custom-vlm")
        assert default_judge_spec() == "together:org/custom-vlm"


# ---------------------------------------------------------------------------
# JudgeBackend.judge error handling
# ---------------------------------------------------------------------------


class _FlakyJudge(JudgeBackend):
    """Judge whose _call_single raises on sample_idx 1."""

    name = "flaky"

    def __init__(self, concurrency: int = 1):
        self.concurrency = concurrency

    def _call_single(self, comp: Comparison) -> dict[str, str]:
        if comp.sample_idx == 1:
            raise RuntimeError("boom")
        return {"winner": "A", "reason": "ok"}


class _FatalStatusJudge(JudgeBackend):
    name = "fatal"

    def __init__(self, status_code: int = 401, concurrency: int = 1):
        self.status_code = status_code
        self.concurrency = concurrency
        self.calls = 0

    def _call_single(self, comp: Comparison) -> dict[str, str]:
        self.calls += 1
        raise _StatusError(self.status_code)


class TestJudgeErrorHandling:
    def test_sequential_failure_yields_empty_dict(self):
        """A transient/non-4xx call failure must not abort the run."""
        comps = [_make_comparison(i) for i in range(3)]
        results = _FlakyJudge(concurrency=1).judge(comps)
        assert results[0] == {"winner": "A", "reason": "ok"}
        assert results[1] == {}
        assert results[2] == {"winner": "A", "reason": "ok"}

    def test_concurrent_failure_yields_empty_dict(self):
        comps = [_make_comparison(i) for i in range(3)]
        results = _FlakyJudge(concurrency=2).judge(comps)
        assert results[0] == {"winner": "A", "reason": "ok"}
        assert results[1] == {}
        assert results[2] == {"winner": "A", "reason": "ok"}

    @pytest.mark.parametrize("status_code", [401, 402, 403, 404])
    def test_fatal_auth_or_not_found_raises_immediately_sequential(self, status_code):
        judge = _FatalStatusJudge(status_code=status_code, concurrency=1)
        comps = [_make_comparison(i) for i in range(5)]
        with pytest.raises(FatalJudgeError, match=f"HTTP {status_code}"):
            judge.judge(comps)
        assert judge.calls == 1  # aborted on first call, did not hammer all 5

    @pytest.mark.parametrize("status_code", [400, 413, 422])
    @pytest.mark.parametrize("concurrency", [1, 2])
    def test_per_page_4xx_fails_only_that_comparison(self, status_code, concurrency):
        """Page-specific 400/413/422 (e.g. oversized page) must not abort the run."""

        class _SinglePageBadRequestJudge(JudgeBackend):
            name = "page-4xx"

            def __init__(self) -> None:
                self.concurrency = concurrency

            def _call_single(self, comp: Comparison) -> dict[str, str]:
                if comp.sample_idx == 1:
                    raise _StatusError(status_code)
                return {"winner": "A", "reason": "ok"}

        comps = [_make_comparison(i) for i in range(3)]
        results = _SinglePageBadRequestJudge().judge(comps)
        assert results[0] == {"winner": "A", "reason": "ok"}
        assert results[1] == {}
        assert results[2] == {"winner": "A", "reason": "ok"}

    def test_fatal_4xx_raises_concurrent(self):
        judge = _FatalStatusJudge(status_code=401, concurrency=4)
        comps = [_make_comparison(i) for i in range(8)]
        with pytest.raises(FatalJudgeError, match="HTTP 401"):
            judge.judge(comps)


# ---------------------------------------------------------------------------
# aggregate_jury_votes
# ---------------------------------------------------------------------------


class TestAggregateJuryVotes:
    def test_majority_vote(self):
        results = [
            [{"winner": "A", "reason": "better"}],
            [{"winner": "A", "reason": "more complete"}],
            [{"winner": "B", "reason": "disagree"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2", "j3"])
        assert len(agg) == 1
        assert agg[0]["winner"] == "A"
        assert agg[0]["agreement"] == "2/3"

    def test_unanimity(self):
        results = [
            [{"winner": "B", "reason": "r1"}],
            [{"winner": "B", "reason": "r2"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2"])
        assert agg[0]["winner"] == "B"
        assert agg[0]["agreement"] == "2/2"

    def test_single_judge(self):
        results = [[{"winner": "tie", "reason": "equal"}]]
        agg = aggregate_jury_votes(results, ["j1"])
        assert agg[0]["winner"] == "tie"
        assert agg[0]["agreement"] == "1/1"

    def test_no_valid_votes(self):
        results = [[{}], [{}]]
        agg = aggregate_jury_votes(results, ["j1", "j2"])
        assert agg == [{}]

    def test_empty_results(self):
        agg = aggregate_jury_votes([], [])
        assert agg == []

    def test_multiple_comparisons(self):
        results = [
            [{"winner": "A", "reason": "r1"}, {"winner": "B", "reason": "r2"}],
            [{"winner": "A", "reason": "r3"}, {"winner": "A", "reason": "r4"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2"])
        assert len(agg) == 2
        assert agg[0]["winner"] == "A"
        assert agg[0]["agreement"] == "2/2"
        # Second comparison is a 1-1 split: resolves to tie, 0 judges voted tie.
        assert agg[1]["winner"] == "tie"
        assert agg[1]["agreement"] == "0/2"

    def test_two_judge_split_is_tie(self):
        """An even A/B split must not side with the first-listed judge."""
        results = [
            [{"winner": "A", "reason": "prefers A"}],
            [{"winner": "B", "reason": "prefers B"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2"])
        assert agg[0]["winner"] == "tie"
        assert agg[0]["agreement"] == "0/2"
        # Judge order must not matter
        agg_rev = aggregate_jury_votes(list(reversed(results)), ["j2", "j1"])
        assert agg_rev[0]["winner"] == "tie"
        assert agg_rev[0]["agreement"] == "0/2"

    def test_four_judge_even_split_is_tie(self):
        results = [
            [{"winner": "A", "reason": "r"}],
            [{"winner": "A", "reason": "r"}],
            [{"winner": "B", "reason": "r"}],
            [{"winner": "B", "reason": "r"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2", "j3", "j4"])
        assert agg[0]["winner"] == "tie"
        assert agg[0]["agreement"] == "0/4"

    def test_four_judge_plurality_without_majority_is_tie(self):
        results = [
            [{"winner": "A", "reason": "r"}],
            [{"winner": "A", "reason": "r"}],
            [{"winner": "B", "reason": "r"}],
            [{"winner": "tie", "reason": "r"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2", "j3", "j4"])
        assert agg[0]["winner"] == "tie"
        assert agg[0]["agreement"] == "1/4"

    def test_three_way_split_is_tie(self):
        results = [
            [{"winner": "A", "reason": "r"}],
            [{"winner": "B", "reason": "r"}],
            [{"winner": "tie", "reason": "r"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2", "j3"])
        assert agg[0]["winner"] == "tie"
        assert agg[0]["agreement"] == "1/3"

    def test_strict_majority_still_wins(self):
        results = [
            [{"winner": "B", "reason": "r"}],
            [{"winner": "B", "reason": "r"}],
            [{"winner": "tie", "reason": "r"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2", "j3"])
        assert agg[0]["winner"] == "B"
        assert agg[0]["agreement"] == "2/3"

    def test_short_judge_list_pads_as_failure(self):
        """A judge that died is reflected in the denominator (1/2, not 1/1)."""
        results = [
            [{"winner": "A", "reason": "r1"}, {"winner": "A", "reason": "r2"}],
            [{"winner": "A", "reason": "r3"}],  # judge died after first comparison
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2"])
        assert len(agg) == 2
        assert agg[0]["agreement"] == "2/2"
        assert agg[1]["winner"] == "A"
        assert agg[1]["agreement"] == "1/2"


# ---------------------------------------------------------------------------
# InferenceProviderJudge
# ---------------------------------------------------------------------------


class TestInferenceProviderJudge:
    @patch("ocr_bench.backends.InferenceClient")
    def test_judge_parses_response(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"winner": "A", "reason": "better"}'
        mock_client.chat_completion.return_value = mock_response

        judge = InferenceProviderJudge(model="test-model", provider="novita")
        judge.client = mock_client

        comp = _make_comparison()
        results = judge.judge([comp])
        assert len(results) == 1
        assert results[0]["winner"] == "A"

    @patch("ocr_bench.backends.InferenceClient")
    def test_judge_multiple_comparisons(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        responses = []
        for winner in ["A", "B", "tie"]:
            r = MagicMock()
            r.choices = [MagicMock()]
            r.choices[0].message.content = f'{{"winner": "{winner}", "reason": "test"}}'
            responses.append(r)

        mock_client.chat_completion.side_effect = responses

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client

        comps = [_make_comparison(i) for i in range(3)]
        results = judge.judge(comps)
        assert [r["winner"] for r in results] == ["A", "B", "tie"]

    @patch("ocr_bench.backends.InferenceClient")
    def test_none_content_and_empty_choices_yield_empty_dict(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        none_resp = MagicMock()
        none_resp.choices = [MagicMock()]
        none_resp.choices[0].message.content = None

        empty_resp = MagicMock()
        empty_resp.choices = []

        mock_client.chat_completion.side_effect = [none_resp, empty_resp]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert results == [{}, {}]

    @patch("ocr_bench.backends.InferenceClient")
    def test_thinking_toggle_sent_only_for_qwen_by_default(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        mock_client.chat_completion.return_value = resp

        unpinned_qwen = InferenceProviderJudge(model="Qwen/Qwen3.8-27B")
        unpinned_qwen.client = mock_client
        unpinned_qwen.judge([_make_comparison()])
        assert mock_client.chat_completion.call_args.kwargs["extra_body"] == {
            "reasoning_effort": "none"
        }

        novita_qwen = InferenceProviderJudge(model="Qwen/Qwen3.8-27B", provider="novita")
        novita_qwen.client = mock_client
        novita_qwen.judge([_make_comparison()])
        assert mock_client.chat_completion.call_args.kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }

        other = InferenceProviderJudge(model="meta-llama/Llama-4", provider="together")
        other.client = mock_client
        other.judge([_make_comparison()])
        assert "extra_body" not in mock_client.chat_completion.call_args.kwargs


# ---------------------------------------------------------------------------
# OpenAICompatibleJudge
# ---------------------------------------------------------------------------


class TestOpenAICompatibleJudge:
    @patch("ocr_bench.backends.OpenAI")
    def test_judge_parses_response(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"winner": "B", "reason": "more complete"}'
        mock_client.chat.completions.create.return_value = mock_response

        judge = OpenAICompatibleJudge(base_url="http://localhost:8000/v1")
        judge.client = mock_client

        comp = _make_comparison()
        results = judge.judge([comp])
        assert len(results) == 1
        assert results[0]["winner"] == "B"

    @patch("ocr_bench.backends.OpenAI")
    def test_uses_standard_json_object_without_vendor_extra_body_by_default(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"winner": "tie", "reason": "equal"}'
        mock_client.chat.completions.create.return_value = mock_response

        judge = OpenAICompatibleJudge(base_url="http://localhost:8000/v1")
        judge.client = mock_client

        judge.judge([_make_comparison()])
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["response_format"] == {"type": "json_object"}
        assert "extra_body" not in call_kwargs

    @patch("ocr_bench.backends.OpenAI")
    def test_explicit_extra_body_is_forwarded(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        mock_client.chat.completions.create.return_value = mock_response

        judge = OpenAICompatibleJudge(
            base_url="http://localhost:8000/v1",
            extra_body={"guided_json": {"type": "object"}},
        )
        judge.client = mock_client
        judge.judge([_make_comparison()])
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "guided_json" in call_kwargs["extra_body"]
        assert "response_format" not in call_kwargs

        ie_judge = OpenAICompatibleJudge(
            base_url="https://abc.endpoints.huggingface.cloud/v1",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        ie_judge.client = mock_client
        ie_judge.judge([_make_comparison()])
        ie_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert ie_kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
        assert ie_kwargs["response_format"] == {"type": "json_object"}
