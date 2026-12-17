"""Tests for judge backends."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests
import stamina
from structlog.testing import capture_logs

from ocr_bench.backends import (
    _JSON_OBJECT_RESPONSE_FORMAT,
    _JSON_SCHEMA_RESPONSE_FORMAT,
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


@pytest.mark.parametrize("spec", ["org/model", "https://private.host/v1/:org/model"])
@pytest.mark.parametrize("status", [429, 503])
def test_stamina_retry_logs_never_include_comparison_or_provider_body(spec, status, caplog):
    comp = _make_comparison()
    comp.text_a, comp.text_b = "PRIVATE OCR A", "PRIVATE OCR B"
    image = "data:image/png;base64,cHJpdmF0ZSBwYWdl"
    comp.messages = [{"role": "user", "content": [comp.text_a, comp.text_b, image]}]
    error = _StatusError(status)
    error.args = (f"Bearer PRIVATE_TOKEN {image} {comp.text_a}",)
    response = MagicMock()
    response.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
    response.choices[0].finish_reason = "stop"
    with patch("ocr_bench.backends.InferenceClient"), patch("ocr_bench.backends.OpenAI"):
        backend = parse_judge_spec(spec)
    send = (
        backend.client.chat_completion
        if isinstance(backend, InferenceProviderJudge)
        else backend.client.chat.completions.create
    )
    send.side_effect = [error, response]
    with stamina.set_testing(True, attempts=2), capture_logs() as logs:
        assert backend.judge([comp])[0]["winner"] == "A"
    assert send.call_count == 2
    assert any(record["event"] == "stamina.retry_scheduled" for record in logs)
    for secret in (comp.text_a, comp.text_b, image, "PRIVATE_TOKEN"):
        assert secret not in repr(comp) + repr(logs) + caplog.text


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
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        resp.choices[0].finish_reason = "stop"
        mock_client.chat.completions.create.return_value = resp

        backend = parse_judge_spec("https://abc--8000.hf.jobs" + suffix)
        mock_openai.assert_called_once_with(
            base_url="https://abc--8000.hf.jobs/v1",
            api_key="hf_test_token",
            max_retries=0,
            timeout=DEFAULT_TIMEOUT,
        )
        assert backend.model == ("judge" if suffix.endswith(":judge") else "default")
        assert backend.extra_body is None

        backend.judge([_make_comparison()])
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["response_format"] == _JSON_SCHEMA_RESPONSE_FORMAT
        assert call_kwargs["response_format"]["json_schema"]["schema"]["additionalProperties"] is (
            False
        )
        assert "extra_body" not in call_kwargs

    @patch("ocr_bench.backends.OpenAI")
    @patch("ocr_bench.backends.InferenceClient")
    @patch("huggingface_hub.get_token", return_value="hf_test_token")
    @pytest.mark.parametrize(
        "spec",
        [
            "Qwen/Qwen3.8-27B",
            "novita:Qwen/Qwen3.8-27B",
            "together:meta-llama/Llama-4",
            "https://abc.endpoints.huggingface.cloud",
            "https://abc--8000.hf.jobs/v1/:judge",
            "https://api.openai.com/v1",
        ],
    )
    def test_reasoning_effort_overrides_thinking_defaults_across_backends(
        self, mock_get_token, mock_hf_client, mock_openai, spec
    ):
        backend = parse_judge_spec(spec, reasoning_effort="low")
        assert backend.extra_body == {"reasoning_effort": "low"}
        assert "chat_template_kwargs" not in backend.extra_body
        assert "guided_json" not in backend.extra_body

    @patch("ocr_bench.backends.OpenAI")
    @patch("ocr_bench.backends.InferenceClient")
    @patch("huggingface_hub.get_token", return_value="hf_test_token")
    @pytest.mark.parametrize(
        "spec",
        [
            "novita:Qwen/Qwen3.8-27B",
            "https://abc.endpoints.huggingface.cloud",
        ],
    )
    def test_reasoning_effort_none_preserves_enable_thinking_false(
        self, mock_get_token, mock_hf_client, mock_openai, spec
    ):
        backend = parse_judge_spec(spec, reasoning_effort="none")
        assert backend.extra_body == {
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }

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

    def test_truncated_failure_dict_ignored_as_non_vote(self):
        results = [
            [{"finish_reason": "length"}],
            [{"winner": "B", "reason": "ok", "finish_reason": "stop"}],
        ]
        agg = aggregate_jury_votes(results, ["j1", "j2"])
        assert agg == [{"winner": "B", "reason": "j2: ok", "agreement": "1/2"}]

        all_truncated = [[{"finish_reason": "length"}], [{"finish_reason": "length"}]]
        assert aggregate_jury_votes(all_truncated, ["j1", "j2"]) == [{}]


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
        none_resp.choices[0].finish_reason = "stop"

        empty_resp = MagicMock()
        empty_resp.choices = []

        # Each comparison retries parse once before returning {}.
        mock_client.chat_completion.side_effect = [none_resp, none_resp, empty_resp, empty_resp]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert results == [{}, {}]
        assert mock_client.chat_completion.call_count == 4

    @patch("ocr_bench.backends.InferenceClient")
    def test_uses_json_schema_by_default(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        resp.choices[0].finish_reason = "stop"
        mock_client.chat_completion.return_value = resp

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison()])
        assert results == [{"winner": "A", "reason": "ok", "finish_reason": "stop"}]
        assert (
            mock_client.chat_completion.call_args.kwargs["response_format"]
            == _JSON_SCHEMA_RESPONSE_FORMAT
        )
        assert JUDGE_SCHEMA["additionalProperties"] is False

    @patch("ocr_bench.backends.InferenceClient")
    @pytest.mark.parametrize("status_code", [400, 422])
    def test_json_schema_rejected_falls_back_and_caches(self, mock_client_cls, status_code):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        mock_client.chat_completion.side_effect = [
            _StatusError(status_code),  # comp 0 with json_schema
            ok_resp,  # comp 0 fallback with json_object
            ok_resp,  # comp 1 goes straight to json_object
        ]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert [r["winner"] for r in results] == ["A", "A"]
        assert mock_client.chat_completion.call_count == 3
        formats = [
            call.kwargs["response_format"] for call in mock_client.chat_completion.call_args_list
        ]
        assert formats == [
            _JSON_SCHEMA_RESPONSE_FORMAT,
            _JSON_OBJECT_RESPONSE_FORMAT,
            _JSON_OBJECT_RESPONSE_FORMAT,
        ]

    @patch("ocr_bench.backends.InferenceClient")
    def test_per_page_400_does_not_disable_json_schema(self, mock_client_cls):
        """If both json_schema and json_object fail with 400, keep json_schema enabled."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "B", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        mock_client.chat_completion.side_effect = [
            _StatusError(400),  # comp 0 json_schema -> 400 (oversized page)
            _StatusError(400),  # comp 0 json_object -> 400 (still oversized)
            ok_resp,  # comp 1 should still try json_schema
        ]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert results[0] == {}
        assert results[1]["winner"] == "B"
        formats = [
            call.kwargs["response_format"] for call in mock_client.chat_completion.call_args_list
        ]
        assert formats == [
            _JSON_SCHEMA_RESPONSE_FORMAT,
            _JSON_OBJECT_RESPONSE_FORMAT,
            _JSON_SCHEMA_RESPONSE_FORMAT,
        ]

    @patch("ocr_bench.backends.InferenceClient")
    def test_parse_retry_succeeds_on_second_attempt(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        bad_resp = MagicMock()
        bad_resp.choices = [MagicMock()]
        bad_resp.choices[0].message.content = "not valid json"
        bad_resp.choices[0].finish_reason = "stop"

        good_resp = MagicMock()
        good_resp.choices = [MagicMock()]
        good_resp.choices[0].message.content = '{"winner": "B", "reason": "cleaner"}'
        good_resp.choices[0].finish_reason = "stop"

        mock_client.chat_completion.side_effect = [bad_resp, good_resp]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison()])
        assert results == [{"winner": "B", "reason": "cleaner", "finish_reason": "stop"}]
        assert mock_client.chat_completion.call_count == 2

    @patch("ocr_bench.backends.InferenceClient")
    def test_length_truncated_output_skips_retry_and_reports_length(self, mock_client_cls):
        """A finish_reason='length' failure is not retried (avoids doubling cutoff spend)."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        trunc_resp = MagicMock()
        trunc_resp.choices = [MagicMock()]
        trunc_resp.choices[0].message.content = "<think>long reasoning cut off"
        trunc_resp.choices[0].finish_reason = "length"

        mock_client.chat_completion.return_value = trunc_resp

        judge = InferenceProviderJudge(model="test-model", max_tokens=512)
        judge.client = mock_client
        with patch("ocr_bench.backends.logger") as mock_logger:
            results = judge.judge([_make_comparison()])
        assert mock_client.chat_completion.call_count == 1
        assert results == [{"finish_reason": "length"}]
        trunc_warnings = [
            call
            for call in mock_logger.warning.call_args_list
            if call.args and call.args[0] == "judge_response_truncated"
        ]
        assert len(trunc_warnings) == 1
        assert trunc_warnings[0].kwargs["finish_reason"] == "length"
        assert trunc_warnings[0].kwargs["max_tokens"] == 512

    @patch("ocr_bench.backends.InferenceClient")
    def test_fallback_transient_error_does_not_disable_json_schema(self, mock_client_cls):
        """A 400 on json_schema followed by 503 on fallback does not disable json_schema."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        mock_client.chat_completion.side_effect = [
            _StatusError(400),  # attempt 1: json_schema -> 400
            _StatusError(503),  # attempt 1 fallback: json_object -> transient 503
            ok_resp,  # stamina retry: json_schema still enabled and succeeds
        ]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        with patch("stamina.instrumentation"):
            results = judge.judge([_make_comparison()])
        assert results == [{"winner": "A", "reason": "ok", "finish_reason": "stop"}]
        assert judge._use_json_schema is True
        formats = [
            call.kwargs["response_format"] for call in mock_client.chat_completion.call_args_list
        ]
        assert formats == [
            _JSON_SCHEMA_RESPONSE_FORMAT,
            _JSON_OBJECT_RESPONSE_FORMAT,
            _JSON_SCHEMA_RESPONSE_FORMAT,
        ]

    @patch("ocr_bench.backends.InferenceClient")
    def test_response_format_dict_is_isolated_per_call(self, mock_client_cls):
        """In-place mutation of response_format by a provider SDK cannot poison later calls."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        seen_strict: list[bool] = []

        def mutating_call(**kwargs):
            rf = kwargs["response_format"]
            seen_strict.append(rf["json_schema"]["strict"])
            rf["json_schema"]["strict"] = False  # simulate provider in-place mutation
            return ok_resp

        mock_client.chat_completion.side_effect = mutating_call

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert [r["winner"] for r in results] == ["A", "A"]
        assert seen_strict == [True, True]
        assert _JSON_SCHEMA_RESPONSE_FORMAT["json_schema"]["strict"] is True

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
    def test_uses_json_schema_without_vendor_extra_body_by_default(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"winner": "tie", "reason": "equal"}'
        mock_response.choices[0].finish_reason = "stop"
        mock_client.chat.completions.create.return_value = mock_response

        judge = OpenAICompatibleJudge(base_url="http://localhost:8000/v1")
        judge.client = mock_client

        results = judge.judge([_make_comparison()])
        assert results == [{"winner": "tie", "reason": "equal", "finish_reason": "stop"}]
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["response_format"] == _JSON_SCHEMA_RESPONSE_FORMAT
        assert "extra_body" not in call_kwargs

    @patch("ocr_bench.backends.OpenAI")
    @pytest.mark.parametrize("status_code", [400, 422])
    def test_json_schema_rejected_falls_back_and_caches(self, mock_openai_cls, status_code):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        mock_client.chat.completions.create.side_effect = [
            _StatusError(status_code),
            ok_resp,
            ok_resp,
        ]

        judge = OpenAICompatibleJudge(base_url="http://localhost:8000/v1")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert [r["winner"] for r in results] == ["A", "A"]
        assert mock_client.chat.completions.create.call_count == 3
        formats = [
            call.kwargs["response_format"]
            for call in mock_client.chat.completions.create.call_args_list
        ]
        assert formats == [
            _JSON_SCHEMA_RESPONSE_FORMAT,
            _JSON_OBJECT_RESPONSE_FORMAT,
            _JSON_OBJECT_RESPONSE_FORMAT,
        ]

    @patch("ocr_bench.backends.OpenAI")
    def test_parse_retry_on_stop_unparseable_and_reasoning_effort(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        bad_resp = MagicMock()
        bad_resp.choices = [MagicMock()]
        bad_resp.choices[0].message.content = "unparseable"
        bad_resp.choices[0].finish_reason = "stop"

        good_resp = MagicMock()
        good_resp.choices = [MagicMock()]
        good_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        good_resp.choices[0].finish_reason = "stop"

        mock_client.chat.completions.create.side_effect = [bad_resp, good_resp]

        judge = OpenAICompatibleJudge(base_url="http://localhost:8000/v1", reasoning_effort="high")
        judge.client = mock_client
        results = judge.judge([_make_comparison()])
        assert results == [{"winner": "A", "reason": "ok", "finish_reason": "stop"}]
        assert mock_client.chat.completions.create.call_count == 2
        assert mock_client.chat.completions.create.call_args.kwargs["extra_body"] == {
            "reasoning_effort": "high"
        }

    @patch("ocr_bench.backends.OpenAI")
    def test_explicit_extra_body_is_forwarded(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        mock_response.choices[0].finish_reason = "stop"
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
        assert ie_kwargs["response_format"] == _JSON_SCHEMA_RESPONSE_FORMAT

    @patch("ocr_bench.backends.InferenceClient")
    @pytest.mark.parametrize("status_code", [400, 422])
    def test_page_specific_4xx_fallback_does_not_disable_json_schema(
        self, mock_client_cls, status_code
    ):
        """A per-page context-length 400/422 where json_object fits must not poison the cache."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        class _PageError(Exception):
            def __init__(self, code: int, msg: str):
                super().__init__(msg)
                self.status_code = code

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        mock_client.chat_completion.side_effect = [
            _PageError(status_code, "maximum context length exceeded: too many tokens"),
            ok_resp,
            ok_resp,
        ]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert [r["winner"] for r in results] == ["A", "A"]
        assert judge._use_json_schema is True
        formats = [
            call.kwargs["response_format"] for call in mock_client.chat_completion.call_args_list
        ]
        assert formats == [
            _JSON_SCHEMA_RESPONSE_FORMAT,
            _JSON_OBJECT_RESPONSE_FORMAT,
            _JSON_SCHEMA_RESPONSE_FORMAT,
        ]

    @patch("ocr_bench.backends.InferenceClient")
    def test_fallback_and_failure_logs_do_not_echo_error_body(self, mock_client_cls):
        """Provider 400/422 bodies can echo private OCR text and must not reach warning logs."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        secret = "PRIVATE_OCR_SECRET_MARKER_991"

        class _LeakyError(Exception):
            status_code = 422

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        mock_client.chat_completion.side_effect = [
            _LeakyError(f"validation error echoing {secret}"),
            ok_resp,
            _LeakyError(f"second failure echoing {secret}"),
        ]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        with patch("ocr_bench.backends.logger") as mock_logger:
            results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert results[0]["winner"] == "A"
        assert results[1] == {}
        for call in mock_logger.warning.call_args_list:
            assert secret not in repr(call)

    @patch("ocr_bench.backends.InferenceClient")
    def test_deeply_nested_json_triggers_parse_retry_and_preserves_length_marker(
        self, mock_client_cls
    ):
        """RecursionError in parse_judge_output must be treated as an ordinary parse failure."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        nested_stop = MagicMock()
        nested_stop.choices = [MagicMock()]
        nested_stop.choices[0].message.content = "[" * 3000
        nested_stop.choices[0].finish_reason = "stop"

        good_resp = MagicMock()
        good_resp.choices = [MagicMock()]
        good_resp.choices[0].message.content = '{"winner": "B", "reason": "ok"}'
        good_resp.choices[0].finish_reason = "stop"

        nested_len = MagicMock()
        nested_len.choices = [MagicMock()]
        nested_len.choices[0].message.content = "[" * 3000
        nested_len.choices[0].finish_reason = "length"

        mock_client.chat_completion.side_effect = [nested_stop, good_resp, nested_len]

        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        results = judge.judge([_make_comparison(0), _make_comparison(1)])
        assert results[0]["winner"] == "B"
        assert results[1] == {"finish_reason": "length"}
        assert mock_client.chat_completion.call_count == 3

    @patch("ocr_bench.backends.InferenceClient")
    def test_schema_rejection_with_policy_or_max_tokens_still_caches_and_fatal_scrubs_body(
        self, mock_client_cls
    ):
        """Schema rejection caches despite policy/max_tokens; fatal errors scrub body."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        class _Err(Exception):
            def __init__(self, code: int, msg: str):
                super().__init__(msg)
                self.status_code = code

        ok_resp = MagicMock()
        ok_resp.choices = [MagicMock()]
        ok_resp.choices[0].message.content = '{"winner": "A", "reason": "ok"}'
        ok_resp.choices[0].finish_reason = "stop"

        # Schema rejection mentioning "policy" and echoing "max_tokens" must still cache.
        mock_client.chat_completion.side_effect = [
            _Err(
                400,
                "Provider policy does not support response_format=json_schema "
                '({"max_tokens": 4096})',
            ),
            ok_resp,
            ok_resp,
        ]
        judge = InferenceProviderJudge(model="test-model")
        judge.client = mock_client
        judge.judge([_make_comparison(0), _make_comparison(1)])
        assert judge._use_json_schema is False
        assert mock_client.chat_completion.call_count == 3

        # Prompt-too-long phrasing must NOT poison the cache.
        mock_client.chat_completion.reset_mock()
        mock_client.chat_completion.side_effect = [
            _Err(400, "Prompt is too long: 8193 tokens > 8192 maximum"),
            ok_resp,
            ok_resp,
        ]
        judge2 = InferenceProviderJudge(model="test-model")
        judge2.client = mock_client
        judge2.judge([_make_comparison(0), _make_comparison(1)])
        assert judge2._use_json_schema is True

        # FatalJudgeError must not echo private provider error body.
        secret = "PRIVATE_OCR_FATAL_SECRET_552"
        mock_client.chat_completion.side_effect = _Err(403, f"blocked echoing {secret}")
        judge3 = InferenceProviderJudge(model="test-model")
        judge3.client = mock_client
        with pytest.raises(FatalJudgeError, match="HTTP 403") as exc_info:
            judge3.judge([_make_comparison(0)])
        assert secret not in str(exc_info.value)
