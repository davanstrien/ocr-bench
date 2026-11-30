"""OCR model orchestration — launch HF Jobs for multiple OCR models."""

from __future__ import annotations

import re
import time
import tomllib
from dataclasses import dataclass, field
from typing import Any

import structlog
from huggingface_hub import HfApi, get_token
from huggingface_hub.utils import get_session

logger = structlog.get_logger()


@dataclass
class ModelConfig:
    """Configuration for a single OCR model.

    ``image`` / ``python`` / ``env`` override the recipe's own launch settings.
    Leave them ``None`` to use the image, interpreter and environment named in
    the recipe's ``[tool.hf-jobs]`` header (see :func:`launch_settings`); set
    them only where ocr-bench must run a model differently from its recipe.
    """

    script: str
    model_id: str
    size: str
    default_flavor: str = "l4x1"
    default_args: list[str] = field(default_factory=list)
    image: str | None = None
    python: str | None = None
    env: dict[str, str] | None = None


# Pinned revision of uv-scripts/ocr recipes. Bump this single constant when
# upgrading recipes so runs do not silently drift with floating `main`.
UV_SCRIPTS_OCR_REV = "bfc76153d052fe8740ccd06691e48651e250a635"
_UV_SCRIPTS_OCR_BASE = f"https://huggingface.co/datasets/uv-scripts/ocr/raw/{UV_SCRIPTS_OCR_REV}"

# Image-mode invocation for models needing prebuilt CUDA kernels (Qwen3.5 /
# flashinfer). The default uv-script image has no ``nvcc`` so flashinfer's JIT
# compile fails at vLLM warmup; the vllm/vllm-openai image ships them prebuilt.
# ``python`` points at that image's interpreter and ``env`` puts its site-packages
# on the path so ``uv run`` reuses them instead of rebuilding.
_VLLM_OPENAI_IMAGE = "vllm/vllm-openai:latest"
_VLLM_OPENAI_PYTHON = "/usr/bin/python3"
_VLLM_OPENAI_ENV = {"PYTHONPATH": "/usr/local/lib/python3.12/dist-packages"}


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "falcon-ocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/falcon-ocr.py",
        model_id="tiiuae/Falcon-OCR",
        size="0.3B",
        default_flavor="l4x1",
    ),
    "glm-ocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/glm-ocr.py",
        model_id="zai-org/GLM-OCR",
        size="0.9B",
        default_flavor="l4x1",
    ),
    "deepseek-ocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/deepseek-ocr-vllm.py",
        model_id="deepseek-ai/DeepSeek-OCR",
        size="4B",
        default_flavor="l4x1",
        default_args=["--prompt-mode", "free"],
    ),
    "lighton-ocr-2": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/lighton-ocr2.py",
        model_id="lightonai/LightOnOCR-2-1B",
        size="1B",
        default_flavor="a100-large",
    ),
    "ovis-ocr2": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/ovis-ocr2.py",
        model_id="ATH-MaaS/OvisOCR2",
        size="0.9B",
        default_flavor="l4x1",
    ),
    "dots-ocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/dots-ocr.py",
        model_id="rednote-hilab/dots.ocr",
        size="1.7B",
        default_flavor="l4x1",
    ),
    "firered-ocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/firered-ocr.py",
        model_id="FireRedTeam/FireRed-OCR",
        size="2.1B",
        default_flavor="l4x1",
    ),
    "qianfan-ocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/qianfan-ocr.py",
        model_id="baidu/Qianfan-OCR",
        size="4.7B",
        default_flavor="l4x1",
    ),
    "dots-mocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/dots-mocr.py",
        model_id="rednote-hilab/dots.mocr",
        size="3B",
        default_flavor="l4x1",
    ),
    # Image-mode models (Qwen3.5 / flashinfer) — need the vllm/vllm-openai image.
    "nuextract3": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/nuextract3.py",
        model_id="numind/NuExtract3",
        size="4B",
        default_flavor="a100-large",
        image=_VLLM_OPENAI_IMAGE,
        python=_VLLM_OPENAI_PYTHON,
        env=_VLLM_OPENAI_ENV,
    ),
    "paddleocr-vl-1.6": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/paddleocr-vl-1.6.py",
        model_id="PaddlePaddle/PaddleOCR-VL-1.6",
        size="0.9B",
        default_flavor="a100-large",
        image=_VLLM_OPENAI_IMAGE,
        python=_VLLM_OPENAI_PYTHON,
        env=_VLLM_OPENAI_ENV,
    ),
    "deepseek-ocr-2": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/deepseek-ocr2-vllm.py",
        model_id="deepseek-ai/DeepSeek-OCR-2",
        size="3.4B",
        default_flavor="l4x1",
        # Free OCR (no <|grounding|>) so the judge sees clean text, matching
        # the deepseek-ocr (v1) entry.
        default_args=["--prompt-mode", "free"],
        # The script's vLLM nightly cu129 wheels need CUDA 13 runtime libs
        # (libnvrtc.so.13) that the default uv image lacks.
        image=_VLLM_OPENAI_IMAGE,
        python=_VLLM_OPENAI_PYTHON,
        env=_VLLM_OPENAI_ENV,
    ),
    "unlimited-ocr": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/unlimited-ocr-vllm.py",
        model_id="baidu/Unlimited-OCR",
        size="3.3B",
        default_flavor="l4x1",
        # --strip-grounding: judge sees clean text, not <|det|> layout boxes.
        default_args=["--strip-grounding"],
        # Baidu's dedicated vLLM image (vllm + torch from the image, per the
        # script's own docstring); use the :unlimited-ocr-cu129 tag on Hopper.
        image="vllm/vllm-openai:unlimited-ocr",
        python=_VLLM_OPENAI_PYTHON,
        env=_VLLM_OPENAI_ENV,
    ),
    "olmocr-2": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/olmocr2-vllm.py",
        model_id="allenai/olmOCR-2-7B-1025-FP8",
        size="8.3B",
        default_flavor="l4x1",
    ),
    # Classical (non-VLM) baselines
    "tesseract": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/tesseract-ocr.py",
        model_id="tesseract-5",
        size="n/a",
        default_flavor="cpu-upgrade",
    ),
    "pp-ocrv6": ModelConfig(
        script=f"{_UV_SCRIPTS_OCR_BASE}/pp-ocrv6.py",
        model_id="PaddlePaddle/PP-OCRv6_medium",
        size="34.5M",
        default_flavor="t4-small",
        default_args=["--model-tier", "medium"],
    ),
}

DEFAULT_MODELS = ["glm-ocr", "deepseek-ocr", "lighton-ocr-2", "dots-ocr", "firered-ocr"]


@dataclass
class JobRun:
    """Tracks a launched HF Job."""

    model_slug: str
    job_id: str
    job_url: str
    status: str = "running"


def list_models() -> list[str]:
    """Return sorted list of available model slugs."""
    return sorted(MODEL_REGISTRY.keys())


# PEP 723 inline-metadata block: the specification's reference regex. The body
# is greedy, so a block ends at the last ``# ///`` line of its comment run, which
# lets a TOML multi-line string contain a ``# ///`` line.
_PEP723_BLOCK = re.compile(
    r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$"
)


def parse_hf_jobs_header(script_text: str) -> dict[str, Any]:
    """Return a UV script's ``[tool.hf-jobs]`` table, or ``{}`` when it has none.

    The table sits in the script's PEP 723 ``script`` block. ``hf jobs uv run``
    reads it for launch settings such as the Docker image; ``HfApi.run_uv_job``
    does not, so :func:`launch_settings` applies it for ocr-bench. Raises
    ``ValueError`` for more than one ``script`` block, as PEP 723 requires.
    """
    text = script_text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [m for m in _PEP723_BLOCK.finditer(text) if m.group("type") == "script"]
    if len(blocks) > 1:
        raise ValueError("multiple PEP 723 `script` blocks")
    if not blocks:
        return {}
    lines = blocks[0].group("content").splitlines(keepends=True)
    toml_text = "".join(line[2:] if line.startswith("# ") else line[1:] for line in lines)
    tool = tomllib.loads(toml_text).get("tool")
    if not isinstance(tool, dict):
        return {}
    table = tool.get("hf-jobs")
    return table if isinstance(table, dict) else {}


def fetch_hf_jobs_header(script_url: str) -> dict[str, Any]:
    """Download a recipe and return its ``[tool.hf-jobs]`` table (``{}`` if absent).

    Raises ``RuntimeError`` when the script cannot be fetched or parsed, so a
    launch stops before any job starts rather than running on the wrong image.
    """
    try:
        response = get_session().get(script_url, follow_redirects=True, timeout=30)
        response.raise_for_status()
        return parse_hf_jobs_header(response.text)
    except Exception as exc:
        raise RuntimeError(
            f"Could not read the [tool.hf-jobs] header of {script_url}: {exc}"
        ) from exc


def launch_settings(
    config: ModelConfig,
    *,
    flavor_override: str | None = None,
    header: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the ``run_uv_job`` keyword arguments that pick hardware and runtime.

    - ``flavor``: ``flavor_override``, else the registry's ``default_flavor``.
      The header's ``flavor``, ``timeout``, ``secrets`` and ``labels`` are
      deliberately ignored: ocr-bench picks hardware and timeout per run and
      always passes ``HF_TOKEN``.
    - When the registry sets ``image``, its ``image``/``python``/``env`` are
      used as a set and the script header is ignored (a deliberate override).
    - Otherwise each runtime key comes from the script header, as with
      ``hf jobs uv run``: ``image`` and ``python`` from the header unless the
      registry sets ``python``; ``env`` is the header's merged with the
      registry's, the registry winning. Recipes that moved vLLM out of their
      dependencies into a header image need this to start at all.
    """
    settings: dict[str, Any] = {"flavor": flavor_override or config.default_flavor}
    if config.image:
        settings["image"] = config.image
        if config.python:
            settings["python"] = config.python
        if config.env:
            settings["env"] = dict(config.env)
        return settings
    header = header if isinstance(header, dict) else {}
    image = header.get("image")
    if isinstance(image, str) and image:
        settings["image"] = image
    header_python = header.get("python")
    python = config.python or (
        header_python if isinstance(header_python, str) and header_python else None
    )
    if python:
        settings["python"] = python
    raw_header_env = header.get("env")
    if isinstance(raw_header_env, dict):
        header_env = {str(k): str(v) for k, v in raw_header_env.items()}
    else:
        if raw_header_env is not None:
            logger.warning(
                "invalid_hf_jobs_header_env",
                env_type=type(raw_header_env).__name__,
            )
        header_env = {}
    env = {**header_env, **(config.env or {})}
    if env:
        settings["env"] = env
    return settings


def resolve_launch_settings(
    config: ModelConfig, *, flavor_override: str | None = None
) -> dict[str, Any]:
    """Fetch the recipe header when needed and return its ``run_uv_job`` settings.

    Used by both ``run --dry-run`` and :func:`launch_ocr_jobs`, so the plan
    shown is the plan launched. A registry ``image`` skips the fetch.
    """
    header = {} if config.image else fetch_hf_jobs_header(config.script)
    return launch_settings(config, flavor_override=flavor_override, header=header)


def build_script_args(
    input_dataset: str,
    output_repo: str,
    config_name: str,
    *,
    split: str = "train",
    max_samples: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the script_args list for run_uv_job."""
    args = [
        input_dataset,
        output_repo,
        "--config",
        config_name,
        "--create-pr",
        "--split",
        split,
    ]
    if max_samples is not None:
        args += ["--max-samples", str(max_samples)]
    if shuffle:
        args.append("--shuffle")
    args += ["--seed", str(seed)]
    if extra_args:
        args += extra_args
    return args


def _resolve_api_token(api: HfApi) -> str | None:
    """Resolve the HF token from ``api.token`` without leaking an ambient token on opt-out."""
    api_token = getattr(api, "token", None)
    if api_token is False:
        return None
    if isinstance(api_token, str) and api_token:
        return api_token
    return get_token()


def launch_ocr_jobs(
    input_dataset: str,
    output_repo: str,
    *,
    models: list[str] | None = None,
    max_samples: int | None = None,
    split: str = "train",
    shuffle: bool = False,
    seed: int = 42,
    flavor_override: str | None = None,
    timeout: str = "4h",
    private: bool = False,
    allow_public: bool = False,
    ensure_visibility: bool = True,
    api: HfApi | None = None,
) -> list[JobRun]:
    """Launch HF Jobs for each model. Returns list of JobRun tracking objects."""
    if private and allow_public:
        raise ValueError("private and allow_public cannot both be True.")

    if api is None:
        api = HfApi()

    token = _resolve_api_token(api)
    if not token:
        raise RuntimeError("No HF token found. Log in with `hf auth login` or set HF_TOKEN.")

    raw_selected = models or DEFAULT_MODELS
    selected = list(dict.fromkeys(raw_selected))
    if len(selected) < len(raw_selected):
        logger.warning("duplicate_models_ignored", requested=raw_selected, selected=selected)

    for slug in selected:
        if slug not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model: {slug}. Available: {', '.join(MODEL_REGISTRY.keys())}"
            )

    # Resolve every model's launch settings before starting any job, so an
    # unreadable script header stops the whole run instead of leaving it partial.
    settings_by_slug: dict[str, dict[str, Any]] = {}
    for slug in selected:
        settings_by_slug[slug] = resolve_launch_settings(
            MODEL_REGISTRY[slug], flavor_override=flavor_override
        )

    if ensure_visibility:
        from ocr_bench.publish import ensure_dataset_repo

        ensure_dataset_repo(
            output_repo,
            private=private,
            allow_public=allow_public,
            source_repo=input_dataset,
            api=api,
        )

    jobs: list[JobRun] = []
    for slug in selected:
        config = MODEL_REGISTRY[slug]
        settings = settings_by_slug[slug]
        script_args = build_script_args(
            input_dataset,
            output_repo,
            slug,
            split=split,
            max_samples=max_samples,
            shuffle=shuffle,
            seed=seed,
            extra_args=config.default_args or None,
        )

        logger.info(
            "launching_job",
            model=slug,
            flavor=settings["flavor"],
            script=config.script,
            image=settings.get("image"),
        )
        job = api.run_uv_job(
            script=config.script,
            script_args=script_args,
            secrets={"HF_TOKEN": token},
            timeout=timeout,
            **settings,
        )
        jobs.append(JobRun(model_slug=slug, job_id=job.id, job_url=job.url))
        logger.info("job_launched", model=slug, job_id=job.id, url=job.url)

    return jobs


_TERMINAL_STAGES = frozenset(
    {
        "COMPLETED",
        "ERROR",
        "FAILED",
        "CANCELED",
        "CANCELLED",
        "DELETED",
        "STOPPED",
        "TIMED_OUT",
        "TIMEOUT",
    }
)


def failed_jobs(jobs: list[JobRun]) -> list[JobRun]:
    """Return the jobs that did not finish in the COMPLETED state.

    ``poll_jobs`` records the terminal stage lowercased ("completed", "error",
    "failed", "canceled", "cancelled", "deleted", "stopped", "timed_out",
    "timeout"); anything other than "completed" is a failure. A still-"running"
    job (one that was never polled) also counts as not completed.
    """
    return [j for j in jobs if j.status != "completed"]


def poll_jobs(
    jobs: list[JobRun],
    *,
    interval: int = 30,
    max_consecutive_errors: int = 5,
    api: HfApi | None = None,
) -> list[JobRun]:
    """Poll until all jobs complete or fail. Updates status in-place and returns the list.

    Retries transient ``api.inspect_job`` errors with exponential backoff up to
    ``max_consecutive_errors`` consecutive failures per job before raising.
    """
    if max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be at least 1.")
    if api is None:
        api = HfApi()

    pending = {j.job_id: j for j in jobs if j.status == "running"}
    consecutive_errors: dict[str, int] = {job_id: 0 for job_id in pending}

    while pending:
        max_err = max((consecutive_errors.get(job_id, 0) for job_id in pending), default=0)
        sleep_seconds = (
            min(interval * (2 ** min(max_err, 4)), max(interval, 300)) if max_err else interval
        )
        time.sleep(sleep_seconds)
        still_running: dict[str, JobRun] = {}
        for job_id, job_run in pending.items():
            try:
                info = api.inspect_job(job_id=job_id)
            except Exception as exc:
                attempts = consecutive_errors.get(job_id, 0) + 1
                consecutive_errors[job_id] = attempts
                if attempts >= max_consecutive_errors:
                    raise
                logger.warning(
                    "inspect_job_failed",
                    model=job_run.model_slug,
                    job_id=job_id,
                    attempt=attempts,
                    max_attempts=max_consecutive_errors,
                    error=str(exc),
                )
                still_running[job_id] = job_run
                continue

            consecutive_errors[job_id] = 0
            stage = str(info.status.stage).strip().upper()
            if stage in _TERMINAL_STAGES:
                job_run.status = stage.lower()
                logger.info("job_finished", model=job_run.model_slug, status=job_run.status)
            else:
                still_running[job_id] = job_run
        pending = still_running
        if pending:
            slugs = [j.model_slug for j in pending.values()]
            logger.info("jobs_pending", models=slugs)

    return jobs
