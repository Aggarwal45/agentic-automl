"""Phase 12: the settings of the final benchmark, and the checks that stop it.

benchmarks/final.yaml   what to run (read and checked with Pydantic)
final_manifest.json     written at the first start: the LLM model and a fingerprint of
                        the frozen code (agent, prompts, ML, data). If either changes,
                        the benchmark refuses to continue.
final_state.json        when to continue after a daily limit, and the runs skipped for now
"""

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import Field, ValidationError, model_validator

from automl_agent.schemas import Strict

FINAL_CONFIG = Path("benchmarks/final.yaml")
MANIFEST_FILE = Path("benchmarks/results/final_manifest.json")
STATE_FILE = Path("artifacts/benchmark/final_state.json")
PACKAGE = Path(__file__).resolve().parents[1]  # src/automl_agent
# The agent and its prompts, and everything that trains and scores. Not the benchmark code.
FROZEN = ["agent", "ml", "data", "schemas.py", "config.py"]
FROZEN_SUFFIXES = {".py", ".txt", ".html"}
GB = 1024**3
TAG = "benchmark-v1"


class StopBenchmark(Exception):  # noqa: N818 (a stop signal, named for why it stops)
    """The whole benchmark must stop. The message says why and what to do."""


class ModelChanged(StopBenchmark):
    pass


class SourceChanged(StopBenchmark):
    pass


class DiskTooLow(StopBenchmark):
    pass


class WaitForReset(StopBenchmark):
    pass


class LongRuns(Strict):
    datasets: list[str]
    seed: int
    minutes: float = Field(gt=0)


class FinalConfig(Strict):
    llm_provider: str
    llm_model: str = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    variants: dict[str, int]  # name -> the most LLM rounds; run in this order
    max_trials: int = Field(ge=1)
    minutes: dict[str, float] = Field(min_length=1)  # dataset -> time limit per run
    autogluon_long: LongRuns
    min_free_gb: float = Field(ge=0)
    llm_tries: int = Field(default=3, ge=1)
    llm_wait_seconds: float = Field(default=300, ge=0)

    @model_validator(mode="after")
    def check(self) -> "FinalConfig":
        if any(not 0 <= r <= 3 for r in self.variants.values()):
            raise ValueError("a variant has 0 to 3 LLM rounds (AGENT_MAX_LLM_ROUNDS)")
        if any(m <= 0 for m in self.minutes.values()):
            raise ValueError("every time limit must be above 0 minutes")
        if {"AG", "AG30"} & set(self.variants):
            raise ValueError("AG and AG30 are the names of the AutoGluon runs")
        return self

    def llm_variants(self) -> list[str]:
        return [name for name, rounds in self.variants.items() if rounds > 0]


def load_final_config(path: str | Path = FINAL_CONFIG) -> FinalConfig:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return FinalConfig.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise StopBenchmark(f"{path} is not valid: {error}") from None


# ---------- the freeze ----------


def source_hash(root: Path = PACKAGE) -> str:
    """A fingerprint of the frozen code. Line endings do not count, so a Git checkout on
    another system gives the same value."""
    digest = hashlib.sha256()
    for part in FROZEN:
        path = root / part
        files = [path] if path.is_file() else sorted(path.rglob("*"))
        for file in files:
            if file.suffix not in FROZEN_SUFFIXES or "__pycache__" in file.parts:
                continue
            digest.update(file.relative_to(root).as_posix().encode())
            digest.update(file.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def check_manifest(config: FinalConfig, path: Path, root: Path, now: str) -> str:
    """First start: write the manifest. Later starts: refuse if the model or code changed.
    Returns a line for the log."""
    found = source_hash(root)
    if not path.is_file():
        manifest = {
            "llm_provider": config.llm_provider,
            "llm_model": config.llm_model,
            "source_hash": found,
            "frozen": FROZEN,
            "tag": TAG,
            "created_at": now,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return f"First start: saved {path} (LLM {config.llm_model}, code {found})."
    manifest = json.loads(path.read_text(encoding="utf-8"))
    used = (manifest["llm_provider"], manifest["llm_model"])
    if used != (config.llm_provider, config.llm_model):
        raise ModelChanged(
            f"The benchmark started with the LLM {used[0]} {used[1]}, but the config now says "
            f"{config.llm_provider} {config.llm_model}. One fixed LLM is used for every run, "
            "so it refuses to continue. Put the old model back to continue."
        )
    if manifest["source_hash"] != found:
        raise SourceChanged(
            f"The agent, prompt or ML code changed after the benchmark started (fingerprint "
            f"{manifest['source_hash']} then, {found} now). The code is frozen at the tag "
            f"{TAG}, so it refuses to continue. Go back to the tagged code to continue."
        )
    return f"Same LLM ({config.llm_model}) and same frozen code ({found}) as at the first start."


def check_rows_model(config: FinalConfig, models: set[str]) -> None:
    """Rows made with another LLM model must never be mixed with new ones."""
    other = sorted(m for m in models if m and m != config.llm_model)
    if other:
        raise ModelChanged(
            f"The results file has rows made with {', '.join(other)}, but the config says "
            f"{config.llm_model}. It refuses to mix models."
        )


def disk_free(folder: Path = Path(".")) -> int:
    return shutil.disk_usage(folder).free


def check_disk(free_bytes: int, min_free_gb: float) -> None:
    if free_bytes < min_free_gb * GB:
        raise DiskTooLow(
            f"Only {free_bytes / GB:.1f} GB free on the disk; at least {min_free_gb:g} GB is "
            "needed. Free some space, then run the same command again (finished runs are kept)."
        )


# ---------- the state between starts ----------


def load_state(path: Path) -> dict:
    if not path.is_file():
        return {"continue_after": None, "skipped": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps(state, indent=2), encoding="utf-8")
    new.replace(path)


def check_continue_after(state: dict, now: datetime, when_text) -> None:
    """Refuse to start (and to call the LLM) before the daily limit starts again."""
    after = state.get("continue_after")
    if after and now < datetime.fromisoformat(after):
        raise WaitForReset(
            f"The LLM's daily limit was used up. Continue after "
            f"{when_text(datetime.fromisoformat(after))}: run the same command again then."
        )
