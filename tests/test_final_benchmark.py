"""Phase 12: the final benchmark with a fake LLM and a fake AutoGluon (no network).

The runs are real but tiny: one linear model, 2 tuning trials, a 30-second limit.
"""

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from automl_agent.agent.fake_llm import rate_limit, unavailable
from automl_agent.agent.llm_base import LLMError, Reply
from automl_agent.agent.loop import AGENT_LOG_FILE
from automl_agent.benchmark import datasets as datasets_module
from automl_agent.benchmark import runner
from automl_agent.benchmark.datasets import load_datasets
from automl_agent.benchmark.final import (
    FINAL_COLUMNS,
    FinalSettings,
    plan_jobs,
    progress,
    read_final,
    run_final,
    same_inputs,
)
from automl_agent.benchmark.final_config import (
    DiskTooLow,
    FinalConfig,
    LongRuns,
    ModelChanged,
    SourceChanged,
    WaitForReset,
    load_final_config,
    load_state,
    source_hash,
)
from automl_agent.benchmark.results import append_row, read_results
from automl_agent.benchmark.strict_llm import DailyLimitReached, next_reset
from automl_agent.config import Settings
from automl_agent.schemas import PipelinePlan
from automl_agent.services.db import CallLog, LLMCall
from tests.test_benchmark_fair import FakeAutoGluon, shop_data, shop_dataset

GB = 1024**3
STOP = json.dumps({"diagnosis": "Nothing clear is left to try.", "action": "stop"})


class ScriptedLLM:
    """Answers the start check and every review ("stop"). `errors` are raised first, one
    per review call, in order."""

    provider, model = "fake", "fake-model"

    def __init__(self, errors: list[LLMError] | None = None, check_errors=None):
        self.errors = list(errors or [])
        self.check_errors = list(check_errors or [])
        self.reviews = 0
        self.checks = 0

    def complete(self, messages, *, max_tokens: int) -> Reply:
        text = messages[-1]["content"]
        if "Return exactly this JSON object" in text:
            self.checks += 1
            if self.check_errors:
                raise self.check_errors.pop(0)
            return Reply(text='{"ok": true}', input_tokens=10, output_tokens=5)
        self.reviews += 1
        if self.errors:
            raise self.errors.pop(0)
        return Reply(text=STOP, input_tokens=100, output_tokens=20)


def config(variants: dict, names: list[str], long: list[str] | None = None) -> FinalConfig:
    return FinalConfig(
        llm_provider="fake",
        llm_model="fake-model",
        seeds=[1],
        variants=variants,
        max_trials=2,
        minutes=dict.fromkeys(names, 0.5),
        autogluon_long=LongRuns(datasets=long or [], seed=1, minutes=0.5),
        min_free_gb=10,
        llm_tries=3,
        llm_wait_seconds=0,
    )


def setup(folder: Path, cfg: FinalConfig, llm, **changes) -> FinalSettings:
    names = list(dict.fromkeys([*cfg.minutes, *cfg.autogluon_long.datasets]))
    datasets = {}
    for number, name in enumerate(names):
        dataset = shop_dataset(name)
        if not dataset.csv.is_file():
            dataset.files_dir.mkdir(parents=True)
            shop_data(seed=number).to_csv(dataset.csv, index=False)
        datasets[name] = dataset
    source = folder / "src" / "agent"
    source.mkdir(parents=True, exist_ok=True)
    (source / "prompt.txt").write_text("the frozen prompt", encoding="utf-8")
    said: list[str] = []
    settings = FinalSettings(
        config=cfg,
        datasets=datasets,
        max_mb=10,
        max_rows=10_000,
        app=Settings(_env_file=None),
        make_backend=lambda: llm,
        results_file=folder / "final.csv",
        phase5_file=folder / "phase5.csv",
        manifest_file=folder / "manifest.json",
        state_file=folder / "state.json",
        artifacts=folder / "final",
        lock_file=folder / "lock",
        samples_dir=folder / "samples",
        database=folder / "calls.db",
        source_root=folder / "src",
        free_disk=lambda: 100 * GB,
        free_memory=lambda: 10**12,
        step_runner=FakeAutoGluon(),
        sleep=lambda seconds: None,
        log=said.append,
    )
    for key, value in changes.items():
        setattr(settings, key, value)
    settings.said = said  # for the tests only
    return settings


@pytest.fixture
def small_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(runner, "DEFAULT_PLAN", PipelinePlan(models=["linear"], rationale="test"))
    return tmp_path


@pytest.fixture(scope="module")
def final_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("final")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(datasets_module, "DATA_DIR", folder / "data")
        patch.setattr(runner, "DEFAULT_PLAN", PipelinePlan(models=["linear"], rationale="test"))
        llm = ScriptedLLM()
        cfg = config({"C": 0, "B": 1, "A": 3}, ["shop", "shop2"], long=["shop"])
        s = setup(folder, cfg, llm)
        # Phase 5 had run "shop" seed 1 (ours and AutoGluon), with the same limit.
        phase5 = runner.BenchmarkSettings(
            our_seeds=[1],
            ag_seeds=[1],
            minutes=0.5,
            max_mb=10,
            max_rows=10_000,
            n_trials=2,
            results_file=s.phase5_file,
            artifacts=folder / "phase5",
            lock_file=folder / "lock",
            free_memory=lambda: 10**12,
        )
        runner.run_benchmark([s.datasets["shop"]], phase5, step_runner=s.step_runner, log=print)
        ag_calls_phase5 = len(s.step_runner.calls)
        run_final(s)
        rows = read_final(s.results_file)
        first = {"reviews": llm.reviews, "checks": llm.checks, "ag": len(s.step_runner.calls)}
        run_final(s)  # again: everything is finished
        again = read_final(s.results_file)
    return {
        "s": s,
        "rows": rows,
        "again": again,
        "llm": llm,
        "first": first,
        "ag_calls_phase5": ag_calls_phase5,
    }


def row(rows: pd.DataFrame, dataset: str, variant: str) -> dict:
    found = rows[(rows["dataset"] == dataset) & (rows["variant"] == variant)]
    assert len(found) == 1, f"{dataset} {variant}: {len(found)} rows"
    return found.iloc[0].to_dict()


def test_every_run_has_exactly_one_row(final_run):
    rows = final_run["rows"]
    assert len(rows) == 9  # 2 datasets x (C, B, A, AG) + AG30 for shop
    assert (rows["status"] == "ok").all(), rows[["dataset", "variant", "error"]]
    assert list(rows.columns) == FINAL_COLUMNS


def test_c_never_calls_the_llm_b_and_a_get_their_round_limits(final_run):
    rows = final_run["rows"]
    for dataset in ("shop", "shop2"):
        c, b, a = (row(rows, dataset, v) for v in ("C", "B", "A"))
        assert c["llm_calls"] == 0 and c["llm_model"] == "" and c["stop_code"] == "max_rounds"
        assert b["llm_calls"] == 1 and b["llm_model"] == "fake-model"
        assert a["llm_calls"] == 1 and a["stop_code"] == "review_stop"
        for variant, rounds in (("C", 0), ("B", 1), ("A", 3)):
            run_dir = Path(row(rows, dataset, variant)["run_dir"])
            log = json.loads((run_dir / AGENT_LOG_FILE).read_text(encoding="utf-8"))
            assert log["max_llm_rounds"] == rounds
    assert final_run["first"]["reviews"] == 4  # B and A, two datasets: one review each


def test_all_variants_get_the_same_inputs_time_and_trial_cap(final_run):
    rows = final_run["rows"]
    for dataset in ("shop", "shop2"):
        mine = rows[(rows["dataset"] == dataset) & (rows["variant"] != "AG30")]
        assert mine["train_rows_hash"].nunique() == 1 and mine["test_rows_hash"].nunique() == 1
        assert mine["time_limit_seconds"].astype(float).nunique() == 1
        ours = mine[mine["variant"].isin(["A", "B", "C"])]
        assert set(ours["max_trials"].astype(int)) == {2}


def test_a_second_start_skips_every_finished_run(final_run):
    assert len(final_run["again"]) == len(final_run["rows"])
    assert final_run["llm"].reviews == final_run["first"]["reviews"]  # no new review
    assert len(final_run["s"].step_runner.calls) == final_run["first"]["ag"]


def test_the_phase5_autogluon_row_is_reused_only_with_the_same_inputs(final_run):
    rows, s = final_run["rows"], final_run["s"]
    reused = row(rows, "shop", "AG")
    phase5 = read_results(s.phase5_file)
    old = phase5[phase5["tool"] == "autogluon"].iloc[0]
    assert "phase5.csv (Phase 5" in reused["reused_from"]
    assert reused["score"] == pytest.approx(old["score"]) and reused["run_dir"] == old["run_dir"]
    fresh = row(rows, "shop2", "AG")  # no Phase 5 row: AutoGluon ran on C's split
    assert fresh["reused_from"] == "" and fresh["inputs_from"] == row(rows, "shop2", "C")["run_dir"]
    folder = Path(fresh["run_dir"]) / "autogluon"
    assert (folder / "predictions.parquet").is_file() and not (folder / "model").exists()


def test_autogluon_with_30_minutes_uses_its_phase5_inputs_and_keeps_no_model(final_run):
    rows, s = final_run["rows"], final_run["s"]
    long = row(rows, "shop", "AG30")
    ours5 = read_results(s.phase5_file)
    ours5 = ours5[ours5["tool"] == "ours"].iloc[0]
    assert long["inputs_from"] == ours5["run_dir"] and float(long["time_limit_seconds"]) == 30
    assert long["train_rows_hash"] == ours5["train_rows_hash"]
    folder = Path(long["run_dir"]) / "autogluon"
    assert (folder / "predictions.parquet").is_file() and not (folder / "model").exists()


def test_the_progress_line_shows_runs_and_llm_calls_today(final_run):
    said = final_run["s"].said
    lines = [m for m in said if m.startswith("[")]
    assert lines[0].startswith("[0 finished, 9 left, 0 skipped for now] LLM calls today")
    # the end of the first start: its check call and the 4 reviews
    assert any(re.search(r"^\[9 finished, 0 left, 0 skipped for now\] .*: 5$", m) for m in lines)
    assert lines[-1].endswith(": 6") and "fake-model" in lines[-1]  # + the second check


def test_same_inputs_needs_the_same_rows_columns_metric_and_limit():
    base = {
        "status": "ok",
        "train_rows_hash": "a",
        "test_rows_hash": "b",
        "metric": "roc_auc",
        "time_limit_seconds": 600.0,
        "dropped_columns": json.dumps({"id": "an ID"}),
    }
    assert same_inputs(base, base | {"dropped_columns": json.dumps({"id": "other words"})})
    assert not same_inputs(base, base | {"train_rows_hash": "x"})
    assert not same_inputs(base, base | {"dropped_columns": "{}"})
    assert not same_inputs(base, base | {"time_limit_seconds": 300.0})
    assert not same_inputs(base, base | {"status": "failed"})


@pytest.mark.slow
def test_a_daily_limit_saves_no_row_and_refuses_to_start_too_early(small_runs):
    llm = ScriptedLLM([rate_limit(daily=True)])
    s = setup(small_runs, config({"C": 0, "B": 1}, ["shop"]), llm)
    with pytest.raises(DailyLimitReached):
        run_final(s)
    rows = read_final(s.results_file)
    assert rows["variant"].tolist() == ["C"]  # B has no row, AutoGluon did not start
    assert not list((s.artifacts / "shop" / "seed1" / "B" / "runs").iterdir())  # thrown away
    reset = next_reset(datetime.now(UTC))
    assert load_state(s.state_file)["continue_after"] == reset.isoformat()
    reviews = llm.reviews
    with pytest.raises(WaitForReset, match="Continue after"):
        run_final(s)
    assert llm.reviews == reviews and llm.checks == 1  # no LLM call before the reset
    s.now = lambda: reset + timedelta(minutes=1)
    run_final(s)  # the next day: B runs again from its start, then AutoGluon
    assert read_final(s.results_file)["variant"].tolist() == ["C", "B", "AG"]
    assert load_state(s.state_file)["continue_after"] is None


@pytest.mark.slow
def test_a_short_llm_problem_throws_the_run_away_and_runs_it_again(small_runs):
    llm = ScriptedLLM([unavailable("server error 503")])
    s = setup(small_runs, config({"B": 1}, ["shop"]), llm)
    run_final(s)
    b = row(read_final(s.results_file), "shop", "B")
    assert b["status"] == "ok" and b["llm_calls"] == 1  # only the call of the kept run
    assert any("thrown away (try 1 of 3)" in m for m in s.said)
    assert len(list((s.artifacts / "shop" / "seed1" / "B" / "runs").iterdir())) == 1


@pytest.mark.slow
def test_a_run_whose_llm_keeps_failing_is_skipped_and_the_others_go_on(small_runs):
    llm = ScriptedLLM([unavailable("server error 503")] * 6)
    s = setup(small_runs, config({"C": 0, "B": 1}, ["shop"]), llm)
    left = run_final(s)  # 3 tries, then 3 more at the end of this start
    assert left == ["shop/seed1/B"] and llm.reviews == 6
    rows = read_final(s.results_file)
    assert rows["variant"].tolist() == ["C", "AG"]  # C and AutoGluon still finished
    assert "shop/seed1/B" in load_state(s.state_file)["skipped"]
    assert any(m.startswith("SKIPPED FOR NOW: shop/seed1/B") for m in s.said)
    assert "1 skipped for now" in progress(s, plan_jobs(s.config, s.datasets))
    run_final(s)  # the next start tries it again; now the LLM answers
    assert read_final(s.results_file)["variant"].tolist() == ["C", "AG", "B"]
    assert load_state(s.state_file)["skipped"] == {}


@pytest.mark.slow
def test_a_failed_llm_check_skips_llm_runs_at_once_and_checks_again_at_the_end(small_runs):
    llm = ScriptedLLM(check_errors=[unavailable("model not found (404)")])
    s = setup(small_runs, config({"C": 0, "B": 1}, ["shop"]), llm)
    waits = []
    s.sleep = waits.append
    assert run_final(s) == []  # the second check answered, so B ran at the end
    assert waits == [] and llm.checks == 2 and llm.reviews == 1
    assert read_final(s.results_file)["variant"].tolist() == ["C", "AG", "B"]
    assert any("skipped for now" in m and "check failed" in m for m in s.said)
    assert any(m.startswith("SKIPPED FOR NOW: shop/seed1/B") for m in s.said)


def test_a_changed_model_or_changed_code_is_refused(small_runs):
    s = setup(small_runs, config({"C": 0}, ["shop"]), ScriptedLLM())
    s.manifest_file.write_text(
        json.dumps({"llm_provider": "fake", "llm_model": "other", "source_hash": "x"}),
        encoding="utf-8",
    )
    with pytest.raises(ModelChanged, match="refuses to continue"):
        run_final(s)
    s.manifest_file.write_text(
        json.dumps({"llm_provider": "fake", "llm_model": "fake-model", "source_hash": "old"}),
        encoding="utf-8",
    )
    with pytest.raises(SourceChanged, match="frozen"):
        run_final(s)
    s.manifest_file.unlink()
    append_row(
        s.results_file,
        {"dataset": "shop", "seed": 1, "variant": "B", "llm_model": "other"},
        FINAL_COLUMNS,
    )
    with pytest.raises(ModelChanged, match="refuses to mix"):
        run_final(s)
    assert not s.lock_file.exists()


def test_the_code_fingerprint_changes_with_a_prompt_but_not_with_line_endings(tmp_path):
    prompt = tmp_path / "agent" / "prompts" / "review.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_bytes(b"line one\nline two\n")
    before = source_hash(tmp_path)
    prompt.write_bytes(b"line one\r\nline two\r\n")
    assert source_hash(tmp_path) == before
    prompt.write_bytes(b"line one\nline 2\n")
    assert source_hash(tmp_path) != before


def test_low_disk_space_stops_before_any_run(small_runs):
    llm = ScriptedLLM()
    s = setup(small_runs, config({"C": 0}, ["shop"]), llm, free_disk=lambda: 5 * GB)
    with pytest.raises(DiskTooLow, match="at least 10 GB"):
        run_final(s)
    assert read_final(s.results_file).empty and llm.checks == 0


def test_the_progress_line_counts_this_models_calls_today(small_runs):
    s = setup(small_runs, config({"C": 0, "B": 1}, ["shop"]), ScriptedLLM())
    append_row(
        s.results_file,
        {"dataset": "shop", "seed": 1, "variant": "C", "status": "ok"},
        FINAL_COLUMNS,
    )
    log = CallLog(s.database)
    for model in ("fake-model", "fake-model", "another"):
        log.add(LLMCall("r", "review_results", "fake", model, "v1", 1, 1, 1, 0.1, "ok"))
    line = progress(s, plan_jobs(s.config, s.datasets))
    assert line.startswith("[1 finished, 2 left, 0 skipped for now] LLM calls today (fake-model")
    assert line.endswith(": 2")


# ---------- the real settings ----------


def test_the_seven_datasets_and_their_phase5_time_limits():
    cfg = load_final_config()
    datasets = load_datasets()
    assert list(cfg.minutes) == [
        "telco",
        "credit_card_fraud",
        "obesity",
        "house_prices",
        "california",
        "airline_satisfaction",
        "student_scores",
    ]
    assert cfg.variants == {"C": 0, "B": 1, "A": 3} and cfg.seeds == [1, 2, 3]
    assert cfg.llm_provider == "gemini" and cfg.min_free_gb == 10
    phase5 = read_results()
    for name, minutes in cfg.minutes.items():
        if datasets[name].hidden:
            assert datasets[name].sample_rows == 50_000 and minutes == 10
        else:  # the same limit as every Phase 5 row of that dataset
            limits = set(phase5.loc[phase5["dataset"] == name, "time_limit_seconds"])
            assert limits == {60 * minutes}, name
    assert cfg.autogluon_long.datasets == ["telco", "credit_card_fraud", "otto"]
    assert cfg.autogluon_long.minutes == 30 and cfg.autogluon_long.seed == 1
    assert len(plan_jobs(cfg, datasets)) == 7 * 3 * 4 + 3


def test_the_summary_compares_variants_and_autogluon_from_the_rows(tmp_path):
    from automl_agent.benchmark.final_summary import markdown

    def line(seed, variant, score, **extra):
        return {
            "dataset": "d",
            "seed": seed,
            "variant": variant,
            "tool": "autogluon" if variant.startswith("AG") else "ours",
            "status": "ok",
            "metric": "roc_auc",
            "score": score,
            "score_shown": score,
            "dummy_score": 0.5,
            "dummy_shown": 0.5,
            "train_rows_hash": "a",
            "test_rows_hash": "b",
            "dropped_columns": "{}",
            "llm_model": "m" if variant in ("A", "B") else "",
            "llm_calls": 2 if variant in ("A", "B") else 0,
            "best_round": 1 if variant == "A" else 0,
            "stop_code": "not_better",
            "tool_seconds": 60,
            **extra,
        }

    path = tmp_path / "final.csv"
    for item in [
        line(1, "C", 0.80),  # normalized 0.75
        line(1, "B", 0.90),  # 1.00: a tie
        line(1, "A", 0.94),  # 1.10: a win
        line(1, "AG", 0.90),
        line(2, "C", 0.0, status="failed", error="ValueError: boom"),
        line(2, "AG", 0.90),
    ]:
        append_row(path, item, FINAL_COLUMNS)
    no_phase5 = pd.DataFrame(columns=["dataset", "seed", "tool"])
    text = markdown(read_final(path), no_phase5, ["C", "B", "A"])
    assert "| d | ROC AUC |" in text
    assert "0.7500" in text and "1.1000" in text  # C and A normalized
    assert "| A | 1 | 0 | 0 | 1 |" in text and "| B | 0 | 1 | 0 | 1 |" in text
    assert "| A - B | B - C |" in text.replace(" | A - C", "")
    assert "0.1000" in text and "0.2500" in text  # A - B and B - C
    assert "- d seed 2 C: ValueError: boom" in text
    assert "Every variant and AutoGluon used C's rows and columns." in text
