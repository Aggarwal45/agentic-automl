"""Phase 7: the final explanation. Every number in the LLM text is checked."""

import json

import pytest

from automl_agent.agent.fake_llm import FakeBackend, FakeClock
from automl_agent.agent.llm_client import LLMClient
from automl_agent.agent.numbers import mark_unchecked, matches, numbers_in, wrong_numbers
from automl_agent.agent.reporter import explain, facts_text, read_facts, template_text

LOG = {
    "metric": "accuracy",
    "metric_name": "accuracy",
    "max_llm_rounds": 3,
    "rounds": [
        {
            "number": 0,
            "made_by": "default plan",
            "diagnosis": "",
            "changes": [],
            "best_model": "catboost",
            "score": 0.8412,
            "spread": 0.0289,
            "fold_scores": [0.839, 0.874, 0.803, 0.817, 0.873],
            "gain": None,
            "needed": None,
            "kept": True,
            "outcome": "Round 0",
            "seconds": 30.0,
        },
        {
            "number": 1,
            "made_by": "groq (gpt-oss-120b)",
            "diagnosis": "The gap is 0.99, so drop Ticket.",
            "changes": [{"what": "drop 'Ticket'", "why": "it scores 0.77 alone"}],
            "best_model": "catboost",
            "score": 0.8315,
            "spread": 0.01,
            "fold_scores": [0.825, 0.839, 0.831, 0.817, 0.845],
            "gain": -0.0097,
            "needed": 0.0071,
            "kept": False,
            "outcome": "Round 1",
            "seconds": 30.0,
        },
    ],
    "best_round": 0,
    "stop_code": "not_better",
    "stop_reason": "Round 1 was not better than round 0, so round 0's plan stays.",
}


@pytest.fixture
def run_dir(tmp_path):
    files = {
        "task.json": {"target": "Survived", "metric": "accuracy", "problem_type": "binary"},
        "winner.json": {"model": "catboost", "mean": 0.8384812, "std": 0.0005549},
        "split.json": {"rows_train": 712, "rows_test": 179, "n_folds": 5},
        "agent_log.json": LOG,
        "test/scores.json": {
            "shown": 0.8100559,
            "interval": [0.7486034, 0.8659218],
            "rows": 179,
            "dummy_shown": 0.6145251,
        },
    }
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def facts(run_dir) -> str:
    return facts_text(read_facts(run_dir))


def client_with(*replies) -> tuple[LLMClient, FakeBackend]:
    fake = FakeBackend(list(replies))
    clock = FakeClock()
    return LLMClient([fake], clock=clock, sleep=clock.sleep), fake


def text(words: str) -> str:
    return json.dumps({"text": words})


GOOD = (
    "The default plan (round 0) was kept, because round 1 was not better on the same 5 folds. "
    "CatBoost won with a CV accuracy of 0.838 after tuning. On 179 test rows it scored 0.81, "
    "95% range 0.749 to 0.866, against 0.61 for a simple guess."
)


def test_numbers_are_found_but_not_digits_inside_words():
    found = [(t, v, d, p) for t, v, d, p in numbers_in("0.84, 7,043 rows, 95% log1p f1 xgboost 5")]
    assert found == [
        ("0.84", 0.84, 2, False),
        ("7,043", 7043.0, 0, False),
        ("95%", 95.0, 0, True),
        ("5", 5.0, 0, False),
    ]


def test_a_correct_explanation_with_95_percent_range_and_5_folds_is_used(run_dir):
    assert wrong_numbers(GOOD, facts(run_dir)) == []
    client, fake = client_with(text(GOOD))
    found = explain(client, "predict who survived", run_dir)
    assert found.source == "llm" and found.text == GOOD
    assert found.provider == "fake" and len(fake.requests) == 1


def test_rounding_is_allowed_but_an_invented_number_is_not(run_dir):
    known = facts(run_dir)
    assert wrong_numbers("CV accuracy 84.1% or 0.84 or 0.8412", known) == []
    assert wrong_numbers("the 712 training rows", known) == []
    assert wrong_numbers("accuracy of 0.85", known) == ["0.85"]
    assert wrong_numbers("it improved by 12%", known) == ["12%"]


def test_whole_numbers_stand_only_for_whole_facts_or_big_numbers():
    assert matches(52, 0, False, 51.7, False)  # "52" for an RMSE of 51.7
    assert not matches(1, 0, False, 0.84, False)  # "1" never stands for 0.84
    assert not matches(4, 0, False, 5, True)


def test_a_number_from_an_llm_text_never_becomes_a_fact(run_dir):
    known = facts(run_dir)
    assert "0.99" not in known and "0.77" not in known  # diagnosis and reasons are left out
    assert wrong_numbers("the gap was 0.99", known) == ["0.99"]


def test_an_invented_number_is_sent_back_once_then_the_standard_text_is_used(run_dir):
    client, fake = client_with(
        text("CatBoost reached 0.91 on the test rows."), text("It got 0.95.")
    )
    found = explain(client, "predict who survived", run_dir)
    assert len(fake.requests) == 2  # one answer and one retry
    assert "these numbers are not in <facts>: 0.91" in fake.requests[1][-1]["content"]
    assert found.source == "template"
    assert found.text == template_text(read_facts(run_dir))


def test_a_wrong_number_fixed_on_the_retry_is_used(run_dir):
    client, fake = client_with(text("CatBoost reached 0.91 on the test rows."), text(GOOD))
    found = explain(client, "predict who survived", run_dir)
    assert found.source == "llm" and found.text == GOOD


def test_the_standard_text_passes_its_own_check(run_dir):
    standard = template_text(read_facts(run_dir))
    assert wrong_numbers(standard, facts(run_dir)) == []
    assert "kept round 0" in standard and "95% range 0.7486 to 0.8659" in standard
    assert explain(LLMClient([]), "goal", run_dir).source == "template"


def test_the_facts_hold_only_numbers_from_the_saved_results(run_dir):
    known = facts(run_dir)
    for part in [
        "Training rows: 712. Test rows: 179. CV folds: 5",
        "Plans trained by the agent: 2.",
        "Round 0 (default plan; no changes): best model catboost, CV accuracy 0.8412",
        "Round 1 (groq (gpt-oss-120b); drop 'Ticket'): best model catboost, CV accuracy 0.8315",
        "Mean gain over the folds -0.0097, needed more than 0.0071. Not kept.",
        "Winner after tuning: catboost, CV accuracy 0.8385",
        "Test accuracy: 0.8101, 95% range 0.7486 to 0.8659, on 179 test rows",
    ]:
        assert part in known


def test_numbers_that_are_not_facts_are_marked_not_checked():
    known = "gap 0.1050, recall 0.72, 571 values, 5 folds"
    text = "A gap of 0.105 and recall 0.72; 571 values; the gap is 0.31 over 6 folds."
    assert mark_unchecked(text, known) == (
        "A gap of 0.105 and recall 0.72; 571 values; the gap is 0.31 [not checked] "
        "over 6 [not checked] folds."
    )
    assert mark_unchecked("no numbers here, only log1p", known) == "no numbers here, only log1p"
