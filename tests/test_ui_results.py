"""Phase 10 fixes: the comparison table shows the score before and after tuning, and
yes/no problems show the report's threshold table (out-of-fold training predictions)."""

from automl_agent.ui.results import comparison_rows, threshold_rows


def method(name: str, cv: float | None, *, winner=False, tuned=False, ok=True, error=None):
    return {
        "name": name,
        "idea": "an idea",
        "ok": ok,
        "cv": cv,
        "spread": 0.01,
        "seconds": 1.234,
        "error": error,
        "tuned": tuned,
        "winner": winner,
    }


def test_tuned_methods_show_the_score_before_and_after_tuning():
    view = {
        "comparison": [
            method("CatBoost", 0.84, winner=True, tuned=True),
            method("LightGBM", 0.83, tuned=True),
            method("Logistic regression", 0.80),
            method("XGBoost", None, ok=False, error="out of time"),
        ],
        "tuning": [
            {"name": "CatBoost", "default": 0.84, "best": 0.851},
            {"name": "LightGBM", "default": 0.83, "best": 0.846},
        ],
    }
    rows = {row["method"]: row for row in comparison_rows(view)}
    assert rows["CatBoost"]["score before tuning (CV)"] == 0.84
    assert rows["CatBoost"]["score after tuning (CV)"] == 0.851  # as in "why the winner won"
    assert rows["CatBoost"]["note"] == "winner"
    assert rows["LightGBM"]["score after tuning (CV)"] == 0.846
    assert rows["Logistic regression"]["score after tuning (CV)"] is None  # not tuned
    assert rows["XGBoost"]["note"] == "did not finish: out of time"


def test_the_threshold_table_reads_like_the_report():
    table = [
        {
            "threshold": 0.3,
            "real_positives": 50,
            "found": 45,
            "found_share": 0.9,
            "answered": 90,
            "right_share": 0.5,
            "rows": 200,
            "marked_share": 0.45,
        },
        {
            "threshold": 0.5,
            "real_positives": 50,
            "found": 30,
            "found_share": 0.6,
            "answered": 40,
            "right_share": 0.75,
            "rows": 200,
            "marked_share": 0.2,
        },
        {
            "threshold": 0.95,
            "real_positives": 50,
            "found": 0,
            "found_share": 0.0,
            "answered": 0,
            "right_share": None,
            "rows": 200,
            "marked_share": 0.0,
        },
    ]
    rows = threshold_rows(table, used=0.5, positive="yes")
    assert [r["threshold"] for r in rows] == ["30%", "50%", "95%"]
    assert rows[0]["real 'yes' rows found"] == "45 of 50 (90%)"
    assert rows[0]["'yes' answers that are right"] == "45 of 90 (50%)"
    assert rows[0]["rows marked 'yes'"] == "90 of 200 (45%)"
    assert [r[""] for r in rows] == ["", "used by the model", ""]
    assert rows[2]["'yes' answers that are right"] == "no 'yes' answers"
