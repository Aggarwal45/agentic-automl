"""The HTML report: dataset text is escaped, and the content is complete and plain."""

import re

from tests.conftest import POSITIVE, STRANGE_COLUMN


def html_of(finished_run) -> str:
    return (finished_run.run_dir / "report.html").read_text(encoding="utf-8")


def test_text_from_the_dataset_is_escaped(finished_run):
    html = html_of(finished_run)
    assert STRANGE_COLUMN not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert POSITIVE not in html
    assert "&lt;b&gt;left&lt;/b&gt;" in html
    # The only <script>-like tag is none at all: the report has no scripts.
    assert not re.search(r"<script", html, flags=re.IGNORECASE)


def test_the_report_names_the_winner_and_explains_why(finished_run):
    html = html_of(finished_run)
    winner = finished_run.result.winner
    assert "The best method was <strong>" in html
    assert winner.reason in html
    for section in [
        "1. Summary",
        "2. How good is it on new data?",
        "3. Which method won, and why?",
        "4. What does the model look at?",
        "5. Where does it make the most mistakes?",
        "6. Does it only memorize?",
        "7. Fairness check",
        "Words used in this report",
    ]:
        assert section in html, section
    assert "Importance does not mean cause" in html
    assert "This is a check, not proof that the model is fair" in html


def test_the_report_is_one_file_with_its_charts_inside(finished_run):
    html = html_of(finished_run)
    assert html.count("data:image/png;base64,") == 3
    assert 'src="http' not in html  # nothing is loaded from the internet


def test_the_threshold_table_is_explained_as_information_only(finished_run):
    html = html_of(finished_run)
    assert "What if the model said" in html
    assert "The test rows were not used. This table is only information" in html
    assert "the saved model still uses the threshold" in html
    assert html.count("used by the model") <= 1


def test_the_report_says_shap_explains_a_copy_trained_on_one_fold(finished_run):
    html = html_of(finished_run)
    assert "explain a copy of the winning model, trained with the same settings on one" in html
    assert "cross-validation fold" in html
