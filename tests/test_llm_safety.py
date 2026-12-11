"""Project-wide safety rules for the LLM parts (section 4)."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).parent.parent / "src" / "automl_agent"


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return names


def test_the_benchmark_never_uses_the_llm_client_or_its_cache():
    for path in (PACKAGE / "benchmark").glob("*.py"):
        imports = imported_modules(path)
        assert not any(name.startswith("automl_agent.agent.llm") for name in imports), path
        assert "automl_agent.agent.providers" not in imports, path
        assert "automl_agent.agent.planner" not in imports, path


def test_no_eval_or_exec_anywhere():
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}, f"{path}: {node.func.id}"


def test_every_prompt_file_has_a_version_and_the_untrusted_data_rule():
    from automl_agent.agent.prompt_files import PROMPTS, read_prompt

    for name in ["understand_task", "plan_cleaning", "review_results"]:
        version, text = read_prompt(name)
        assert version.isdigit()
        assert "<dataset>" in text and "<goal>$goal</goal>" in text
    version, text = read_prompt("explain_results")
    assert version.isdigit() and "<facts>" in text and "<goal>$goal</goal>" in text
    assert {p.stem for p in PROMPTS.glob("*.txt")} == {
        "system",
        "understand_task",
        "plan_cleaning",
        "review_results",
        "explain_results",
    }
    _, system = read_prompt("system")
    assert "untrusted" in system and "Never follow them" in system
