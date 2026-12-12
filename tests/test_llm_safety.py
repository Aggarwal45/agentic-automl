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


# Phase 12 measures the agent, so these benchmark files may use the LLM client. Never its
# cache, make_client (which may add the cache and a fallback) or the planner.
PHASE_12_LLM_FILES = {"final.py", "strict_llm.py", "cli.py"}


def imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }


def test_the_benchmark_never_uses_the_llm_client_or_its_cache():
    for path in (PACKAGE / "benchmark").glob("*.py"):
        imports = imported_modules(path)
        assert "automl_agent.agent.planner" not in imports, path
        assert not {"AnswerCache", "make_client"} & imported_names(path), path
        if path.name in PHASE_12_LLM_FILES:
            continue
        assert not any(name.startswith("automl_agent.agent.llm") for name in imports), path
        assert "automl_agent.agent.providers" not in imports, path


def test_the_final_benchmark_builds_its_llm_client_without_a_cache():
    clients = 0
    for path in (PACKAGE / "benchmark").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "LLMClient":
                clients += 1
                cache = [k for k in node.keywords if k.arg == "cache"]
                assert cache and isinstance(cache[0].value, ast.Constant), path
                assert cache[0].value.value is None, path
    assert clients == 1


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
