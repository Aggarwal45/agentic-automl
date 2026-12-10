"""Check a PipelinePlan against the real data (section 6.2 of PROJECT_PLAN.md).

Pydantic checks the shape. These functions check the plan against the real columns.
The error texts will be sent back to the LLM (Phase 6), so they must be clear.
"""

from automl_agent.schemas import PipelinePlan, TaskSpec

TWO_INPUT_OPS = {"ratio", "difference", "sum", "product", "group_mean"}
NUMBER_OPS = {"ratio", "difference", "sum", "product", "log1p"}


def validate_plan(plan: PipelinePlan, task: TaskSpec, columns: set[str]) -> list[str]:
    """Return a list of problems. An empty list means that the plan is valid."""
    errors: list[str] = []
    features = columns - {task.target}

    used = [("drop", d.column) for d in plan.drop]
    used += [("impute", r.column) for r in plan.impute]
    used += [("encode", r.column) for r in plan.encode]
    used += [("new_features", c) for f in plan.new_features for c in f.inputs]
    for section, column in used:
        if column == task.target:
            errors.append(f"{section}: the target '{column}' cannot be used")
        elif column not in features:
            errors.append(f"{section}: column '{column}' does not exist")

    dropped = {d.column for d in plan.drop}
    if features and features <= dropped:
        errors.append("drop: at least one feature must remain")

    names: set[str] = set()
    for f in plan.new_features:
        needed = 2 if f.op in TWO_INPUT_OPS else 1
        if len(f.inputs) != needed:
            errors.append(f"new_features: '{f.op}' needs {needed} input(s)")
        if f.name in columns or f.name in names:
            errors.append(f"new_features: name '{f.name}' is already used")
        names.add(f.name)

    if task.problem_type == "regression" and plan.imbalance != "none":
        errors.append("imbalance: must be 'none' for regression")
    if task.problem_type != "regression" and plan.target_transform != "none":
        errors.append("target_transform: must be 'none' for classification")
    return errors


def check_plan_against_data(
    plan: PipelinePlan, kinds: dict[str, str], forbidden: dict[str, str]
) -> list[str]:
    """Problems that need the column kinds and the columns we never train on.

    kinds: column -> "number", "category", "date", "text", "id" or "constant".
    forbidden: column -> reason, for ID columns, the group column and leaks.
    A forbidden column may be listed in "drop" (harmless), but never used.
    """
    errors: list[str] = []
    used = [("impute", r.column) for r in plan.impute]
    used += [("encode", r.column) for r in plan.encode]
    used += [(f"new_features '{f.name}'", c) for f in plan.new_features for c in f.inputs]
    for section, column in used:
        if column in forbidden:
            errors.append(f"{section}: column '{column}' cannot be used ({forbidden[column]})")

    encoded = {r.column for r in plan.encode}
    for rule in plan.impute:
        is_number = kinds.get(rule.column) == "number"
        if rule.strategy in {"median", "mean"} and not is_number:
            errors.append(f"impute: '{rule.strategy}' needs a number column, not '{rule.column}'")
        elif rule.strategy in {"median", "mean"} and rule.column in encoded:
            errors.append(
                f"impute: '{rule.strategy}' cannot be used on '{rule.column}', because it is "
                "encoded as a category; use most_frequent or missing_label"
            )
        if rule.strategy == "missing_label" and is_number and rule.column not in encoded:
            errors.append(
                f"impute: missing_label on the number column '{rule.column}' needs an encode "
                "rule for it; otherwise use median, mean or most_frequent"
            )
    for rule in plan.encode:
        kind = kinds.get(rule.column)
        if kind == "date":
            errors.append(f"encode: '{rule.column}' is a date; use the date_parts feature")
        if rule.method == "tfidf" and kind not in {"text", "category"}:
            errors.append(f"encode: tfidf needs a text column, not '{rule.column}'")
    for f in plan.new_features:
        errors += _feature_kind_errors(f.name, f.op, f.inputs, kinds)
    return errors


def _feature_kind_errors(name: str, op: str, inputs: list[str], kinds: dict[str, str]) -> list:
    wrong: list[str] = []
    need = ""
    if op in NUMBER_OPS:
        wrong = [c for c in inputs if kinds.get(c) != "number"]
        need = "number"
    elif op == "date_parts":
        wrong = [c for c in inputs if kinds.get(c) != "date"]
        need = "date"
    elif op == "text_length":
        wrong = [c for c in inputs if kinds.get(c) not in {"text", "category"}]
        need = "text"
    elif op == "group_mean" and len(inputs) == 2:
        wrong = [inputs[1]] if kinds.get(inputs[1]) != "number" else []
        need = "number (the second input of group_mean is the value to average)"
    if not wrong:
        return []
    listed = ", ".join(f"'{c}'" for c in wrong if c in kinds)
    return [f"new_features '{name}': {op} needs {need} columns, not {listed}"] if listed else []
