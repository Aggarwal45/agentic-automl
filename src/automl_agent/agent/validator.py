"""Check a PipelinePlan against the real data (section 6.2 of PROJECT_PLAN.md).

Pydantic checks the shape. These functions check the plan against the real columns.
The error texts will be sent back to the LLM (Phase 6), so they must be clear.
"""

import pandas as pd

from automl_agent.data.profiler import DatasetProfile
from automl_agent.ml.pipeline import MAX_MISSING_SHARE
from automl_agent.schemas import PipelinePlan, TaskSpec

ONEHOT_LIMIT = 50  # onehot makes one column per value: more values need target encoding
MAX_CLASSES = 100  # more classes than this: probably a number, so regression
SHOWN_COLUMNS = 40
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


def check_plan_against_rows(plan: PipelinePlan, train: pd.DataFrame, target: str) -> list[str]:
    """Problems that need the training rows: too many values for onehot, and a column
    that is mostly missing but used without an impute rule."""
    errors: list[str] = []
    imputed = {r.column for r in plan.impute}
    dropped = {d.column for d in plan.drop}
    for rule in plan.encode:
        column = rule.column
        if column == target or column not in train.columns:
            continue  # validate_plan already says why
        values = train[column]
        n_values = int(values.nunique(dropna=True))
        if rule.method == "onehot" and n_values > ONEHOT_LIMIT:
            errors.append(
                f"encode: onehot on '{column}' is not allowed: it has {n_values} different "
                f"values in the training rows (onehot is allowed up to {ONEHOT_LIMIT}). "
                "Use target encoding or drop the column"
            )
        missing = float(values.isna().mean())
        if missing > MAX_MISSING_SHARE and column not in imputed and column not in dropped:
            errors.append(
                f"encode: '{column}' is {missing:.0%} missing in the training rows (more than "
                f"{MAX_MISSING_SHARE:.0%}); add an impute rule for it (for example "
                "missing_label) or drop it"
            )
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


def check_task_against_data(
    task: TaskSpec, profile: DatasetProfile, data: pd.DataFrame
) -> list[str]:
    """Problems between an understood task and the real data. Empty: the task fits.

    profile: the whole-file profile. data: the loaded table of text values.
    The texts are sent back to the LLM, and shown to the user if they remain.
    """
    if not task.supported:
        return []
    columns = {c.name: c for c in profile.columns}
    target = columns.get(task.target)
    if target is None:
        names = ", ".join(f"'{n}'" for n in list(columns)[:SHOWN_COLUMNS])
        return [f"target: column '{task.target}' does not exist. Columns: {names}"]
    errors = _type_errors(task, target)
    errors += _label_errors(task, data[task.target], profile.missing_values)
    errors += _split_errors(task, columns)
    errors += _alternative_errors(task, columns)
    return errors


def _alternative_errors(task: TaskSpec, columns: dict) -> list[str]:
    """Every other possible target must be a column that could be predicted."""
    errors = []
    for name in task.alternatives:
        column = columns.get(name)
        if column is None:
            errors.append(f"alternatives: column '{name}' does not exist")
        elif column.kind in {"id", "constant"}:
            errors.append(f"alternatives: '{name}' cannot be predicted ({column.kind} column)")
    return errors


def _type_errors(task: TaskSpec, target) -> list[str]:
    name, n = target.name, target.n_unique
    if target.kind in {"id", "constant"}:
        what = "an ID column" if target.kind == "id" else "the same in every row"
        return [f"target: '{name}' is {what}, so it cannot be predicted"]
    errors = []
    if task.problem_type == "binary" and n != 2:
        errors.append(
            f"problem_type: binary needs exactly 2 values in '{name}', but it has {n} "
            "(missing values not counted)"
        )
    if task.problem_type == "multiclass" and n < 3:
        errors.append(f"problem_type: multiclass needs at least 3 classes; '{name}' has {n}")
    if task.problem_type == "multiclass" and n > MAX_CLASSES:
        errors.append(
            f"problem_type: '{name}' has {n} different values, too many classes; "
            "if it is a number, use regression"
        )
    if task.problem_type == "regression" and target.kind != "number":
        errors.append(
            f"problem_type: regression needs a numeric target, but '{name}' holds "
            f"{target.kind} values"
        )
    if task.metric == "rmsle" and target.minimum is not None and target.minimum < 0:
        errors.append(
            f"metric: rmsle needs a target without negative values; '{name}' goes down to "
            f"{target.minimum:g}"
        )
    return errors


def _label_errors(task: TaskSpec, values: pd.Series, missing: list[str]) -> list[str]:
    label = task.positive_label
    if label is None:
        return []
    if task.problem_type != "binary":
        return ["positive_label: only for binary problems; use null"]
    present = values.dropna().astype(str).str.strip()
    classes = sorted(set(present[~present.isin(missing) & (present != "")]))
    if label not in classes:
        shown = ", ".join(f"'{c}'" for c in classes[:10])
        return [f"positive_label: '{label}' is not a value of '{task.target}'. Values: {shown}"]
    return []


def _split_errors(task: TaskSpec, columns: dict) -> list[str]:
    column = task.split_column
    if column is None:
        return []
    if task.split in {"random", "stratified"}:
        return ["split_column: only used for a group or time split; use null"]
    if column not in columns:
        return [f"split_column: column '{column}' does not exist"]
    if column == task.target:
        return ["split_column: the split column cannot be the target"]
    if task.split == "time" and columns[column].kind not in {"date", "number"}:
        return [f"split_column: a time split needs a date or number column, not '{column}'"]
    return []
