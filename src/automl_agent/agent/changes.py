"""Apply the changes of a review to the best plan (Phase 7).

The LLM never writes a whole plan in a review. It asks for small changes, each with a
reason. Our code applies them here, so we always know exactly what changed. A change
that cannot be applied gives a clear error, which is sent back to the LLM.
"""

import json

from pydantic import ValidationError

from automl_agent.schemas import (
    AddFeatureChange,
    DropColumn,
    DropColumnChange,
    EncodeRule,
    ImputeRule,
    NewFeature,
    PipelinePlan,
    RemoveFeatureChange,
    SetEncodeChange,
    SetImbalanceChange,
    SetImputeChange,
    SetModelsChange,
    SetSelectionChange,
    SetTargetTransformChange,
    UseColumnChange,
)

MAX_RATIONALE = 800

OP_WORDS = {
    "ratio": "ratio of",
    "difference": "difference of",
    "sum": "sum of",
    "product": "product of",
    "log1p": "log1p of",
    "date_parts": "date parts of",
    "text_length": "text length of",
    "group_mean": "group mean of",
}


def apply_changes(
    plan: PipelinePlan, changes: list, rationale: str
) -> tuple[PipelinePlan | None, list[str]]:
    """The new plan, or None and the errors to send back."""
    data = plan.model_dump()
    errors: list[str] = []
    for number, change in enumerate(changes, start=1):
        problem = _apply(data, change)
        if problem:
            errors.append(f"changes.{number - 1} ({change.change}): {problem}")
    if errors:
        return None, errors
    data["rationale"] = rationale[:MAX_RATIONALE]
    try:
        return PipelinePlan.model_validate(data), []
    except ValidationError as error:
        found = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()]
        return None, [f"the changed plan is not valid: {e}" for e in found]


def _apply(data: dict, change) -> str | None:
    """Change the plan data in place. Returns a problem, or None."""
    match change:
        case DropColumnChange(column=column, reason=reason):
            if column in _dropped(data):
                return f"'{column}' is already dropped"
            data["drop"].append(DropColumn(column=column, reason=reason).model_dump())
        case UseColumnChange(column=column):
            if column not in _dropped(data):
                return f"'{column}' is not dropped by the plan, so it cannot be used again"
            data["drop"] = [d for d in data["drop"] if d["column"] != column]
        case SetImputeChange(column=column, strategy=strategy, add_flag=flag):
            rule = ImputeRule(column=column, strategy=strategy, add_flag=flag).model_dump()
            return _set_rule(data, "impute", rule)
        case SetEncodeChange(column=column, method=method):
            return _set_rule(data, "encode", EncodeRule(column=column, method=method).model_dump())
        case AddFeatureChange(name=name, op=op, inputs=inputs):
            if name in {f["name"] for f in data["new_features"]}:
                return f"the plan already has a new feature '{name}'"
            feature = NewFeature(name=name, op=op, inputs=inputs).model_dump()
            data["new_features"].append(feature)
        case RemoveFeatureChange(name=name):
            if name not in {f["name"] for f in data["new_features"]}:
                return f"the plan has no new feature '{name}'"
            data["new_features"] = [f for f in data["new_features"] if f["name"] != name]
        case SetSelectionChange(value=value):
            return _set_value(data, "selection", value)
        case SetImbalanceChange(value=value):
            return _set_value(data, "imbalance", value)
        case SetTargetTransformChange(value=value):
            return _set_value(data, "target_transform", value)
        case SetModelsChange(models=models):
            if sorted(models) == sorted(data["models"]):
                return "the plan already uses exactly these models"
            data["models"] = list(dict.fromkeys(models))
    return None


def _dropped(data: dict) -> set[str]:
    return {d["column"] for d in data["drop"]}


def _set_rule(data: dict, section: str, rule: dict) -> str | None:
    """Replace the rule of this column, or add one."""
    old = [r for r in data[section] if r["column"] == rule["column"]]
    if old == [rule]:
        return f"the plan already has this {section} rule for '{rule['column']}'"
    data[section] = [r for r in data[section] if r["column"] != rule["column"]] + [rule]
    return None


def _set_value(data: dict, name: str, value: str) -> str | None:
    if data[name] == value:
        return f"the plan already uses {name} '{value}'"
    data[name] = value
    return None


# ---------- comparing and describing plans ----------


def plan_key(plan: PipelinePlan) -> str:
    """The same text for plans that train the same way: order, reasons and the
    rationale do not matter."""
    data = plan.model_dump(exclude={"rationale"})
    data["drop"] = sorted(d["column"] for d in data["drop"])
    for section in ("impute", "encode"):
        data[section] = sorted(data[section], key=lambda r: r["column"])
    data["new_features"] = sorted(data["new_features"], key=lambda f: f["name"])
    data["models"] = sorted(data["models"])
    return json.dumps(data, sort_keys=True)


def describe(change) -> str:
    """What one change does, in plain words (without its reason)."""
    match change:
        case DropColumnChange(column=column):
            return f"drop '{column}'"
        case UseColumnChange(column=column):
            return f"use '{column}' again"
        case SetImputeChange(column=column, strategy=strategy, add_flag=flag):
            return f"fill missing '{column}' with {strategy}" + (" + a flag" if flag else "")
        case SetEncodeChange(column=column, method=method):
            return f"encode '{column}' with {method}"
        case AddFeatureChange(name=name, op=op, inputs=inputs):
            return f"add '{name}' = {OP_WORDS[op]} {', '.join(inputs)}"
        case RemoveFeatureChange(name=name):
            return f"remove the feature '{name}'"
        case SetSelectionChange(value=value):
            return f"feature selection: {value}"
        case SetImbalanceChange(value=value):
            return f"class imbalance: {value}"
        case SetTargetTransformChange(value=value):
            return f"target transform: {value}"
        case SetModelsChange(models=models):
            return f"models: {', '.join(models)}"
    return change.change
