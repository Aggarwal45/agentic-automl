"""Pydantic contracts between the LLM and our code (section 6 of PROJECT_PLAN.md).

Phase 1 adds the cleaning contract, Phase 2 the split contract, Phase 3 the task
and pipeline contracts, Phase 7 the review and the final explanation.
Plans use lists of objects instead of free-form dictionaries, because LLMs follow
that shape more reliably.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# pandas' default list of missing-value markers, plus "?" (used in the Adult dataset).
# Empty and whitespace-only cells are always treated as missing as well.
DEFAULT_MISSING_VALUES: list[str] = [
    "",
    "?",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
]

Currency = Literal["$", "€", "₹", "£"]
CURRENCY_SYMBOLS: tuple[str, ...] = ("$", "€", "₹", "£")

# A date format may only use these strptime codes and separators.
DATE_FORMAT_PATTERN = r"^(%[YymdbBHMS]|[ /.,:T-])+$"


class Strict(BaseModel):
    """Reject any field that we did not define."""

    model_config = ConfigDict(extra="forbid")


class NumberFormat(Strict):
    """How a column writes its numbers, for example "₹1,20,000" or "3,14"."""

    decimal: Literal[".", ","] = "."
    thousands: Literal["", ",", "."] = ""
    currency: Currency | None = None
    percent: bool = False  # "50%" is read as 0.5

    @model_validator(mode="after")
    def check_separators(self) -> "NumberFormat":
        if self.thousands == self.decimal:
            raise ValueError("thousands and decimal separators must differ")
        return self


class ParseNumber(Strict):
    action: Literal["parse_number"]
    column: str
    number_format: NumberFormat = NumberFormat()
    reason: str = Field(default="", max_length=200)


class ParseDate(Strict):
    action: Literal["parse_date"]
    column: str
    # Tried in order for every value, for example ["%Y-%m-%d", "%d/%m/%Y"]
    formats: list[Annotated[str, Field(pattern=DATE_FORMAT_PATTERN)]] = Field(
        min_length=1, max_length=10
    )
    reason: str = Field(default="", max_length=200)


class ValueMapping(Strict):
    source: str = Field(min_length=1, max_length=100)
    target: str = Field(min_length=1, max_length=100)


class MapValues(Strict):
    action: Literal["map_values"]
    column: str
    mapping: list[ValueMapping] = Field(min_length=1, max_length=200)
    ignore_case: bool = True
    reason: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def check_unique_sources(self) -> "MapValues":
        sources = [m.source.casefold() if self.ignore_case else m.source for m in self.mapping]
        if len(sources) != len(set(sources)):
            raise ValueError(f"map_values on '{self.column}': a source value appears twice")
        return self


class SetMissingOutsideRange(Strict):
    action: Literal["set_missing_outside_range"]
    column: str
    minimum: float | None = None
    maximum: float | None = None
    reason: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def check_range(self) -> "SetMissingOutsideRange":
        if self.minimum is None and self.maximum is None:
            raise ValueError("set_missing_outside_range needs a minimum, a maximum or both")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not be larger than maximum")
        return self


class TreatAsMissing(Strict):
    action: Literal["treat_as_missing"]
    column: str
    values: list[str] = Field(min_length=1, max_length=50)
    reason: str = Field(default="", max_length=200)


CleaningStep = Annotated[
    ParseNumber | ParseDate | MapValues | SetMissingOutsideRange | TreatAsMissing,
    Field(discriminator="action"),
]

TEXT_STEPS = {"map_values", "treat_as_missing"}
CONVERT_STEPS = {"parse_number", "parse_date"}


class CleaningPlan(Strict):
    """Every cleaning decision, saved with the model so new data is cleaned the same way."""

    strip_whitespace: bool = True
    missing_values: list[str] = Field(
        default_factory=lambda: list(DEFAULT_MISSING_VALUES), max_length=50
    )
    steps: list[CleaningStep] = Field(default=[], max_length=200)

    @model_validator(mode="after")
    def check_step_order(self) -> "CleaningPlan":
        converted: dict[str, str] = {}
        for step in self.steps:
            done = converted.get(step.column)
            if step.action in CONVERT_STEPS and done:
                raise ValueError(f"column '{step.column}' is converted twice")
            if step.action in TEXT_STEPS and done:
                raise ValueError(f"{step.action} on '{step.column}' must come before {done}")
            if step.action == "set_missing_outside_range" and done != "parse_number":
                raise ValueError(
                    f"set_missing_outside_range on '{step.column}' needs an earlier parse_number"
                )
            if step.action in CONVERT_STEPS:
                converted[step.column] = step.action
        return self


# ---------- Phase 2: split ----------

ProblemType = Literal["binary", "multiclass", "regression"]
SplitType = Literal["random", "stratified", "group", "time"]


class SplitConfig(Strict):
    """How the rows are split into training and test parts, and into CV folds."""

    target: str
    problem_type: ProblemType
    split: SplitType
    split_column: str | None = None
    seed: int

    @model_validator(mode="after")
    def check_split(self) -> "SplitConfig":
        # The same rules as TaskSpec in section 6.1 of PROJECT_PLAN.md.
        if self.split in {"group", "time"} and not self.split_column:
            raise ValueError(f"a {self.split} split needs split_column")
        if self.split in {"random", "stratified"} and self.split_column:
            raise ValueError("split_column is only used for a group or time split")
        if self.split == "stratified" and self.problem_type == "regression":
            raise ValueError("a stratified split is only for classification")
        if self.split_column == self.target:
            raise ValueError("the split column cannot be the target")
        return self


# ---------- Phase 3: task and pipeline plan (section 6.1) ----------

Metric = Literal[
    "roc_auc",
    "average_precision",
    "f1",
    "accuracy",
    "f1_macro",
    "log_loss",
    "rmse",
    "mae",
    "rmsle",
    "r2",
]
ModelName = Literal["linear", "random_forest", "xgboost", "lightgbm", "catboost"]

ALLOWED_METRICS: dict[str, set[str]] = {
    "binary": {"roc_auc", "average_precision", "f1", "accuracy", "log_loss"},
    "multiclass": {"f1_macro", "accuracy", "log_loss"},
    "regression": {"rmse", "mae", "rmsle", "r2"},
}


# Below this confidence the LLM says it is unsure. It must be below it when it lists
# other columns that could also be the target (TaskSpec.alternatives).
UNSURE_CONFIDENCE = 0.7
MAX_ALTERNATIVES = 5


class TaskSpec(Strict):
    supported: bool
    problem_type: ProblemType | None = None
    target: str | None = None
    positive_label: str | None = None
    metric: Metric | None = None
    # Only for a metric that is not the usual one: the exact words of the goal that ask
    # for it, for example "find as many churners as possible". Without them, our code
    # uses the usual metric (agent/default_plan.py, metric_rule).
    metric_quote: str | None = Field(default=None, max_length=200)
    split: SplitType = "random"
    split_column: str | None = None
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=500)
    # Other columns that could also be what the goal means, copied exactly. The user
    # is asked "Did you mean ...?" before anything is trained.
    alternatives: list[str] = Field(default_factory=list, max_length=MAX_ALTERNATIVES)

    @model_validator(mode="after")
    def check_complete(self) -> "TaskSpec":
        if not self.supported:
            if self.alternatives:
                raise ValueError("alternatives are only for supported tasks")
            return self
        if self.target in self.alternatives or len(set(self.alternatives)) < len(self.alternatives):
            raise ValueError("alternatives must be other columns than the target, each once")
        if self.alternatives and self.confidence >= UNSURE_CONFIDENCE:
            raise ValueError(
                f"with alternatives, confidence must be below {UNSURE_CONFIDENCE}: "
                "more than one column could match the goal"
            )
        if not (self.problem_type and self.target and self.metric):
            raise ValueError("supported tasks need problem_type, target and metric")
        if self.metric not in ALLOWED_METRICS[self.problem_type]:
            raise ValueError(f"{self.metric} does not fit {self.problem_type}")
        if self.split in {"group", "time"} and not self.split_column:
            raise ValueError(f"{self.split} split needs split_column")
        if self.split == "stratified" and self.problem_type == "regression":
            raise ValueError("stratified split is only for classification")
        return self


class DropColumn(Strict):
    column: str
    reason: str = Field(max_length=200)


class ImputeRule(Strict):
    column: str
    strategy: Literal["median", "mean", "most_frequent", "missing_label"]
    add_flag: bool = False


class EncodeRule(Strict):
    column: str
    method: Literal["onehot", "target", "ordinal", "tfidf"]


class NewFeature(Strict):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,40}$")
    op: Literal[
        "ratio",
        "difference",
        "sum",
        "product",
        "log1p",
        "date_parts",
        "text_length",
        "group_mean",
    ]
    # ratio, difference: [a, b] means a / b and a - b. group_mean: [group, value].
    inputs: list[str] = Field(min_length=1, max_length=2)


class PipelinePlan(Strict):
    drop: list[DropColumn] = []
    impute: list[ImputeRule] = []
    encode: list[EncodeRule] = []
    new_features: list[NewFeature] = Field(default=[], max_length=10)
    selection: Literal["none", "correlation", "importance"] = "none"
    imbalance: Literal["none", "class_weight", "oversample", "smote"] = "none"
    target_transform: Literal["none", "log1p"] = "none"
    models: list[ModelName] = Field(min_length=1, max_length=5)
    rationale: str = Field(max_length=800)


# ---------- Phase 7: the review of a round ----------
# The LLM does not write a whole new plan. It asks for small changes to the best plan,
# each with a reason, and our code applies them (agent/changes.py). So the decision
# log can say exactly what changed and why. There is no metric field: the metric is
# fixed by the confirmed task, and an unknown field is rejected.

Reason = Annotated[str, Field(min_length=5, max_length=200)]


class DropColumnChange(Strict):
    change: Literal["drop_column"]
    column: str
    reason: Reason


class UseColumnChange(Strict):
    """Undo a drop of an earlier round."""

    change: Literal["use_column"]
    column: str
    reason: Reason


class SetImputeChange(Strict):
    change: Literal["set_impute"]
    column: str
    strategy: Literal["median", "mean", "most_frequent", "missing_label"]
    add_flag: bool = False
    reason: Reason


class SetEncodeChange(Strict):
    change: Literal["set_encode"]
    column: str
    method: Literal["onehot", "target", "ordinal", "tfidf"]
    reason: Reason


class AddFeatureChange(Strict):
    change: Literal["add_feature"]
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,40}$")
    op: Literal[
        "ratio",
        "difference",
        "sum",
        "product",
        "log1p",
        "date_parts",
        "text_length",
        "group_mean",
    ]
    inputs: list[str] = Field(min_length=1, max_length=2)
    reason: Reason


class RemoveFeatureChange(Strict):
    change: Literal["remove_feature"]
    name: str
    reason: Reason


class SetSelectionChange(Strict):
    change: Literal["set_selection"]
    value: Literal["none", "correlation", "importance"]
    reason: Reason


class SetImbalanceChange(Strict):
    change: Literal["set_imbalance"]
    value: Literal["none", "class_weight", "oversample", "smote"]
    reason: Reason


class SetTargetTransformChange(Strict):
    change: Literal["set_target_transform"]
    value: Literal["none", "log1p"]
    reason: Reason


class SetModelsChange(Strict):
    change: Literal["set_models"]
    models: list[ModelName] = Field(min_length=1, max_length=5)
    reason: Reason


PlanChange = Annotated[
    DropColumnChange
    | UseColumnChange
    | SetImputeChange
    | SetEncodeChange
    | AddFeatureChange
    | RemoveFeatureChange
    | SetSelectionChange
    | SetImbalanceChange
    | SetTargetTransformChange
    | SetModelsChange,
    Field(discriminator="change"),
]

MAX_CHANGES = 3


class Review(Strict):
    diagnosis: str = Field(max_length=800)
    action: Literal["stop", "revise"]
    changes: list[PlanChange] = Field(default=[], max_length=MAX_CHANGES)

    @model_validator(mode="after")
    def check_changes(self) -> "Review":
        if self.action == "revise" and not self.changes:
            raise ValueError("revise needs at least one change")
        if self.action == "stop" and self.changes:
            raise ValueError("stop must come without changes")
        return self


class Explanation(Strict):
    """The final summary for the user (agent/reporter.py checks every number in it)."""

    text: str = Field(min_length=20, max_length=1000)
