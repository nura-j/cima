"""The discovery tasks and their labels."""

from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Sequence

from data_generation.causalgym.config import CAUSALGYM_FAMILIES

SEMANTIC_ROLES = "SemanticRoles"
FACTUAL = "Factual"
CAUSALGYM = "CausalGym"


@dataclass(frozen=True)
class Task:
    """A task and the labels stored with each of its circuits.

    name is the split-file stem (lower-cased) and the record name; for a
    prompt variant it carries the suffix, e.g. 'Goal_v1'. operation_type and
    logical_category are optional labels for the later stages.
    """

    name: str
    family: str
    role: str
    operation_type: Optional[str] = None
    logical_category: Optional[str] = None

    @property
    def key(self) -> str:
        return self.name.lower()

    def variant(self, v: str) -> "Task":
        return replace(self, name=f"{self.name}_{v}")


def _role(name: str) -> Task:
    return Task(name, SEMANTIC_ROLES, name, "binding", "ROLE")


def _factual(attribute: str) -> Task:
    return Task(f"Factual_{attribute}", FACTUAL, attribute, "recall")


def _causalgym(task: str, family: str) -> Task:
    # the phenomenon (agreement, npi, filler_gap, ...) is the operation type
    return Task(f"CG_{task}", CAUSALGYM, task, family)


TASKS: List[Task] = [
    Task("IOI", "IOI", "IOI", "selection", "PREDICATE"),
    Task("GreaterThan", "GreaterThan", "GreaterThan", "comparison", "OPERATOR"),
    *[_role(r) for r in ("Location", "Time", "Path", "Beneficiary",
                         "Goal", "Instrument", "Source", "Topic")],
    Task("SVA", "SVA", "SVA", "agreement"),
    *[_factual(a) for a in ("Country", "Continent", "Language")],
    *[_causalgym(t, f) for f, ts in CAUSALGYM_FAMILIES.items() for t in ts],
]

TASK_NAMES = [t.name for t in TASKS]


def get_task(name: str) -> Task:
    """Task by name, ignoring case ('ioi', 'factual_country')."""
    for t in TASKS:
        if t.key == name.lower():
            return t
    raise KeyError(f"unknown task {name!r}; choose from {TASK_NAMES}")


def select_tasks(names: Optional[Iterable[str]] = None,
                 variants: Sequence[str] = ()) -> List[Task]:
    """Tasks by name (all tasks when names is None), expanded to one task per variant."""
    tasks = TASKS if names is None else [get_task(n) for n in names]
    if variants:
        tasks = [t.variant(v) for t in tasks for v in variants]
    return list(tasks)
