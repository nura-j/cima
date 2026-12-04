"""Learning one architectural signature per task from labelled circuits.

Pool A and Pool B propose candidate clauses from the training circuits of a
task (positives) and of the other tasks (negatives). Each pool's clause is
the one with the highest training F1, ties going to the shorter clause and
then to the clause text; A+B takes the better of the two the same way.
"""

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .clauses import evaluate_pool_a, rule_length
from .config import ILPConfig
from .pool_a import generate_pool_a
from .pool_b import find_witness, generate_pool_b, is_pool_b, parse
from .records import CircuitExample

EMPTY_CLAUSE = "arch_empty(C) :- size(C,N), N < 0."


def covers(clause: str, example: CircuitExample) -> bool:
    """Whether the circuit satisfies the clause (it is in the clause's class)."""
    if is_pool_b(clause):
        return find_witness(parse(clause), example.graph) is not None
    return evaluate_pool_a(clause, example.features, example.raw)


def witness(clause: str, example: CircuitExample) -> Optional[Dict[str, str]]:
    """Components that satisfy a Pool B clause ({variable: node}); {} for a
    satisfied Pool A clause; None if the circuit does not satisfy it."""
    if is_pool_b(clause):
        return find_witness(parse(clause), example.graph)
    return {} if covers(clause, example) else None


def coverage(clause: str, examples: Sequence[CircuitExample]) -> np.ndarray:
    return np.array([covers(clause, e) for e in examples], dtype=bool)


def f1_counts(truth, predicted) -> Dict[str, float]:
    y, p = np.asarray(truth, dtype=bool), np.asarray(predicted, dtype=bool)
    tp, fp = int(np.sum(y & p)), int(np.sum(~y & p))
    fn, tn = int(np.sum(y & ~p)), int(np.sum(~y & ~p))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0}


@dataclass
class LearnedClause:
    clause: str
    pool: str
    train_f1: float
    length: int

    def to_dict(self) -> Dict:
        return asdict(self)


def select(candidates: Sequence[str], pool: str, examples: Sequence[CircuitExample],
           truth) -> LearnedClause:
    """Candidate with the best training F1, then the fewest atoms, then the smallest text."""
    best = None
    for clause in candidates:
        f1 = f1_counts(truth, coverage(clause, examples))["f1"]
        key = (-f1, rule_length(clause), clause, pool)
        if best is None or key < best[0]:
            best = (key, LearnedClause(clause, pool, f1, rule_length(clause)))
    return best[1] if best else LearnedClause(EMPTY_CLAUSE, "empty", 0.0, 2)


def better(a: LearnedClause, b: LearnedClause) -> LearnedClause:
    return min((a, b), key=lambda r: (-r.train_f1, r.length, r.clause, r.pool))


@dataclass
class Signature:
    """The learned clauses of one task: Pool A, Pool B and the better of the two."""
    task: str
    A: LearnedClause
    B: LearnedClause
    best: LearnedClause
    candidates_A: List[str] = field(default_factory=list)
    candidates_B: List[str] = field(default_factory=list)
    search: Dict = field(default_factory=dict)   # Pool B search statistics

    def to_dict(self, with_candidates: bool = False) -> Dict:
        out = {"task": self.task, "A": self.A.to_dict(), "B": self.B.to_dict(),
               "A+B": self.best.to_dict(), "n_A": len(self.candidates_A),
               "n_B": len(self.candidates_B), "search": self.search}
        if with_candidates:
            out.update(candidates_A=self.candidates_A, candidates_B=self.candidates_B)
        return out


class SignatureLearner:
    """Learns a task's signature from positive and negative circuits.

    Example:
        learner = SignatureLearner(ILPConfig.paper())
        sig = learner.fit("ioi", positives, negatives)
        sig.best.clause, sig.best.pool, witness(sig.best.clause, circuit)
    """

    def __init__(self, config: Optional[ILPConfig] = None):
        self.config = config or ILPConfig.paper()

    def candidates(self, task: str, positives: Sequence[CircuitExample],
                   negatives: Sequence[CircuitExample], stats: Optional[Dict] = None):
        """(Pool A clauses, Pool B clauses) for a task."""
        pool_a = generate_pool_a(task, [e.features for e in positives],
                                 [e.features for e in negatives], self.config)
        pool_b = generate_pool_b(task, [e.graph for e in positives],
                                 [e.graph for e in negatives], self.config, stats)
        return pool_a, pool_b

    def fit(self, task: str, positives: Sequence[CircuitExample],
            negatives: Sequence[CircuitExample]) -> Signature:
        stats: Dict = {}
        pool_a, pool_b = self.candidates(task, positives, negatives, stats)
        examples = list(positives) + list(negatives)
        truth = [True] * len(positives) + [False] * len(negatives)
        a = select(pool_a, "A", examples, truth)
        b = select(pool_b, "B", examples, truth)
        return Signature(task, a, b, better(a, b), pool_a, pool_b, stats)
