import glob
import re
from dataclasses import dataclass
from typing import List, Optional

from .examples import ANSWER_MODES
from .labellers import LINGUISTIC_LEVELS

DEFAULT_EPSILON = 0.05


@dataclass
class CFSConfig:
    """CFS for one circuit per task of a model: the k* circuit of one variant and split.

    answer='token' scores the stored answer token (correct_idx); 'word'
    encodes target_word without a leading space, as the stored CFS records do.
    linguistic_level chooses the shared roles of the attention profiles:
    'simple' (six roles) or 'detailed' (thirteen subtypes of them).
    """

    epsilon: float = DEFAULT_EPSILON
    max_examples: int = 50
    answer: str = "token"
    contrast: bool = False        # subtract the incorrect answer's logit
    apply_ln: bool = True         # final layer norm before the unembedding (DLA, logit lens)
    linguistic_level: str = "simple"
    task_profiles: bool = True    # task-role profiles besides the shared roles
    logit_lens: bool = False
    variant: str = "v1"
    split: int = 0
    all_circuits: bool = False          # every variant and split, written as <task>_v<i>_s<j>.json
    tasks: Optional[List[str]] = None   # task keys, e.g. ['goal', 'ioi']; None: all with a record
    kstar: Optional[int] = None         # None: the single <model>-k*_multi folder
    records_dir: str = "./analysis/{model}-k{kstar}_multi/results"
    splits_dir: str = "./analysis/{model}/splits_variants"
    out_dir: str = "./analysis/cfs_scaled/{model}"
    overwrite: bool = False

    def __post_init__(self):
        if self.answer not in ANSWER_MODES:
            raise ValueError(f"answer must be one of {ANSWER_MODES}")
        if self.linguistic_level not in LINGUISTIC_LEVELS:
            raise ValueError(f"linguistic_level must be one of {LINGUISTIC_LEVELS}")
        if self.epsilon < 0 or self.max_examples <= 0:
            raise ValueError("epsilon must be >= 0 and max_examples positive")

    @classmethod
    def stored(cls, **kwargs) -> "CFSConfig":
        """Settings of the stored records: target_word answers, simple shared roles only,
        no final layer norm."""
        return cls(**{"answer": "word", "task_profiles": False, "linguistic_level": "simple",
                      "apply_ln": False, **kwargs})

    def resolve_kstar(self, model: str) -> int:
        if self.kstar is not None:
            return self.kstar
        template = self.records_dir.rstrip("/")
        regex = re.compile(re.escape(template).replace(re.escape("{model}"), re.escape(model))
                           .replace(re.escape("{kstar}"), r"(\d+)") + "$")
        found = sorted(int(m.group(1)) for d in glob.glob(template.format(model=model, kstar="*"))
                       if (m := regex.match(d.rstrip("/"))))
        if len(found) != 1:
            raise ValueError(f"set kstar: found {found or 'no'} k* folders for {model}")
        return found[0]
