from dataclasses import dataclass, field
from typing import Dict, List

ROLES = ["Beneficiary", "Goal", "Instrument", "Location", "Path", "Source", "Time", "Topic"]

# Fixed seed offset per role, so that each role draws its own random stream
# and a rerun gives the same pool whatever Python's hash seed.
ROLE_SEED_OFFSETS = {
    "Beneficiary": 669, "Goal": 949, "Instrument": 406, "Location": 789,
    "Path": 537, "Source": 134, "Time": 685, "Topic": 559,
}


@dataclass
class RoleVariantConfig:
    """Configuration for semantic-role prompt variants.

    The lexicon of each role (agents, verbs, themes, scaffold pairs, fillers,
    foils) is mined with spaCy from filtered role-cross pairs, the
    `<source_dir>/<Role>/<split>/prompts.csv` files written by
    data_generation.scripts.filter_dataset. New sentences are then built in
    three frames: v1 active, v2 passive or event subject, v3 relative clause.

    Defaults: the both_correct pairs written by filter_dataset to
    ./data/semroles_filtered, 2000 rows per role and variant, seed 42 plus a
    fixed offset per role. Pairs filtered with several models can be pooled
    by listing several source folders.
    """

    source_dirs: List[str] = field(default_factory=lambda: ["./data/semroles_filtered"])
    split: str = "both_correct"
    roles: List[str] = field(default_factory=lambda: list(ROLES))
    n_rows: int = 2000
    seed: int = 42
    # Role -> offset added to seed. A role missing here uses offset 0.
    role_seed_offsets: Dict[str, int] = field(default_factory=lambda: dict(ROLE_SEED_OFFSETS))
    # Give up on a variant after n_rows * patience attempts.
    patience: int = 20
    # The dependency parse labels "the" as the subject of a few source prompts,
    # giving sentences like "The the saved the package for the". Such rows are
    # dropped after generation (their base ids are kept as gaps).
    drop_determiner_agents: bool = True
    spacy_model: str = "en_core_web_sm"

    def __post_init__(self):
        if self.n_rows <= 0:
            raise ValueError("n_rows must be positive")
        if not self.source_dirs:
            raise ValueError("need at least one source directory")
        unknown = [r for r in self.roles if r not in ROLES]
        if unknown:
            raise ValueError(f"Unknown roles {unknown}; choose from {ROLES}")

    @classmethod
    def small(cls, **kwargs) -> 'RoleVariantConfig':
        """Quick smoke-test setting."""
        defaults = {'n_rows': 20}
        defaults.update(kwargs)
        return cls(**defaults)
