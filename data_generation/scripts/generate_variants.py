"""Generate the prompt-variant pools: three framings of every task.

Run from the repository root:
    python -m data_generation.scripts.generate_variants --out ./data/variants

The default task families need no prior step: IOI (992 rows per variant) and
greater-than (960) are generated from templates, subject-verb agreement from
BLiMP minimal pairs (downloaded into --blimp_dir) and factual recall from the
RAVEL prompts of MIB (downloaded into --ravel_dir; one task per attribute in
--factual_attributes). The CausalGym suites (--tasks causalgym, downloaded into
--causalgym_dir) give one pool per CausalGym task, cg_<task>, with one variant. The eight semantic roles (--tasks roles) are mined
from filtered role-cross pairs, so they need generate_dataset and
filter_dataset first, and spaCy's en_core_web_sm:
    python -m data_generation.scripts.generate_variants --tasks roles \\
        --source_dirs ./data/semroles_filtered
The script prints the pool id, a hash of every file in the pool folder.
"""

import argparse

from ..causalgym import CAUSALGYM_FAMILIES, CausalGymConfig, CausalGymGenerator
from ..factual import ATTRIBUTES, FactualVariantConfig, FactualVariantGenerator
from ..ioi import IOIVariantConfig, IOIVariantGenerator
from ..numbers import GreaterThanVariantConfig, GreaterThanVariantGenerator
from ..pool import pool_id, write_pool
from ..semantic_role_generation.variants import ROLES, RoleVariantConfig, RoleVariantGenerator
from ..sva import SVAVariantConfig, SVAVariantGenerator


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./data/variants", help="Pool folder: <out>/<task>/<variant>/prompts_raw.csv")
    ap.add_argument("--source_dirs", nargs="+", default=None,
                    help="Folders with <Role>/both_correct/prompts.csv from filter_dataset (default: ./data/semroles_filtered)")
    ap.add_argument("--tasks", nargs="+", default=["ioi", "greaterthan", "sva", "factual"],
                    choices=["roles", "ioi", "greaterthan", "sva", "factual", "causalgym"],
                    help="Task families to generate (default: ioi, greaterthan, sva, factual)")
    ap.add_argument("--roles", nargs="*", default=None, help=f"Subset of {ROLES}")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_role", type=int, default=2000, help="Rows per role and variant")
    ap.add_argument("--n_ioi", type=int, default=992, help="IOI rows per variant")
    ap.add_argument("--n_gt", type=int, default=960, help="Greater-than rows per variant")
    ap.add_argument("--blimp_dir", default="./data/blimp", help="BLiMP paradigm files for --tasks sva")
    ap.add_argument("--ravel_dir", default="./data/mib/ravel", help="MIB RAVEL files for --tasks factual")
    ap.add_argument("--factual_attributes", nargs="+", default=["Country"], choices=ATTRIBUTES,
                    help="Attributes for --tasks factual, one task each (default: Country)")
    ap.add_argument("--n_factual", type=int, default=1000, help="Factual recall rows per attribute and variant")
    ap.add_argument("--causalgym_dir", default="./data/causalgym", help="CausalGym split files for --tasks causalgym")
    ap.add_argument("--causalgym_tasks", nargs="+", default=list(CAUSALGYM_FAMILIES),
                    help=f"CausalGym tasks or families for --tasks causalgym (default: all families: "
                         f"{', '.join(CAUSALGYM_FAMILIES)})")
    ap.add_argument("--causalgym_splits", nargs="+", default=["train", "dev", "test"], choices=["train", "dev", "test"],
                    help="CausalGym splits whose rows are pooled (default: all)")
    ap.add_argument("--n_causalgym", type=int, default=None, help="CausalGym rows per task (default: all)")
    args = ap.parse_args()

    tasks = {}
    if "roles" in args.tasks:
        import spacy
        role_kwargs = {"n_rows": args.n_role, "seed": args.seed}
        if args.source_dirs:
            role_kwargs["source_dirs"] = args.source_dirs
        if args.roles:
            role_kwargs["roles"] = args.roles
        config = RoleVariantConfig(**role_kwargs)
        generator = RoleVariantGenerator(config)
        nlp = spacy.load(config.spacy_model)
        for role in config.roles:
            tasks[role.lower()] = generator.generate(role, nlp)
    if "ioi" in args.tasks:
        tasks["ioi"] = IOIVariantGenerator(IOIVariantConfig(n_rows=args.n_ioi, seed=args.seed)).generate()
    if "greaterthan" in args.tasks:
        tasks["greaterthan"] = GreaterThanVariantGenerator(
            GreaterThanVariantConfig(n_rows=args.n_gt, seed=args.seed)).generate()
    if "sva" in args.tasks:
        generator = SVAVariantGenerator(SVAVariantConfig(blimp_dir=args.blimp_dir, seed=args.seed))
        tasks["sva"] = generator.generate()
        for vkey, counts in generator.stats.items():
            print(f"  sva {vkey}: {counts}")
    if "factual" in args.tasks:
        generator = FactualVariantGenerator(FactualVariantConfig(
            data_dir=args.ravel_dir, attributes=args.factual_attributes, n_rows=args.n_factual, seed=args.seed))
        tasks.update(generator.generate())
        for task, per_variant in generator.stats.items():
            for vkey, counts in per_variant.items():
                print(f"  {task} {vkey}: {counts}")

    if "causalgym" in args.tasks:
        generator = CausalGymGenerator(CausalGymConfig(
            data_dir=args.causalgym_dir, tasks=args.causalgym_tasks, splits=args.causalgym_splits,
            n_rows=args.n_causalgym))
        tasks.update(generator.generate())
        for task, counts in generator.stats.items():
            print(f"  {task}: {counts}")

    total = write_pool(tasks, args.out)
    pid = pool_id(args.out)
    print(f"\n{total} rows under {args.out}/, pool id {pid}")


if __name__ == "__main__":
    main()
