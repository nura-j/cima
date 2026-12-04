"""Greater-than prompt templates.

The EAP-IG template (Hanna et al., 2023) is the one in GreaterThanConfig.
VARIANT_TEMPLATES are the three framings of the prompt-variant pools; each
takes {noun}, the start year {y} and the century prefix {cc} of the end year.
"""

from typing import List

VARIANT_TEMPLATES = {
    "v1": ("went_on_until",
           "The {noun} went on from the year {y} until the year {cc}"),
    "v2": ("continued_through",
           "The {noun} continued from the year {y} through the year {cc}"),
    "v3": ("records_date",
           "Historical records date the {noun} from the year {y} to the year {cc}"),
}

VARIANT_NOUNS: List[str] = [
    "war", "contract", "dynasty", "empire", "famine", "project",
    "marriage", "treaty", "occupation", "renovation", "expedition",
    "monarchy", "rebellion", "drought", "pilgrimage",
]
