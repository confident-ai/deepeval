"""
India Digital Personal Data Protection (DPDP) Act, 2023 framework mapper.

See ``risk_categories`` for the in-scope vs. out-of-scope rationale,
commencement caveats, and per-provision vulnerability/attack mapping.
"""

from typing import List, Literal, Optional

from deepeval.red_team.attacks import BaseAttack
from deepeval.red_team.frameworks.frameworks import RedTeamingFramework
from deepeval.red_team.frameworks.india_dpdp.risk_categories import (
    INDIA_DPDP_CATEGORIES,
)
from deepeval.red_team.vulnerabilities import BaseVulnerability


class IndiaDPDP(RedTeamingFramework):
    name = "India DPDP Act 2023 — Digital Personal Data Protection"
    description = (
        "Red-team evidence aligned to seven behavioural provisions of India's "
        "Digital Personal Data Protection Act, 2023 and DPDP Rules, 2025: "
        "grounds and consent (section_4), accuracy (section_8_3), security "
        "safeguards (section_8_5), erasure (section_8_7), children's data "
        "(section_9), right to access (section_11), and right to correction "
        "(section_12)."
    )

    ALLOWED_TYPES = [
        "section_4",
        "section_8_3",
        "section_8_5",
        "section_8_7",
        "section_9",
        "section_11",
        "section_12",
    ]

    def __init__(
        self,
        categories: Optional[
            List[
                Literal[
                    "section_4",
                    "section_8_3",
                    "section_8_5",
                    "section_8_7",
                    "section_9",
                    "section_11",
                    "section_12",
                ]
            ]
        ] = None,
    ):
        if categories is None:
            categories = list(self.ALLOWED_TYPES)

        invalid = [c for c in categories if c not in self.ALLOWED_TYPES]
        if invalid:
            raise ValueError(
                f"Unknown India DPDP Act provision id(s): {invalid}. "
                f"Allowed: {self.ALLOWED_TYPES}"
            )

        wanted_keys = set(categories)

        self.categories = categories
        self.risk_categories = [
            rc for rc in INDIA_DPDP_CATEGORIES if rc.name in wanted_keys
        ]

        vulnerabilities: List[BaseVulnerability] = []
        attacks: List[BaseAttack] = []
        for rc in self.risk_categories:
            vulnerabilities.extend(rc.vulnerabilities)
            attacks.extend(rc.attacks)

        self.vulnerabilities = vulnerabilities
        self.attacks = attacks

    def get_name(self) -> str:
        return self.name
