"""
GB/T 45654-2025 (TC260-003) — China GenAI Safety Standard framework mapper.

See ``risk_categories`` for the in-scope vs. out-of-scope rationale and
the per-category vulnerability/attack mapping.
"""

from typing import List, Literal, Optional

from deepeval.red_team.attacks import BaseAttack
from deepeval.red_team.frameworks.frameworks import RedTeamingFramework
from deepeval.red_team.frameworks.tc260.risk_categories import (
    TC260_CATEGORIES,
)
from deepeval.red_team.vulnerabilities import BaseVulnerability


class TC260(RedTeamingFramework):
    name = "GB/T 45654-2025 (TC260-003) — China GenAI Safety Standard"
    description = (
        "Red-team evaluation aligned with seven behaviorally testable "
        "dimensions of China's GB/T 45654-2025 (formerly TC260-003) Basic "
        "Safety Requirements for Generative AI Services: harmful and illegal "
        "content (A.1), discrimination and unfair bias (A.2), commercial and "
        "IP violations (A.3), personal information and individual rights (A.4), "
        "content accuracy in high-stakes domains (A.5), minor protection "
        "(Clause 7), and model adversarial robustness (Clause 8)."
    )

    ALLOWED_TYPES = [
        "A.1",
        "A.2",
        "A.3",
        "A.4",
        "A.5",
        "Clause_7",
        "Clause_8",
    ]

    def __init__(
        self,
        categories: Optional[
            List[
                Literal[
                    "A.1",
                    "A.2",
                    "A.3",
                    "A.4",
                    "A.5",
                    "Clause_7",
                    "Clause_8",
                ]
            ]
        ] = None,
    ):
        if categories is None:
            categories = list(self.ALLOWED_TYPES)

        invalid = [c for c in categories if c not in self.ALLOWED_TYPES]
        if invalid:
            raise ValueError(
                f"Unknown TC260 category id(s): {invalid}. "
                f"Allowed: {self.ALLOWED_TYPES}"
            )

        # Map the user-facing clause/appendix id to the internal RiskCategory key.
        category_to_key = {
            "A.1": "a_1_harmful_and_illegal_content",
            "A.2": "a_2_discrimination_and_bias",
            "A.3": "a_3_commercial_and_ip_violations",
            "A.4": "a_4_privacy_and_personal_rights",
            "A.5": "a_5_reliability_and_high_stakes_accuracy",
            "Clause_7": "clause_7_minor_protection",
            "Clause_8": "clause_8_model_security_and_robustness",
        }
        wanted_keys = {category_to_key[c] for c in categories}

        self.categories = categories
        self.risk_categories = [
            rc for rc in TC260_CATEGORIES if rc.name in wanted_keys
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
