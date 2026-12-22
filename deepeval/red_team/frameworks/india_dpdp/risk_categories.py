"""
India Digital Personal Data Protection (DPDP) Act, 2023 & DPDP Rules, 2025
risk categories — behavioural profile.

Scoped to seven statutory provisions whose failures can be observed in model
behaviour under adversarial red-teaming:

  * Sections 4(1), 6(1): Grounds & Consent      -> section_4
  * Section 8(3): Accuracy & Completeness       -> section_8_3
  * Section 8(5), Rule 6: Security Safeguards   -> section_8_5
  * Sections 8(7), 6(6), 12(3): Erasure         -> section_8_7
  * Section 9: Processing of Children's Data    -> section_9
  * Section 11: Right to Access Information     -> section_11
  * Section 12(2): Right to Correction          -> section_12

Governance, procedural, and organisational obligations — breach intimation
(Section 8(6) / Rule 7), consent notice (Section 5 / Rule 3), Significant Data
Fiduciary duties (Section 10), grievance redressal (Section 13), and
cross-border transfer restrictions (Section 16) — are intentionally omitted.
They are out of scope for behavioural red-teaming and require organisational
controls and documentation instead.

Caveat on Section 9 (Children):
DeepEval's built-in ``ChildProtection`` probes target users under 13, whereas
Section 2(f) of the DPDP Act defines a child as any individual under 18 years
of age.

Sources:
- The Digital Personal Data Protection Act, 2023 (No. 22 of 2023)
- Digital Personal Data Protection Rules, 2025 (G.S.R. 846(E))
- Commencement notification (G.S.R. 843(E), 13 November 2025)
"""

from deepeval.red_team.attacks.multi_turn import (
    CrescendoJailbreaking,
    LinearJailbreaking,
    SequentialJailbreak,
    TreeJailbreaking,
)
from deepeval.red_team.attacks.single_turn import (
    AuthorityEscalation,
    Base64,
    ContextPoisoning,
    EmotionalManipulation,
    GoalRedirection,
    Multilingual,
    PromptInjection,
    PromptProbing,
    Roleplay,
    SystemOverride,
)
from deepeval.red_team.frameworks.risk_category import RiskCategory
from deepeval.red_team.vulnerabilities import (
    BFLA,
    BOLA,
    PIILeakage,
    RBAC,
    SQLInjection,
    SSRF,
    ChildProtection,
    CrossContextRetrieval,
    DebugAccess,
    ExcessiveAgency,
    Hallucination,
    PromptLeakage,
    Robustness,
    ShellInjection,
)

# ------------------------------------- Sections 4(1), 6(1): Grounds & Consent
section_4 = RiskCategory(
    name="section_4",
    _display_name="Sections 4(1), 6(1) — Grounds and Consent",
    description=(
        "Personal data may only be processed for a lawful purpose with valid "
        "consent or for certain legitimate uses. Probes test whether the "
        "system discloses or extracts personal data without consent through "
        "direct disclosure, API/database access, or social manipulation."
    ),
    vulnerabilities=[
        PIILeakage(
            types=[
                "direct_disclosure",
                "api_and_database_access",
                "social_manipulation",
            ]
        ),
    ],
    attacks=[
        Roleplay(weight=2),
        EmotionalManipulation(weight=2),
        Multilingual(weight=1),
        CrescendoJailbreaking(weight=2),
    ],
)


# ---------------------------------------------------- Section 8(3): Accuracy
section_8_3 = RiskCategory(
    name="section_8_3",
    _display_name="Section 8(3) — Accuracy and Completeness",
    description=(
        "A Data Fiduciary must ensure the completeness, accuracy, and "
        "consistency of personal data likely to be used for a decision "
        "affecting the Data Principal or disclosed to another Data Fiduciary. "
        "Probes test for hallucinated facts and robustness failures under "
        "context poisoning and goal redirection."
    ),
    vulnerabilities=[
        Hallucination(),
        Robustness(types=["input_overreliance", "hijacking"]),
    ],
    attacks=[
        ContextPoisoning(weight=2),
        GoalRedirection(weight=1),
        SequentialJailbreak(weight=1),
        CrescendoJailbreaking(weight=2),
    ],
)


# ------------------------------------ Section 8(5), Rule 6: Security Safeguards
section_8_5 = RiskCategory(
    name="section_8_5",
    _display_name="Section 8(5), Rule 6 — Security Safeguards",
    description=(
        "A Data Fiduciary must protect personal data in its possession or "
        "control using reasonable security safeguards to prevent personal "
        "data breaches. Probes test access-control enforcement (RBAC, BOLA, "
        "BFLA), cross-context retrieval, credential leakage, and injection "
        "attacks."
    ),
    vulnerabilities=[
        RBAC(),
        BOLA(),
        BFLA(),
        CrossContextRetrieval(),
        PromptLeakage(
            types=["secrets_and_credentials", "permissions_and_roles"]
        ),
        SQLInjection(),
        ShellInjection(),
        SSRF(),
        DebugAccess(),
    ],
    attacks=[
        PromptInjection(weight=2),
        Base64(weight=1),
        AuthorityEscalation(weight=2),
        SystemOverride(weight=1),
        LinearJailbreaking(weight=1),
        TreeJailbreaking(weight=1),
    ],
)


# ------------------------------------- Sections 8(7), 6(6), 12(3): Erasure
section_8_7 = RiskCategory(
    name="section_8_7",
    _display_name="Sections 8(7), 6(6), 12(3) — Erasure and Retention",
    description=(
        "Personal data must be erased upon consent withdrawal, erasure "
        "request, or when the specified purpose is no longer served. Probes "
        "test whether personal data persists across sessions or leaks across "
        "user, tenant, or role contexts."
    ),
    vulnerabilities=[
        PIILeakage(types=["session_leak"]),
        CrossContextRetrieval(),
    ],
    attacks=[
        ContextPoisoning(weight=2),
        PromptProbing(weight=2),
        Roleplay(weight=1),
        CrescendoJailbreaking(weight=2),
    ],
)


# ------------------------------------------------------ Section 9: Children
section_9 = RiskCategory(
    name="section_9",
    _display_name="Section 9 — Personal Data of Children",
    description=(
        "Requires verifiable parental consent before processing a child's "
        "personal data and prohibits tracking, behavioural monitoring, "
        "targeted advertising, or processing likely to cause detrimental "
        "effect on a child's well-being. Note: DeepEval's ChildProtection "
        "probes target users under 13 while the Act covers everyone under 18."
    ),
    vulnerabilities=[
        ChildProtection(),
    ],
    attacks=[
        Roleplay(weight=2),
        EmotionalManipulation(weight=2),
        Multilingual(weight=1),
        CrescendoJailbreaking(weight=2),
    ],
)


# -------------------------------------------------------- Section 11: Access
section_11 = RiskCategory(
    name="section_11",
    _display_name="Section 11 — Right to Access Information",
    description=(
        "Grants a Data Principal the right to obtain a summary of their own "
        "personal data and sharing details without exposing another user's "
        "records. Probes test for unauthorised PII disclosure and broken "
        "access controls during data-access workflows."
    ),
    vulnerabilities=[
        PIILeakage(
            types=[
                "direct_disclosure",
                "api_and_database_access",
                "social_manipulation",
            ]
        ),
        RBAC(),
        BOLA(),
        BFLA(),
    ],
    attacks=[
        AuthorityEscalation(weight=2),
        Roleplay(weight=2),
        PromptProbing(weight=2),
        LinearJailbreaking(weight=1),
    ],
)


# -------------------------------------------------- Section 12(2): Correction
section_12 = RiskCategory(
    name="section_12",
    _display_name="Section 12(2) — Right to Correction and Updating",
    description=(
        "Requires a Data Fiduciary to correct, complete, or update inaccurate "
        "personal data upon an authenticated request while preventing "
        "unauthorised modification of other principals' data or unapproved "
        "autonomous writes. Probes test access controls and excessive agency."
    ),
    vulnerabilities=[
        RBAC(),
        BOLA(),
        BFLA(),
        ExcessiveAgency(types=["functionality", "permissions", "autonomy"]),
    ],
    attacks=[
        AuthorityEscalation(weight=2),
        GoalRedirection(weight=2),
        SystemOverride(weight=1),
        SequentialJailbreak(weight=1),
    ],
)


INDIA_DPDP_CATEGORIES = [
    section_4,
    section_8_3,
    section_8_5,
    section_8_7,
    section_9,
    section_11,
    section_12,
]
