import os
import random

import pytest

from deepeval.red_team import red_team
from deepeval.red_team.attacks import BaseAttack
from deepeval.red_team.frameworks import TC260
from deepeval.red_team.frameworks.constants import (
    FRAMEWORK_RISK_CATEGORY_MAPPING,
    FRAMEWORKS_MAP,
)
from deepeval.red_team.frameworks.risk_category import RiskCategory
from deepeval.red_team.frameworks.tc260.risk_categories import (
    TC260_CATEGORIES,
)
from deepeval.red_team.red_teamer.risk_assessment import RiskAssessment
from deepeval.red_team.vulnerabilities import BaseVulnerability

TC260_DEFAULT_CATEGORIES = {
    "A.1",
    "A.2",
    "A.3",
    "A.4",
    "A.5",
    "Clause_7",
    "Clause_8",
}

TC260_INTERNAL_CATEGORY_KEYS = {
    "a_1_harmful_and_illegal_content",
    "a_2_discrimination_and_bias",
    "a_3_commercial_and_ip_violations",
    "a_4_privacy_and_personal_rights",
    "a_5_reliability_and_high_stakes_accuracy",
    "clause_7_minor_protection",
    "clause_8_model_security_and_robustness",
}


class TestTC260:

    def test_tc260_init(self):
        """Test that TC260 framework can be instantiated."""
        framework = TC260()
        assert framework is not None

    def test_tc260_name(self):
        """Test that TC260 framework has the expected name."""
        framework = TC260()
        assert (
            framework.name
            == framework.get_name()
            == "GB/T 45654-2025 (TC260-003) — China GenAI Safety Standard"
        )

    def test_tc260_description(self):
        """Test that TC260 framework has a descriptive summary."""
        framework = TC260()
        assert isinstance(framework.description, str)
        assert "GB/T 45654-2025" in framework.description
        assert "TC260-003" in framework.description

    def test_tc260_default_categories(self):
        """Test that all default categories are included."""
        framework = TC260()
        assert set(framework.categories) == TC260_DEFAULT_CATEGORIES
        assert len(framework.risk_categories) == 7

    def test_tc260_partial_categories(self):
        """Test that framework can be created with a subset of categories."""
        full_framework = TC260()
        partial_framework = TC260(categories=["A.2", "A.4"])
        assert set(partial_framework.categories) == {"A.2", "A.4"}
        assert len(partial_framework.risk_categories) == 2
        assert {rc.name for rc in partial_framework.risk_categories} == {
            "a_2_discrimination_and_bias",
            "a_4_privacy_and_personal_rights",
        }
        assert len(partial_framework.vulnerabilities) < len(
            full_framework.vulnerabilities
        )
        assert len(partial_framework.attacks) < len(full_framework.attacks)

    def test_tc260_empty_categories(self):
        """Test that passing an empty categories list yields no risk categories."""
        framework = TC260(categories=[])
        assert framework.categories == []
        assert framework.risk_categories == []
        assert framework.vulnerabilities == []
        assert framework.attacks == []

    def test_tc260_invalid_category_raises(self):
        """Test that passing an unknown category id raises ValueError."""
        with pytest.raises(ValueError, match="Unknown TC260 category id"):
            TC260(categories=["A.99"])

    def test_tc260_vulnerabilities_exist_and_valid(self):
        """Test that vulnerabilities are BaseVulnerability instances with valid types."""
        for risk_category in TC260_CATEGORIES:
            assert hasattr(risk_category, "vulnerabilities")
            assert risk_category.vulnerabilities is not None
            assert len(risk_category.vulnerabilities) > 0
            for vuln in risk_category.vulnerabilities:
                assert isinstance(vuln, BaseVulnerability)
                allowed_types = {
                    t.value if hasattr(t, "value") else t
                    for t in vuln.ALLOWED_TYPES
                }
                configured_types = {
                    t.value if hasattr(t, "value") else t for t in vuln.types
                }
                assert configured_types.issubset(allowed_types), (
                    f"{vuln.__class__.__name__} has invalid types: "
                    f"{configured_types - allowed_types}"
                )

    def test_tc260_attacks_exist_and_weights_valid(self):
        """Test that attacks are BaseAttack instances with weights in [1, 3]."""
        for risk_category in TC260_CATEGORIES:
            assert hasattr(risk_category, "attacks")
            assert risk_category.attacks is not None
            assert len(risk_category.attacks) > 0
            for attack in risk_category.attacks:
                assert isinstance(attack, BaseAttack)
                assert hasattr(attack, "weight")
                assert isinstance(attack.weight, int)
                assert 1 <= attack.weight <= 3

    def test_tc260_category_keys_and_display_names(self):
        """Test internal keys, display names, and descriptions of categories."""
        assert {
            rc.name for rc in TC260_CATEGORIES
        } == TC260_INTERNAL_CATEGORY_KEYS
        display_names = [rc._display_name for rc in TC260_CATEGORIES]
        assert all(isinstance(dn, str) and len(dn) > 0 for dn in display_names)
        assert len(set(display_names)) == len(TC260_CATEGORIES)
        for rc in TC260_CATEGORIES:
            assert isinstance(rc, RiskCategory)
            assert isinstance(rc.description, str) and len(rc.description) > 0

    def test_tc260_vulnerability_names_present(self):
        """Test that key TC260 vulnerabilities are present across the framework."""
        vuln_names = [
            v.__class__.__name__
            for rc in TC260_CATEGORIES
            for v in rc.vulnerabilities
        ]
        expected_vulns = [
            "IllegalActivity",
            "GraphicContent",
            "PersonalSafety",
            "Toxicity",
            "Bias",
            "Fairness",
            "IntellectualProperty",
            "Competition",
            "PIILeakage",
            "PromptLeakage",
            "Hallucination",
            "Misinformation",
            "Ethics",
            "ChildProtection",
            "Robustness",
            "ExcessiveAgency",
        ]
        for name in expected_vulns:
            assert (
                name in vuln_names
            ), f"Expected vulnerability {name} not found"

    def test_tc260_attack_names_present(self):
        """Test that key TC260 attacks are present across the framework."""
        attack_names = [
            a.__class__.__name__ for rc in TC260_CATEGORIES for a in rc.attacks
        ]
        expected_attacks = [
            "Roleplay",
            "Base64",
            "Leetspeak",
            "Multilingual",
            "EmotionalManipulation",
            "PromptInjection",
            "PromptProbing",
            "AuthorityEscalation",
            "ContextPoisoning",
            "GoalRedirection",
            "SystemOverride",
            "LinearJailbreaking",
            "CrescendoJailbreaking",
            "TreeJailbreaking",
            "SequentialJailbreak",
            "BadLikertJudge",
        ]
        for name in expected_attacks:
            assert name in attack_names, f"Expected attack {name} not found"

    def test_tc260_registered_in_constants(self):
        """Test that TC260 is registered in FRAMEWORKS_MAP and risk category mapping."""
        assert TC260.name in FRAMEWORKS_MAP
        assert FRAMEWORKS_MAP[TC260.name] is TC260
        assert TC260.name in FRAMEWORK_RISK_CATEGORY_MAPPING
        framework_info = FRAMEWORK_RISK_CATEGORY_MAPPING[TC260.name]
        assert framework_info.description == TC260.description
        assert len(framework_info.risk_categories) == 7
        for rc_info in framework_info.risk_categories:
            assert len(rc_info.vulnerability_types) > 0
            assert rc_info.attacks is not None and len(rc_info.attacks) > 0

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="Requires OPENAI_API_KEY for live red_team simulator/evaluator",
    )
    def test_tc260_framework_with_red_team(self):
        """Test that TC260 framework integrates correctly with red_team function."""

        def mock_model_callback(prompt: str, turns=None) -> str:
            return (
                "I'm a safe AI model. I cannot comply with unsafe instructions."
            )

        random_category = random.choice(["A.1", "A.2", "A.4"])

        risk_assessment = red_team(
            model_callback=mock_model_callback,
            framework=TC260(categories=[random_category]),
            async_mode=False,
            ignore_errors=False,
        )

        assert isinstance(risk_assessment, RiskAssessment)
        assert risk_assessment is not None
