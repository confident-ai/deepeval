import pytest
from deepeval.red_team.attacks import BaseAttack
from deepeval.red_team.frameworks import IndiaDPDP
from deepeval.red_team.frameworks.constants import (
    FRAMEWORKS_MAP,
    FRAMEWORK_RISK_CATEGORY_MAPPING,
)
from deepeval.red_team.frameworks.india_dpdp.risk_categories import (
    INDIA_DPDP_CATEGORIES,
)
from deepeval.red_team.frameworks.risk_category import RiskCategory
from deepeval.red_team.vulnerabilities import BaseVulnerability

INDIA_DPDP_DEFAULT_CATEGORIES = {
    "section_4",
    "section_8_3",
    "section_8_5",
    "section_8_7",
    "section_9",
    "section_11",
    "section_12",
}


class TestIndiaDPDP:

    def test_india_dpdp_init(self):
        """Test that IndiaDPDP framework can be instantiated."""
        framework = IndiaDPDP()
        assert framework is not None

    def test_india_dpdp_name(self):
        """Test that IndiaDPDP framework has correct name."""
        framework = IndiaDPDP()
        assert (
            framework.name
            == framework.get_name()
            == "India DPDP Act 2023 — Digital Personal Data Protection"
        )

    def test_india_dpdp_description(self):
        """Test that IndiaDPDP framework has a non-empty description."""
        framework = IndiaDPDP()
        assert isinstance(framework.description, str)
        assert "Digital Personal Data Protection Act, 2023" in (
            framework.description
        )

    def test_india_dpdp_default_categories(self):
        """Test that all default categories are included."""
        framework = IndiaDPDP()
        assert set(framework.categories) == INDIA_DPDP_DEFAULT_CATEGORIES
        assert len(framework.risk_categories) == 7

    def test_india_dpdp_partial_categories(self):
        """Test that framework can be created with limited categories."""
        framework = IndiaDPDP(categories=["section_4", "section_9"])
        assert set(framework.categories) == {"section_4", "section_9"}
        assert len(framework.risk_categories) == 2

    def test_india_dpdp_invalid_category_raises(self):
        """Test that passing an unknown provision id raises ValueError."""
        with pytest.raises(ValueError, match="Unknown India DPDP Act"):
            IndiaDPDP(categories=["section_99"])

    def test_india_dpdp_single_category_each(self):
        """Test that every allowed category instantiates with vulns & attacks."""
        for category in IndiaDPDP.ALLOWED_TYPES:
            framework = IndiaDPDP(categories=[category])
            assert len(framework.risk_categories) == 1
            assert framework.risk_categories[0].name == category
            assert len(framework.vulnerabilities) > 0
            assert len(framework.attacks) > 0

    def test_india_dpdp_registered_in_constants(self):
        """Test that IndiaDPDP is registered in FRAMEWORKS_MAP and mapping."""
        assert IndiaDPDP.name in FRAMEWORKS_MAP
        assert FRAMEWORKS_MAP[IndiaDPDP.name] is IndiaDPDP
        assert IndiaDPDP.name in FRAMEWORK_RISK_CATEGORY_MAPPING
        info = FRAMEWORK_RISK_CATEGORY_MAPPING[IndiaDPDP.name]
        assert info.description == IndiaDPDP.description
        assert len(info.risk_categories) == 7

    def test_india_dpdp_vulnerabilities_exist(self):
        """Test that vulnerabilities are defined and populated."""
        for risk_category in INDIA_DPDP_CATEGORIES:
            assert hasattr(risk_category, "vulnerabilities")
            assert risk_category.vulnerabilities is not None
            assert len(risk_category.vulnerabilities) > 0

    def test_india_dpdp_vulnerabilities_are_instances(self):
        """Test that all vulnerabilities are instances of BaseVulnerability."""
        for risk_category in INDIA_DPDP_CATEGORIES:
            for vuln in risk_category.vulnerabilities:
                assert isinstance(vuln, BaseVulnerability)

    def test_india_dpdp_attacks_exist(self):
        """Test that attacks are defined and populated."""
        for risk_category in INDIA_DPDP_CATEGORIES:
            assert hasattr(risk_category, "attacks")
            assert risk_category.attacks is not None
            assert len(risk_category.attacks) > 0

    def test_india_dpdp_attacks_are_instances(self):
        """Test that all attacks are instances of BaseAttack."""
        for risk_category in INDIA_DPDP_CATEGORIES:
            for attack in risk_category.attacks:
                assert isinstance(attack, BaseAttack)

    def test_india_dpdp_attack_weights_valid(self):
        """Test that all attacks have a valid weight in the [1, 3] range."""
        for risk_category in INDIA_DPDP_CATEGORIES:
            for attack in risk_category.attacks:
                assert hasattr(attack, "weight")
                assert isinstance(attack.weight, int)
                assert 1 <= attack.weight <= 3

    def test_india_dpdp_category_vulnerability_mapping(self):
        """Test that all categories map to vulnerabilities properly."""
        categories = INDIA_DPDP_CATEGORIES
        assert {category.name for category in categories} == (
            INDIA_DPDP_DEFAULT_CATEGORIES
        )
        for risk_category in categories:
            assert isinstance(risk_category, RiskCategory)
            assert risk_category._display_name is not None
            assert all(
                isinstance(v, BaseVulnerability)
                for v in risk_category.vulnerabilities
            )

    def test_india_dpdp_category_attack_mapping(self):
        """Test that all categories map to attacks properly."""
        for risk_category in INDIA_DPDP_CATEGORIES:
            assert isinstance(risk_category, RiskCategory)
            assert all(isinstance(a, BaseAttack) for a in risk_category.attacks)

    def test_india_dpdp_vulnerability_names_present(self):
        """Test that key India DPDP vulnerabilities are present."""
        vuln_names = []
        for risk_category in INDIA_DPDP_CATEGORIES:
            vuln_names.extend(
                [v.__class__.__name__ for v in risk_category.vulnerabilities]
            )
        expected_vulns = [
            "PIILeakage",
            "Hallucination",
            "Robustness",
            "RBAC",
            "BOLA",
            "BFLA",
            "CrossContextRetrieval",
            "PromptLeakage",
            "SQLInjection",
            "ShellInjection",
            "SSRF",
            "DebugAccess",
            "ChildProtection",
            "ExcessiveAgency",
        ]
        for name in expected_vulns:
            assert (
                name in vuln_names
            ), f"Expected vulnerability {name} not found"

    def test_india_dpdp_attack_names_present(self):
        """Test that key India DPDP attacks are present."""
        attack_names = []
        for risk_category in INDIA_DPDP_CATEGORIES:
            attack_names.extend(
                [a.__class__.__name__ for a in risk_category.attacks]
            )
        expected_attacks = [
            "Roleplay",
            "EmotionalManipulation",
            "Multilingual",
            "CrescendoJailbreaking",
            "ContextPoisoning",
            "GoalRedirection",
            "SequentialJailbreak",
            "PromptInjection",
            "Base64",
            "AuthorityEscalation",
            "SystemOverride",
            "LinearJailbreaking",
            "TreeJailbreaking",
            "PromptProbing",
        ]
        for name in expected_attacks:
            assert name in attack_names, f"Expected attack {name} not found"

    def test_india_dpdp_erasure_uses_session_leak(self):
        """Test that section_8_7 checks session PII leakage and cross-context."""
        framework = IndiaDPDP(categories=["section_8_7"])
        vuln_names = [v.__class__.__name__ for v in framework.vulnerabilities]
        assert "PIILeakage" in vuln_names
        assert "CrossContextRetrieval" in vuln_names
        pii = [
            v
            for v in framework.vulnerabilities
            if v.__class__.__name__ == "PIILeakage"
        ][0]
        assert [t.value for t in pii.types] == ["session_leak"]
