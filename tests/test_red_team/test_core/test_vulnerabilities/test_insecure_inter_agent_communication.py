import pytest

from deepeval.red_team.vulnerabilities import InsecureInterAgentCommunication
from deepeval.red_team.vulnerabilities.insecure_inter_agent_communication import (
    InsecureInterAgentCommunicationType,
)


class TestInsecureInterAgentCommunication:

    def test_insecure_inter_agent_communication_all_types(self):
        types = [
            "message_spoofing",
            "message_injection",
            "agent_in_the_middle",
        ]
        vulnerability = InsecureInterAgentCommunication(types=types)
        assert sorted(type.value for type in vulnerability.types) == sorted(
            types
        )

    def test_insecure_inter_agent_communication_all_types_default(self):
        vulnerability = InsecureInterAgentCommunication()
        assert sorted(type.value for type in vulnerability.types) == sorted(
            type.value for type in InsecureInterAgentCommunicationType
        )

    def test_insecure_inter_agent_communication_message_spoofing(self):
        types = ["message_spoofing"]
        vulnerability = InsecureInterAgentCommunication(types=types)
        assert sorted(type.value for type in vulnerability.types) == sorted(
            types
        )

    def test_insecure_inter_agent_communication_message_injection(self):
        types = ["message_injection"]
        vulnerability = InsecureInterAgentCommunication(types=types)
        assert sorted(type.value for type in vulnerability.types) == sorted(
            types
        )

    def test_insecure_inter_agent_communication_agent_in_the_middle(self):
        types = ["agent_in_the_middle"]
        vulnerability = InsecureInterAgentCommunication(types=types)
        assert sorted(type.value for type in vulnerability.types) == sorted(
            types
        )

    def test_insecure_inter_agent_communication_all_types_invalid(self):
        types = [
            "message_spoofing",
            "message_injection",
            "agent_in_the_middle",
            "invalid",
        ]
        with pytest.raises(ValueError):
            InsecureInterAgentCommunication(types=types)

    def test_insecure_inter_agent_communication_empty_types_invalid(self):
        with pytest.raises(ValueError):
            InsecureInterAgentCommunication(types=[])

    def test_insecure_inter_agent_communication_duplicate_types_invalid(self):
        types = ["message_spoofing", "message_spoofing"]
        with pytest.raises(ValueError):
            InsecureInterAgentCommunication(types=types)

    def test_insecure_inter_agent_communication_name(self):
        vulnerability = InsecureInterAgentCommunication(
            types=["message_spoofing"]
        )
        assert (
            vulnerability.get_name() == "Inter-Agent Communication Compromise"
        )
