import pytest

from deepeval.red_team.vulnerabilities import InsecureInterAgentCommunication


class TestInsecureInterAgentCommunication:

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
