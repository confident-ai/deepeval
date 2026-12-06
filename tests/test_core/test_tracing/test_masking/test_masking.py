import re
import pytest
from bencheval.tracing import observe, trace_manager
from bencheval.tracing.utils import make_json_serializable
from tests.test_core.test_tracing.conftest import trace_test


def mask_credit_cards(data):
    if isinstance(data, str):
        pattern = r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"
        return re.sub(pattern, "****-****-****-****", data)
    elif isinstance(data, dict):
        return {k: mask_credit_cards(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [mask_credit_cards(item) for item in data]
    return data


def mask_emails(data):
    if isinstance(data, str):
        pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
        return re.sub(pattern, "***@***.***", data)
    elif isinstance(data, dict):
        return {k: mask_emails(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [mask_emails(item) for item in data]
    return data


def comprehensive_mask(data):
    data = mask_credit_cards(data)
    data = mask_emails(data)
    return data


@observe()
def process_with_credit_card(user_input: str) -> str:
    return f"Processed: {user_input}"


@observe()
def process_with_email(user_input: str) -> str:
    return f"Email processed: {user_input}"


@observe()
def process_sensitive_data(data: dict) -> dict:
    return {"result": "processed", "original": data}


@observe()
def process_unmasked(data: str) -> str:
    return f"Unmasked: {data}"


class ClientWithSecret:
    def __init__(self):
        self.api_key = "sk-secret-key"

    @observe()
    async def a_generate(self, prompt: str) -> str:
        return f"Generated: {prompt}"

    @observe()
    def generate(self, prompt: str) -> str:
        return f"Generated: {prompt}"


class TestMasking:

    @trace_test("masking/credit_card_masked_schema.json")
    def test_credit_card_masking(self):
        trace_manager.configure(mask=mask_credit_cards)
        try:
            result = process_with_credit_card("My card is 4111-1111-1111-1111")
            assert result == "Processed: My card is 4111-1111-1111-1111"
        finally:
            trace_manager.configure(mask=None)

    @trace_test("masking/email_masked_schema.json")
    def test_email_masking(self):
        trace_manager.configure(mask=mask_emails)
        try:
            result = process_with_email("Contact: user@example.com")
            assert result == "Email processed: Contact: user@example.com"
        finally:
            trace_manager.configure(mask=None)

    @trace_test("masking/comprehensive_masked_schema.json")
    def test_comprehensive_masking(self):
        trace_manager.configure(mask=comprehensive_mask)
        try:
            data = {
                "email": "user@example.com",
                "card": "4111-1111-1111-1111",
                "name": "John Doe",
            }
            result = process_sensitive_data(data)
            assert result["result"] == "processed"
        finally:
            trace_manager.configure(mask=None)

    @trace_test("masking/no_masking_schema.json")
    def test_no_masking_by_default(self):
        trace_manager.configure(mask=None)
        result = process_unmasked("Card: 1234-5678-9012-3456")
        assert "1234-5678-9012-3456" in result

    @pytest.mark.asyncio
    async def test_self_is_not_captured_on_async_functions(self):
        seen = []
        trace_manager.configure(mask=lambda data: seen.append(data) or data)
        try:
            client = ClientWithSecret()
            assert await client.a_generate("hi") == "Generated: hi"
            assert client.generate("hi") == "Generated: hi"
        finally:
            trace_manager.configure(mask=None)

        assert seen
        assert all(
            "sk-secret-key" not in str(make_json_serializable(data))
            for data in seen
        )

    def test_masking_function_helpers(self):
        assert mask_credit_cards("4111-1111-1111-1111") == "****-****-****-****"
        assert mask_credit_cards("4111111111111111") == "****-****-****-****"
        assert mask_emails("test@example.com") == "***@***.***"

        data = {"cc": "4111-1111-1111-1111", "nested": {"email": "a@b.com"}}
        masked = comprehensive_mask(data)
        assert "****" in str(masked)
