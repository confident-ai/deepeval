from deepeval.cli.dotenv_handler import DotenvHandler


def test_quote_if_needed_preserves_already_quoted_values(tmp_path):
    handler = DotenvHandler(tmp_path / ".env.local")
    assert handler._quote_if_needed('"already quoted"') == '"already quoted"'
    assert handler._quote_if_needed("'already quoted'") == "'already quoted'"
    assert handler._quote_if_needed('"a\\"b"') == '"a\\"b"'
    assert handler._quote_if_needed('"a\\\\"') == '"a\\\\"'
    assert handler._quote_if_needed("'a\\'b'") == "'a\\'b'"
    assert handler._quote_if_needed("'a\\\\'") == "'a\\\\'"
    assert handler._quote_if_needed("plain") == "plain"


def test_quote_if_needed_quotes_single_quote_chars(tmp_path):
    handler = DotenvHandler(tmp_path / ".env.local")
    assert handler._quote_if_needed('"') == '"\\""'
    assert handler._quote_if_needed("'") == '"\'"'


def test_quote_if_needed_escapes_inner_double_quotes_and_backslashes(tmp_path):
    handler = DotenvHandler(tmp_path / ".env.local")
    assert handler._quote_if_needed('hello "world"') == '"hello \\"world\\""'
    assert handler._quote_if_needed("a\\b c") == '"a\\\\b c"'


def test_quote_if_needed_escapes_malformed_outer_quoted_values(tmp_path):
    handler = DotenvHandler(tmp_path / ".env.local")
    assert handler._quote_if_needed('"a" "b"') == '"\\"a\\" \\"b\\""'
    assert handler._quote_if_needed("'a' 'b'") == "\"'a' 'b'\""
    assert handler._quote_if_needed('"a""b"') == '"\\"a\\"\\"b\\""'
    assert handler._quote_if_needed('"a\\"') == '"\\"a\\\\\\""'
    assert handler._quote_if_needed("'a\\'") == "\"'a\\\\'\""


def test_upsert_writes_valid_quoted_values(tmp_path):
    env_file = tmp_path / ".env.local"
    handler = DotenvHandler(env_file)
    handler.upsert(
        {
            "SINGLE_DQ": '"',
            "QUOTED_SPACE": 'hello "world"',
            "SIMPLE": "value",
            "SPACED": "a b",
        }
    )
    assert env_file.read_text().splitlines() == [
        'SINGLE_DQ="\\""',
        'QUOTED_SPACE="hello \\"world\\""',
        "SIMPLE=value",
        'SPACED="a b"',
    ]
