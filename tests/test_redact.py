"""Secret redaction, and the audit log's write-time guarantees.

This exists because `.ryu/audit.log` held a live GitHub PAT in plaintext, in 12
places, in a 5.7 MB world-readable file, for the project's entire history.
"""

from __future__ import annotations

import json

import pytest

from ryu_ai.redact import has_secret, redact, redact_obj

SECRETS = [
    ("github_pat", "git push https://github_pat_11BL2CGTA0kABCDEFGH1234567890abcdefXYZ@github.com/a/b"),
    ("github_token", "gh_auth ghp_ABCDEFGHIJKLMNOP1234567890abcd"),
    ("gitlab_token", "glpat-ABCDEFGHIJKLMNOP1234"),
    ("anthropic_key", "ANTHROPIC_API_KEY=sk-ant-api03-AAAABBBBCCCCDDDDEEEE1234"),
    ("openrouter_key", "sk-or-v1-abcdef0123456789abcdef0123456789"),
    # Synthetic key of the real shape — never a live credential in a tracked file.
    ("venice_key", "export VENICE_API_KEY=VENICE_ADMIN_KEY_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
    # The form audit.log actually stored it in: var named `KEY`, not *API_KEY.
    ("venice_key_bare_var", 'cd /repo && KEY="VENICE_ADMIN_KEY_BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"'),
    ("google_key", "AIzaSyA1234567890abcdefghijklmnopqrstuvw"),
    ("hf_token", "hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"),
    ("aws_access_key", "aws_access_key_id AKIAIOSFODNN7EXAMPLE"),
    ("slack_token", "xoxb-1234567890-ABCDEFGHIJKLMNOP"),
    ("stripe_key", "sk_live_ABCDEFGHIJKLMNOP1234"),
    ("npm_token", "npm_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"),
    ("jwt", "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K"),
]

INNOCENT = [
    "git commit -m 'fix the token parser'",
    "ls -la /home/user/project",
    "def redact(text: str) -> str: return text",
    "grep -rn 'password' --include=*.py .",
    "abcdef1234567890abcdef1234567890abcdef12",
    "550e8400-e29b-41d4-a716-446655440000",
    "https://example.com/path?q=search&page=2",
    "SECRET_KEY_NAME",
    # Structural config whose key merely mentions a secret word. Redacting
    # these made the audit log unable to record ryu's own context settings.
    "max_context_token_count=180_000",
    "max_response_token_count: 16000",
    "max_compaction_token_count=8000",
    "credential_path=/etc/creds",
    "token_limit=5",
]


@pytest.mark.parametrize("label,text", SECRETS, ids=[s[0] for s in SECRETS])
def test_known_credential_shapes_are_redacted(label, text):
    out = redact(text)
    assert "<redacted:" in out, f"{label} not redacted: {out}"
    assert has_secret(text)
    assert not has_secret(out)


@pytest.mark.parametrize("text", INNOCENT)
def test_ordinary_text_is_untouched(text):
    assert redact(text) == text, f"false positive on: {text}"


GAP_SECRETS = [
    ("json_quoted_key", '{"api_key": "abcdef1234567890"}', "abcdef1234567890"),
    ("pass_var", "export DB_PASS=hunter2secret", "hunter2secret"),
    ("url_creds", "postgres://user:hunter2secret@db/x", "hunter2secret"),
    ("curl_user", "curl -u admin:hunter2secret https://x", "hunter2secret"),
    ("password_flag", "mysql --password hunter2secret", "hunter2secret"),
    ("password_flag_eq", "mysql --password=hunter2secret", "hunter2secret"),
    ("json_authorization", '{"headers": {"Authorization": "Bearer abcdefghijklmnopqrstuvwxyz"}}', "abcdefghijklmnop"),
    ("dict_authorization", "headers={'Authorization': 'Token abcdefghijklmnopqrstu'}", "abcdefghijklmnop"),
    ("scheme_after_key", "X-Auth-Token: Bearer abcdefghijklmnopqrstuvwxyz123456", "abcdefghijklmnop"),
    ("quoted_password_flag", 'mysql --password "correct horse battery"', "horse"),
    ("url_password_slash", "https://bob:ab/cd+ef@github.com/x", "cd+ef"),
    ("url_password_digits_slash", "https://bob:123/abc@github.com/x", "123/abc"),
    ("url_password_digits", "https://bob:123456@github.com/x", "123456"),
    ("pgpassword", "PGPASSWORD=hunter2secret psql", "hunter2secret"),
    ("client_secret", "client_secret=hunter2secret", "hunter2secret"),
    ("x_api_key", "X-Api-Key: hunter2secret", "hunter2secret"),
    ("private_token", "PRIVATE-TOKEN: hunter2secret", "hunter2secret"),
    ("aws_secret", "AWS_SECRET_ACCESS_KEY: hunter2secret", "hunter2secret"),
]

GAP_INNOCENT = [
    "pytest -k passes --passes 3",
    "https://user@example.com/repo.git",
    "compass_heading=north_east",
    "curl -u admin https://x",
    "https://host:8080/path",
    "https://host:8080/path?q=1",
    "max_context_token_count=180_000",
    "credential_path=/etc/creds",
]


@pytest.mark.parametrize("label,text,value", GAP_SECRETS, ids=[s[0] for s in GAP_SECRETS])
def test_redaction_gap_patterns(label, text, value):
    out = redact(text)
    assert value not in out, f"{label} leaked: {out}"
    assert redact(out) == out


@pytest.mark.parametrize("text", GAP_INNOCENT)
def test_redaction_gap_patterns_no_false_positive(text):
    assert redact(text) == text


def test_redaction_is_idempotent():
    """A second pass must not re-match the marker written by the first —
    otherwise `has_secret` reports a false positive on an already-clean file."""
    once = redact("export MY_API_KEY=abcdef1234567890")
    assert redact(once) == once
    assert not has_secret(once)


def test_private_key_block_is_redacted():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
    assert "<redacted:private_key>" in redact(pem)


def test_unterminated_private_key_block_is_redacted_to_end():
    pem = "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEowIBAAKCAQEA7x" * 50
    out = redact(pem[:500])
    assert "MIIEow" not in out and "<redacted:private_key>" in out


def test_audit_preview_redacts_before_truncating(tmp_path):
    """A key longer than the 500-char preview must not leak its body."""
    key = tmp_path / "id_rsa"
    key.write_text("-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEowIBAAKCAQEA7x" * 50 + "\n-----END RSA PRIVATE KEY-----\n")
    te = _executor(tmp_path)
    te.exec_tool({"name": "bash", "input": {"command": f"cat {key}"}})
    raw = (tmp_path / "audit.log").read_text()
    assert "MIIEowIBAAKCAQEA7x" not in raw


def test_auth_header_keeps_the_header_name():
    out = redact("curl -H 'Authorization: Bearer abcdefghijklmnop1234'")
    assert "Authorization" in out and "abcdefghijklmnop1234" not in out


def test_redact_obj_walks_nested_structures():
    obj = {"cmd": "echo ghp_ABCDEFGHIJKLMNOP1234567890abcd", "args": [{"k": "AKIAIOSFODNN7EXAMPLE"}]}
    out = redact_obj(obj)
    assert "ghp_" not in json.dumps(out)
    assert "AKIAIOSFODNN7EXAMPLE" not in json.dumps(out)


def test_redact_obj_redacts_values_named_by_secret_keys():
    out = redact_obj({"env": {"PASSWORD": "hunter2hunter2", "HOME": "/root"}})
    assert out == {"env": {"PASSWORD": "<redacted:key_secret>", "HOME": "/root"}}
    out = redact_obj([{"api_key": "abc123"}, {"token_count": "180000", "credential_path": "/etc/creds"}])
    assert out == [{"api_key": "<redacted:key_secret>"}, {"token_count": "180000", "credential_path": "/etc/creds"}]


def test_redact_obj_is_depth_bounded():
    deep: object = "AKIAIOSFODNN7EXAMPLE"
    for _ in range(40):
        deep = [deep]
    assert "too-deep" in json.dumps(redact_obj(deep))


def test_redact_preserves_non_string_scalars():
    assert redact_obj({"n": 1, "b": True, "z": None}) == {"n": 1, "b": True, "z": None}


def _last_entry(path):
    return json.loads(path.read_text().strip().splitlines()[-1])


def _executor(tmp_path):
    from ryu_ai.core import Ryu

    ryu = Ryu(allow_user_input=False)
    ryu.config.data_root = tmp_path
    return ryu.tool_executor


def test_secrets_never_reach_the_audit_log(tmp_path):
    """The regression the task asked for: a PAT on a command line must not
    round-trip to disk."""
    te = _executor(tmp_path)
    pat = "github_pat_11BL2CGTA0kABCDEFGH1234567890abcdefXYZ"
    te.exec_tool({"name": "bash", "input": {"command": f"echo tok={pat}"}})

    raw = (tmp_path / "audit.log").read_text()
    assert pat not in raw, "credential round-tripped into the audit log"
    assert "<redacted:github_pat>" in raw
    entry = _last_entry(tmp_path / "audit.log")
    assert pat not in entry["result_preview"]


def test_audit_entries_carry_session_and_origin(tmp_path):
    """Without origin tagging, usage analytics train on the test suite."""
    te = _executor(tmp_path)
    te.exec_tool({"name": "bash", "input": {"command": "echo hi"}})
    entry = _last_entry(tmp_path / "audit.log")
    assert entry["origin"] == "test"
    assert entry["session"]
    te.exec_tool({"name": "bash", "input": {"command": "echo hi2"}})
    assert _last_entry(tmp_path / "audit.log")["session"] == entry["session"]


def test_audit_log_is_owner_only(tmp_path):
    te = _executor(tmp_path)
    te.exec_tool({"name": "bash", "input": {"command": "echo hi"}})
    mode = (tmp_path / "audit.log").stat().st_mode & 0o777
    assert mode == 0o600, f"audit log is {oct(mode)}, expected 0600"


def test_audit_log_rotates_when_oversized(tmp_path, monkeypatch):
    te = _executor(tmp_path)
    monkeypatch.setattr(type(te), "_AUDIT_MAX_BYTES", 500)
    for i in range(40):
        te.exec_tool({"name": "bash", "input": {"command": f"echo {'x' * 50} {i}"}})
    assert (tmp_path / "audit.log.1").exists(), "log never rotated"
    assert (tmp_path / "audit.log").stat().st_size <= 500 * 4


def test_audit_write_failure_never_breaks_a_tool_call(tmp_path):
    """Logging is bookkeeping; a broken log must not fail the actual work."""
    te = _executor(tmp_path)
    te.config.data_root = tmp_path / "does" / "not" / "exist"
    out = te.exec_tool({"name": "bash", "input": {"command": "echo survived"}})
    assert "survived" in out
