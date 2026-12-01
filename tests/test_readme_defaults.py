"""README's config-defaults table must match the Config dataclass (task 97)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ryu_ai.config import Config

README = Path(__file__).resolve().parent.parent / "README.md"


def _defaults_table() -> dict[str, str]:
    lines = README.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if "defaults from the `Config` dataclass" in line)
    rows: dict[str, str] = {}
    for line in lines[start + 1 :]:
        if rows and not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        m = re.fullmatch(r"`(\w+)`", cells[0]) if cells else None
        if m and len(cells) >= 2:
            rows[m.group(1)] = cells[1]
    return rows


def _literal(cell: str):
    m = re.fullmatch(r"`(.*)`", cell)
    assert m, f"default cell is not a single code literal: {cell!r}"
    text = m.group(1)
    if text == '""':
        return ""
    try:
        return json.loads(text)
    except ValueError:
        return text


@pytest.mark.skipif(not README.exists(), reason="needs the repo checkout")
def test_readme_defaults_table_matches_config_dataclass():
    rows = _defaults_table()
    assert {"backend", "model", "tool_set"} <= rows.keys()
    cfg = Config()
    wrong = {
        k: (cell, getattr(cfg, k))
        for k, cell in rows.items()
        if (getattr(cfg, k) not in (None, "") if cell == "—" else _literal(cell) != getattr(cfg, k))
    }
    assert not wrong, wrong
