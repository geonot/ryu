"""Tests for the knowledge-dense memory & metadata upgrade.

Covers: structured typed entries, salience ranking, TF-IDF relevance search
(with stemming), token-budgeted relevance-gated injection, backward-compat
loading of the legacy flat schema, consolidation/dedup, generative capture,
and the structured MetadataStore.
"""

from __future__ import annotations

import json

from ryu_ai.memory import MemoryStore, _stem, _content_tokens
from ryu_ai.metadata import MetadataStore


# ── stemming / tokenization ─────────────────────────────────────────────────

class TestStemming:
    def test_plurals_and_gerunds_unify(self):
        assert _stem("tokens") == _stem("token")
        assert _stem("running") == "runn" or _stem("running") == "run"
        assert _stem("decisions") == _stem("decision")

    def test_stopwords_removed(self):
        toks = _content_tokens("the system is a set of the tools")
        assert "the" not in toks and "is" not in toks and "a" not in toks
        assert "system" in toks


# ── structured entries + salience ───────────────────────────────────────────

class TestStructuredMemory:
    def test_kind_and_tags_persist(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("d1", "use JWT", kind="decision", tags=["auth", "security"], confidence=0.95)
        e = ms.entry("d1")
        assert e.kind == "decision"
        assert "auth" in e.tags
        assert e.confidence == 0.95

    def test_invalid_kind_falls_back(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("x", "y", kind="bogus")
        assert ms.entry("x").kind == "fact"

    def test_decisions_outrank_facts_in_injection(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("trivia", "the mascot is a dragon", kind="fact", confidence=0.5)
        ms.set("arch", "services talk over gRPC not REST", kind="decision", confidence=0.95)
        section = ms.build_prompt_section()  # no query → pure salience
        # decision should appear before the fact
        assert section.index("arch") < section.index("trivia")

    def test_set_preserves_unspecified_fields(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "v1", kind="pitfall", tags=["a"])
        ms.set("k", "v2")  # update value only
        e = ms.entry("k")
        assert e.value == "v2"
        assert e.kind == "pitfall"
        assert e.tags == ["a"]


# ── relevance search ─────────────────────────────────────────────────────────

class TestRelevanceSearch:
    def test_search_finds_lexical_match(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("auth", "we chose JWT over sessions for stateless scaling", kind="decision")
        ms.set("color", "the logo is teal", kind="fact")
        hits = ms.search("scale the session token", _as_text=False, record_access=False)
        assert hits, "expected at least one hit"
        assert hits[0][0] == "auth"

    def test_search_no_match_returns_message(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("auth", "JWT decision", kind="decision")
        out = ms.search("completely unrelated quantum chromodynamics")
        assert "No memories matching" in out

    def test_search_records_access(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("auth", "JWT stateless scaling decision", kind="decision")
        before = ms.entry("auth").access_count
        ms.search("stateless scaling", record_access=True)
        assert ms.entry("auth").access_count > before


# ── token-budgeted injection ─────────────────────────────────────────────────

class TestBudgetedInjection:
    def test_budget_limits_entries(self, tmp_path):
        ms = MemoryStore(tmp_path)
        for i in range(40):
            ms.set(f"fact{i}", f"some moderately long factual statement number {i} " * 3, kind="fact")
        section = ms.build_prompt_section(token_budget=120)
        # Should be far fewer than 40 lines given the tiny budget.
        body_lines = [ln for ln in section.splitlines() if ln.startswith("- ")]
        assert 0 < len(body_lines) < 40

    def test_pinned_always_included(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("pin_me", "critical pinned note", kind="fact")
        ms.pin("pin_me")
        for i in range(30):
            ms.set(f"noise{i}", f"irrelevant noise {i}", kind="fact")
        section = ms.build_prompt_section("something totally different", token_budget=80)
        assert "pin_me" in section

    def test_high_conf_decisions_always_included(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("big_decision", "monorepo not polyrepo", kind="decision", confidence=0.95)
        for i in range(30):
            ms.set(f"noise{i}", f"irrelevant chatter {i}", kind="fact")
        section = ms.build_prompt_section("unrelated query about widgets", token_budget=80)
        assert "big_decision" in section

    def test_empty_store_injects_nothing(self, tmp_path):
        ms = MemoryStore(tmp_path)
        assert ms.build_prompt_section("anything") == ""


# ── backward compatibility ───────────────────────────────────────────────────

class TestBackwardCompat:
    def test_loads_legacy_flat_schema(self, tmp_path):
        path = tmp_path / "memory.json"
        path.write_text(json.dumps({
            "style": {"value": "concise python", "ts": "2024-01-01T00:00:00+00:00"},
        }))
        ms = MemoryStore(tmp_path)
        assert ms.entry("style") is not None
        assert "concise python" in ms.get("style")

    def test_loads_bare_string_values(self, tmp_path):
        path = tmp_path / "memory.json"
        path.write_text(json.dumps({"k": "just a string"}))
        ms = MemoryStore(tmp_path)
        assert "just a string" in ms.get("k")

    def test_new_envelope_round_trips(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("a", "b", kind="convention", tags=["t"])
        ms2 = MemoryStore(tmp_path)
        e = ms2.entry("a")
        assert e.kind == "convention" and e.tags == ["t"]


# ── consolidation / capture ──────────────────────────────────────────────────

class TestConsolidation:
    def test_consolidate_merges_near_duplicates(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("a", "always run pytest before committing changes", kind="convention")
        ms.set("b", "always run pytest before committing changes", kind="convention")
        removed = ms.consolidate()
        assert removed == 1
        assert len(ms) == 1

    def test_capture_dedupes_by_content(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.capture("the build uses cmake", kind="fact")
        ms.capture("the build uses cmake", kind="fact")
        assert len(ms) == 1


# ── metadata store ───────────────────────────────────────────────────────────

class TestMetadataStore:
    def test_legacy_flat_load_and_categorize(self, tmp_path):
        (tmp_path / ".ryu").mkdir()
        (tmp_path / ".ryu" / "metadata.json").write_text(
            json.dumps({"name": "ryu", "language": "python"})
        )
        m = MetadataStore(tmp_path)
        section = m.build_prompt_section()
        assert "identity" in section and "name=ryu" in section
        assert "stack" in section and "language=python" in section

    def test_set_with_category_and_confidence(self, tmp_path):
        m = MetadataStore(tmp_path)
        m.set("auth", "JWT only", category="constraint", confidence=0.95)
        assert m.entry("auth").category == "constraint"
        section = m.build_prompt_section()
        assert "constraint" in section

    def test_round_trips(self, tmp_path):
        m = MetadataStore(tmp_path)
        m.set("goal", "ship v1", category="goal")
        m2 = MetadataStore(tmp_path)
        assert m2.entry("goal").value == "ship v1"
        assert m2.entry("goal").category == "goal"

    def test_empty_renders_nothing(self, tmp_path):
        m = MetadataStore(tmp_path)
        assert m.build_prompt_section() == ""

    def test_as_dict_flat_view(self, tmp_path):
        m = MetadataStore(tmp_path)
        m.set("a", "1")
        m.set("b", "2")
        assert m.as_dict() == {"a": "1", "b": "2"}
