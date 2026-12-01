"""Tests for the knowledge-dense memory & metadata upgrade.

Covers: structured typed entries, salience ranking, TF-IDF relevance search
(with stemming), token-budgeted relevance-gated injection, backward-compat
loading of the legacy flat schema, consolidation/dedup, generative capture,
and the structured MetadataStore.
"""

from __future__ import annotations

import json

from ryu_ai.memory import MemoryStore, _content_tokens, _stem
from ryu_ai.metadata import MetadataStore


class TestStemming:
    def test_plurals_and_gerunds_unify(self):
        assert _stem("tokens") == _stem("token")
        assert _stem("running") == "runn" or _stem("running") == "run"
        assert _stem("decisions") == _stem("decision")

    def test_stopwords_removed(self):
        toks = _content_tokens("the system is a set of the tools")
        assert "the" not in toks and "is" not in toks and "a" not in toks
        assert "system" in toks


class TestConcurrentReadMerge:
    def test_read_in_one_store_does_not_revert_siblings_write(self, tmp_path):
        a = MemoryStore(tmp_path)
        a.set("k", "v1")
        b = MemoryStore(tmp_path)
        b.set("k", "v2-from-B")
        a.get("k")
        assert MemoryStore(tmp_path).get("k", record_access=False).endswith("v2-from-B")

    def test_pin_in_one_store_does_not_revert_siblings_write(self, tmp_path):
        a = MemoryStore(tmp_path)
        a.set("k", "v1")
        c = MemoryStore(tmp_path)
        c.set("k", "v3-from-C")
        a.pin("k")
        fresh = MemoryStore(tmp_path)
        assert fresh.get("k", record_access=False).endswith("v3-from-C")
        assert fresh._entries["k"].pinned is True

    def test_read_counts_add_up_across_stores(self, tmp_path):
        a = MemoryStore(tmp_path)
        a.set("k", "v1")
        b = MemoryStore(tmp_path)
        a.get("k")
        b.get("k")
        assert MemoryStore(tmp_path)._entries["k"].access_count == 2

    def test_own_content_change_still_wins(self, tmp_path):
        a = MemoryStore(tmp_path)
        a.set("k", "v1")
        b = MemoryStore(tmp_path)
        b.set("k", "v2-from-B")
        a.set("k", "v3-from-A")
        assert MemoryStore(tmp_path).get("k", record_access=False).endswith("v3-from-A")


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

    def test_decisions_outrank_facts_in_index(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("trivia", "the mascot is a dragon", kind="fact", confidence=0.5)
        ms.set("arch", "services talk over gRPC not REST", kind="decision", confidence=0.95)
        listing = ms.index()
        assert listing.index("arch") < listing.index("trivia")

    def test_set_preserves_unspecified_fields(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "v1", kind="pitfall", tags=["a"])
        ms.set("k", "v2")
        e = ms.entry("k")
        assert e.data == "v2"
        assert e.kind == "pitfall"
        assert e.tags == ["a"]


class TestRelevanceSearch:
    def test_query_finds_lexical_match(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("auth", "we chose JWT over sessions for stateless scaling", kind="decision")
        ms.set("color", "the logo is teal", kind="fact")
        hits = ms.rank("scale the session token")
        assert hits and hits[0].key == "auth"
        assert "color" not in {e.key for e in hits}

    def test_query_no_match(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("auth", "JWT decision", kind="decision")
        assert "No memories matching" in ms.index("completely unrelated quantum chromodynamics")

    def test_summary_is_searchable(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "body text about widgets", summary="podman grading workaround")
        assert ms.rank("podman")[0].key == "k"


class TestKeySummaryData:
    """The reason for the v3 rework: no truncated bodies, nothing injected."""

    def test_get_returns_full_data_untruncated(self, tmp_path):
        ms = MemoryStore(tmp_path)
        data = "HEAD line\n" + ("x" * 5000) + "\nTAIL-SENTINEL"
        ms.set("big", data, summary="a big one")
        out = ms.get("big")
        assert "TAIL-SENTINEL" in out and "x" * 5000 in out
        assert "summary: a big one" in out

    def test_index_never_contains_data(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "first line\nSECRET-BODY-DETAIL", summary="short summary")
        listing = ms.index()
        assert "k — short summary" in listing
        assert "SECRET-BODY-DETAIL" not in listing

    def test_index_lists_every_entry(self, tmp_path):
        ms = MemoryStore(tmp_path)
        for i in range(60):
            ms.set(f"k{i}", f"statement {i} " * 50)
        listing = ms.index()
        assert all(f"k{i} —" in listing for i in range(60))
        assert "60 of 60" in listing

    def test_summary_derived_from_first_line(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "\n## Title line here\nbody")
        assert ms.entry("k").summary == "Title line here"

    def test_long_summary_capped_at_word_boundary(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "word " * 200)
        s = ms.entry("k").summary
        assert len(s) <= 160 and s.endswith("…") and not s.endswith("wor…")

    def test_explicit_summary_survives_unrelated_update(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "data", summary="curated")
        ms.set("k", "data", kind="pitfall")
        assert ms.entry("k").summary == "curated"

    def test_changed_data_without_summary_rederives(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "old content", summary="describes old content")
        ms.set("k", "new content")
        assert ms.entry("k").summary == "new content"

    def test_get_many(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("a", "alpha data")
        ms.set("b", "beta data")
        out = ms.get_many(["a", "b", "missing"])
        assert "alpha data" in out and "beta data" in out and "'missing' not found" in out

    def test_missing_key_suggests(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("podman_grading", "podman grading notes")
        assert "podman_grading" in ms.get("podman")

    def test_get_records_access_index_does_not(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("k", "v")
        ms.index()
        assert ms.entry("k").access_count == 0
        ms.get("k")
        assert ms.entry("k").access_count == 1

    def test_pinned_listed_first(self, tmp_path):
        ms = MemoryStore(tmp_path)
        ms.set("dec", "important", kind="decision", confidence=1.0)
        ms.set("note", "minor", kind="todo", confidence=0.1)
        ms.pin("note")
        assert ms.index().index("note") < ms.index().index("dec")

    def test_no_prompt_injection_api(self):
        assert not hasattr(MemoryStore, "build_prompt_section")


class TestBackwardCompat:
    def test_v2_value_entries_migrate_to_v3_on_load(self, tmp_path):
        (tmp_path / "memory.json").write_text(
            json.dumps({"version": 2, "entries": {"k": {"value": "First line\nrest of body", "kind": "pitfall"}}})
        )
        ms = MemoryStore(tmp_path)
        e = ms.entry("k")
        assert e.summary == "First line" and e.data == "First line\nrest of body" and e.kind == "pitfall"
        on_disk = json.loads((tmp_path / "memory.json").read_text())
        assert on_disk["version"] == 3
        assert on_disk["entries"]["k"]["data"] == "First line\nrest of body"
        assert "value" not in on_disk["entries"]["k"]

    def test_loads_legacy_flat_schema(self, tmp_path):
        path = tmp_path / "memory.json"
        path.write_text(
            json.dumps(
                {
                    "style": {"value": "concise python", "ts": "2024-01-01T00:00:00+00:00"},
                }
            )
        )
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


class TestMetadataStore:
    def test_legacy_flat_load_and_categorize(self, tmp_path):
        (tmp_path / ".ryu").mkdir()
        (tmp_path / ".ryu" / "metadata.json").write_text(json.dumps({"name": "ryu", "language": "python"}))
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
