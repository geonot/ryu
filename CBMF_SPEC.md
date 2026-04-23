# Codebase Map Format (CBMF)
### A Structured, Language-Agnostic Standard for AI-Navigable Codebase Representation

**Status:** Draft — Request for Comment  
**Version:** 0.1.0  
**Authors:** CBMF Working Group  
**Repository:** https://github.com/cbmf/spec  
**License:** CC BY 4.0  

---

## Abstract

AI coding agents operating on large software systems face a fundamental constraint: the
context window. To reason about a codebase, agents currently read raw source files — an
approach whose token cost grows quadratically with task complexity, crowding out the context
budget available for actual code generation. On a 50,000-line codebase, an agent performing a
non-trivial refactor may consume over 100,000 tokens before writing a single line of code —
and still produce an incomplete change plan because its discovery process was unbounded.

This document specifies the **Codebase Map Format (CBMF)**, a structured, language-agnostic
representation of codebases designed for machine consumption by AI coding agents. CBMF models
a codebase as a directed graph: nodes are symbols (modules, classes, interfaces, functions,
methods, variables) and edges are relationships (imports, calls, inherits, implements,
overrides). Every symbol is reachable via a deterministic, human-readable path address.
Signatures, docstring summaries, line ranges, and complexity metrics are first-class fields.

A CBMF-enabled agent follows a three-phase cycle — **Orient, Navigate, Act** — loading
compact graph data for orientation (~2,000–8,000 tokens) and issuing targeted graph queries
for navigation, then reading raw source only for the specific symbols it will modify. Across
two worked examples, CBMF reduces the context cost of pre-write discovery by 10–40× while
simultaneously improving change completeness (by exposing cross-package dependency edges
invisible to source-reading approaches).

CBMF v0.1 defines the node schema, edge schema, path grammar, JSON serialization format,
SQLite storage schema, and a normative CBMF server API. It is designed to be implemented in
an afternoon by any team with tree-sitter familiarity, and consumed by any agent architecture
that supports tool calls. The specification is offered as an open standard with a public
community process.

---

## Table of Contents

1. [Motivation & Problem Statement](#1-motivation--problem-statement)
2. [Prior Art Survey](#2-prior-art-survey)
3. [Core Design Principles](#3-core-design-principles)
4. [Format Specification](#4-format-specification)
5. [Path Addressing System](#5-path-addressing-system)
6. [The Agentic Operation Model](#6-the-agentic-operation-model)
7. [Worked Examples](#7-worked-examples)
8. [Tooling & Implementation Guide](#8-tooling--implementation-guide)
9. [Open Questions & Future Work](#9-open-questions--future-work)
10. [Conclusion](#10-conclusion)

**Appendices**
- [Appendix A: Quick Reference — Node & Edge Kinds](#appendix-a-quick-reference)
- [Appendix B: CBMF vs. Prior Art Comparison Table](#appendix-b-cbmf-vs-prior-art)
- [Appendix C: Normative References](#appendix-c-normative-references)

---

## 1. Motivation & Problem Statement

### 1.1 The New Compute Bottleneck: Attention, Not FLOPS

For the first time in software history, the dominant productivity constraint in AI-assisted coding is
not raw compute throughput — it is *context*. Large language models operate within fixed-size
context windows. Every token fed into that window consumes capacity that could otherwise hold
decision-relevant information. When an AI coding agent must read source files to understand a
codebase, it must spend its most precious resource — context tokens — on the least semantically
dense representation of code that exists: raw text.

This creates a structural tension at the heart of agentic software engineering. The systems most
worth automating — large, complex, production codebases — are precisely the ones whose raw
representation is too large to fit in any practical context window. A 100,000-line Python
monorepo, tokenized, occupies roughly 1.2–1.8 million tokens. The most capable models available
as of 2025 support windows of 200,000 tokens at the high end, often with significant degradation
in reasoning quality beyond 50,000–100,000 tokens due to the *lost-in-the-middle* effect
documented by Liu et al. (2023). The gap between what matters and what fits is not marginal — it
is an order of magnitude.

The consequence is that today's AI coding agents are fundamentally context-impoverished when
operating on real software. They hallucinate function signatures because they have not read the
file defining them. They propose refactors that break callers they have never seen. They miss
architectural patterns that span dozens of files. They ask the user to paste code snippets — a
human-mediated, error-prone, non-scalable retrieval mechanism — because they have no other path
to the information they need.

**CBMF (Codebase Map Format) is a response to this bottleneck**: a compact, structured, machine-
readable representation of a codebase's semantic skeleton, designed so that an AI agent can
reason about an entire system's architecture, navigate to exactly the artifact it needs, and act
with high confidence — all without reading raw source code.

---

### 1.2 Anatomy of the Context Inflation Problem

To understand why CBMF is necessary rather than merely convenient, we must be precise about the
failure modes of current approaches. There are three dominant strategies agents use today to
acquire codebase understanding, and each has a disqualifying flaw at scale.

#### Strategy A: Full-Context Ingestion

The agent reads all relevant files at the start of a session. For small projects (under ~2,000
lines), this works adequately. Beyond that threshold, the agent faces a forced triage problem: it
cannot read everything, so it reads what it guesses is relevant. This guessing is itself
uninformed — the agent has no structural map to guide the guess. The result is a feedback loop of
blind file reads: read a file, discover a dependency, read that file, discover another, until the
context window is exhausted or the task is abandoned.

**Failure mode**: Exponential context growth from dependency cascades. A single function call can
pull three levels of abstraction — the call site, the function definition, and the interface it
implements — each in a different file. For a non-trivial task touching five components, the agent
routinely ingests 15–30 files before it has enough information to act.

#### Strategy B: RAG-Based Retrieval

Retrieval-Augmented Generation (RAG) pipelines embed code chunks into vector stores and retrieve
the top-*k* semantically similar passages at query time. This reduces per-session context
consumption by deferring reads to query time. However, RAG over code has well-documented
structural deficiencies:

- **Semantic proximity ≠ structural relevance.** A function that calls `authenticate_user` is
  structurally dependent on its implementation, but their vector representations may differ
  substantially if one is business logic and the other is cryptographic plumbing. Embedding
  distance does not capture call graph distance.
  
- **Chunk boundary artifacts.** Chunking strategies that split on lines, tokens, or even function
  boundaries lose the module-level and class-level context that gives code meaning. The retrieved
  chunk for `validate_schema()` tells you nothing about the class it belongs to, whether it is
  overridden in subclasses, or what exceptions it is documented to raise.

- **No graph traversal.** RAG is inherently document-centric. It cannot answer "what are all
  callers of this function?" or "what classes inherit from this base?" without precomputing and
  indexing those relationships explicitly — at which point it is no longer pure RAG; it is
  implicit graph retrieval with no principled schema.

- **Retrieval quality degrades with codebase size.** As the corpus grows, recall on structurally
  relevant chunks declines. Agents compensate by increasing *k*, which reintroduces context
  inflation.

**Failure mode**: Structural blindness. The agent finds syntactically similar code but misses the
architectural relationships that determine whether its proposed change is safe.

#### Strategy C: Tool-Mediated File I/O

The agent is given tools to list directories, read files, and search for symbols. It conducts a
programmatic exploration — list the repo, find the relevant module, read the file, find the
function. This is the most common pattern in production agentic coding systems as of 2025.

This strategy is better than the preceding two because it is lazy — the agent reads only what it
asks for — and because explicit tool calls are auditable. However, it has its own structural
pathology: **exploration latency and exploration cost compound multiplicatively**.

Consider an agent tasked with "add an `audit_log` parameter to `UserService.delete_user` and
propagate the change to all callers." To execute this correctly, the agent must:

1. Find `UserService` — likely a directory search or grep (`1 tool call, ~200 tokens`)
2. Read the file containing `UserService` to find `delete_user`'s signature (`1 read, ~800 tokens`)
3. Find all callers of `delete_user` — either a grep across the repo or a static analysis call (`1–N reads`)
4. For each caller, read its file to understand calling context before modifying it (`N reads`)
5. Verify that the callers do not themselves have callers that need updating (if the signature change propagates) (`recursive expansion`)

On a real codebase, step 3 might return 12 callers. Steps 4–5 then require 12 file reads plus
their own recursive expansions. An agent with a 128k-token window can easily exhaust it before
determining the *scope* of the change — before writing a single line of code.

**Failure mode**: Quadratic context growth relative to change scope. The more impactful the
task, the more context it consumes for discovery alone, leaving less for execution.

---

### 1.3 What Is Actually at Stake

The context inflation problem is not merely an inconvenience for AI tooling teams. It has direct,
measurable consequences for the reliability and safety of AI-assisted software modification:

**1. Incomplete refactors ship.** When an agent exhausts its context budget during caller
discovery, it either hallucinates the remaining callers (inventing changes it cannot verify) or
truncates the refactor, producing code that is internally inconsistent. Both outcomes are worse
than no change at all: the first introduces subtle bugs; the second introduces compile-time or
runtime errors that the developer must discover and triage.

**2. Architectural understanding is session-local.** Every new session starts cold. The agent
has no accumulated model of the codebase's structure. Each task requires re-exploring the same
territory — re-reading the same files, re-discovering the same patterns — with no amortization
across sessions. At scale, this is a massive waste of compute and latency.

**3. Cross-cutting concerns become invisible.** Patterns that manifest across many files —
authentication middleware applied across routes, a logging convention used in every service,
a transaction management pattern woven through the data layer — are invisible to an agent that
reads files one at a time. The agent optimizes locally and violates global invariants, because
it has no representation of those invariants.

**4. The context window becomes a liability for trust.** When an agent reads 40 files to answer
one question, the user cannot audit what the agent "knows" versus what it has inferred or
hallucinated. The opacity of a bloated context erodes trust. Ironically, *more* context can mean
*less* trustworthy outputs.

**5. Latency and cost scale with complexity.** In commercial deployments, each token processed
has a direct monetary cost and latency contribution. An agent that requires 80,000 tokens of
context to begin writing code on a complex task is not only slower — it is economically
unviable at scale. Context inflation is a billing problem as much as it is a technical one.

---

### 1.4 The Cartography Analogy

Consider how human engineers navigate large codebases. A senior engineer joining a new team does
not read every source file. They:

1. Read the README and architecture overview — *what does this system do, at a high level?*
2. Examine the module structure — *how is the system organized?*
3. Identify the key abstractions — *what are the core classes and interfaces?*
4. Trace a critical path — *how does a request flow from ingress to database?*
5. Read specific files only when they need to modify or understand them in depth.

This is *cartographic* navigation. The engineer carries a mental map of the territory, then
descends into the territory only when the task demands it. The map is not the territory — it is
a semantically compressed representation that enables efficient, targeted exploration.

Current AI coding agents have no map. They navigate by walking the territory blindly, file by
file, function by function, spending context tokens on raw source text that is 80–95% irrelevant
to the task at hand.

**CBMF is the map.** It is a first-class, machine-readable artifact that captures the semantic
structure of a codebase — modules, classes, functions, relationships, signatures — in a compact,
navigable form. An agent equipped with a CBMF file can answer orientation questions instantly,
without reading source:

- *"What modules does this project contain, and what are their responsibilities?"*
- *"What is the full signature of `UserService.delete_user`, including its documented exceptions?"*
- *"Who calls `authenticate_token`?"*
- *"What classes implement the `StorageBackend` interface?"*
- *"Which functions in the `billing` module have cyclomatic complexity above 10?"*

Once oriented, the agent reads *exactly* the source it needs — directed by the map rather than
discovered by exhaustive search — and acts with the confidence of structural understanding rather
than the fragility of partial inference.

---

### 1.5 The Paradigm Shift: From Source-as-Context to Map-as-Context

The conceptual shift CBMF proposes is fundamental: **source code is not a context artifact; it
is a retrieval target**.

Under current practice, an agent conflates two roles that should be separated:

- **Orientation** (understanding architecture, relationships, and signatures) → currently served
  by reading source
- **Execution** (reading or modifying specific code) → currently served by reading source

Both roles consume the same context budget with the same medium (raw text), even though
orientation requires only a fraction of the information density that raw source provides. CBMF
decouples these roles:

- **Orientation** → served by CBMF (compact, structured, cached, shareable)
- **Execution** → served by targeted source reads, scoped by CBMF-guided navigation

This separation has cascading benefits:

| Concern | Source-as-Context (Current) | Map-as-Context (CBMF) |
|---|---|---|
| Context tokens for orientation | 10,000–200,000+ | 2,000–15,000 |
| Cross-session amortization | None (cold start every session) | Full (CBMF is a persistent artifact) |
| Structural completeness | Partial (reads what fits) | Complete (whole-codebase graph) |
| Caller/callee discovery | File search + grep | Direct graph lookup |
| Signature accuracy | Hallucinated if file unread | Exact (generated from source) |
| Auditability | Low (opaque context blob) | High (explicit graph queries) |
| Cost scaling | O(n) to O(n²) with codebase size | O(1) with CBMF + O(k) targeted reads |

The last row is the most important. A well-designed CBMF allows an agent's context *footprint*
to remain roughly constant as the codebase grows, because the map grows without bloating the
agent's working context. The agent loads the map summary (or queries it via a CBMF server), then
fetches precisely the nodes and edges it needs. This is not a marginal improvement — it is a
change in the asymptotic complexity of agentic codebase navigation.

---

### 1.6 Why a Standard, Not a Tool

A natural objection at this point: language servers already provide some of this. IDEs have
symbol indexes. `ctags` has existed since 1978. Why propose a new standard rather than building
on existing infrastructure?

The answer is threefold, and addressed in full in Section 2 (Prior Art Survey). In summary:

1. **Existing formats are optimized for interactive human IDE tooling**, not for machine
   consumption by AI agents. The Language Server Protocol (LSP) is a request/response protocol
   requiring a live language server process — not a portable, file-based representation an agent
   can load cold. LSIF (Language Server Index Format) is closer, but its vertex/edge model
   optimizes for IDE hover/jump-to-definition, not for agent-oriented graph traversal and
   signature summarization.

2. **No existing format provides agent-semantics**: docstring summaries, complexity annotations,
   change frequency signals, and cross-file relationship graphs in a single portable document
   that an agent can load without running a language server.

3. **Standardization enables an ecosystem.** A CBMF generator for Python is useful to Python
   agents. A CBMF generator for Go, Rust, TypeScript, and Java, all producing the same format,
   enables a single agent architecture to navigate any codebase. Standards create network effects
   that tools cannot.

---

### 1.7 Scope of This Specification

This document specifies CBMF version 0.1 — a foundation covering the core representation needs
for single-repository, single-language codebases, with extension points for polyglot and
distributed systems. Specifically, v0.1 defines:

- The node model: modules, classes, functions, methods
- The edge model: imports, calls, inheritance, implementation, overrides
- The path addressing system: deterministic, human-readable symbol paths
- The signature representation: argument types, return types, docstring summaries, line ranges
- The graph serialization format: JSON-based with normative schema
- The agentic operation model: how agents load, query, and navigate CBMF artifacts

The following are explicitly out of scope for v0.1 but identified as extension targets in
Section 9:

- Runtime call graphs (dynamic dispatch resolution)
- Test-to-source coverage mapping
- Multi-repo / distributed monorepo federation
- Semantic versioning of the map relative to source history
- Embedding-augmented CBMF (vector annotations on nodes)

The design of v0.1 deliberately reserves extension points for all of these. The format is
versioned, and the schema is designed to be forward-compatible with future node and edge types.

---

## 2. Prior Art Survey

The problem of representing codebase structure for machine consumption is not new. Since the
early 1970s, software tools have attempted to build navigable indexes of source code —
first for human-operated editors, then for IDEs, and most recently for language-aware developer
tooling. CBMF is not proposed in ignorance of this history. It is proposed because each prior
system made design choices that were correct for its era and use case, and those choices
collectively leave a gap that only a purpose-built agent-oriented format can fill.

This section surveys the most relevant prior systems, characterizes their design intent, and
states precisely what each fails to provide for the agentic coding use case.

---

### 2.1 ctags / Universal Ctags (1978–present)

**What it is.** `ctags`, originally written by Ken Arnold in 1978, generates a flat index file
(the `tags` file) mapping symbol names to file paths and line numbers. `Universal Ctags` is the
actively maintained fork, supporting over 100 languages via regex-based and parser-based
extraction.

**Design intent.** Navigate from a symbol name to its definition — specifically, to support the
`:tag` command in `vi`. The target user is a human pressing a keyboard shortcut; the target
latency is milliseconds.

**What it captures:**
- Symbol name → file path + line number
- Symbol kind (function, class, macro, variable, etc.)
- Optional: scope (which class or namespace a symbol belongs to)
- Optional: signature (some language parsers)

**What it misses for CBMF purposes:**

1. **No edge representation.** `ctags` is a symbol *index*, not a graph. It records where
   symbols are defined but has no concept of who calls whom, what imports what, or which class
   inherits from which base. The caller/callee relationship — arguably the most important
   structural relationship for agentic reasoning — is entirely absent.

2. **No type information.** The `tags` file format has a `typeref` extension field, but it is
   sparsely populated and non-normative. There is no standardized representation of parameter
   types, return types, or generic bounds.

3. **No docstring or summary extraction.** `ctags` records line numbers, not semantics. An agent
   cannot ask "what does this function do?" without reading the raw source.

4. **Name-keyed, not path-addressed.** Tags files use flat symbol names as keys. In any
   non-trivial codebase, symbol names collide (`get`, `update`, `validate` appear hundreds of
   times). Navigation requires disambiguation by file path, which requires knowing the file path
   — which requires knowing the structure, which is the problem we are trying to solve.

5. **Regex-based parsers are unsound.** For languages where Universal Ctags falls back to regex
   (as opposed to proper parsers), the output is approximate. Macros, decorators, metaprogramming,
   and generated code all produce incorrect or missing entries.

**Verdict.** ctags is a symbol *locator* for human editors. It is a useful primitive but not a
foundation for agent-navigable structural representation.

---

### 2.2 Language Server Protocol (LSP) — Microsoft, 2016

**What it is.** LSP is a JSON-RPC protocol that standardizes the interface between editors/IDEs
(clients) and language-specific analysis servers (servers). It enables features like
autocomplete, go-to-definition, find-references, hover documentation, and rename refactoring —
across all editors that implement the client side.

**Design intent.** Decouple language intelligence from editor implementation. The target users
are human developers interacting with an IDE in real time; the target latency is tens to hundreds
of milliseconds per request.

**What it captures (via server computation):**
- Symbol definitions and references (textDocument/definition, textDocument/references)
- Hover documentation including type signatures and docstrings
- Workspace symbol search
- Call hierarchy (incoming/outgoing calls) — added in LSP 3.16
- Type hierarchy (supertypes/subtypes) — added in LSP 3.17
- Semantic tokens (fine-grained syntax classification)

**What it misses for CBMF purposes:**

1. **Process-bound, not portable.** LSP is a *protocol*, not a *format*. There is no LSP file
   you can serialize, commit to a repository, distribute to an agent, and query offline. Accessing
   LSP data requires spawning a language server process, establishing a JSON-RPC connection,
   sending requests, and waiting for responses. This is appropriate for an IDE; it is a
   prohibitive operational dependency for an AI agent navigating a codebase in a sandboxed
   environment or a CI context where a language server may not be available.

2. **Request granularity is file-local.** LSP requests operate on text document positions
   (`textDocument/URI` + line + column). Getting a full codebase-level call graph requires issuing
   one request per symbol, per file — thousands of round trips, with no bulk query API.

3. **No persistent snapshot.** LSP servers maintain in-memory state tied to open editor sessions.
   There is no supported mechanism to serialize the full analysis state into a portable artifact.
   Every agent session must re-warm the language server.

4. **Server quality is highly variable.** The richness of LSP data depends entirely on the
   quality of the language server implementation. `rust-analyzer` returns excellent type
   information; many community language servers for Python (before `pyright`), Ruby, and PHP
   returned incomplete or incorrect results for years. CBMF, generated from a dedicated extractor,
   can enforce completeness guarantees that LSP cannot.

5. **Not designed for whole-codebase graph export.** While LSP 3.16+ added call hierarchy, it
   was designed for on-demand, user-initiated queries ("show me callers of this function as I
   browse"). Exporting the complete call graph for a 500-function module is not a supported or
   efficient use case.

**Verdict.** LSP is the most capable existing system for language-aware code intelligence, and
CBMF generators SHOULD use LSP-compatible language servers as a backend where available. But
LSP is a runtime protocol, not a portable artifact format. CBMF occupies the complementary
role: the serialized, offline, agent-consumable snapshot that LSP can help generate.

---

### 2.3 Language Server Index Format (LSIF) — Microsoft, 2019

**What it is.** LSIF is a static dump format for LSP data — a JSON-Lines file encoding the
same graph that LSP servers compute dynamically, persisted to disk for offline consumption.
It was designed primarily to power code navigation in web-based code hosting (GitHub, Sourcegraph,
GitLab) without requiring a live language server.

**Design intent.** Enable code intelligence features (hover, go-to-definition, find-references)
in static code hosting contexts. Target users are human developers browsing code on the web.

**What it captures:**
- Documents (files), ranges (spans within files)
- Definition edges (range → definition range)
- Reference edges (range → all reference ranges)
- Hover results (documentation, type signatures as rendered Markdown)
- Diagnostic results
- Implementation edges (interface → implementations)

**What it misses for CBMF purposes:**

1. **Optimized for position-lookup, not graph traversal.** LSIF's data model is range-centric:
   everything is anchored to a `(file, line, column)` range. To find "all callers of function X,"
   an LSIF consumer must: locate the definition range of X, find the `referenceResult` vertex
   connected to it, iterate all reference ranges. This is an O(n) scan over the LSIF file with
   no indexing. For agent graph queries ("give me all callers of X as a list"), LSIF is the wrong
   data structure.

2. **No semantic node types.** LSIF has no concept of "this range is a function with these
   parameters and this return type." It has ranges and hover text (Markdown strings). The hover
   text for a function in LSIF is a rendered Markdown blob — a human-readable string, not a
   machine-parseable signature record. An agent parsing LSIF hover text to extract argument types
   is doing string parsing of rendered documentation, which is fragile and language-specific.

3. **Enormous file sizes.** LSIF files for large codebases are massive. The LSIF export for the
   TypeScript compiler itself (roughly 150k lines) produces a multi-gigabyte LSIF file because
   every reference range for every occurrence of every symbol is recorded. This is useful for
   web-based hover functionality; it is unusable as an agent context artifact.

4. **No call graph representation.** LSIF records *references* (all places a symbol appears) but
   not *calls* (the directional relationship "function A invokes function B with these arguments").
   This distinction matters: a symbol can be referenced without being called (passed as a
   callback, stored in a data structure, used in a type annotation). CBMF needs the call graph,
   not the reference graph.

5. **No docstring summarization.** Hover text is a rendered documentation string, not a
   structured summary. CBMF treats the docstring summary as a first-class field — a concise,
   agent-readable description of what a symbol does, not a raw docstring dump.

**Verdict.** LSIF is the closest prior art to CBMF's positioning as a serialized, offline code
intelligence artifact. CBMF acknowledges LSIF as its most direct predecessor and improves on it
on four axes: semantic node types, graph-query optimization, agent-scale compactness, and
call-graph representation. CBMF generators SHOULD leverage LSIF as an intermediate representation
where language toolchains support it.

---

### 2.4 tree-sitter (GitHub, 2018)

**What it is.** tree-sitter is a parser-generator framework and incremental parsing library.
It produces concrete syntax trees (CSTs) from source code with sub-millisecond latency and
error recovery, supporting over 100 languages. It is the parsing foundation for Neovim, GitHub's
code search, and many AI coding tools.

**Design intent.** Provide fast, accurate, error-tolerant parsing as a universal library primitive.
tree-sitter produces syntax trees; what you do with them is up to the consumer.

**What it captures (as a library, not a format):**
- Full concrete syntax trees (every token, every delimiter, every comment)
- Node types per language grammar
- Incremental re-parsing on edit (for editor integration)
- Pattern matching via tree-sitter query language (S-expression patterns)

**What it misses for CBMF purposes:**

1. **tree-sitter produces CSTs, not semantic graphs.** A CST is a faithful representation of the
   source text — every parenthesis, every comma, every whitespace-significant token is a node.
   This is ideal for syntax highlighting and incremental parsing; it is the wrong granularity for
   agent reasoning. An agent asking "what is the signature of `UserService.delete_user`?" does not
   want a 40-node CST subtree — it wants a structured record with name, parameters, types, and
   docstring.

2. **No cross-file analysis.** tree-sitter is a single-file, syntax-level tool. It has no concept
   of imports, of symbol resolution across files, or of the relationship between a function call
   site and its definition in another module. Cross-file analysis requires a semantic layer built
   on top.

3. **No type inference.** tree-sitter grammars capture syntactic type annotations (if present)
   but perform no type inference. In Python, the argument type of a function that lacks
   annotations is unknown to tree-sitter. CBMF requires type information from semantic analysis.

4. **No output format.** tree-sitter is a library, not a serialization standard. There is no
   canonical format for "a tree-sitter analysis of this codebase." Different consumers build
   different schemas on top of tree-sitter, producing a fragmentation problem that CBMF resolves.

**Verdict.** tree-sitter is the ideal parsing backbone for CBMF *generators* — fast, accurate,
language-agnostic parsing with a rich query language for symbol extraction. CBMF generators
SHOULD use tree-sitter (or equivalent) as their first-pass parser. But tree-sitter itself is not
a codebase representation format; it is a parsing primitive that CBMF builds upon.

---

### 2.5 OpenGrok (Sun Microsystems / Oracle, 2006)

**What it is.** OpenGrok is a source code search and cross-reference engine, originally built
for navigating the OpenSolaris source tree. It indexes large codebases and provides a web
interface for cross-reference navigation, text search, and history browsing.

**Design intent.** Enable human developers to navigate very large source trees (millions of
lines) via a web browser. Optimized for read-heavy, cross-reference workloads.

**What it captures:**
- Full-text search index (Lucene-based)
- Cross-reference index: symbol definitions and usages by file and line
- Directory and file tree browsing
- VCS history integration (blame, log, diff)

**What it misses for CBMF purposes:**

1. **Server-bound, not portable.** OpenGrok is an indexing and serving system. Its indexes are
   opaque Lucene structures; there is no documented format for extracting its cross-reference
   graph as a portable artifact.

2. **Text-search granularity.** OpenGrok's cross-references are text-based (all occurrences of
   the string "delete_user"), not semantically resolved. A reference to `delete_user` in a
   comment, a string literal, and a call site are indistinguishable in the index.

3. **No type information, no signatures, no call graph.** OpenGrok is a documentation and
   navigation system, not a semantic analysis system. It answers "where does this name appear?"
   not "what is the relationship between these two symbols?"

4. **Not agent-operable.** OpenGrok is a web application. An agent would need to make HTTP
   requests to an OpenGrok server, scrape HTML, and parse the results — a brittle integration
   with no machine-readable API.

**Verdict.** OpenGrok solves the large-codebase navigation problem for human developers in a
browser, not for AI agents in a context window. It is not a relevant foundation for CBMF but
confirms the universal need that CBMF addresses: at scale, codebase structure must be indexed,
not read raw.

---

### 2.6 Kythe (Google, 2015)

**What it is.** Kythe is a framework for building cross-reference and code intelligence systems
over very large codebases. It defines a language-agnostic graph schema for code facts (the
"Kythe schema"), a set of indexer tools for major languages (C++, Java, Go, Python, TypeScript),
and a serving infrastructure for querying the resulting graph.

**Design intent.** Power cross-reference and semantic analysis at Google's monorepo scale (billions
of lines). Target users are Google engineers and internal tools requiring high-fidelity semantic
analysis.

**What it captures (schema):**
- Nodes: files, packages, named entities (functions, classes, variables, parameters)
- Facts on nodes: node kind, complete name, type, documentation
- Edges: defines, ref, ref/call, ref/init, extends, overrides, generates, satisfies
- Anchors: byte-range positions in source files, linked to nodes via defines/ref edges

**What it misses for CBMF purposes:**

1. **Operational complexity is prohibitive.** Running Kythe requires language-specific
   indexers, a serving pipeline (LevelDB or Bigtable), and a GraphStore query layer. The
   operational overhead is appropriate for a company running it at Google scale with dedicated
   infrastructure. It is not viable for a developer team wanting to generate a codebase map in
   a CI pipeline in under 30 seconds.

2. **No portable single-file format.** Kythe's storage format is a GraphStore (a key-value store
   with a specialized schema). There is a protobuf serialization format for Kythe entries
   (`kythe/proto/storage.proto`), but it is not designed for direct agent consumption — it is an
   internal storage format.

3. **Not designed for context-window consumption.** Kythe's outputs are designed for serving
   infrastructure queries, not for loading into an AI context window. A full Kythe graph for a
   medium codebase would be gigabytes of protobuf.

4. **Schema complexity exceeds agent needs.** Kythe's schema has 40+ edge kinds and extensive
   support for language-specific features (generated code, macros, template instantiation). This
   richness is valuable at Google scale; for CBMF, it is noise that degrades the signal-to-noise
   ratio of agent context.

**Verdict.** Kythe is the most semantically complete prior art for CBMF's graph model. Its node
and edge taxonomy directly informed CBMF's design. However, Kythe optimizes for infrastructure-
scale serving while CBMF optimizes for portable, agent-consumable artifacts. CBMF is to Kythe
what SQLite is to Oracle: deliberately constrained, deployable anywhere, and good enough for 99%
of real-world use cases.

---

### 2.7 Call Graph Tools: Doxygen, Understand, CodeChef, Sourcetrail

A family of tools generates call graphs and dependency graphs for specific languages or general
purposes. Representative examples:

- **Doxygen**: Documentation generator that produces call/caller graphs as Graphviz `.dot` files
  for C, C++, and related languages. Output is visualization-oriented (SVG/PNG), not
  machine-parseable for agent queries. No structured serialization of the graph.

- **Scitools Understand**: Commercial static analysis suite producing call graphs, dependency
  graphs, and metrics for C/C++, Java, Python, and others. Excellent analysis quality but
  proprietary format, license-gated, and not designed for AI agent integration.

- **Sourcetrail** (discontinued 2021): Open-source code exploration tool generating a navigable
  graph of symbols and dependencies. Stored in a SQLite database with a documented schema —
  notably, the most agent-accessible prior art in this category. Discontinued without a
  successor; the SQLite schema was not designed for portability or agent consumption.

- **python-call-graph, pycallgraph2, py2neo**: Language-specific call graph generators for
  Python. Produce Graphviz or Neo4j graphs from runtime tracing or static analysis. Runtime
  tracing produces dynamic call graphs (accurate but not static); static analysis variants are
  approximate and miss dynamic dispatch. No standard output format.

**What these tools collectively miss:**

They are all point tools for a single language or a single concern (visualization, metrics,
documentation). None produces a comprehensive, language-agnostic, structured artifact that
combines signatures + relationships + docstring summaries + line ranges in a single portable
file. Each solves a fragment of what CBMF solves holistically.

---

### 2.8 Emerging AI-Specific Approaches

Several recent systems have recognized the same gap CBMF addresses and proposed partial
solutions:

- **Aider's repo-map (2023)**: Aider generates a "repository map" — a structured text summary of
  files and their key symbols, formatted as a prompt prefix for the LLM. This is conceptually
  aligned with CBMF's orientation role but is a free-text format (not a structured schema),
  lacks edge representation, and is designed for a single tool's prompt architecture rather than
  as a portable interoperability standard.

- **Sourcegraph Cody's context engine**: Embeds code chunks into vectors and retrieves them
  per-query. As analyzed in §1.2 (Strategy B), this has the structural blindness failure mode.
  Sourcegraph's more recent "symbol graph" work moves toward explicit graph retrieval, but is
  tied to the Sourcegraph platform rather than exposed as an open format.

- **OpenAI Codex / GitHub Copilot context construction**: Proprietary heuristics for selecting
  relevant files and snippets to prepend to prompts. Not a documented or portable format;
  optimized for single-completion rather than multi-step agentic workflows.

- **Microsoft's CodeBERT / GraphCodeBERT**: Research models incorporating data flow graphs and
  AST structure into code embeddings. These inform the embedding-augmented extension point in
  CBMF v0.2 but are not navigable representations in the CBMF sense — they produce dense
  vectors, not traversable graphs.

---

### 2.9 The Gap Matrix

The following table summarizes what each prior system provides against CBMF's core requirements:

| Requirement | ctags | LSP | LSIF | tree-sitter | Kythe | Aider repo-map | **CBMF** |
|---|---|---|---|---|---|---|---|
| Portable file artifact | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✓ |
| Language-agnostic | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Typed signatures | ✗ | ✓* | ~† | ✗ | ✓ | ✗ | ✓ |
| Docstring summaries | ✗ | ✓* | ~† | ✗ | ✓ | ~ | ✓ |
| Call graph edges | ✗ | ✓* | ✗ | ✗ | ✓ | ✗ | ✓ |
| Import/dep edges | ✗ | ✓* | ✗ | ✗ | ✓ | ✗ | ✓ |
| Inheritance edges | ✗ | ✓* | ~ | ✗ | ✓ | ✗ | ✓ |
| Path addressing | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Agent-scale compact | ✓ | N/A | ✗ | N/A | ✗ | ✓ | ✓ |
| Normative schema | ~ | ✓ | ✓ | N/A | ✓ | ✗ | ✓ |
| Offline / no server | ✓ | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ |
| Graph-query ready | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ |

*Via live server process only — not portable  
†As rendered Markdown strings, not structured records

The gap is clear: no existing system satisfies all twelve requirements simultaneously. CBMF is
designed to fill the full matrix.

---

## 3. Core Design Principles

CBMF's format specification does not emerge from arbitrary choices. Every structural decision
is governed by a small set of explicit, prioritized design principles. These principles exist to
resolve conflicts — when two reasonable design options are in tension, the principles provide a
deterministic decision procedure. They also serve as a litmus test for future extensions: a
proposed addition to the format must be justified against these principles or explicitly
acknowledged as a deliberate tension with them.

There are five principles, ordered by precedence. When two principles conflict, the lower-
numbered principle wins.

---

### Principle 1: Graph-First

**Statement.** CBMF is a directed graph. Every design decision must be evaluated in terms of
its graph semantics. Nodes and edges are the primary abstractions; everything else is annotation.

**Justification.** A codebase is fundamentally relational. A function is not meaningful in
isolation — it is meaningful in the context of what it calls, what calls it, what module it
belongs to, and what interface it implements. Flat formats (ctags, directory listings) lose
these relationships. Hierarchical formats (ASTs, file trees) capture *containment* but not
*invocation*, *inheritance*, or *dependency* — the relationships that actually determine whether
a change is safe.

The graph model is also the natural fit for the two core agent operations: **traversal**
(follow the call chain from this entry point to the database layer) and **neighborhood query**
(what are all nodes directly connected to this node?). Both are O(1) or O(degree) in a
properly indexed graph; both are O(n) in a flat or hierarchical format.

**Implications for the format:**
- Nodes and edges are first-class citizens with their own identity (stable IDs).
- Every relationship between symbols is an edge with a typed kind — never encoded implicitly in
  a field value (e.g., not `"parent_class": "BaseModel"` — instead an `inherits` edge from the
  child node to the parent node).
- The serialization format preserves the graph structure explicitly (separate node list and
  edge list) rather than embedding relationships inside node records via nesting.

**Known tension.** A pure graph serialization (node list + edge list) is less human-readable at
a glance than a nested hierarchical JSON where a class contains its methods. CBMF resolves this
tension by providing both: the canonical graph representation (nodes + edges) plus a
`containment_tree` convenience structure for human inspection. The graph is normative; the tree
is derived and informational.

---

### Principle 2: Path-Addressability

**Statement.** Every symbol in a CBMF file must be reachable via a deterministic, human-readable
path string. Path strings must be constructible from the symbol's name and its containment
context alone — without consulting the graph.

**Justification.** Agents communicate about symbols using natural language: "update
`billing.InvoiceService.generate_pdf`," "add a parameter to `auth.tokens.validate`." Path
strings are the bridge between natural language symbol references and CBMF graph nodes. Without
a canonical path addressing system, agents must search for symbols by name (which may be
ambiguous) or by node ID (which is opaque to natural language).

Path-addressability also enables the CBMF server model (§6): an agent can request a node by
path (`GET /node/auth.tokens.validate`) without loading the entire CBMF file into context.
This is the key mechanism that allows CBMF to scale to repositories with hundreds of thousands
of symbols while keeping agent context bounded.

**Implications for the format:**
- Every node has a `path` field: a dot-separated string uniquely identifying it within the
  codebase (e.g., `services.user.UserService.delete_user`).
- Paths are constructed by the generator from the module path, class name (if applicable), and
  symbol name — deterministically, without relying on graph traversal.
- The path is stable across CBMF regenerations as long as the symbol is not renamed or moved.
- Paths for overloaded symbols (same name, different signatures) are disambiguated by a
  canonical suffix (see §5 for the full path addressing specification).

**Known tension.** In languages with anonymous functions, closures, or generated symbols
(JavaScript callbacks, Python list comprehensions, Rust closures), a unique human-readable path
may not be naturally constructable. CBMF v0.1 handles this by requiring that anonymous symbols
be assigned a generated path component (e.g., `module.outer_function.<lambda:42>`) that encodes
the line number to ensure uniqueness. These paths are stable within a version but may change
across edits — acceptable for their limited use case.

---

### Principle 3: Precision Over Verbosity

**Statement.** Every field in a CBMF node or edge must earn its place by answering a specific
agent query that cannot be answered without it. When a field can be derived from other fields
via a trivial computation, it must not appear in the normative schema.

**Justification.** Context tokens are the scarcest resource in the agentic coding use case (§1).
Every byte in a CBMF file that does not carry decision-relevant information for an agent is a
byte of waste. Unlike human-readable documentation (where repetition aids comprehension), CBMF
is consumed by machines that do not benefit from redundancy.

This principle acts as a bloat filter. Prior formats — LSIF in particular — became unwieldy
because every source location, every hover text, every diagnostic was recorded regardless of
whether it contributed to structural reasoning. CBMF deliberately excludes:

- Raw docstring text (replaced by a concise `summary` field — one sentence or less)
- Full type expressions when a simplified canonical form suffices
- Source text snippets (source is a retrieval target, not a CBMF citizen)
- Redundant cross-reference entries (if A calls B, record one `calls` edge; do not also record
  B in a `callers` list on A's node — that list is derivable from the edge set)

**Implications for the format:**
- The schema is defined with a minimal required field set. Optional fields exist for enrichment
  (complexity scores, change frequency) but are clearly marked as non-normative extensions.
- Docstrings are not stored verbatim. The generator is responsible for producing a one-sentence
  `summary` from the docstring (or from the function signature + name if no docstring exists).
- Line ranges are stored as `[start, end]` integer pairs — not as full location objects with
  file URIs repeated on every node (the file URI is on the module node; all child nodes inherit
  it by containment).

**Known tension.** "Precision over verbosity" may sacrifice recall in edge cases: a one-sentence
summary may lose nuance present in a 10-line docstring. CBMF resolves this by design — the
summary is for orientation, and agents that need full docstring detail are expected to read the
source file at the path indicated by the node's `line_range`. The summary is not a replacement
for the docstring; it is a navigation aid.

---

### Principle 4: Language-Agnosticism

**Statement.** The CBMF schema must be expressible for any general-purpose programming language
without requiring language-specific node types or edge kinds. Language-specific semantics (e.g.,
Python decorators, Rust traits, Haskell type classes) are captured via a generic `attributes`
map, not via dedicated schema fields.

**Justification.** A standard that only works for one language is a tool, not a standard. The
value of CBMF is that an agent architecture built against it can navigate Python codebases, Go
services, TypeScript frontends, and Java backends using identical code paths. This requires a
schema that abstracts over language-specific concepts at the right level.

The key insight is that most language-specific features map onto a small number of universal
semantic relationships:
- Python protocols, Java interfaces, Go interfaces, Rust traits → `implements` edges
- Python `@classmethod`, Java `static`, Rust `impl` blocks → `is_static: bool` flag on method nodes
- Python `@property`, C# properties → `is_property: bool` flag on method nodes
- Python decorators, Java annotations → entries in the `attributes` map

**Implications for the format:**
- Node kinds are: `module`, `class`, `function`, `method`, `interface` (abstract type), and
  `variable` (module-level constants and type aliases). No language-specific node kinds.
- Edge kinds are: `imports`, `calls`, `inherits`, `implements`, `overrides`, `contains`,
  `references` (non-call usage). No language-specific edge kinds.
- The `attributes` map on any node accepts arbitrary string key-value pairs for
  language-specific annotations. These are non-normative and not traversed by standard
  agent queries, but are preserved for language-specific tooling.

**Known tension.** Some languages have structural features that do not map cleanly onto this
universal set. Rust's lifetimes, Haskell's type classes, C++ templates, and SQL stored
procedures all present edge cases. CBMF v0.1 acknowledges these as known gaps and documents
recommended mappings in the Language Profiles appendix (§A). The principle is not that all
languages are identical — it is that the *core schema* remains stable across languages, and
language-specific richness flows through the extension mechanism.

---

### Principle 5: Agent Operability

**Statement.** Every design decision must be evaluated against the question: *can an AI agent
use this to reason, navigate, and act without reading raw source?* A design that requires
source-reading for any query answerable from structural information fails this principle.

**Justification.** This is the terminal purpose of CBMF. Principles 1–4 are in service of
Principle 5. A format that is a beautiful graph (Principle 1) but requires a 2 GB file to load
(violating Principle 3) is not agent-operable. A format that is compact and portable but uses
opaque node IDs instead of path addresses (violating Principle 2) requires agents to search
rather than navigate.

Agent operability has four specific sub-requirements:

**5a. Loadability.** A CBMF file for a medium codebase (up to ~50k lines) must fit in an agent
context window as a usable artifact — meaning the full file (or a summary view generated from
it) is under 15,000 tokens. This is the token budget target for the orientation phase. Larger
codebases are served by the CBMF server model (§6), which allows selective node/edge loading.

**5b. Self-describing.** A CBMF file must contain enough metadata to be interpreted without
external documentation. The `cbmf_version`, `language`, `generator`, and `generated_at` fields
on the root object provide this context. An agent encountering a CBMF file for the first time
must be able to understand its structure from the file alone.

**5c. Query-complete for orientation.** The standard set of agent orientation queries — "what
modules exist?", "what are the public methods of class X?", "who calls function Y?", "what does
function Z's signature look like?" — must be answerable from the CBMF file without reading source.
This is the operability contract: generators that produce CBMF files must populate the fields
required to answer these queries.

**5d. Action-enabling.** CBMF must provide the information needed to scope and plan code
modifications — specifically, the `line_range` for every symbol (so the agent knows exactly
where to write), the full signature (so the agent knows what the interface contract is), and
the caller/callee graph (so the agent knows the blast radius of any change). These three
capabilities together define the minimum viable CBMF for agentic code modification.

**Implications for the format:**
- The `line_range` field is **required** on all nodes. An agent cannot write code without knowing
  where in the file to write it.
- The `summary` field is **required** on all function, method, class, and module nodes. An agent
  cannot reason about whether to interact with a symbol without a minimal semantic description.
- Signature fields (`parameters`, `return_type`) are required on function and method nodes.
- The normative CBMF schema designates fields as `required`, `recommended`, or `optional`, with
  clear documentation of which agent queries each field enables.

---

### 3.1 Principle Interaction Summary

The five principles form a coherent decision framework, not an independent checklist:

| Decision | Governing Principle(s) |
|---|---|
| Nodes + edges instead of nested JSON | P1 (Graph-First) |
| `path` field on every node | P2 (Path-Addressability) |
| One-sentence `summary` instead of raw docstring | P3 (Precision) + P5 (Agent Operability) |
| No language-specific node kinds | P4 (Language-Agnosticism) |
| `line_range` required on all nodes | P5d (Action-enabling) |
| `attributes` map for language extensions | P4 + P3 |
| CBMF server model for large codebases | P5a (Loadability) |
| Canonical graph + derived containment tree | P1 + P5b (Self-describing) |

When an extension to CBMF is proposed, it must be evaluated against this table. If it cannot be
justified by at least one principle, it does not belong in the normative schema.

---

## 4. Format Specification

This section defines CBMF version 0.1 normatively. All CBMF-compliant files MUST conform to
the schema described here. Generators MUST populate all `required` fields. Consumers MUST
tolerate unknown fields in `optional` or `attributes` positions — forward-compatibility
requires treating unknown fields as opaque rather than as errors.

The key words MUST, MUST NOT, REQUIRED, SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL
in this section are to be interpreted as described in RFC 2119.

---

### 4.1 File Structure

A CBMF document is a single JSON object. The top-level structure is:

```
CbmfDocument {
    cbmf_version   : string          -- REQUIRED. Semver string, e.g. "0.1.0"
    generated_at   : string          -- REQUIRED. ISO 8601 UTC timestamp
    generator      : GeneratorInfo   -- REQUIRED. Tool that produced this file
    project        : ProjectInfo     -- REQUIRED. Codebase metadata
    nodes          : Node[]          -- REQUIRED. All symbol nodes
    edges          : Edge[]          -- REQUIRED. All relationship edges
    containment    : ContainmentTree -- OPTIONAL. Derived human-readable tree
}
```

**Normative JSON Schema (top level):**

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://cbmf.dev/schema/0.1/cbmf.json",
  "title": "CbmfDocument",
  "type": "object",
  "required": ["cbmf_version", "generated_at", "generator", "project", "nodes", "edges"],
  "additionalProperties": false,
  "properties": {
    "cbmf_version":  { "type": "string", "pattern": "^\\d+\\.\\d+\\.\\d+$" },
    "generated_at":  { "type": "string", "format": "date-time" },
    "generator":     { "$ref": "#/$defs/GeneratorInfo" },
    "project":       { "$ref": "#/$defs/ProjectInfo" },
    "nodes":         { "type": "array", "items": { "$ref": "#/$defs/Node" } },
    "edges":         { "type": "array", "items": { "$ref": "#/$defs/Edge" } },
    "containment":   { "$ref": "#/$defs/ContainmentTree" }
  }
}
```

---

### 4.2 GeneratorInfo and ProjectInfo

```
GeneratorInfo {
    name     : string   -- REQUIRED. e.g. "cbmf-python", "cbmf-go"
    version  : string   -- REQUIRED. Semver of the generator tool
    language : string   -- REQUIRED. Primary language, ISO 639 tag or IANA name
                        --   e.g. "python", "typescript", "go", "rust", "java"
}

ProjectInfo {
    name       : string    -- REQUIRED. Project/repository name
    root       : string    -- REQUIRED. Absolute or relative root path of the source tree
    vcs_commit : string    -- RECOMMENDED. Git commit SHA (or equivalent)
    vcs_branch : string    -- OPTIONAL. Branch name at generation time
    total_nodes: integer   -- REQUIRED. Count of nodes[] for integrity verification
    total_edges: integer   -- REQUIRED. Count of edges[] for integrity verification
}
```

The `root` field establishes the base path for all relative file paths in module nodes.
All `file` fields on `Module` nodes MUST be relative to this root.

---

### 4.3 Node Schema

All nodes share a common base schema. Specific node kinds extend this base with additional
required and optional fields.

#### 4.3.1 NodeBase (common to all node kinds)

```
NodeBase {
    id         : string       -- REQUIRED. Globally unique, stable identifier.
                              --   Format: UUIDv5 derived from (project_root + cbmf_path)
                              --   Stable across regenerations as long as path is unchanged.
    kind       : NodeKind     -- REQUIRED. One of: "module" | "class" | "interface"
                              --   | "function" | "method" | "variable"
    path       : string       -- REQUIRED. Dot-separated fully qualified path.
                              --   See §5 for construction rules.
    name       : string       -- REQUIRED. Simple (unqualified) symbol name.
    summary    : string       -- REQUIRED. One-sentence agent-readable description.
                              --   Max 200 characters. Generator MUST produce this
                              --   from the docstring or, if absent, from name+signature.
    line_range : [int, int]   -- REQUIRED. [first_line, last_line], 1-indexed, inclusive.
    visibility : Visibility   -- REQUIRED. "public" | "protected" | "private" | "internal"
    is_abstract: boolean      -- REQUIRED. True if the symbol has no concrete implementation
                              --   in this node (abstract class, interface method, etc.)
    attributes : object       -- OPTIONAL. Arbitrary string→string map for language-specific
                              --   annotations (decorators, pragmas, annotations, etc.)
}
```

**On `id` stability.** Node IDs are UUIDv5 (namespace: `6ba7b810-9dad-11d1-80b4-00c04fd430c8`)
computed over the string `{project.root}::{node.path}`. This ensures:
- IDs are stable across regenerations for unchanged symbols
- IDs are globally unique across CBMF files (different projects produce different IDs)
- IDs can be computed independently by any tool that knows the project root and symbol path

**On `summary` generation.** The generator MUST apply the following priority order:
1. First sentence of the symbol's docstring/JSDoc/Javadoc comment, truncated to 200 chars.
2. If no docstring: `"<NodeKind> <name>(<param_types>) -> <return_type>"` for callables.
3. If neither: `"<NodeKind> <name>"`.

The summary MUST NOT be empty.

#### 4.3.2 Module Node

```
Module extends NodeBase {
    kind     : "module"    -- fixed
    file     : string      -- REQUIRED. Relative path to source file (from project.root).
    language : string      -- REQUIRED. Language of this file (may differ from project language
                           --   in polyglot repos).
    loc      : integer     -- RECOMMENDED. Lines of code (non-blank, non-comment).
    complexity: integer    -- OPTIONAL. Aggregate cyclomatic complexity of all callables.
}
```

A `module` node represents a single source file. In languages with package/namespace concepts
(Java, Go, C#), the module node represents the file; the package is encoded in the `path` prefix.

#### 4.3.3 Class Node

```
Class extends NodeBase {
    kind         : "class"     -- fixed
    is_dataclass : boolean     -- OPTIONAL. True if this is a record/dataclass/struct
                               --   (Python @dataclass, Kotlin data class, Rust struct, etc.)
    type_params  : string[]    -- OPTIONAL. Generic type parameter names, e.g. ["T", "K", "V"]
}
```

#### 4.3.4 Interface Node

```
Interface extends NodeBase {
    kind        : "interface"   -- fixed
    type_params : string[]      -- OPTIONAL. Generic type parameter names.
}
```

`interface` nodes represent abstract type contracts: Java/TypeScript `interface`, Python
`Protocol`, Rust `trait`, Go `interface`, Haskell `typeclass`. The `is_abstract` field on
`NodeBase` is always `true` for `interface` nodes.

#### 4.3.5 Function Node

```
Function extends NodeBase {
    kind        : "function"   -- fixed
    parameters  : Parameter[]  -- REQUIRED. Ordered list of parameters.
    return_type : TypeExpr     -- REQUIRED. Return type expression. "void" / "None" / "unit"
                               --   for procedures. "unknown" if type cannot be determined.
    is_async    : boolean      -- REQUIRED. True for async/coroutine functions.
    is_generator: boolean      -- REQUIRED. True for generator/iterator functions.
    raises      : string[]     -- RECOMMENDED. Exception/error types this function may raise,
                               --   extracted from docstring or type annotations.
    complexity  : integer      -- OPTIONAL. McCabe cyclomatic complexity.
}

Parameter {
    name         : string     -- REQUIRED.
    type         : TypeExpr   -- REQUIRED. "unknown" if not determinable.
    default      : string     -- OPTIONAL. String representation of the default value.
    is_variadic  : boolean    -- REQUIRED. True for *args / ...rest / vararg.
    is_keyword   : boolean    -- REQUIRED. True for **kwargs / keyword-only params.
}

TypeExpr : string
    -- A canonical string representation of a type.
    -- MUST be human-readable and unambiguous within the language.
    -- Examples: "str", "int | None", "List[User]", "Dict[str, Any]",
    --           "Promise<Response>", "Option<Box<dyn Error>>", "chan<- int"
    -- Generators SHOULD normalize to the language's canonical form.
    -- "unknown" is the reserved value for undeterminable types.
```

#### 4.3.6 Method Node

```
Method extends Function {
    kind        : "method"     -- fixed (overrides Function's kind)
    is_static   : boolean      -- REQUIRED. True for static/class methods.
    is_property : boolean      -- REQUIRED. True for property getters/setters.
    is_constructor: boolean    -- REQUIRED. True for __init__ / constructor / new methods.
    is_override : boolean      -- RECOMMENDED. True if this method overrides a parent method.
                               --   MUST be consistent with the presence of an "overrides" edge.
}
```

`Method` extends `Function` — all `Function` fields apply. The distinction is that a `method`
node always has a `contains` edge from a parent `class` or `interface` node.

#### 4.3.7 Variable Node

```
Variable extends NodeBase {
    kind       : "variable"   -- fixed
    type       : TypeExpr     -- REQUIRED. "unknown" if not determinable.
    is_const   : boolean      -- REQUIRED. True for compile-time constants.
    value      : string       -- OPTIONAL. String representation of the value, for constants.
                              --   MUST be omitted for non-constant variables.
}
```

`variable` nodes represent module-level variables, constants, and type aliases. Class-level
attributes are NOT represented as `variable` nodes in v0.1; they appear in the `attributes`
map of the parent `class` node under the key `"fields"` as a JSON-encoded array.

---

### 4.4 Edge Schema

```
Edge {
    id       : string    -- REQUIRED. UUIDv5 over "{source_id}::{kind}::{target_id}".
                         --   Stable for the same relationship across regenerations.
    kind     : EdgeKind  -- REQUIRED. See §4.4.1.
    source   : string    -- REQUIRED. Node ID of the relationship's origin.
    target   : string    -- REQUIRED. Node ID of the relationship's destination.
    metadata : object    -- OPTIONAL. Kind-specific metadata. See §4.4.2.
}
```

#### 4.4.1 Edge Kinds

| Kind | Source | Target | Semantics |
|---|---|---|---|
| `contains` | module / class / interface | any node | Source lexically contains target (ownership) |
| `imports` | module | module | Source file imports/requires target file |
| `calls` | function / method | function / method | Source invokes target |
| `inherits` | class | class | Source extends target (single or multiple) |
| `implements` | class | interface | Source fulfills target's contract |
| `overrides` | method | method | Source overrides target in a parent class |
| `references` | function / method / variable | any node | Source uses target without calling it |

**Directionality convention.** All edges are directed source → target. The semantics of
"source" and "target" follow the natural English reading of the edge kind:
- "module A **imports** module B" → source=A, target=B
- "class Dog **inherits** class Animal" → source=Dog, target=Animal
- "method `pay` **calls** method `charge`" → source=pay, target=charge

**On `references` edges.** A `references` edge captures non-call structural usage: a function
that accepts a class as a parameter type, a variable annotated with an interface type, a
`isinstance()` check. These are weaker than `calls` edges and OPTIONAL in v0.1. Generators
SHOULD emit them when derivable from static analysis; consumers MUST NOT require them.

#### 4.4.2 Edge Metadata

Each edge kind supports specific metadata fields:

```
calls metadata {
    call_count    : integer   -- OPTIONAL. Number of call sites (if source calls target
                              --   multiple times in its body).
    is_conditional: boolean   -- OPTIONAL. True if the call is inside a conditional branch.
    line           : integer  -- RECOMMENDED. Line number of the primary call site.
}

imports metadata {
    symbols    : string[]    -- OPTIONAL. Specific symbols imported (e.g. ["User", "Session"])
                             --   Empty or absent means wildcard/namespace import.
    is_dynamic : boolean     -- OPTIONAL. True for runtime imports (importlib, require(), etc.)
}

inherits metadata {
    is_mixin   : boolean     -- OPTIONAL. True for mixin-style multiple inheritance.
    mro_index  : integer     -- OPTIONAL. Position in MRO (Python-specific; attributes map).
}

overrides metadata {
    is_final   : boolean     -- OPTIONAL. True if this override cannot itself be overridden.
}
```

---

### 4.5 ContainmentTree (Optional Derived Structure)

```
ContainmentTree {
    root    : ContainmentNode[]   -- Top-level module nodes
}

ContainmentNode {
    id       : string              -- Node ID (reference to nodes[])
    path     : string              -- Node path
    kind     : NodeKind
    name     : string
    summary  : string
    children : ContainmentNode[]   -- Nested contained symbols
}
```

The `containment` field is a denormalized, human-readable tree representation derived from the
`contains` edges in the graph. It is provided for inspection and for simplified loading by
agents that do not need full graph traversal. It is OPTIONAL and MUST be consistent with the
`contains` edges in `edges[]` when present. If any conflict exists between the `containment`
tree and the canonical `edges[]`, the `edges[]` MUST be treated as authoritative.

---

### 4.6 Complete Schema Reference (Consolidated)

The following is the full normative JSON Schema for CBMF 0.1. This schema is the definitive
reference for validation. Generators MUST produce files that validate against this schema.
Consumers MAY validate incoming files before processing.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://cbmf.dev/schema/0.1/cbmf.json",
  "title": "CbmfDocument",
  "type": "object",
  "required": ["cbmf_version", "generated_at", "generator", "project", "nodes", "edges"],
  "properties": {
    "cbmf_version": { "type": "string" },
    "generated_at": { "type": "string", "format": "date-time" },
    "generator": {
      "type": "object",
      "required": ["name", "version", "language"],
      "properties": {
        "name":     { "type": "string" },
        "version":  { "type": "string" },
        "language": { "type": "string" }
      }
    },
    "project": {
      "type": "object",
      "required": ["name", "root", "total_nodes", "total_edges"],
      "properties": {
        "name":        { "type": "string" },
        "root":        { "type": "string" },
        "vcs_commit":  { "type": "string" },
        "vcs_branch":  { "type": "string" },
        "total_nodes": { "type": "integer", "minimum": 0 },
        "total_edges": { "type": "integer", "minimum": 0 }
      }
    },
    "nodes": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["id", "kind", "path", "name", "summary", "line_range",
                     "visibility", "is_abstract"],
        "properties": {
          "id":          { "type": "string", "format": "uuid" },
          "kind":        { "type": "string",
                           "enum": ["module","class","interface",
                                    "function","method","variable"] },
          "path":        { "type": "string" },
          "name":        { "type": "string" },
          "summary":     { "type": "string", "maxLength": 200 },
          "line_range":  { "type": "array", "items": { "type": "integer" },
                           "minItems": 2, "maxItems": 2 },
          "visibility":  { "type": "string",
                           "enum": ["public","protected","private","internal"] },
          "is_abstract": { "type": "boolean" },
          "attributes":  { "type": "object" },
          "file":        { "type": "string" },
          "language":    { "type": "string" },
          "loc":         { "type": "integer" },
          "complexity":  { "type": "integer" },
          "is_dataclass":{ "type": "boolean" },
          "type_params": { "type": "array", "items": { "type": "string" } },
          "parameters":  { "type": "array" },
          "return_type": { "type": "string" },
          "is_async":    { "type": "boolean" },
          "is_generator":{ "type": "boolean" },
          "raises":      { "type": "array", "items": { "type": "string" } },
          "is_static":   { "type": "boolean" },
          "is_property": { "type": "boolean" },
          "is_constructor": { "type": "boolean" },
          "is_override": { "type": "boolean" },
          "type":        { "type": "string" },
          "is_const":    { "type": "boolean" },
          "value":       { "type": "string" }
        }
      }
    },
    "edges": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["id", "kind", "source", "target"],
        "properties": {
          "id":       { "type": "string", "format": "uuid" },
          "kind":     { "type": "string",
                        "enum": ["contains","imports","calls","inherits",
                                 "implements","overrides","references"] },
          "source":   { "type": "string", "format": "uuid" },
          "target":   { "type": "string", "format": "uuid" },
          "metadata": { "type": "object" }
        }
      }
    }
  }
}
```

---

### 4.7 Encoding, Size, and Streaming

**Encoding.** CBMF files MUST be UTF-8 encoded. JSON MUST be valid per RFC 8259. Files MAY be
pretty-printed (human inspection) or minified (production use). The canonical serialization for
hashing and signing is minified JSON with keys sorted lexicographically.

**Size guidance.** Generators SHOULD target the following file sizes:

| Codebase scale | LOC range | Target CBMF size | Max CBMF size |
|---|---|---|---|
| Small | < 5,000 | < 50 KB | 200 KB |
| Medium | 5,000–50,000 | 50–500 KB | 2 MB |
| Large | 50,000–500,000 | 500 KB–5 MB | 20 MB |
| Very large | > 500,000 | CBMF server mode | N/A |

For very large codebases, the full CBMF file is not intended for direct agent context loading.
Instead, a CBMF server (§6.3) exposes the graph via a query API. The CBMF file serves as the
server's backing store.

**Streaming.** Generators producing very large CBMF files MAY emit a streaming variant: a
JSON-Lines format where each line is either a `Node` or `Edge` object, preceded by a single-
line header object. The streaming format uses the file extension `.cbmfl` (CBMF Lines).
Standard CBMF (`.cbmf`) is always a single JSON object.

---

## 5. Path Addressing System

The path addressing system is CBMF's most agent-facing feature. It is the mechanism by which
natural language symbol references — "update `billing.InvoiceService.generate_pdf`," "check
all callers of `auth.verify_token`" — become precise, unambiguous lookups into the CBMF graph.
Getting this right is a prerequisite for agent operability. A path addressing system that is
ambiguous, non-deterministic, or difficult to construct from natural language defeats the purpose
of the format.

---

### 5.1 Path Grammar

A CBMF path is a dot-separated sequence of *path components*. The grammar is:

```
path          ::= component ("." component)*
component     ::= identifier | disambiguator
identifier    ::= [a-zA-Z_][a-zA-Z0-9_]*
disambiguator ::= identifier "[" qualifier "]"
qualifier     ::= overload_index | line_anchor | anon_anchor
overload_index::= "overload:" [0-9]+
line_anchor   ::= "line:" [0-9]+
anon_anchor   ::= "lambda:" [0-9]+ | "closure:" [0-9]+ | "comprehension:" [0-9]+
```

**Examples of valid paths:**

```
myapp                                          -- module
myapp.utils                                   -- submodule
myapp.models.User                             -- class
myapp.models.User.save                        -- method
myapp.models.User.__init__                    -- constructor method
myapp.services.billing.InvoiceService         -- class in nested module
myapp.services.billing.InvoiceService.generate_pdf  -- method
myapp.utils.parse[overload:0]                 -- first overload of parse()
myapp.utils.parse[overload:1]                 -- second overload
myapp.handlers.process.<lambda:42>            -- anonymous lambda at line 42
myapp.config.MAX_RETRIES                      -- module-level constant
```

---

### 5.2 Path Construction Rules

Generators MUST construct paths according to the following deterministic rules. Given these
rules, any tool or agent can compute the expected path for a symbol independently of the CBMF
file.

#### Rule 1: Module path from file path

The path prefix for a module is derived from its file path relative to `project.root` by:
1. Strip the file extension.
2. Replace all path separators (`/`, `\`) with `.`.
3. Remove any trailing `__init__` component (for Python packages).
4. Replace any non-identifier characters in directory or file names with `_`.

```
project.root = "/repo/src"

file: "services/billing/invoice.py"  →  path: "services.billing.invoice"
file: "services/billing/__init__.py" →  path: "services.billing"
file: "models/user_model.py"         →  path: "models.user_model"
file: "api/v2/routes.ts"             →  path: "api.v2.routes"
file: "cmd/server/main.go"           →  path: "cmd.server.main"
```

#### Rule 2: Class and interface path

A class or interface's path is its module path + "." + its simple name.

```
module path: "services.billing.invoice"
class name:  "InvoiceService"
→ path:      "services.billing.invoice.InvoiceService"
```

For nested classes (classes defined inside classes), each nesting level adds a component:

```
outer class: "services.billing.invoice.InvoiceService"
inner class: "LineItem"
→ path:      "services.billing.invoice.InvoiceService.LineItem"
```

#### Rule 3: Function and method path

A function's path is its module path + "." + its simple name.
A method's path is its class path + "." + its simple name.

```
module path: "utils.validators"
function:    "validate_email"
→ path:      "utils.validators.validate_email"

class path:  "services.billing.invoice.InvoiceService"
method:      "generate_pdf"
→ path:      "services.billing.invoice.InvoiceService.generate_pdf"
```

#### Rule 4: Overloaded symbols

When two or more symbols in the same scope share the same name (overloaded functions, same-named
methods in the same class), paths are disambiguated by appending `[overload:N]` where N is the
0-indexed position in source order (top to bottom in the file).

```
class path:  "utils.parser.Parser"
methods:     "parse" (line 40), "parse" (line 55)  -- TypeScript overloads
→ paths:     "utils.parser.Parser.parse[overload:0]"
             "utils.parser.Parser.parse[overload:1]"
```

Generators MUST assign overload indices in source order. Consumers MUST use the overload index
when a path is ambiguous without it.

#### Rule 5: Anonymous symbols

Anonymous callables (lambdas, closures, comprehensions) receive a generated path component
encoding their kind and starting line number.

```
module path: "handlers.event"
function:    "process_events" (contains a lambda at line 88)
→ lambda path: "handlers.event.process_events.<lambda:88>"

class path:  "workers.pipeline.Stage"
method:      "run" (contains a closure at line 201)
→ closure path: "workers.pipeline.Stage.run.<closure:201>"
```

If multiple anonymous symbols of the same kind appear on the same line (unusual but possible),
a secondary 0-indexed counter is appended: `<lambda:88:0>`, `<lambda:88:1>`.

#### Rule 6: Module-level variables and constants

Variables follow the same rule as functions: module path + "." + name.

```
module path: "config.settings"
variable:    "MAX_RETRIES"
→ path:      "config.settings.MAX_RETRIES"
```

---

### 5.3 Path Addressing Operations

Agents interact with CBMF via four path operations. These operations define the query surface
of both direct CBMF file access and the CBMF server API (§6.3).

#### Operation 1: Exact Lookup

Retrieve the node at a given exact path.

```
GET /node/{path}

Examples:
  GET /node/services.billing.invoice.InvoiceService.generate_pdf
  GET /node/utils.validators.validate_email
```

Returns: the full node record, including all fields.

An exact lookup MUST return exactly one node or a `not_found` error. It MUST NOT return
multiple nodes.

#### Operation 2: Prefix Scan

Retrieve all nodes whose path begins with a given prefix. This is the "list all symbols
in module X" or "list all methods of class Y" query.

```
GET /nodes?prefix={path_prefix}

Examples:
  GET /nodes?prefix=services.billing.invoice
  → Returns all nodes in the billing.invoice module

  GET /nodes?prefix=services.billing.invoice.InvoiceService
  → Returns InvoiceService itself and all its methods
```

Returns: a list of node records (full or summary view — see §5.4).

Prefix scans MUST be evaluated against the `path` field, treating `.` as a component separator
rather than a character match. The path `services.billing.invoice_util` MUST NOT match the
prefix `services.billing.invoice`.

#### Operation 3: Neighborhood Query

Retrieve all edges connected to a given node, optionally filtered by edge kind.

```
GET /edges?node={path}&kind={edge_kind}

Examples:
  GET /edges?node=services.billing.invoice.InvoiceService.generate_pdf&kind=calls
  → Returns all "calls" edges where source or target is generate_pdf

  GET /edges?node=models.User&kind=inherits
  → Returns inherits edges for User

  GET /edges?node=auth.verify_token&direction=incoming&kind=calls
  → Returns all nodes that call auth.verify_token
```

Parameters:
- `node`: REQUIRED. Exact path of the subject node.
- `kind`: OPTIONAL. Filter by edge kind. Omit for all edges.
- `direction`: OPTIONAL. `"outgoing"` (source=subject), `"incoming"` (target=subject),
  or `"both"` (default).

#### Operation 4: Partial Path Resolution

When an agent provides an incomplete or ambiguous path (e.g., just `"InvoiceService"` without
the module prefix), the resolver returns candidate matches ranked by specificity.

```
GET /resolve?partial={partial_path}

Examples:
  GET /resolve?partial=InvoiceService
  → Returns all nodes whose path ends with "InvoiceService"

  GET /resolve?partial=billing.InvoiceService
  → Returns all nodes matching "*.billing.InvoiceService"
```

Returns: ranked list of `{ path, node_id, summary }` records, most specific first.

Specificity ranking:
1. Exact match (highest)
2. Suffix match with fewest leading components omitted
3. Component substring match (lowest)

---

### 5.4 Summary View vs. Full View

To control context token usage, nodes can be returned in two views:

**Summary view** (for listing and orientation):
```json
{
  "id":         "...",
  "kind":       "method",
  "path":       "services.billing.invoice.InvoiceService.generate_pdf",
  "name":       "generate_pdf",
  "summary":    "Generates a PDF invoice for the given order ID.",
  "line_range": [145, 189],
  "visibility": "public"
}
```

**Full view** (for inspection and action-planning):
```json
{
  "id":          "...",
  "kind":        "method",
  "path":        "services.billing.invoice.InvoiceService.generate_pdf",
  "name":        "generate_pdf",
  "summary":     "Generates a PDF invoice for the given order ID.",
  "line_range":  [145, 189],
  "visibility":  "public",
  "is_abstract": false,
  "is_static":   false,
  "is_property": false,
  "is_constructor": false,
  "is_async":    true,
  "is_generator":false,
  "is_override": false,
  "parameters": [
    { "name": "order_id", "type": "UUID",    "is_variadic": false, "is_keyword": false },
    { "name": "template", "type": "str | None", "default": "None",
      "is_variadic": false, "is_keyword": false },
    { "name": "options",  "type": "Dict[str, Any]", "default": "{}",
      "is_variadic": false, "is_keyword": true }
  ],
  "return_type": "bytes",
  "raises":      ["InvoiceNotFoundError", "PDFRenderError"],
  "complexity":  7,
  "attributes":  { "decorator": "@require_billing_role" }
}
```

The `?view=summary` and `?view=full` query parameters control which view is returned.
Default is `full` for exact lookups, `summary` for prefix scans and resolutions.

---

### 5.5 Path Stability Contract

Generators MUST honor the following stability guarantees to enable cross-session agent
reasoning:

1. **Rename stability.** If a symbol is not renamed or moved between two CBMF generations,
   its path MUST be identical in both.

2. **Overload index stability.** Overload indices MUST be assigned in source order and MUST
   remain stable as long as no new overloads are inserted before an existing one. If an overload
   is inserted at position N, indices N and above MUST be incremented.

3. **Anonymous symbol stability.** Anonymous symbol paths are tied to line numbers and MUST
   change when the symbol moves in the file. Agents SHOULD NOT cache anonymous symbol paths
   across regenerations.

4. **ID stability.** Node IDs (UUIDv5) are derived from paths (§4.3.1) and therefore inherit
   path stability. A stable path implies a stable ID.

5. **Deprecation notice.** When a symbol is removed, generators SHOULD emit a `tombstone` entry
   in a separate `tombstones[]` array (OPTIONAL v0.1 extension) recording the removed path and
   the CBMF generation in which it last appeared.

---

### 5.6 Cross-Codebase Path References

In v0.1, CBMF paths are scoped to a single `project.root`. References to external symbols
(third-party library calls, system library functions) are represented as `stub` nodes —
placeholder nodes with `kind: "function"` (or appropriate kind), `summary: "[external]"`, and
an `attributes` entry `{ "is_external": "true", "package": "<package name>" }`.

Stub nodes are included in the `nodes[]` array and referenced by `calls`, `imports`, and
`implements` edges exactly like local nodes. Their paths follow a convention:

```
<package_name>.<symbol_path>

Examples:
  stdlib.os.path.join
  requests.Session.get
  numpy.ndarray
  @angular/core.Component
```

The `__external__` prefix in paths is reserved for packages whose names cannot be resolved to a
canonical identifier:

```
__external__.unknown.SomeClass
```

Cross-codebase federation (linking multiple CBMF files into a unified graph) is an explicit v0.2
target documented in §9.

---

## 6. The Agentic Operation Model

The format specification in §4 and §5 defines *what* CBMF contains. This section defines *how*
an AI agent uses it. The agentic operation model is not a normative requirement of the format —
a CBMF file is valid regardless of how it is consumed — but it is the design target against
which every format decision was evaluated. A tooling team building a CBMF-native agent, or an
agent team integrating CBMF into an existing system, should treat this section as the reference
architecture.

---

### 6.1 The Three-Phase Cycle

Every CBMF-enabled agent task follows a three-phase cycle: **Orient → Navigate → Act**. The
phases are not strictly sequential — real agent behavior is iterative — but each phase has a
distinct character, distinct context budget, and distinct interaction mode with the CBMF file.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    CBMF-Enabled Agent Task Cycle                    │
│                                                                     │
│  ┌───────────────┐    ┌────────────────┐    ┌───────────────────┐  │
│  │  1. ORIENT    │───▶│  2. NAVIGATE   │───▶│    3. ACT         │  │
│  │               │    │                │    │                   │  │
│  │  Load CBMF    │    │  Path queries  │    │  Read source      │  │
│  │  summary view │    │  Neighborhood  │    │  (targeted, few   │  │
│  │               │    │  traversal     │    │   files)          │  │
│  │  Budget:      │    │                │    │  Write/modify     │  │
│  │  ~2k–8k tokens│    │  Budget:       │    │                   │  │
│  │               │    │  ~1k–5k tokens │    │  Budget:          │  │
│  │               │    │  per query     │    │  ~5k–40k tokens   │  │
│  └───────────────┘    └────────────────┘    └───────────────────┘  │
│                                                                     │
│  Total orientation + navigation: ~5k–20k tokens                    │
│  vs. source-reading equivalent: ~50k–200k+ tokens                  │
└─────────────────────────────────────────────────────────────────────┘
```

#### Phase 1: Orient

**Goal.** Acquire a working model of the codebase's structure sufficient to understand where the
relevant code lives and what the key relationships are.

**CBMF interaction.** The agent loads the CBMF `containment` tree and/or issues a top-level
prefix scan. For small-to-medium codebases (< 50k LOC), the agent may load the entire
`containment` tree into context as a structured prompt prefix. For large codebases, it loads
only the top-level module list plus summary views of modules relevant to the task.

**Output of orientation.** A set of candidate paths — modules, classes, and functions that are
likely relevant to the task. These candidates inform Phase 2.

**Concrete agent behavior:**

```
Task: "Add rate limiting to the API authentication endpoints."

Orient:
1. Load CBMF module list → identify candidates:
   - "api.auth" (summary: "Authentication routes and middleware")
   - "api.middleware" (summary: "Request middleware pipeline")
   - "services.auth" (summary: "Authentication business logic")
   - "config.rate_limits" (summary: "Rate limiting configuration constants")

2. Prefix scan "api.auth" → get summary views of all classes/functions:
   - api.auth.login_handler (summary: "Handles POST /auth/login")
   - api.auth.logout_handler (summary: "Handles POST /auth/logout")
   - api.auth.token_refresh (summary: "Refreshes an expiring JWT token")
   - api.auth.AuthMiddleware (summary: "JWT validation middleware")

Context consumed: ~800 tokens (module list + api.auth summary scan)
```

Compare: navigating to the same understanding via raw file reads would consume the full text of
`api/auth/__init__.py`, `api/middleware.py`, and likely `services/auth/service.py` —
approximately 8,000–15,000 tokens for a medium-sized Flask or FastAPI application.

#### Phase 2: Navigate

**Goal.** Resolve the precise scope of the task: which symbols must be read, which must be
modified, what is the blast radius of any change.

**CBMF interaction.** The agent issues targeted graph queries using the candidate paths from
Phase 1. Typical query patterns:

- **Caller discovery**: neighborhood query on a function, direction=incoming, kind=calls
  → "who calls this function?"
- **Dependency chain**: neighborhood query, direction=outgoing, kind=calls, then follow
  transitively to a depth the task requires
- **Interface contract**: exact lookup on an interface + prefix scan for implementors
  → "what classes implement this interface, and what methods must I update?"
- **Inheritance tree**: neighborhood query, kind=inherits, then recursive expansion
  → "what is the full class hierarchy under this base class?"

**Output of navigation.** A scoped work plan: exactly which files must be read and which
symbols must be modified, with line ranges for each. The agent can produce this plan entirely
from CBMF data, without reading a single source file.

**Concrete agent behavior (continuing from Orient example):**

```
Navigate:
1. Exact lookup "api.auth.AuthMiddleware" →
   Full view: class with methods [__init__, __call__, validate_token]
   line_range: [45, 112]

2. Neighborhood query "api.auth.AuthMiddleware.__call__", kind=calls →
   Outgoing: services.auth.verify_token, services.auth.decode_jwt
   
3. Exact lookup "services.auth.verify_token" →
   Full view: parameters=[token:str], return_type=AuthResult,
   raises=[InvalidTokenError, ExpiredTokenError]
   line_range: [23, 67]

4. Neighborhood query "api.auth.login_handler", kind=calls →
   Outgoing: services.auth.authenticate_user, utils.jwt.create_token

5. Resolve partial "rate_limit" →
   Candidates: [api.middleware.RateLimitMiddleware, config.rate_limits.DEFAULT_LIMIT,
               utils.redis.rate_limiter.check_rate_limit]

Context consumed (queries 1-5): ~1,200 tokens of CBMF data

Work plan produced:
- Read: api/auth/__init__.py lines 45-112 (AuthMiddleware.__call__)
- Read: api/middleware.py (RateLimitMiddleware — assess integration point)
- Modify: api/auth/__init__.py, api/middleware.py
- Verify: no callers of AuthMiddleware.__call__ outside api.auth module ✓
```

The agent now has a precise, verified work plan from ~2,000 total tokens of CBMF interaction,
before reading a single source file.

#### Phase 3: Act

**Goal.** Read the specific source files at the specific line ranges identified in Phase 2, then
write or modify code.

**CBMF interaction.** Minimal — the agent may issue one or two confirmatory lookups if
discoveries in the source code suggest an unexpected dependency. Primarily the agent is reading
and writing source.

**Source reads are now targeted and bounded.** Because Phase 2 produced exact file paths and
line ranges, the agent reads only the sections of source it needs. For the rate-limiting task:
- `api/auth/__init__.py` lines 45–112: ~800 tokens
- `api/middleware.py` (full, to understand RateLimitMiddleware structure): ~600 tokens

Total source read: ~1,400 tokens. Total task context: ~3,500 tokens before writing begins.

**The critical invariant.** Under the CBMF model, the agent *never* reads source for orientation
purposes. Source is read exactly once, for exactly the lines required, immediately before
modifying them. This invariant, if enforced by the agent architecture, guarantees the context
efficiency gains summarized in §1.5.

---

### 6.2 The Five Standard Agent Queries

The following five queries cover the vast majority of agent navigation needs. A CBMF file that
satisfies these five queries satisfies the agent operability contract (Principle 5, §3).

**Q1: Module inventory**
> "What modules does this codebase contain, and what does each do?"

```
Operation:  Prefix scan of root ("") with view=summary
Returns:    All module nodes with path + summary
Tokens:     ~20 tokens per module; 50-module codebase = ~1,000 tokens
```

**Q2: Class surface**
> "What are the public methods of class X, and what do they do?"

```
Operation:  Prefix scan of class path with visibility=public, view=summary
Returns:    All public method nodes under the class
Tokens:     ~30 tokens per method; 10-method class = ~300 tokens
```

**Q3: Caller graph**
> "What calls function X?"

```
Operation:  Neighborhood query on X, kind=calls, direction=incoming
Returns:    All method/function nodes that have a "calls" edge targeting X
Tokens:     ~25 tokens per caller; 10 callers = ~250 tokens
```

**Q4: Full signature**
> "What is the complete signature of function X, including types, defaults, and exceptions?"

```
Operation:  Exact lookup of X, view=full
Returns:    Full node record with parameters[], return_type, raises[]
Tokens:     ~80–150 tokens for a typical function
```

**Q5: Inheritance and implementation tree**
> "What classes implement interface I, and what classes inherit from class C?"

```
Operation:  Neighborhood query on I, kind=implements, direction=incoming
            + Neighborhood query on C, kind=inherits, direction=incoming
Returns:    All implementors and subclasses
Tokens:     ~25 tokens per class; 5 implementors = ~125 tokens
```

---

### 6.3 CBMF Server Mode

For codebases too large for direct file loading (> ~50k LOC), CBMF operates in *server mode*.
A CBMF server is a process that:

1. Loads a CBMF file (or `.cbmfl` streaming variant) into an indexed in-memory graph
2. Exposes the four path operations from §5.3 as an HTTP API
3. Optionally exposes a graph traversal API for multi-hop queries

The agent interacts with the CBMF server via tool calls rather than loading the file directly
into context. This allows the graph to be arbitrarily large while the agent's per-query context
cost remains bounded.

**Minimum viable CBMF server HTTP API:**

```http
GET  /node/{path}                      -- Exact lookup
GET  /nodes?prefix={p}&view={v}        -- Prefix scan
GET  /edges?node={p}&kind={k}&dir={d}  -- Neighborhood query
GET  /resolve?partial={p}              -- Partial path resolution
GET  /stats                            -- File metadata (project info, node/edge counts)
GET  /health                           -- Liveness check
```

All endpoints return `Content-Type: application/json`. Error responses use standard HTTP status
codes: 404 for not-found, 400 for malformed path, 200 for success.

**Agent tool definition (OpenAI-compatible function call schema):**

```json
{
  "name": "cbmf_query",
  "description": "Query the codebase structure map. Use for orientation, symbol lookup, caller discovery, and navigation before reading source files.",
  "parameters": {
    "type": "object",
    "required": ["operation"],
    "properties": {
      "operation": {
        "type": "string",
        "enum": ["lookup", "scan", "edges", "resolve"],
        "description": "lookup=exact path, scan=prefix list, edges=neighbors, resolve=partial match"
      },
      "path": {
        "type": "string",
        "description": "Exact or partial CBMF path (e.g. 'services.billing.InvoiceService.generate_pdf')"
      },
      "edge_kind": {
        "type": "string",
        "enum": ["calls", "imports", "inherits", "implements", "overrides", "references", "contains"],
        "description": "Filter edges by kind (for 'edges' operation)"
      },
      "direction": {
        "type": "string",
        "enum": ["incoming", "outgoing", "both"],
        "default": "both",
        "description": "Edge direction relative to 'path' node"
      },
      "view": {
        "type": "string",
        "enum": ["summary", "full"],
        "default": "full",
        "description": "summary=compact list, full=all fields including signature"
      }
    }
  }
}
```

---

### 6.4 Context Budget Management

A CBMF-aware agent runtime SHOULD enforce a context budget protocol:

**Budget allocation (recommended defaults):**

| Phase | Token budget | CBMF operations | Source reads |
|---|---|---|---|
| Orient | 8,000 | Unlimited | None |
| Navigate | 10,000 | Unlimited | None |
| Act | Remaining | Confirmatory only | Targeted, bounded |
| Reserve | 20% of window | — | — |

**Budget guardrails the agent runtime SHOULD enforce:**
1. Do not read a source file if the CBMF file has not been queried for the relevant symbol first.
2. Do not read more than 500 lines of source without a CBMF navigation step confirming the read
   is necessary.
3. If a source read reveals an unexpected dependency, issue a CBMF navigation query before
   proceeding — do not chase the dependency by reading more source.

These guardrails are not part of the CBMF format specification. They are RECOMMENDED agent
runtime behaviors that maximally exploit CBMF's context efficiency guarantees.

---

### 6.5 Failure Modes and Graceful Degradation

CBMF does not eliminate all context challenges; it changes their character. Agents SHOULD
handle these known degradation scenarios:

**Stale CBMF.** If the CBMF file was generated before recent source changes, paths may be
outdated (line ranges shifted, methods renamed). The `generated_at` field and `vcs_commit`
field allow the agent to detect staleness. Agents SHOULD warn the user if CBMF is more than
24 hours old or if the current VCS commit does not match `project.vcs_commit`.

**Missing type information.** For dynamically typed code without annotations, many `type` and
`return_type` fields will be `"unknown"`. Agents MUST NOT infer types from context — they MUST
use the source file for any type-dependent decision when CBMF types are `"unknown"`.

**External symbol stubs.** Calls to external library functions are represented as stubs (§5.6).
Agents encountering a stub node for a called function SHOULD retrieve the library's official
documentation via a separate tool call rather than attempting to infer the behavior from the
CBMF stub.

**Very deep call graphs.** Some tasks require following a call chain 10+ hops deep (debugging
a data corruption that originates deep in the call stack). CBMF neighborhood queries support
traversal, but agents SHOULD limit transitive expansion to a maximum depth (recommended: 5
hops) to prevent context explosion. Beyond 5 hops, the agent SHOULD surface the intermediate
call chain to the user and request guidance.

---

## 7. Worked Examples

Theory is necessary but insufficient. This section grounds the CBMF specification in two
complete worked examples: a medium-scale Python web service and a large TypeScript monorepo.
For each, we show (1) a representative subset of the CBMF document the generator would produce,
and (2) a full agent navigation trace for a realistic modification task. The traces demonstrate
every CBMF operation defined in §5.3 in context, and quantify the context savings relative to
the source-reading approach.

---

### 7.1 Example 1: Python Web Service

#### 7.1.1 Codebase Description

**Project:** `Meridian` — a Python REST API for a project management SaaS application.  
**Scale:** ~8,200 lines of code across 34 files.  
**Stack:** FastAPI, SQLAlchemy, Pydantic, PostgreSQL, Redis.  
**Structure:**

```
meridian/
├── api/
│   ├── __init__.py
│   ├── routes/
│   │   ├── projects.py     (Project CRUD endpoints)
│   │   ├── tasks.py        (Task CRUD endpoints)
│   │   └── users.py        (User management endpoints)
│   └── middleware/
│       ├── auth.py         (JWT auth middleware)
│       └── rate_limit.py   (Redis-backed rate limiter)
├── services/
│   ├── project_service.py
│   ├── task_service.py
│   └── notification_service.py
├── models/
│   ├── base.py
│   ├── project.py
│   ├── task.py
│   └── user.py
├── schemas/
│   ├── project_schemas.py
│   └── task_schemas.py
└── config.py
```

#### 7.1.2 CBMF Document (Representative Excerpt)

```json
{
  "cbmf_version": "0.1.0",
  "generated_at": "2025-09-14T08:32:11Z",
  "generator": {
    "name": "cbmf-python",
    "version": "0.1.0",
    "language": "python"
  },
  "project": {
    "name": "meridian",
    "root": "/repo",
    "vcs_commit": "a4f8e2c1",
    "vcs_branch": "main",
    "total_nodes": 187,
    "total_edges": 341
  },
  "nodes": [
    {
      "id": "550e8400-e29b-41d4-a716-446655440001",
      "kind": "module",
      "path": "meridian.services.task_service",
      "name": "task_service",
      "summary": "Business logic for task creation, update, assignment, and completion.",
      "line_range": [1, 241],
      "visibility": "public",
      "is_abstract": false,
      "file": "meridian/services/task_service.py",
      "language": "python",
      "loc": 198
    },
    {
      "id": "550e8400-e29b-41d4-a716-446655440010",
      "kind": "class",
      "path": "meridian.services.task_service.TaskService",
      "name": "TaskService",
      "summary": "Manages task lifecycle operations against the database and event bus.",
      "line_range": [22, 241],
      "visibility": "public",
      "is_abstract": false
    },
    {
      "id": "550e8400-e29b-41d4-a716-446655440011",
      "kind": "method",
      "path": "meridian.services.task_service.TaskService.create_task",
      "name": "create_task",
      "summary": "Creates a new task and sends a creation event to the notification bus.",
      "line_range": [45, 89],
      "visibility": "public",
      "is_abstract": false,
      "is_static": false,
      "is_property": false,
      "is_constructor": false,
      "is_async": true,
      "is_generator": false,
      "is_override": false,
      "parameters": [
        { "name": "self",    "type": "TaskService",       "is_variadic": false, "is_keyword": false },
        { "name": "project_id", "type": "UUID",           "is_variadic": false, "is_keyword": false },
        { "name": "payload", "type": "TaskCreateSchema",  "is_variadic": false, "is_keyword": false },
        { "name": "created_by", "type": "UUID",           "is_variadic": false, "is_keyword": false }
      ],
      "return_type": "Task",
      "raises": ["ProjectNotFoundError", "PermissionDeniedError"],
      "complexity": 5
    },
    {
      "id": "550e8400-e29b-41d4-a716-446655440012",
      "kind": "method",
      "path": "meridian.services.task_service.TaskService.assign_task",
      "name": "assign_task",
      "summary": "Assigns a task to a user, validating project membership and sending notification.",
      "line_range": [91, 134],
      "visibility": "public",
      "is_abstract": false,
      "is_static": false,
      "is_property": false,
      "is_constructor": false,
      "is_async": true,
      "is_generator": false,
      "is_override": false,
      "parameters": [
        { "name": "self",    "type": "TaskService", "is_variadic": false, "is_keyword": false },
        { "name": "task_id", "type": "UUID",        "is_variadic": false, "is_keyword": false },
        { "name": "assignee_id", "type": "UUID",    "is_variadic": false, "is_keyword": false },
        { "name": "actor_id", "type": "UUID",       "is_variadic": false, "is_keyword": false }
      ],
      "return_type": "Task",
      "raises": ["TaskNotFoundError", "UserNotFoundError", "PermissionDeniedError"],
      "complexity": 7
    },
    {
      "id": "550e8400-e29b-41d4-a716-446655440020",
      "kind": "module",
      "path": "meridian.services.notification_service",
      "name": "notification_service",
      "summary": "Async notification dispatch to email, webhook, and in-app channels.",
      "line_range": [1, 155],
      "visibility": "public",
      "is_abstract": false,
      "file": "meridian/services/notification_service.py",
      "language": "python",
      "loc": 127
    },
    {
      "id": "550e8400-e29b-41d4-a716-446655440021",
      "kind": "class",
      "path": "meridian.services.notification_service.NotificationService",
      "name": "NotificationService",
      "summary": "Routes task and project events to appropriate notification channels.",
      "line_range": [18, 155],
      "visibility": "public",
      "is_abstract": false
    },
    {
      "id": "550e8400-e29b-41d4-a716-446655440022",
      "kind": "method",
      "path": "meridian.services.notification_service.NotificationService.send_task_event",
      "name": "send_task_event",
      "summary": "Dispatches a task lifecycle event to all subscribed notification channels.",
      "line_range": [44, 91],
      "visibility": "public",
      "is_abstract": false,
      "is_static": false,
      "is_async": true,
      "is_generator": false,
      "is_property": false,
      "is_constructor": false,
      "is_override": false,
      "parameters": [
        { "name": "self",       "type": "NotificationService", "is_variadic": false, "is_keyword": false },
        { "name": "event_type", "type": "TaskEventType",       "is_variadic": false, "is_keyword": false },
        { "name": "task",       "type": "Task",                "is_variadic": false, "is_keyword": false },
        { "name": "actor_id",   "type": "UUID",                "is_variadic": false, "is_keyword": false }
      ],
      "return_type": "None",
      "raises": ["NotificationDeliveryError"],
      "complexity": 8
    }
  ],
  "edges": [
    {
      "id": "660e8400-e29b-41d4-a716-446655440101",
      "kind": "calls",
      "source": "550e8400-e29b-41d4-a716-446655440011",
      "target": "550e8400-e29b-41d4-a716-446655440022",
      "metadata": { "line": 82, "is_conditional": false }
    },
    {
      "id": "660e8400-e29b-41d4-a716-446655440102",
      "kind": "calls",
      "source": "550e8400-e29b-41d4-a716-446655440012",
      "target": "550e8400-e29b-41d4-a716-446655440022",
      "metadata": { "line": 128, "is_conditional": true }
    },
    {
      "id": "660e8400-e29b-41d4-a716-446655440103",
      "kind": "contains",
      "source": "550e8400-e29b-41d4-a716-446655440010",
      "target": "550e8400-e29b-41d4-a716-446655440011",
      "metadata": {}
    },
    {
      "id": "660e8400-e29b-41d4-a716-446655440104",
      "kind": "contains",
      "source": "550e8400-e29b-41d4-a716-446655440010",
      "target": "550e8400-e29b-41d4-a716-446655440012",
      "metadata": {}
    }
  ]
}
```

*(Full CBMF for Meridian: 187 nodes, 341 edges. Excerpt shows 6 nodes and 4 edges.)*

#### 7.1.3 Agent Task: Add an `audit_trail` parameter

**Task:** "Add an `audit_trail: bool = True` parameter to `TaskService.create_task` and
`TaskService.assign_task`. When `True`, log the operation to the audit table. Propagate the
parameter to all callers."

**Phase 1 — Orient (CBMF queries only):**

```
Q: Prefix scan "meridian.services.task_service", view=summary
A: TaskService (class), TaskService.create_task, TaskService.assign_task,
   TaskService.complete_task, TaskService.delete_task, TaskService.get_task,
   TaskService.list_tasks
   → 7 nodes, ~200 tokens

Q: Resolve partial "audit"
A: No existing audit-related nodes found.
   → Confirms audit_table integration is new work.
```

**Phase 2 — Navigate (CBMF queries only):**

```
Q: Neighborhood "meridian.services.task_service.TaskService.create_task",
   kind=calls, direction=incoming
A: 
   - meridian.api.routes.tasks.create_task_endpoint (line 67)
   - meridian.api.routes.tasks.bulk_create_tasks (line 112)
   → 2 callers

Q: Neighborhood "meridian.services.task_service.TaskService.assign_task",
   kind=calls, direction=incoming
A:
   - meridian.api.routes.tasks.assign_task_endpoint (line 145)
   - meridian.services.project_service.ProjectService.create_project_with_defaults (line 203)
   → 2 callers

Q: Exact lookup "meridian.api.routes.tasks.bulk_create_tasks", view=full
A: parameters=[project_id:UUID, payloads:List[TaskCreateSchema], created_by:UUID],
   return_type=List[Task], line_range=[112, 141]
   → Confirms it calls create_task in a loop; audit_trail will need to pass through.

Q: Exact lookup "meridian.services.project_service.ProjectService.create_project_with_defaults",
   view=full
A: parameters=[owner_id:UUID, template:ProjectTemplate | None], return_type=Project,
   line_range=[199, 234]
   → Internal call; audit_trail should default to True here, no API exposure needed.
```

**Work plan (from CBMF alone, before reading source):**

```
Files to read:
1. meridian/services/task_service.py lines 45–134    (create_task + assign_task bodies)
2. meridian/api/routes/tasks.py lines 67–141         (create_task_endpoint + bulk_create)
3. meridian/api/routes/tasks.py lines 145–175        (assign_task_endpoint)
4. meridian/services/project_service.py lines 199–234 (create_project_with_defaults)

Files to modify: task_service.py, api/routes/tasks.py, services/project_service.py
New dependency needed: meridian.models (audit table model — check if exists)
```

**Phase 3 — Act:** Agent reads the 4 targeted ranges (~2,200 tokens combined) and makes
precise, informed changes.

**Token accounting:**

| Step | Source-reading approach | CBMF approach |
|---|---|---|
| Orientation | Read 34 files (guessing) ≈ 98,000 tokens | Prefix scan ≈ 200 tokens |
| Caller discovery (create_task) | grep + read caller files ≈ 6,000 tokens | Neighborhood query ≈ 150 tokens |
| Caller discovery (assign_task) | grep + read caller files ≈ 7,500 tokens | Neighborhood query ≈ 150 tokens |
| Signature confirmation | Already in memory ≈ 0 | Exact lookup ≈ 120 tokens |
| **Total before writing** | **~111,500 tokens** | **~620 tokens** |
| Source reads for modification | ~2,200 tokens | ~2,200 tokens |
| **Grand total** | **~113,700 tokens** | **~2,820 tokens** |

**40× context reduction.** The agent using CBMF spends 2.5% of the tokens to reach the same
state of understanding as an agent that reads source directly — and the CBMF-guided agent's
understanding is *more complete* (it didn't miss the `project_service` caller that grep might
not have caught with a naive pattern).

---

### 7.2 Example 2: TypeScript Monorepo

#### 7.2.1 Codebase Description

**Project:** `Nexus` — a TypeScript monorepo for a real-time collaboration platform.  
**Scale:** ~47,000 lines of code across 6 packages, 218 files.  
**Stack:** Node.js, NestJS, TypeScript, GraphQL (Apollo), Prisma, WebSockets, Redis.  
**Structure (abridged):**

```
packages/
├── api/           (NestJS GraphQL API — 18,000 LOC)
├── realtime/      (WebSocket server — 9,000 LOC)
├── worker/        (Background job processor — 7,000 LOC)
├── shared/        (Shared types, utilities — 6,000 LOC)
├── db/            (Prisma schema + migrations — 4,500 LOC)
└── client/        (React client — 2,500 LOC, excluded from CBMF v0.1)
```

At 47,000 LOC this codebase is in CBMF server mode territory for direct file loading.
The CBMF file contains 1,247 nodes and 2,891 edges.

#### 7.2.2 Representative CBMF Nodes (TypeScript-specific features)

```json
{
  "id": "770e8400-e29b-41d4-a716-446655440001",
  "kind": "interface",
  "path": "packages.shared.src.types.collaboration.CollaborationSession",
  "name": "CollaborationSession",
  "summary": "Represents an active real-time collaboration session with participant and document state.",
  "line_range": [14, 38],
  "visibility": "public",
  "is_abstract": true,
  "type_params": [],
  "attributes": {
    "exported": "true"
  }
}
```

```json
{
  "id": "770e8400-e29b-41d4-a716-446655440010",
  "kind": "class",
  "path": "packages.api.src.modules.collaboration.CollaborationService",
  "name": "CollaborationService",
  "summary": "NestJS service managing session lifecycle, presence tracking, and conflict resolution.",
  "line_range": [22, 318],
  "visibility": "public",
  "is_abstract": false,
  "attributes": {
    "decorator": "@Injectable()",
    "nestjs_module": "CollaborationModule"
  }
}
```

```json
{
  "id": "770e8400-e29b-41d4-a716-446655440011",
  "kind": "method",
  "path": "packages.api.src.modules.collaboration.CollaborationService.resolveConflict",
  "name": "resolveConflict",
  "summary": "Applies operational transform to resolve a document edit conflict between two sessions.",
  "line_range": [187, 241],
  "visibility": "public",
  "is_abstract": false,
  "is_static": false,
  "is_property": false,
  "is_constructor": false,
  "is_async": true,
  "is_generator": false,
  "is_override": false,
  "parameters": [
    { "name": "sessionId",  "type": "string",        "is_variadic": false, "is_keyword": false },
    { "name": "localOp",    "type": "Operation",      "is_variadic": false, "is_keyword": false },
    { "name": "remoteOp",   "type": "Operation",      "is_variadic": false, "is_keyword": false },
    { "name": "options",    "type": "ConflictResolveOptions | undefined",
      "default": "undefined", "is_variadic": false, "is_keyword": false }
  ],
  "return_type": "Promise<ResolvedOperation>",
  "raises": ["SessionNotFoundError", "ConflictResolutionError"],
  "complexity": 14,
  "attributes": {
    "decorator": "@Span('collaboration.resolveConflict')"
  }
}
```

```json
{
  "id": "770e8400-e29b-41d4-a716-446655440020",
  "kind": "class",
  "path": "packages.realtime.src.gateway.CollaborationGateway",
  "name": "CollaborationGateway",
  "summary": "WebSocket gateway handling real-time document sync, cursor sharing, and presence events.",
  "line_range": [18, 287],
  "visibility": "public",
  "is_abstract": false,
  "attributes": {
    "decorator": "@WebSocketGateway({ namespace: '/collab' })",
    "implements": "OnGatewayConnection, OnGatewayDisconnect"
  }
}
```

**Edge examples showing cross-package relationships:**

```json
[
  {
    "id": "880e8400-e29b-41d4-a716-446655440001",
    "kind": "implements",
    "source": "770e8400-e29b-41d4-a716-446655440010",
    "target": "770e8400-e29b-41d4-a716-446655440001",
    "metadata": {}
  },
  {
    "id": "880e8400-e29b-41d4-a716-446655440002",
    "kind": "calls",
    "source": "770e8400-e29b-41d4-a716-446655440030",
    "target": "770e8400-e29b-41d4-a716-446655440011",
    "metadata": { "line": 112, "is_conditional": false }
  },
  {
    "id": "880e8400-e29b-41d4-a716-446655440003",
    "kind": "imports",
    "source": "770e8400-e29b-41d4-a716-446655440020",
    "target": "770e8400-e29b-41d4-a716-446655440010",
    "metadata": { "symbols": ["CollaborationService"] }
  }
]
```

#### 7.2.3 Agent Task: Propagate a new `clientVersion` field

**Task:** "The `CollaborationSession` interface needs a `clientVersion: string` field. Add it
to the interface, update all implementations, and update all places that construct or validate
a `CollaborationSession` object."

This is a cross-package, cross-service change — exactly the kind of task that exhausts agents
operating without a map.

**Phase 1 — Orient (CBMF server queries):**

```
Q: Exact lookup "packages.shared.src.types.collaboration.CollaborationSession"
A: Interface, public, 11 fields (from line_range 14–38)
   → Baseline: I know what I'm changing and where it lives.

Q: Resolve partial "CollaborationSession"
A: 
   packages.shared.src.types.collaboration.CollaborationSession           (interface)
   packages.api.src.modules.collaboration.CollaborationService             (class — implements it)
   packages.realtime.src.gateway.CollaborationGateway                      (class — uses it)
   packages.api.src.modules.collaboration.resolvers.CollaborationResolver  (class — uses it)
   packages.worker.src.jobs.SessionCleanupJob                              (class — uses it)
   packages.shared.src.validation.validateCollaborationSession             (function — validates it)
   → 5 implementors/consumers, across 4 packages. Scope confirmed.
```

**Phase 2 — Navigate (CBMF server queries):**

```
Q: Neighborhood "packages.shared.src.types.collaboration.CollaborationSession",
   kind=implements, direction=incoming
A: [CollaborationService, CollaborationGateway]
   → 2 direct implementors.

Q: Neighborhood "packages.shared.src.types.collaboration.CollaborationSession",
   kind=references, direction=incoming
A: [CollaborationResolver, SessionCleanupJob, validateCollaborationSession,
    packages.api.src.modules.collaboration.dto.CreateSessionInput,
    packages.api.src.modules.collaboration.dto.SessionResponse]
   → 5 additional consumers, including two DTO classes.

Q: Exact lookup "packages.shared.src.validation.validateCollaborationSession", view=full
A: parameters=[session: unknown], return_type: "session is CollaborationSession",
   line_range=[12, 44]
   → Type guard function. Must add clientVersion to Zod schema inside.

Q: Exact lookup "packages.api.src.modules.collaboration.dto.CreateSessionInput", view=full
A: class, is_dataclass=false, attributes={"decorator": "@InputType()"},
   line_range=[8, 29]
   → GraphQL input type. Must add @Field() clientVersion.

Q: Prefix scan "packages.api.src.modules.collaboration.CollaborationService",
   kind=method, view=summary
A: [createSession, joinSession, leaveSession, resolveConflict, getSessionState,
    updatePresence, broadcastOperation] → 7 methods

Q: Neighborhood "packages.api.src.modules.collaboration.CollaborationService.createSession",
   view=full
A: parameters=[input: CreateSessionInput, userId: string],
   return_type: "Promise<CollaborationSession>", line_range=[45, 89]
   → Creates and returns CollaborationSession. Must populate clientVersion.
```

**Work plan (from CBMF alone):**

```
Files to modify (8 files across 4 packages):
1. packages/shared/src/types/collaboration.ts        lines 14–38   [add field to interface]
2. packages/shared/src/validation/*.ts               lines 12–44   [add to Zod schema]
3. packages/api/src/modules/collaboration/service.ts lines 45–89   [createSession body]
4. packages/api/src/modules/collaboration/dto/*.ts   lines 8–29    [CreateSessionInput DTO]
5. packages/api/src/modules/collaboration/dto/*.ts   (SessionResponse DTO — add field)
6. packages/api/src/modules/collaboration/resolver.ts               [pass through to DTO]
7. packages/realtime/src/gateway/collaboration.ts                   [gateway constructor]
8. packages/worker/src/jobs/session-cleanup.ts                      [uses session object]

Cross-package impact confirmed. Change is additive (new required field) — all consumers
must be updated before any deployment.
```

**Token accounting (47,000 LOC codebase):**

| Step | Source-reading approach | CBMF server approach |
|---|---|---|
| Orientation (cross-package) | Manual grep + read 218 files? Impossible. Partial read ≈ 60,000 tokens | 3 CBMF queries ≈ 800 tokens |
| Implementor discovery | grep "CollaborationSession" → noise + 10+ file reads ≈ 22,000 tokens | implements + references queries ≈ 400 tokens |
| DTO and validator identification | Guesswork or missed entirely | Neighborhood queries ≈ 300 tokens |
| Scope confirmation | Incomplete — likely missed SessionCleanupJob | Complete — 8 files identified |
| **Total pre-write** | **~82,000 tokens (incomplete)** | **~1,500 tokens (complete)** |
| Source reads for modification | ~7,500 tokens (8 targeted files) | ~7,500 tokens |
| **Grand total** | **~89,500 tokens + missed changes** | **~9,000 tokens, complete** |

The CBMF approach not only uses **10× less context** — it produces a *more complete* change
plan. The source-reading approach would almost certainly miss the `SessionCleanupJob` consumer,
leading to a runtime crash in the worker package post-deployment.

---

### 7.3 Cross-Example Observations

These two examples surface four patterns that hold across all CBMF-enabled agent tasks:

**1. Caller/consumer discovery is always the critical win.** In both examples, the most context-
expensive step under the source-reading model is discovering all places that depend on the
symbol being changed. CBMF's `calls` and `references` edge traversal reduces this from an O(n)
grep over the entire codebase to an O(degree) graph lookup. On a 47k-LOC codebase, the
difference is ~22,000 tokens vs. ~400 tokens.

**2. Cross-package visibility is qualitatively different.** A source-reading agent working on
the TypeScript monorepo cannot efficiently discover that a change in `packages/shared` affects
`packages/worker` — these are separate package directories. CBMF edges span packages by design
(the edge graph is the whole codebase, not per-package). This is a qualitative correctness
improvement, not just a efficiency gain.

**3. The agent's scope confirmation step becomes reliable.** In both examples, Phase 2 ends with
a complete, verified list of files to modify. Under the source-reading model, the agent cannot
know when its discovery is complete — there might always be one more grep match it hasn't seen.
CBMF's finite, complete graph gives the agent a *termination condition* for discovery.

**4. Source reads remain necessary but become bounded.** CBMF does not eliminate source reads —
it changes their character from *exploratory* to *confirmatory*. The agent reads source to
write code, not to understand architecture. This is the correct division of labor.

---

## 8. Tooling & Implementation Guide

A specification is only as useful as the tooling built against it. This section provides a
practical implementation guide for two distinct implementor audiences: teams building **CBMF
generators** (tools that extract CBMF from source code), and teams building **CBMF consumers**
(agents, servers, and IDEs that load and query CBMF files). Both audiences should be able to
begin implementation immediately after reading this section.

---

### 8.1 CBMF Generator Architecture

A CBMF generator transforms a source tree into a CBMF document. The canonical pipeline has
four stages:

```
Source Tree
     │
     ▼
┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  1. Parse   │────▶│  2. Extract  │────▶│  3. Resolve  │────▶│  4. Emit     │
│             │     │              │     │              │     │              │
│  tree-sitter│     │ Symbol walk  │     │ Cross-file   │     │ Node/Edge    │
│  (per file) │     │ → Node recs  │     │ reference    │     │ serializer   │
│             │     │ → Local edge │     │ resolution   │     │ → .cbmf file │
│             │     │   candidates │     │ → Final edges│     │              │
└─────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

#### Stage 1: Parse

For each source file, produce a syntax tree. **tree-sitter** is the recommended parser
backend for v0.1 generators:

- Language-agnostic API; 100+ language grammars available
- Sub-millisecond parse time per file (suitable for large codebases)
- Error recovery: produces a partial tree on syntax errors rather than failing
- Query language (S-expression patterns) for symbol extraction

For languages where a higher-quality language-specific parser is available (e.g., `rustc`'s
`syn`, TypeScript's compiler API, Python's `ast` module), generators SHOULD prefer the
language-native AST for richer type information, falling back to tree-sitter for languages
without a quality native option.

**Parallelism.** Parse all files in parallel (one goroutine/thread per file). Parse is
embarrassingly parallel; generators for large codebases SHOULD saturate available CPU cores.

#### Stage 2: Extract

Walk each file's syntax tree and produce:
- A `Node` record for each symbol (module, class, interface, function, method, variable)
- **Local** edge candidates: `contains` edges (from tree structure), and `calls` edge
  candidates within the same file (symbol name references — not yet resolved to node IDs)

**Symbol extraction patterns (tree-sitter queries, Python example):**

```scheme
; Class definitions
(class_definition
  name: (identifier) @class.name
  body: (block) @class.body) @class.def

; Function definitions (module-level)
(function_definition
  name: (identifier) @func.name
  parameters: (parameters) @func.params
  return_type: (type)? @func.return
  body: (block) @func.body) @func.def

; Method definitions (inside class body)
(class_definition
  body: (block
    (function_definition
      name: (identifier) @method.name
      parameters: (parameters) @method.params) @method.def))

; Import statements
(import_from_statement
  module_name: (dotted_name) @import.module
  name: [(dotted_name)(aliased_import)] @import.symbol)

; Function calls (local edge candidates)
(call
  function: [(identifier)(attribute)] @call.target)
```

**Summary generation.** During extraction, for each callable node, the generator MUST produce
a `summary` string. The summary pipeline:

```
1. Locate the node's docstring (first string literal in body, or JSDoc comment above)
2. Extract first sentence (split on '. ' or '\n')
3. Truncate to 200 characters
4. If no docstring: format as "<NodeKind> <name>(<param_types>) -> <return_type>"
5. If parameters/types unknown: "<NodeKind> <name>"
```

Generators SHOULD use a local NLP library (e.g., `spacy`, `nltk`) for sentence boundary
detection in docstrings, rather than naive `. ` splitting, to handle abbreviations and edge
cases correctly.

#### Stage 3: Resolve

Cross-file resolution is the most complex stage. It transforms local edge candidates (symbolic
references by name) into resolved edges (node ID → node ID pairs).

**Import resolution.** Build an import graph from all `import` statements. Resolve each import
to a module node ID using the module path derivation rules from §5.2 (Rule 1). For unresolved
imports (third-party packages), create stub nodes (§5.6).

**Call resolution algorithm:**

```
for each call candidate (caller_node_id, callee_name_str, call_line):
    1. Search the caller's scope (local variables, parameters) for callee_name_str.
       If found as a parameter with a known type, resolve to that type's method.
    
    2. Search the caller's class scope (if caller is a method) for callee_name_str.
       If found, resolve to the matching method node in the same class.
    
    3. Search imported names in the caller's module.
       If callee_name_str matches an imported symbol, resolve to that node.
    
    4. Search all exported names in the entire codebase.
       If exactly one match: resolve to that node.
       If multiple matches: resolve to all; emit one edge per match
         with metadata {"ambiguous": "true"}.
    
    5. If still unresolved: create stub node, emit edge to stub.
```

**Type-guided resolution (RECOMMENDED).** For typed languages (TypeScript, Java, Rust),
generators SHOULD perform type-guided resolution: use the inferred or declared type of the
receiver object to resolve method calls without ambiguity. This requires using the language's
type checker (TypeScript compiler API, `mypy`, `rustc`) as a resolution backend. Generators
that do not implement type-guided resolution SHOULD emit `"type_resolution": "name_only"` in
`generator.attributes` to inform consumers.

#### Stage 4: Emit

Serialize the node list and edge list to JSON. Compute:
- Node IDs (UUIDv5 per §4.3.1)
- Edge IDs (UUIDv5 per §4.4)
- `total_nodes` and `total_edges` for integrity verification
- `containment` tree (optional; derived from `contains` edges)
- File-level metadata (`generated_at`, `vcs_commit` from git)

**Emit performance targets:**
- Minified JSON output (strip whitespace for production files)
- For codebases > 50k nodes: emit `.cbmfl` streaming format (one JSON-Lines entry per
  node or edge) to avoid loading the full document into emitter memory

---

### 8.2 Incremental Update Strategy

Full regeneration is acceptable for small codebases (< 5k LOC: < 1 second). For larger
codebases, generators SHOULD implement incremental updates to keep the CBMF file fresh after
each source change without full reanalysis.

**Incremental update protocol:**

```
1. File change detected (inotify / fsevents / VCS hook)
2. Identify changed files F = {f₁, f₂, ...}
3. Remove all nodes whose module path matches any file in F
4. Remove all edges whose source or target node was removed in step 3
5. Re-run stages 1–3 for changed files only
6. Re-run cross-file resolution for:
   - All symbols in changed files
   - All symbols that had edges to removed nodes (their call edges may now be stale)
7. Insert new nodes and edges
8. Update project.total_nodes, project.total_edges, generated_at, vcs_commit
9. Write updated CBMF file
```

**Affected-symbol propagation.** Step 6 requires tracking which nodes had edges into the
changed files. Generators SHOULD maintain an inverted index: `file_path → set(node_ids that
reference this file)` to efficiently find the propagation frontier.

**Incremental update latency targets:**

| Change scope | Target latency |
|---|---|
| Single file changed | < 500 ms |
| 5–10 files changed | < 2 s |
| 50+ files changed (e.g. large merge) | Full regeneration acceptable |

---

### 8.3 Storage Formats

CBMF documents MAY be stored in alternative formats for performance-sensitive use cases. The
canonical format (`.cbmf`, JSON) is always the normative format; alternative formats are
derived from it.

#### JSON (canonical, `.cbmf`)

- Human-readable, universally supported
- Suitable for files up to ~20 MB
- Compress with gzip for transport: CBMF JSON achieves 85–92% compression ratio
  (symbol names and paths are highly repetitive)

#### MessagePack (`.cbmfp`)

- Binary encoding of the same JSON structure
- 40–60% smaller than minified JSON without compression
- Suitable for mobile or embedded agent runtimes where JSON parsing overhead matters
- Generators MAY emit MessagePack as an alternative; the schema is identical

#### SQLite (`.cbmfdb`)

- Recommended for CBMF server mode (codebases > 50k nodes)
- Schema: one table per node kind + one `edges` table + `metadata` key-value table
- Enables SQL queries directly over the graph (e.g., `SELECT * FROM methods WHERE complexity > 10`)
- Supports indexed lookups by `path` (B-tree index), `kind`, `visibility`
- The CBMF server reference implementation uses SQLite as its backing store

**Recommended SQLite schema:**

```sql
CREATE TABLE metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE nodes (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    path        TEXT NOT NULL UNIQUE,
    name        TEXT NOT NULL,
    summary     TEXT NOT NULL,
    line_start  INTEGER NOT NULL,
    line_end    INTEGER NOT NULL,
    visibility  TEXT NOT NULL,
    is_abstract INTEGER NOT NULL DEFAULT 0,
    file        TEXT,
    language    TEXT,
    loc         INTEGER,
    complexity  INTEGER,
    -- function/method fields
    parameters  TEXT,   -- JSON array
    return_type TEXT,
    is_async    INTEGER,
    raises      TEXT,   -- JSON array
    is_static   INTEGER,
    -- variable fields
    type        TEXT,
    is_const    INTEGER,
    -- extension
    attributes  TEXT    -- JSON object
);

CREATE INDEX nodes_path_idx ON nodes(path);
CREATE INDEX nodes_kind_idx ON nodes(kind);
CREATE INDEX nodes_file_idx ON nodes(file);

CREATE TABLE edges (
    id       TEXT PRIMARY KEY,
    kind     TEXT NOT NULL,
    source   TEXT NOT NULL REFERENCES nodes(id),
    target   TEXT NOT NULL REFERENCES nodes(id),
    metadata TEXT  -- JSON object
);

CREATE INDEX edges_source_idx ON edges(source);
CREATE INDEX edges_target_idx ON edges(target);
CREATE INDEX edges_kind_idx   ON edges(kind);
CREATE INDEX edges_src_kind_idx ON edges(source, kind);
CREATE INDEX edges_tgt_kind_idx ON edges(target, kind);
```

The composite indexes `(source, kind)` and `(target, kind)` are critical for neighborhood
queries — they allow O(log n) lookup of "all `calls` edges from node X" rather than a full
table scan.

---

### 8.4 CI/CD Integration

CBMF files SHOULD be generated and committed to the repository as part of the CI pipeline.
This ensures the CBMF file is always up-to-date with the source at every commit.

**Recommended CI workflow:**

```yaml
# .github/workflows/cbmf.yml (GitHub Actions example)
name: Generate CBMF

on:
  push:
    branches: [main, develop]
  pull_request:

jobs:
  cbmf:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Install cbmf-python
        run: pip install cbmf-python
      
      - name: Generate CBMF
        run: |
          cbmf generate \
            --root . \
            --output .cbmf/codebase.cbmf \
            --vcs-commit ${{ github.sha }} \
            --vcs-branch ${{ github.ref_name }}
      
      - name: Validate CBMF
        run: cbmf validate .cbmf/codebase.cbmf
      
      - name: Commit CBMF (main branch only)
        if: github.ref == 'refs/heads/main'
        run: |
          git config --local user.email "cbmf-bot@ci"
          git config --local user.name "CBMF Bot"
          git add .cbmf/codebase.cbmf
          git diff --staged --quiet || git commit -m "chore: update CBMF [skip ci]"
          git push
```

**Pre-commit hook (fast incremental):**

```bash
#!/bin/bash
# .git/hooks/post-commit
cbmf update \
  --root . \
  --output .cbmf/codebase.cbmf \
  --changed-files $(git diff-tree --no-commit-id -r --name-only HEAD) \
  --vcs-commit $(git rev-parse HEAD)
```

Generators SHOULD provide both `generate` (full rebuild) and `update` (incremental) commands.
The `update` command SHOULD be fast enough to run as a post-commit hook (< 1 second for
single-file changes).

---

### 8.5 Language-Specific Generator Notes

#### Python

- **Primary parser**: `tree-sitter-python` + `ast` module for type annotation parsing
- **Type resolution backend**: `mypy` in daemon mode (fast incremental type checking)
- **Special cases**:
  - `@property` decorators: set `is_property=true` on the getter method node
  - `@classmethod` / `@staticmethod`: set `is_static=true`
  - `@dataclass`: set `is_dataclass=true` on the class node
  - `__all__` exports: use to determine `visibility` for module-level symbols
  - Decorators: capture all decorator names in `attributes.decorator` (comma-separated)
  - Protocol classes: emit as `interface` nodes (kind=`interface`)

#### TypeScript / JavaScript

- **Primary parser**: TypeScript compiler API (`ts-morph` wrapper recommended)
  — provides full type resolution without a separate type checker pass
- **Special cases**:
  - `interface` declarations: emit as `interface` nodes
  - `type` aliases: emit as `variable` nodes with `is_const=true`
  - `async function*` (async generators): set both `is_async=true` and `is_generator=true`
  - NestJS / Angular decorators: capture in `attributes.decorator`
  - `export default`: set `visibility=public`, add `"default_export": "true"` to `attributes`
  - Declaration merging: merge nodes with the same path, union their edge sets

#### Go

- **Primary parser**: `go/ast` package (standard library)
- **Special cases**:
  - Packages map to module nodes; files within a package produce `contains` edges from the
    package module node to their symbols
  - Interfaces: emit as `interface` nodes
  - Embedded structs: emit `inherits` edges (Go embedding is structural inheritance)
  - Methods on non-struct types: still emit as `method` nodes with appropriate class parent
  - Unexported symbols (lowercase): `visibility=private`
  - Goroutine spawns (`go func()`): emit a `calls` edge with `metadata.is_goroutine=true`

#### Rust

- **Primary parser**: `syn` crate (proc-macro parsing) or `rust-analyzer` LSP backend
- **Special cases**:
  - `trait` declarations: emit as `interface` nodes
  - `impl Trait for Type`: emit `implements` edge from Type to Trait
  - `impl Type` blocks: emit `contains` edges from the type's `class` node to methods
  - Generic parameters: populate `type_params` on class/interface nodes
  - `pub(crate)`, `pub(super)`: map to `visibility=internal`
  - Lifetime parameters: include in `type_params` with `'` prefix (e.g., `["'a", "T"]`)
  - Macros: emit as `function` nodes with `attributes.is_macro="true"`

#### Java / Kotlin

- **Primary parser**: `tree-sitter-java` / `tree-sitter-kotlin` or JavaParser library
- **Special cases**:
  - Packages: the package declaration determines the path prefix (not the file path)
  - Annotations: capture in `attributes.annotation` (comma-separated)
  - Inner classes: nest via `contains` edges and path components
  - `@Override`: set `is_override=true`, emit `overrides` edge if the parent method is resolvable
  - Checked exceptions: include in `raises[]`
  - `default` interface methods: set `is_abstract=false` on the method node

---

### 8.6 Reference Implementation Structure

The reference CBMF generator for Python (`cbmf-python`) is structured as:

```
cbmf-python/
├── src/
│   ├── cbmf/
│   │   ├── generator.py        -- Orchestration: stages 1–4
│   │   ├── parser.py           -- tree-sitter wrapper + ast fallback
│   │   ├── extractor.py        -- Symbol extraction (stage 2)
│   │   ├── resolver.py         -- Cross-file resolution (stage 3)
│   │   ├── emitter.py          -- JSON/SQLite serialization (stage 4)
│   │   ├── summarizer.py       -- Docstring → one-sentence summary
│   │   ├── incrementor.py      -- Incremental update logic
│   │   ├── validator.py        -- JSON Schema validation
│   │   └── server.py           -- CBMF server HTTP API (Flask/FastAPI)
│   └── cli.py                  -- `cbmf generate|update|validate|serve` commands
├── tests/
│   ├── fixtures/               -- Sample Python projects of various scales
│   └── test_*.py
├── schema/
│   └── cbmf-0.1.json           -- Normative JSON Schema (copy)
└── pyproject.toml
```

**CLI interface:**

```bash
# Full generation
cbmf generate --root /path/to/project --output project.cbmf

# Incremental update
cbmf update --root /path/to/project --output project.cbmf \
  --changed-files src/services/auth.py src/models/user.py

# Validate a CBMF file
cbmf validate project.cbmf

# Start a CBMF server
cbmf serve --file project.cbmf --port 8765

# Convert formats
cbmf convert project.cbmf --format sqlite --output project.cbmfdb

# Query from command line (for debugging)
cbmf query project.cbmf --path "services.auth.AuthService.verify_token"
cbmf query project.cbmf --prefix "services.auth" --view summary
cbmf query project.cbmf --edges "services.auth.AuthService.verify_token" --kind calls
```

---

## 9. Open Questions & Future Work

No specification of this scope is complete at first draft. CBMF v0.1 resolves the core design
questions with principled answers but deliberately defers a set of harder problems to later
versions. This section documents those open questions honestly — both to set expectations for
implementors and to invite the technical community to contribute solutions. For each question,
we characterize the difficulty, the stakes, and the directions we consider most promising.

---

### 9.1 Open Design Questions

#### Q1: Dynamic Dispatch and Runtime Call Graphs

**The problem.** Static call graphs miss dynamically resolved calls: virtual method dispatch,
duck typing, higher-order functions, dependency injection, and event-driven architectures. In a
FastAPI application, the handler that responds to `POST /users` is registered at runtime via
decorator; in a Java Spring application, the `@Autowired` bean that gets injected is determined
by the dependency injection container. Static analysis cannot reliably resolve these.

**The stakes.** For many modern codebases, 20–40% of the meaningful call relationships are
dynamically dispatched. A CBMF file that omits these edges is structurally incomplete for
agent reasoning about those codebases.

**Promising directions:**
- *Runtime tracing with static annotation*: instrument the application, capture dynamic calls
  during test execution, and annotate the static CBMF with runtime-observed edges tagged
  `"source": "runtime"`. This requires test coverage but produces high-confidence edges.
- *Framework-specific resolvers*: implement framework-aware resolution for popular DI containers
  (Spring, NestJS, FastAPI) that can statically resolve the most common patterns.
- *Probability-weighted edges*: for unresolved dynamic calls, emit edges with a `confidence`
  field (0.0–1.0) derived from type analysis. Agents can query by confidence threshold.

**Status for v0.1.** Out of scope. The `attributes` map on edge nodes MAY be used by generators
to annotate edges with `"resolution": "static"` or `"resolution": "dynamic_observed"` as a
non-normative extension.

---

#### Q2: Semantic Embeddings as CBMF Annotations

**The problem.** CBMF's one-sentence summary supports *categorical* similarity ("what does
this do, roughly?") but not *semantic* similarity ("find me all functions that do something
similar to X"). For tasks like "find a utility function that already does what I need," or
"identify functions likely affected by a semantic change to this interface," vector embeddings
on nodes would enable semantic search over the graph.

**The stakes.** Embedding-augmented CBMF would unify the structural precision of CBMF with
the semantic recall of RAG, eliminating the need for a separate vector store in many agentic
workflows.

**Promising directions:**
- Add an optional `embedding` field (array of floats) to the `NodeBase` schema.
- Standardize the embedding model name and dimension in `generator.attributes`.
- Define a semantic similarity operation (`GET /similar?path=X&k=10`) in the CBMF server API.
- Allow hybrid queries: semantic search with graph constraints ("find functions semantically
  similar to X that are callers of Y").

**Open questions:**
- Which embedding model(s) should be normative vs. implementation-defined?
- How does embedding staleness interact with incremental CBMF updates?
- Should embedding generation be a first-class generator responsibility or a post-processing
  step by a separate tool?

**Status for v0.1.** Out of scope. The `attributes` map MAY be used to attach embeddings as
serialized JSON arrays by generators that choose to do so, with no normative semantics.

---

#### Q3: Test Coverage Anchors

**The problem.** An agent modifying a function needs to know: does this function have test
coverage, and which test functions exercise it? Without this, agents make changes blindly —
they cannot verify correctness against existing tests or know which tests to run after a change.

**The stakes.** Test-aware CBMF would enable agents to follow a "modify → verify" loop with
explicit test anchoring, dramatically improving the reliability of agentic code changes.

**Proposed v0.2 extension:**

```
CoverageAnnotation {
    kind         : "coverage"
    source_node  : string   -- Node ID of the production symbol
    test_node    : string   -- Node ID of the test function
    coverage_pct : number   -- 0–100, line coverage of source_node by test_node
    covered_lines: [int]    -- Specific lines covered
}
```

Coverage annotations would be emitted as entries in a separate `coverage[]` array in the
CBMF document, populated by running the test suite with coverage instrumentation and joining
the results to the node graph.

**Open questions:**
- Coverage data becomes stale faster than structural data. What invalidation semantics apply?
- Branch coverage vs. line coverage vs. mutation coverage — which to standardize?
- How to represent parameterized tests that cover the same function at multiple argument sets?

---

#### Q4: Change Frequency and Churn Signals

**The problem.** Not all code is equal in terms of volatility. A utility function that has
been stable for three years and a business logic handler that changes every sprint require
different levels of caution from a modifying agent. VCS history contains this signal, but it
is not currently surfaced in any code intelligence format.

**Proposed v0.2 extension:**

```
ChangeSignal (optional field on NodeBase) {
    commit_count_90d : integer  -- Commits touching this symbol in past 90 days
    last_changed_at  : string   -- ISO 8601 timestamp of last modification
    churn_percentile : number   -- 0–100, relative to codebase (100 = most changed)
    authors_90d      : integer  -- Distinct authors touching this symbol in 90 days
}
```

An agent querying a high-churn symbol should factor that into its change planning ("this
function changes frequently — check with the team before modifying its interface").

**Open questions:**
- How to attribute changes to symbols when a commit modifies many symbols at once?
- Git blame is line-based; CBMF symbols are range-based. Mapping requires care at boundaries.
- Privacy: author-level signals may be sensitive in enterprise deployments.

---

#### Q5: Multi-Repository and Monorepo Federation

**The problem.** Modern software systems span multiple repositories (microservices,
shared libraries, platform services). A CBMF file for one repository may reference symbols
in another (via package imports), but v0.1 represents cross-repo dependencies only as stubs.
Full structural understanding requires federating multiple CBMF files into a unified graph.

**Proposed v0.2 extension — CBMF Federation:**

```
FederatedCbmf {
    members : FederationMember[]
}

FederationMember {
    project_name : string
    cbmf_url     : string   -- URL or path to member CBMF file
    path_prefix  : string   -- Prefix for this member's paths in the federated graph
}
```

A federated CBMF server resolves cross-member edges by loading all member CBMF files and
joining stub nodes (stubs in member A that match real nodes in member B) via path matching.

**Open questions:**
- Version conflicts: member A depends on v1.2 of a library; member B depends on v2.0. How
  should the federated graph represent this?
- Circular dependencies between repositories: not uncommon in monorepos.
- Federated query latency: multi-member neighborhood queries require fan-out to multiple servers.

---

#### Q6: Semantic Versioning of CBMF Relative to Source

**The problem.** When a CBMF file is loaded by an agent, the agent commits to acting on the
structural information it contains. If the CBMF is stale — the source has changed since
generation — the agent may write code targeting line ranges that have shifted or signatures
that have changed. This is a correctness risk.

**Proposed mechanism:** CBMF files include a `source_hash` per module node — a hash of the
source file's content at generation time. Agents SHOULD check `source_hash` against the current
file hash before using any node's `line_range` for a write operation.

```
Module node extension:
    source_hash : string  -- SHA-256 of file content at generation time
```

If the hash does not match, the agent SHOULD re-read the file and SHOULD trigger incremental
CBMF regeneration for that file before proceeding.

**Open questions:**
- Hash granularity: whole-file hash vs. per-symbol content hash?
- In a CBMF server environment, should the server automatically invalidate and regenerate
  stale module nodes when a file watcher detects a change?

---

### 9.2 Known Limitations of v0.1

Beyond the open questions above, the following are known, accepted limitations of CBMF v0.1
that implementors should be aware of:

1. **No runtime type information.** Type fields reflect static analysis only. In Python, Go,
   and JavaScript, many types are `"unknown"` in highly dynamic code. Agents must fall back
   to source-reading for type-dependent decisions on untyped code.

2. **No class-level field/attribute representation.** Instance variables and class attributes
   are stored in the `attributes.fields` map as a JSON string, not as first-class nodes.
   This limits navigation to class-level fields (no field-level `line_range` or `type` nodes).
   Promoted to first-class nodes in v0.2.

3. **Single-language per CBMF file.** Polyglot files (e.g., `.tsx`, Python with inline SQL,
   Jupyter notebooks with markdown + Python) require per-language generators with a merge step.
   No standard merge protocol is defined in v0.1.

4. **No macro/metaprogramming expansion.** Code generated by macros, annotations, or
   metaprogramming frameworks (Rust macros, Java annotation processors, Python metaclasses)
   may not appear in the CBMF file if it is not visible to static analysis. Generators SHOULD
   document their macro expansion capabilities.

5. **Anonymous symbols have unstable paths.** As noted in §5.5, anonymous symbol paths include
   line numbers and change when the enclosing code shifts. Agents SHOULD NOT cache or serialize
   anonymous symbol paths across CBMF regenerations.

---

### 9.3 Community Process and Governance

CBMF is proposed as an open standard. For a standard to succeed, it needs a governance process
that is lightweight enough to move quickly but rigorous enough to prevent fragmentation.

**Proposed process for v0.1 → v0.2 and beyond:**

1. **Issue tracking**: All proposed changes, clarifications, and additions are tracked as
   GitHub issues in the reference repository (`cbmf/spec`). Labels distinguish: `bug`
   (spec ambiguity), `extension` (new feature), `discussion` (open question).

2. **Change proposals (CPs)**: Non-trivial changes require a written Change Proposal — a
   short document (300–500 words) stating the problem, the proposed change, and the tradeoffs.
   CPs are reviewed by the specification editors for alignment with the five design principles.

3. **Reference implementation as ground truth**: When the spec text is ambiguous, the behavior
   of `cbmf-python` (the reference generator) and the reference CBMF server is normative.
   All other implementations are conformance-tested against the reference.

4. **Versioning policy**: CBMF versions follow semantic versioning. Patch versions (0.1.x)
   fix spec ambiguities without schema changes. Minor versions (0.x.0) add optional fields
   or new node/edge kinds (backward-compatible). Major versions (x.0.0) may change required
   fields or remove deprecated features (breaking change, requires migration tooling).

5. **Conformance test suite**: The reference repository MUST maintain a conformance test suite
   — a set of sample codebases and their expected CBMF outputs. Any generator claiming CBMF
   compliance must pass the conformance suite.

---

## 10. Conclusion

Software is getting larger faster than context windows are getting wider. The fundamental
mismatch between codebase scale and the token budget available to an AI agent is not a
temporary limitation to be patched by bigger models — it is a structural property of the
problem. Reading source code for orientation is a category error: raw text is the highest-
fidelity but lowest-density representation of code structure, and orientation requires density,
not fidelity.

CBMF is a bet that the right response to this mismatch is a new artifact class: the codebase
map. Not a documentation site, not an IDE index, not a vector store — a structured, portable,
machine-readable graph that an agent can load in seconds, query in milliseconds, and use to
plan precise, complete, safe code changes before touching a single source file.

The case for CBMF rests on three claims, each substantiated in the preceding sections:

**1. The problem is real and quantifiable.** §1 established that source-reading approaches
scale quadratically with task complexity. On a 50k-LOC TypeScript monorepo, a cross-package
interface change consumed ~82,000 tokens of pre-write discovery under the source-reading
model. Under CBMF, the same discovery required ~1,500 tokens — and was more complete.
The difference is not a rounding error; it is the difference between viable and unviable
at commercial scale.

**2. No existing system fills the gap.** §2 surveyed eight prior systems across four decades.
Each was correctly designed for its era and use case. ctags is for editor navigation. LSP is
for interactive IDE intelligence. LSIF is for static code hosting. Kythe is for Google-scale
infrastructure. None produces a portable, compact, graph-structured artifact with agent-
semantics (summaries, signatures, call graphs, path addressing) in a single file an agent can
load cold. The gap is real, documented, and addressable.

**3. The design is principled and implementable.** §3–§8 specify CBMF with enough precision
that a generator can be built today. The five design principles provide a decision procedure
for every ambiguous design choice. The four-stage generator pipeline maps onto existing tools
(tree-sitter, mypy, TypeScript compiler API) that language tooling teams already use. The
CBMF server API is six endpoints. The SQLite schema is twenty lines. This is not a research
proposal — it is an engineering specification.

### What We Are Asking For

CBMF v0.1 is a Request for Comment. We are asking for three things from the community:

**From language tooling teams:** Build generators. The reference generator `cbmf-python` is
the starting point; generators for Go, TypeScript, Rust, and Java are the immediate priority.
Each generator should run the conformance test suite and report results. Feedback on the path
construction rules, the type expression format, and the edge resolution algorithm is especially
valuable at this stage.

**From AI agent teams:** Build against the CBMF server API. The three-phase Orient/Navigate/Act
cycle (§6) is a proposed architecture, not a decree — agent teams will discover what works and
what does not in practice. Measurement of actual context reduction ratios, changes in task
completion rates, and failure mode characterization will inform v0.2.

**From the broader community:** Challenge the design. The five principles in §3 are explicit so
they can be argued with. If there is a design choice in §4–§5 that fails a principle without
justification, or a principle that should be replaced with a better one, the spec is
stronger for the challenge. The open questions in §9 are genuine — solutions to the dynamic
dispatch problem, the embedding integration question, and the multi-repo federation problem
will determine whether CBMF becomes the foundation for the next generation of AI-assisted
software engineering or a well-intentioned footnote.

The map is drawn. The territory awaits.

---

## Appendix A: Quick Reference

### A.1 Node Kinds

| Kind | Represents | Key additional fields |
|---|---|---|
| `module` | Source file / compilation unit | `file`, `language`, `loc` |
| `class` | Class or struct definition | `type_params`, `is_dataclass` |
| `interface` | Interface, Protocol, Trait, Typeclass | `type_params` |
| `function` | Module-level function | `parameters`, `return_type`, `is_async`, `raises` |
| `method` | Class or interface method | All function fields + `is_static`, `is_property`, `is_constructor`, `is_override` |
| `variable` | Module-level variable or constant | `type`, `is_const`, `value` |

### A.2 Edge Kinds

| Kind | Source → Target | Semantics |
|---|---|---|
| `contains` | module/class/interface → any | Lexical containment (ownership) |
| `imports` | module → module | File-level import/require |
| `calls` | function/method → function/method | Invocation |
| `inherits` | class → class | Extends / subclasses |
| `implements` | class → interface | Fulfills contract |
| `overrides` | method → method | Overrides parent method |
| `references` | function/method/variable → any | Non-call structural usage |

### A.3 Required Fields by Node Kind

| Field | module | class | interface | function | method | variable |
|---|---|---|---|---|---|---|
| `id` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `kind` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `path` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `name` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `summary` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `line_range` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `visibility` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `is_abstract` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `file` | ✓ | — | — | — | — | — |
| `language` | ✓ | — | — | — | — | — |
| `parameters` | — | — | — | ✓ | ✓ | — |
| `return_type` | — | — | — | ✓ | ✓ | — |
| `is_async` | — | — | — | ✓ | ✓ | — |
| `is_generator` | — | — | — | ✓ | ✓ | — |
| `is_static` | — | — | — | — | ✓ | — |
| `is_property` | — | — | — | — | ✓ | — |
| `is_constructor` | — | — | — | — | ✓ | — |
| `type` | — | — | — | — | — | ✓ |
| `is_const` | — | — | — | — | — | ✓ |

### A.4 Path Construction Quick Reference

```
file path → module path:
  src/services/auth.py  →  services.auth
  src/models/__init__.py → models

class:   {module_path}.{ClassName}
method:  {class_path}.{method_name}
function:{module_path}.{function_name}
variable:{module_path}.{VARIABLE_NAME}
overload:{base_path}[overload:N]       (N = 0-indexed source order)
lambda:  {parent_path}.<lambda:LINE>
```

---

## Appendix B: CBMF vs. Prior Art

| Requirement | ctags | LSP | LSIF | tree-sitter | Kythe | Aider repo-map | **CBMF v0.1** |
|---|---|---|---|---|---|---|---|
| Portable file artifact | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | **✓** |
| Language-agnostic | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **✓** |
| Typed signatures | ✗ | ✓† | ~‡ | ✗ | ✓ | ✗ | **✓** |
| Docstring summaries | ✗ | ✓† | ~‡ | ✗ | ✓ | ~ | **✓** |
| Call graph edges | ✗ | ✓† | ✗ | ✗ | ✓ | ✗ | **✓** |
| Import/dep edges | ✗ | ✓† | ✗ | ✗ | ✓ | ✗ | **✓** |
| Inheritance edges | ✗ | ✓† | ~ | ✗ | ✓ | ✗ | **✓** |
| Path addressing | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | **✓** |
| Agent-scale compact | ✓ | N/A | ✗ | N/A | ✗ | ✓ | **✓** |
| Normative schema | ~ | ✓ | ✓ | N/A | ✓ | ✗ | **✓** |
| Offline / no server | ✓ | ✗ | ✓ | ✓ | ✗ | ✓ | **✓** |
| Graph-query ready | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | **✓** |

†Via live language server process only — not portable as a static artifact  
‡As rendered Markdown strings in hover text, not structured records

---

## Appendix C: Normative References

The following documents and standards are referenced normatively in this specification.
Implementors MUST be familiar with their relevant sections.

1. **RFC 2119** — Bradner, S. "Key words for use in RFCs to Indicate Requirement Levels."
   IETF, March 1997. https://datatracker.ietf.org/doc/html/rfc2119

2. **RFC 8259** — Bray, T. "The JavaScript Object Notation (JSON) Data Interchange Format."
   IETF, December 2017. https://datatracker.ietf.org/doc/html/rfc8259

3. **JSON Schema Draft 2020-12** — Wright, A., Andrews, H., Hutton, B. et al.
   https://json-schema.org/draft/2020-12/schema

4. **ISO/IEC 9075** — SQL standard (for SQLite conformance in CBMF storage format).

5. **UUIDv5 (RFC 4122)** — Leach, P., Mealling, M., Salz, R. "A Universally Unique
   IDentifier (UUID) URN Namespace." IETF, July 2005.
   https://datatracker.ietf.org/doc/html/rfc4122

6. **tree-sitter** — Brunsfeld, M. et al. https://tree-sitter.github.io/tree-sitter/

7. **Language Server Protocol Specification 3.17** — Microsoft.
   https://microsoft.github.io/language-server-protocol/specifications/lsp/3.17/specification/

8. **LSIF Specification** — Microsoft.
   https://microsoft.github.io/language-server-protocol/specifications/lsif/0.6.0/specification/

9. **Kythe Schema** — Google. https://kythe.io/docs/schema/

10. **Liu, N. F. et al.** "Lost in the Middle: How Language Models Use Long Contexts."
    arXiv:2307.03172, 2023.

---

*End of CBMF Specification v0.1.0*  
*CBMF Working Group — https://github.com/cbmf/spec*

