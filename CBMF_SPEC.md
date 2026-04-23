# Codebase Map Format (CBMF)
### A Structured, Language-Agnostic Standard for AI-Navigable Codebase Representation

**Status:** Draft  
**Version:** 0.1.0  
**Authors:** CBMF Working Group  

---

## Table of Contents

1. [Motivation & Problem Statement](#1-motivation--problem-statement)
2. Prior Art Survey *(forthcoming)*
3. Core Design Principles *(forthcoming)*
4. Format Specification *(forthcoming)*
5. Path Addressing System *(forthcoming)*
6. The Agentic Operation Model *(forthcoming)*
7. Worked Examples *(forthcoming)*
8. Tooling & Implementation Guide *(forthcoming)*
9. Open Questions & Future Work *(forthcoming)*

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

*Section 2: Prior Art Survey →*

---
