# LSP integration (task `9`): decision memo

Written at v495 (2026-11-30). This is the "written justification against the 20-4 rule" that task `9`'s DoD
asks for before any implementation. Nothing here has been built.

**Verdict: KILL. On this codebase an LSP `find_references` would give an incomplete answer exactly where
the cross-file links live (string-keyed tool dispatch, duck-typed backends). No measured failure exists
that it would fix, and it costs a ~5 MB dependency. Confirming measurement if it is ever reopened:
reference-miss rate, i.e. edits followed within 3 turns by a test failure that names an unedited call site
of the symbol just changed.**

## 1. The one capability

The candidate is `find_references`, which confirms the DoD's own pick. The other three are deferred:

- **definitions.** Already shipped as `search_files(mode="symbol")` (`ryu_ai/tools.json:703`, "matches
  Python class/def"). An LSP version would add jump-from-a-use-site, which the model rarely needs because
  it already knows the name.
- **diagnostics.** `lint` (ruff) and `test` already own this, and they sit in the LOSING band (lint 57.7%,
  test 67.5% bypass) because bash composes them. A third diagnostics tool would land in the same band.
- **rename.** This is a write op built on references, so it inherits every reference miss below as a
  silent partial edit. It can only be built after references is proven, never before.

## 2. The 20-4 argument, quantified

The data is `ryu-toolstats`, 2026-11-23..11-30, 6,676 records:

| capability | bypass | why |
|---|---|---|
| read (multi_file_read) | 9.9% | one structured answer the harness already holds |
| search (search_files) | 31.5% | competes with `grep -rn`, which composes |
| list / lint / test | 52-67.5% | bash pipelines win |

The hopeful framing is that LSP is read-class, so ~10%. **That framing is wrong.** The bash substitute for
`find_references` is `grep -rn name`, not `cat`. The tool competes in the **search** class, and the
honest prior is about 25-35% bypass. It does slightly better than `search_files` only when the model
believes the semantic answer is more correct. Whether it believes that is **unknown until measured**.
Nothing in the week's data predicts it.

The regret signal also argues against a gap: `search_files` → bash-doing-the-same-job happened **9 times
in a week**. The model is not visibly dissatisfied with text search.

## 3. What bash genuinely cannot do, and where the LSP cannot either

These are real cases where `grep -rn` is wrong:

- **Same-named methods across classes.** `send_message` has **29 definitions** across the tree (every
  backend plus test fakes) and 21 `.send_message(` call sites (`grep -rn --include=*.py`). Grep cannot say
  which call reaches which backend.
- **Shadowed and rebound names.** Locals or imports named like a module-level function, and `from x import
  y as z` aliases. Grep finds the text, and the alias is invisible to it.
- **Strings and comments.** A grep for `run` matches 135 `.run(` sites, docstrings and log lines.

The decisive problem is that **in Ryu the important links are exactly the ones static resolution cannot
follow**:

- **Duck-typed dispatch.** `self.api = create_backend(self.config)` (`core.py:2740`) is a factory
  return. jedi or pyright resolves `self.api.send_message` to the declared or inferred type, or gives up.
  It does not return "the 3 backends this config can reach". The headline grep failure above is not fixed.
- **String-keyed tool dispatch.** Tool handlers are bound by name: `"fetch_result": self._exec_fetch_result`
  (`tools.py:308`), schemas in `tools.json`, sets in `toolsets.py`, permissions and summaries keyed by the
  same strings (`tools.py:531`). The project rule "a tool change touches all of them" is a list of
  references **only grep finds**. An LSP `find_references("_exec_fetch_result")` returns 1 hit and looks
  complete. That is worse than grep.
- **Config keys via `getattr`.** For example, `getattr(self.config, "data_root", ...)` (`tools.py:2693`).
  This is invisible to static references.

What remains after the cases where LSP also fails is "grep, minus false positives from strings and
same-named methods in *statically typed* call sites". That reduces to **grep but tidier**, which is the
DoD's own kill criterion.

## 4. Cost, named

Nothing exists today: `jedi`, `pyright`, `pylsp` and `basedpyright` are not installed and not referenced in
the tree. There are three options:

| option | install | startup | no-server behaviour |
|---|---|---|---|
| `jedi` as a core dependency | wheel 4.9 MB (`pip download jedi`, 0.20.1) + `parso` | in-process; first references call parses every file in scope, seconds on `core.py`/`tools.py`/`tui.py` (>5k lines each) | Python only |
| subprocess to user-installed LSP (pyright/pylsp) | 0 for us; Node + ~50 MB for pyright on the user side | server spawn + index per session, seconds-to-tens | absent on this machine today |
| bundled server | largest; per-language | same | n/a |

The only defensible build is jedi, Python only. When the language has no backend, or the server is absent,
the tool must return an explicit `unsupported`/`unavailable` error naming the language. It must **never**
fall back to grep. A silent fallback presents text matches as semantic ones, and that is worse than no
tool.

## 5. Structured return

Task `9`'s DoD says "return a ToolResult". **That type does not exist.** Task `21` shipped `ControlResult(str)`
(`core.py:229`) for loop-control signals, not a structured-result dataclass (`search_files "ToolResult"`
over `ryu_ai/` and `tests/`: 0 hits). A build would need a new type. Sketch:

```
References:
  symbol: str                 # as resolved, e.g. "ryu_ai.tools.ToolExecutor.persist_result"
  definition: Loc | None      # path, line, col
  refs: list[Loc + kind]      # kind: call | import | attribute | assignment
  resolver: str               # "jedi 0.20.1"
  complete: bool              # False whenever dynamic dispatch / getattr / string keys were seen
  unresolved: list[Loc]       # textual hits the resolver could not bind (shown, not hidden)
```

`complete` and `unresolved` are mandatory. Without them, section 3's failure turns into silent wrong answers.
With them, the tool is mostly reporting "see also grep". This is the same conclusion reached from the
other side.

## 6. Verdict

`KILL`. Building `find_references` buys a 5 MB dependency for an answer that is incomplete on this
codebase's main reference pattern, with no measured problem behind it.

If reopened, the confirming measurement is the **reference-miss rate**: across `.ryu/trace/` sessions,
count edits of a def/attribute followed within 3 turns by a test failure that names an unedited call site
of that symbol. Build only if that rate is material. As a stated bar: at least 1 in 20 multi-file edits.
Success would then be that rate falling after the tool ships, not the tool's own bypass rate.

## 7. What would change the verdict

- **The reference-miss survey above comes back material.** That would mean the model breaks callers it did
  not find, which is evidence that the tool fixes a real failure.
- **Most edits turn out to be cross-file renames of statically typed symbols** (ordinary functions and
  classes rather than duck-typed methods or string-keyed tools). jedi would then be complete where it
  matters.
- **Ryu is mostly driven on statically typed codebases** (TS/Rust/Go via a user-installed server), where
  references are complete and grep's false-positive rate is higher. The per-language subprocess option
  becomes the build. It is not justified by work on this repo.
- **A worktree/rename workflow (task `7`) makes multi-agent renames common**, so a missed reference becomes a
  merge conflict rather than a local test failure.
