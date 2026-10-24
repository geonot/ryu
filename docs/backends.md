# Backend architecture

Status: **implemented** (v330). All six migration steps below are done; the
"Deletes once dialects exist" notes describe what was actually removed.

## 1. The supported set

Five backends, two dialects.

| backend | dialect | base_url | auth | optional feature |
|---|---|---|---|---|
| `openai` | openai | `https://api.openai.com/v1` | bearer | — |
| `google` | openai | `https://generativelanguage.googleapis.com/v1beta/openai/` | bearer | — |
| `openrouter` | openai | `https://openrouter.ai/api/v1` | bearer | model catalog, `routing` |
| `venice` | openai | `https://api.venice.ai/api/v1` | bearer | traits |
| `anthropic` | anthropic | `https://api.anthropic.com` | `x-api-key` **or** OAuth | — |

Four of five speak the OpenAI dialect; one of those (`google`) is *already*
pointed at an OpenAI-compatible path today. **After Bedrock is removed there is
exactly one non-OpenAI wire format in the system.**

## 2. Primitives

```python
# data — five rows, no behaviour
Profile(
    name="openrouter",
    base_url="https://openrouter.ai/api/v1",
    env_var="OPENROUTER_API_KEY",
    dialect="openai",
    features=("catalog", "routing"),
)

# pure functions — no I/O, no retries, table-testable
# ryu_ai/dialects/openai.py    encode(req) -> dict ; decode(raw) -> Response
# ryu_ai/dialects/anthropic.py encode(req) -> dict ; decode(raw) -> Response

# two classes
class OpenAIBackend(Backend):     def __init__(self, config, profile): ...
class AnthropicBackend(Backend):  def __init__(self, config, profile, auth): ...

# one transport, one policy
class Transport:  def post(self, payload, headers) -> dict      # single attempt
class Policy:     def run(self, fn, credentials) -> dict        # retry/backoff
```

`Dialect` is a **module of functions, not an ABC.** The repo is the argument:
`_to_openai_messages`, `_to_openai_tools`, `_to_gemini_messages`,
`_to_gemini_tools` each appear exactly once — definition only, **zero call
sites**. Someone tried the object shape, nobody used it, and free functions won.
With a 1:1 dialect↔class mapping an ABC earns nothing.

### Why `send_message` lives on `Backend`, not `Dialect`

A `Dialect.send_message` must serve four vendors that differ in retry
semantics, credential refresh, and routing. That is `if self.vendor is google:
...` inside the codec — precisely the `if self.provider.tools else []`
pathology we are deleting. The split that holds:

```python
class Backend:
    def send_message(self, req: Request) -> Response:
        payload = self.dialect.encode(req)                    # top half
        raw = self.policy.run(                                # bottom half
            lambda: self.transport.post(payload, self.headers()),
            self.credentials,
        )
        return self.dialect.decode(raw, req.model)
```

Six lines, written **once**, inherited by all five backends. The payoff:
dialects are unit-testable with no network and no API key.

Acceptable variant if dialect must orchestrate: `dialect.send(req, transport,
policy)`. Costs testability, buys the mental model. Template method preferred.

## 3. System prompt placement

The bug being fixed is that the IR committed to Anthropic before a backend was
chosen:

```python
# backends.py:117 — the ABC advertises
system: str | None = None
# core.py — the only real producer sends
augmented_system = self._build_system_blocks()   # list[dict], cache_control baked in
```

A live type lie, repaired downstream by `_system_to_text` (3 call sites, cache
markers silently dropped), with the volatile tail smuggled as a synthetic
message tagged `_ryu_status` and hidden again by `strip_internal_keys`, while
`_with_message_cache_breakpoint` did `idx = -2` arithmetic to compensate.

**Implemented (step 1):**

```python
# ryu_ai/ir.py
@dataclass(frozen=True)
class SystemPrompt:
    stable: str      # cacheable prefix — byte-identical turn to turn
    volatile: str    # live token count, advisories — changes every turn
```

| dialect | `stable` → | `volatile` → | marker |
|---|---|---|---|
| openai ×4 | `messages[0] = {role:"system", content: …}` | folded into the same string | none (implicit prefix caching) |
| anthropic | `system=[{type:"text", text:stable, cache_control:{type:"ephemeral"}}]` | trailing uncached message, appended by `messages_with_status` | explicit |

The Anthropic placement is not cosmetic. Measured (v294): across **1,219**
recorded `api_calls`, `cache_read` was **0** every time, because a ~1,692-token
volatile tail inside `system` invalidated the prefix on every request —
including the ~7,593-token tools block, the largest cacheable asset. The stable
body alone is ~817 tokens, under Anthropic's 1,024-token minimum, so the
breakpoint only clears once `tools` are inside the cached prefix.

Migration to reality: core now exposes `_system_prompt_ir()` as the single seam.
`_build_system_blocks()` is retained as an **Anthropic-dialect view** of the IR
so nothing breaks while backends still expect blocks.

**Deletes once dialects exist:** `_system_to_text`, `_system_param` (both
overrides), `_build_system_blocks`, `_with_message_cache_breakpoint`,
`_with_tools_cache_breakpoint`, the `_ryu_status` key, `_is_status_message`,
half of `strip_internal_keys`.

## 4. `provider` is deleted, not preserved

`provider` does not survive as a primitive. The 16-row table that justified it
goes with Bedrock; what remains splits by concern:

- **openrouter** → structured `routing: {order: [...], allow_fallbacks: bool,
  only: [...], ignore: [...]}`, per-request, default `None`. Structured because
  routing preference is intrinsically ordered and multi-valued — a scalar
  `str` physically cannot express it.
- **venice** → traits (`default`, `default_code`, `most_uncensored`) are
  server-resolved **model IDs**, not routing. Expose a `traits` map so logs can
  distinguish a trait from a pinned model.
- **anthropic** → `auth: api_key | subscription`. Two credential strategies,
  one backend — not two backends.
- **openai / google** → nothing.

Backend-to-backend failover on transient errors is a *different* concern from
provider routing. `free_auto_failover` (openrouter → ranked free models, then an
optional local floor) and `/ensemble` already cover it; do not overload. Note
`routing:` never leaves the request — OpenRouter picks the upstream; ryu only
states a preference. `free_auto_failover` is ryu-side and only engages once the
primary has failed.

Result: the user-facing surface returns to **backend + model**, plus `auth` on
one backend and `routing` on one backend.

### 4a. `routing` as implemented (v333)

```yaml
# ~/.ryu/config.yml
backend: openrouter
model: anthropic/claude-sonnet-4.5
routing:
  order: [anthropic, google]
  allow_fallbacks: false
```

Three decisions worth recording:

1. **Validated at load, not at request time.** `profiles.normalise_routing()`
   rejects unknown keys and wrong types with a `ValueError` before any request
   is made. A routing typo does not fail on its own — the request succeeds,
   served by whichever upstream the unapplied preference did not exclude, and
   the only symptom is a different vendor on the bill. Silent no-ops in this
   field are not survivable, so they are not permitted.
2. **Emitted as `extra_body={"provider": {...}}`.** The OpenAI SDK types its
   own `create()` signature and drops unknown top-level keys; anything outside
   `extra_body` never reaches the wire.
3. **Gated on the `ROUTING` feature flag, not the profile name.** A config that
   still carries a `routing:` block while switched to `venice` silently drops
   it rather than sending an unknown object to an endpoint that would reject
   it or mis-bill for it. `OpenAIBackend._build_request` checks
   `profile.has(ROUTING)`.

Observability prerequisite, satisfied in v330: `OpenAIDialect.decode()` now
captures the upstream that actually served the request
(`result["serving_provider"]`, from `resp.provider` or
`resp.system_fingerprint`). Without it, a routing policy could not be
debugged after the fact — you could see the preference you sent but not the
choice that was made.

## 5. Hack inventory

| # | hack | evidence |
|---|---|---|
| 1 | `cfg.provider = cfg.bedrock_provider = effective_provider`, falling back to `BEDROCK_DEFAULT_PROVIDER` | `config.py:566-568` — root cause of the `Unknown compat provider 'anthropic'` class of failure |
| 2 | Google is a whole backend for a base_url | ~160 lines; already OpenAI-compatible (`backends.py:637`), already calls `_openai_format_messages` (`:710`) |
| 3 | three separate retry loops | `backends.py:521`, `:838`, `:1593` |
| 4 | dead dialect seam | 4 helpers, **0 call sites** each |
| 5 | `_to_anthropic_response` defined three times, three signatures | `:572`, `:732`, `:1283` |
| 6 | global alias bleed | `backends.py:794` `MODEL_ALIASES["compat"].update(provider.aliases)` — constructing Venice makes `/model uncensored` resolve to a Venice ID on *any* provider |
| 7 | tier alias drift across auth modes | `opus` → `claude-opus-4-8` (api) vs `claude-opus-5` (subscription); `/backend` preserves the alias *name*, so the model silently changes |
| 8 | hand-maintained prices for 16 vendors | `Provider.price_in/out`, while `modelrank.py` measures live; the docstring itself says verify before trusting |
| 9 | `anthropic-aws` | Anthropic API + `anthropic-workspace-id` header. Nothing to do with AWS. Legacy name |
| 10 | openrouter-as-backend | only because it owns a registry (own v323 ruling). Make `CatalogRegistry` a component any backend may have — Venice's `/models` is an unused seam |
| 11 | three repair paths | `/model venice`, `/backend venice`, `/package venice` all exist to undo namespace mistakes |
| 12 | `default_package` steamrolls explicit config | a config with `backend: claude-code, model: claude-sonnet-4-6` ends up at `compat`/`deepseek-v4-1-flash`/`venice` |
| 13 | Google key rotation | `_load_api_keys` reading `~/.gemini/valid.keys`, `_rotate_key`, `MAX_429_RETRIES_PER_KEY`, cross-key 429 loop |

## 6. Migration order

Each step independently shippable. Steps 1–3 are behaviour-preserving.

1. ✅ **`ir.py` + `SystemPrompt`** — fixes the type lie; core routes through
   `_system_prompt_ir()`. `ryu_ai/ir.py`, `tests/test_ir.py`.
2. ✅ **`dialects/openai.py`** absorbing the three free helpers;
   `OpenAIBackend(profile)`. Migrate `google`, `openrouter`, `venice`, `openai`
   onto it. **Delete key rotation here** (`google_api_keys`, `~/.gemini/valid.keys`).
   Google collapses from a class to a row.
3. ✅ **`Policy`** — collapse the three retry loops into one.
4. ✅ **`dialects/anthropic.py`**; `AnthropicBackend(profile, auth)`; fold in
   `claude-code` (auth=subscription) and `anthropic-aws` (auth=api_key +
   workspace header).
5. ✅ **Delete Bedrock** — −481 lines, 127 refs across 14 files, 12 config fields,
   `/route`, the throttle-rotation handler.
6. ✅ **Delete `config.provider`**, the 16-row table, and the redirect paths. Add
   `routing` to openrouter.

## 7. Open questions

- **`claude-code` identity block.** `ClaudeCodeBackend._system_param` prepends a
  mandatory identity block — Anthropic-specific *and* auth-specific. It belongs
  as a `system_prefix` on the subscription credential strategy, not a dialect
  branch, or "anthropic dialect" means two things again.
- **Unifying `count_tokens_estimate`.** Google and OpenRouter override it with
  tuned heuristics. Collapsing to one OpenAI class means they inherit the
  default. Defensible (all are approximations) but a real behaviour change.
- ✅ **OAuth auth-recovery.** `_classify` is now a pure decision and the refresh
  runs in the policy's `on_auth` hook. See §8.
- ✅ **Local escape hatch.** Done as a `base_url:` config field that re-points
  the chosen backend, *not* as the `openai-compat` profile proposed here. A
  curated compat row would have been the only profile whose identity is a
  shape rather than a vendor — a sixth special case wearing a generalisation's
  clothes. See §8.
- **Observability prerequisite.** `_openai_format_response` keeps
  `choices`/`usage`/`cost` and discards *which upstream served the request*.
  A routing policy cannot be debugged if it cannot be observed. Capture the
  serving provider before adding `routing`.

## 8. Post-implementation notes

Measured after the migration:

| | before | after |
|---|---|---|
| `backends.py` | 2,010 lines, 6 backend classes | 871 lines, 2 + 4 legacy aliases |
| compat table | 16 hand-maintained rows | 5 profiles + 14 `LEGACY_ENDPOINTS` rows (connection data only) |
| separate modules | `providers.py` (365 lines) + `modelrank.py` | `modelrank.py` only |
| price source | hand-maintained `Provider.price_in/out`, unverified | measured `RankedModel.price_in/out`, from real responses |
| retry loops | 3, drifted | 1 (`policy.py`) |
| dead dialect helpers | 4 methods, 0 call sites | gone |
| `_to_anthropic_response` | 3 definitions | 1 |
| config fields | `provider`, `geo`, `bedrock_*` (12) | `auth`, `routing` (+ `provider` as a deprecated legacy key) |

Five things the implementation changed relative to the plan:

- **`max_retries` is a retry count, not a total-attempt count.** It was
  `range(max_retries)` with a break at `max_retries - 1`, so `max_retries=1`
  meant *zero* retries and the last entry of the three-step backoff ladder
  (`[2, 5, 15]`) was unreachable — the 15s sleep never ran. The loop is now
  `range(max_retries + 1)`. The same off-by-one mattered for credentials: on
  the final iteration a 401 triggered a refresh-token rotation and then
  re-raised without ever using the new token, invalidating the Claude Code
  CLI's copy for nothing. Recovery is now skipped when no attempt budget
  remains. `tests/test_policy.py` pins both, since the module had no tests
  before this change.


- **`provider` survives as a deprecated config key, not a live field.** It is
  folded into `backend` during `Config.load()` and never consulted afterwards.
  Deleting it outright would have broken every existing `backend: compat` +
  `provider: <vendor>` config on upgrade; folding it costs one block and keeps
  the escape hatch working.
- **The 16 legacy endpoints still resolve**, through `LEGACY_ENDPOINTS` in
  `profiles.py`, and `create_backend()` passes the resolved profile directly
  rather than delegating to `CompatBackend` — the latter would re-derive the
  name from `config.provider`, which is empty when the name came from
  `backend:`, and would silently land on Venice. Deliberately *not* mapped onto
  a different live endpoint: an early version mapped moonshot→venice, which
  would send a Kimi model to Venice's base URL and bill the wrong account.
- **`providers.py` is deleted, and its prices were not migrated anywhere.**
  `modelrank.py` already measures the same figures from OpenRouter's catalogue
  and real `usage.cost`; a second, hand-maintained, unverified price table is
  precisely the drift surface this refactor removes. `/cost rate` and
  `/free cheap` now read `modelrank.cheapest()`, which returns nothing rather
  than `$0.00` for a model it has not measured — the v307 defect where an
  unmeasured model ranked first as "cheap" was a price conflation bug, and the
  replacement API makes that conflation unrepresentable.
- **`_import_anthropic` was kept as a static seam.** Removing it broke the
  ability to test the backend without the optional `anthropic` package.

Known flake (pre-existing, unrelated): `test_tui_process_message.py` is
order-dependent and fails only in full-suite runs.
