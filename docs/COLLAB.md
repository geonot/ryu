# Collaborative sessions — investigation

Question: two people, two `ryu` terminals, one shared session. Do we need hole
punching? How do we traverse NAT?

Short answer: **no, and asking for hole punching is the wrong frame.** Ryu is a
single-writer application. The blocker is concurrent mutation of one message
list, not reachability. Once you accept one owner, the transport you need is a
reliable ordered channel *to that owner* — and for the stated goal ("same
session through different ryu terminals") that channel is a Unix socket on the
same machine, which has no NAT at all.

Evidence for each claim below, measured 2026-11-17 on this host.

---

## 1. What the network actually looks like

| property | measured | source |
|---|---|---|
| local address | `172.20.20.20` | `socket.getsockname()` after `connect(8.8.8.8:80)` |
| public address | `67.161.100.52` | STUN binding response |
| NAT present | yes | local != mapped |
| NAT mapping | **endpoint-independent** | one socket → one mapping across 4 servers |
| LAN UDP broadcast | works | `255.255.255.255` heard by sibling socket |
| UPnP / NAT-PMP | **no gateway replied** | SSDP M-SEARCH, 2s, no response |
| stdlib TCP + JSON framing | works | 4-byte length prefix roundtrip |

Two of my own probes were buggy and produced the wrong answer first, which is
worth recording because the failure mode is subtle:

1. Querying STUN from a *fresh socket per server* shows a different mapping each
   time and looks like symmetric NAT. It isn't — different local ports
   legitimately get different mappings. You must reuse one socket.
2. The STUN attribute walk loop must bound at `20 + length`, not `8 + length`.
   With the wrong bound the fixed attributes in the header are skipped and
   Google/Cloudflare responses "parse" as having no `XOR-MAPPED-ADDRESS`, which
   reads as "no NAT data" rather than a parsing bug.

With both fixed, four independent STUN servers (Google, Cloudflare, Nextcloud,
sipgate) return the *same* public mapping for one socket: endpoint-independent,
i.e. full-cone. On this network a single mapped endpoint is reusable by any
peer, so even plain hole punching would be easy here.

**But that is a property of one network, not of NAT.** Symmetric NAT and CGNAT
are common on mobile and carrier links, and would need simultaneous punches at
exact peer endpoints plus a relay fallback. A design that only works because
this host happens to be full-cone is not a design.

---

## 2. Why hole punching is the wrong question

Hole punching buys a *peer-to-peer transport*. A collaborative session does not
want peer-to-peer *state* — it wants one authoritative transcript that both
people see identically. That reframes the problem from "connect two peers" to
"connect N clients to one owner", and the second problem is strictly easier:
every client makes one **outbound** connection, which crosses every NAT in
existence including symmetric and CGNAT, with no STUN, no punches, no relay
protocol, and no TURN server to operate.

Concretely: an outbound TCP/WebSocket connection from guest to owner (or to a
relay) is not blocked by the NAT that a listener would be. UDP hole punching is
only needed when *neither* side can accept inbound connections **and** you
refuse a relay. We accept a relay trivially by making the owner the relay.

So: no STUN, no UDP, no hole punching, no TURN. If two people are behind
hostile NATs and neither will run a tunnel, the answer is still not hole
punching — it is "run the owner somewhere reachable" or "use `ssh -R`", both of
which are simpler and more debuggable than a traversal stack.

---

## 3. The real blocker: Ryu is single-writer

`Ryu` delegates `messages`, `context_mgr`, `system_mode` and `_undo_history` to
the active `Session` (`core.py:390-420`). Every turn is a read-modify-write of
that one list, and the TUI serialises turns per instance with
`@work(exclusive=True)` (`tui.py:5530`, `tui.py:5356`). That is correct for one
human and unsafe for two processes.

Measured failure modes:

**Last-write-wins on the transcript.** Two writers doing
`snapshot = list(messages); snapshot.append(turn); messages = snapshot`
kept 300 of 600 turns. Appending with `list.append` under the GIL loses
nothing, but the real loop is a read-modify-write across an await, so it is
exactly the lossy pattern.

**Interleaved peer input destroys history.** This one is not theoretical —
`sanitize_tool_pairs` deletes it:

```
control  (well-formed tool exchange)          in=4 out=4  preserved=True
steering appended to the tool_results turn    in=3 out=3  preserved=True
peer text as its OWN user turn, wedged
  between tool_use and tool_result            in=4 out=1  preserved=False
```

The third case is what "two people typing in one chat" naturally produces, and
`sanitize_tool_pairs` (`context.py:713`) correctly drops the orphaned
`tool_use` turn *and the peer's message with it*. History silently diverges
between the two clients. The fix already exists: guest text must go in as a
text block appended to the `tool_results` turn (the steering queue path,
`tui.py:5781-5786`), never as its own user message.

**No cross-process locking anywhere.** `grep -rn "fcntl\|flock\|filelock\|LOCK_EX"`
over `ryu_ai/` and `tui.py` returns nothing. So two ryu processes already in
one repo race each other today:

- `.ryu/memory.json` is written with `Path.write_text` (`memory.py:242`) —
  non-atomic; a concurrent read can see a truncated file and the store silently
  resets.
- `.ryu/conversations/` payloads are atomic (`tmp.write_text` + `.replace()`,
  `conversations.py:445`), but `_write_index` is a read-modify-write and will
  drop entries.
- `audit.log` appends under a per-process `threading.Lock` (`tools.py:483`),
  which does nothing between processes, and log rotation can race.

This matters beyond collaboration: **two ryu terminals in one project directory
already corrupt each other's memory store.** That is a bug worth fixing on its
own, and a file lock (plus `os.replace` for memory) is the whole fix.

---

## 4. Recommended shape: one owner, N guests

The model, borrowed from `tmux attach`: one process owns the session and is the
only process that calls the model API; guests attach, receive an append-only
record stream, and send input events. Verified end-to-end with a throwaway
prototype:

```
socket mode: 0o600
alice saw: ['[alice] hello from alice', 'reply to alice#1', '[bob] hello from bob']
bob   saw: ['[alice] hello from alice', 'reply to alice#1', '[bob] hello from bob']
owner messages (single transcript): 2 turns
owner model round-trips: 2   (1 per input => no double-billing)
owner scrollback records: 4
both clients converged on identical transcript: True
each client saw the OTHER's input: True
late joiner backlog replayed: 4 records
```

Four properties fall out for free, all of which the alternative (two peer
processes merging state) would have to invent:

- **Convergence.** Guests see the same bytes in the same order because there is
  one log. No merge, no vector clocks, no conflict UI.
- **One identity, one bill.** Only the owner holds API credentials, so two
  people cannot double-spend on one conversation and no key is ever sent to a
  guest.
- **Late join works.** Replay the record log — `_rebuild_conversation`
  (`tui.py:5236`) already replays exactly this record shape from
  `Session.scrollback`.
- **Context discipline stays local.** `auto_evict` and `_sanitize_tool_pairs`
  run on the owner only. Guests never hold a message list, so they cannot
  corrupt pairing. This is the invariant that makes the whole thing safe.

### What the transport should be, in order

1. **Same machine (the stated goal).** Unix domain socket at
   `${XDG_RUNTIME_DIR:-~/.ryu}/ryu/<session-id>.sock`, mode `0700` dir /
   `0600` socket. No NAT, no TLS, no tokens, no crypto to get wrong. Peer
   identity comes from `SO_PEERCRED` (`/proc`-free, unforgeable, per-process).
   Two terminals, `ryu --attach <id>`. This alone satisfies "2 users in the same
   session through different ryu terminals" when they share a host.
2. **Different machines, someone has a shell.** Owner keeps listening on
   `127.0.0.1`; guests use `ssh -L`. Nothing new to build, authenticated by
   SSH, and it traverses every NAT by construction.
3. **Hosted, no shell.** Owner and guests both dial **outbound** to a relay over
   `wss://` (`websockets` 17.0.1 is already installed but not a declared
   dependency — it would have to be added). Session keyed by an unguessable id;
   owner authenticates with a secret, guests with an invite token. Still no
   STUN and no punching.
4. **Never.** UDP hole punching for session transport. It solves a reachability
   problem we do not have, and it degrades worst on exactly the networks
   (CGNAT, symmetric) where a relay would have just worked.

`textual` 8.2.8 does ship a `web_driver`, and `WebDriver` holds a single
`self._app` — so upstream's answer is the same shape: one app, many client
connections. It is not `N terminals each with its own app`, and it is not
exported as a `textual serve` console script in this install.

---

## 5. Design questions that are bigger than transport

These are the ones that will actually decide whether the feature is good, and
none of them are networking:

- **Attribution.** A shared transcript needs to show who said what. Cheapest
  that works: keep `role: "user"` and prefix the content (`[alice] …`), which
  needs no new role class and survives scrollback persistence unchanged. A
  distinct role class would require touching `MessageBlock.add_class`, the
  scrollback schema and every replay site.
- **Authority.** A guest must not be able to approve a gated `exec`. The
  approver is a per-process callable (`tui.py:5833`), so a guest's request
  should either be denied outright or escalated to the *owner's* terminal with
  the requesting name attached. Never auto-approve on a guest's behalf.
- **Whose `get_user_input`?** A tool that blocks for input mid-turn
  (`tui.py:5673`) has no single correct recipient once two people are attached.
  Either route it to the owner (simple, predictable) or broadcast and take the
  first answer, attributed.
- **Interrupt semantics.** `_steering_queue` is per-TUI-instance and only
  consumed during a tool loop (`tui.py:5781`). A guest message arriving mid-turn
  must land in the *owner's* queue; a guest message arriving when idle must go
  through the same path as a local submit.
- **Read-only guests.** `permissions.MODES` already gives `plan` (read-only).
  A guest mode that cannot write or exec is nearly free to express as a
  capability cap on the connection, and is the right default for "watch me
  work".
- **Context eviction ownership.** Only the owner may run `auto_evict` or
  `_sanitize_tool_pairs`. State it as an invariant, assert it in review.

---

## 6. Suggested phasing

| phase | scope | new deps | NAT |
|---|---|---|---|
| 0 | Fix the existing cross-process races: `fcntl` lock on `.ryu`, `os.replace` for `memory.json` | none | n/a |
| 1 | `ShareServer` on a Unix socket + `ryu --attach`; owner-only turns; steering-path injection; attribution | none | none |
| 2 | Guest capability cap (read-only default) + owner-escalated approvals | none | none |
| 3 | Outbound relay for cross-machine (`wss://`) | `websockets` | crossed by design |

Phase 0 is worth doing regardless — it is a live data-loss bug.

Slash surface fits the existing table-driven registry (`commands.py:80`): one
`Command(name="share", ...)` with `start|join|status|stop|kick`, handler
`_cmd_share` on `Ryu`, and a `share` field on `Session`. No second session type;
sharing is an attribute of a session that already exists.

---

## Reproducing

The probes were throwaway files under `/tmp`, not committed. To re-verify the
two claims that matter:

```python
# 1. NAT mapping behaviour -- MUST reuse one socket, MUST bound the
#    attribute walk at 20+length.
# 2. history corruption by interleaved peer input:
from ryu_ai.context import ContextManager
base = [{"role": "user", "content": [{"type": "text", "text": "go"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_A",
                                           "name": "bash", "input": {}}]}]
peer_as_turn = base + [
    {"role": "user", "content": [{"type": "text", "text": "[bob] wait"}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_A",
                                  "content": "ok"}]}]
assert len(ContextManager._sanitize_tool_pairs(peer_as_turn)) == 1  # peer's text is gone
```
