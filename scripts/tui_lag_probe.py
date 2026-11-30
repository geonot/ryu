"""Time every periodic UI callback on a real RyuTUI with N open projects."""

import asyncio
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
home = tmp / "home"
(home / ".ryu").mkdir(parents=True)
(home / ".ryu" / "config.yml").write_text(
    "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\nproject_name: orch\n"
)
work = tmp / "work"
work.mkdir()
os.chdir(work)
os.environ["HOME"] = str(home)
os.environ["RYU_WORKSPACE"] = str(tmp / "ws")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tui  # noqa: E402
from ryu_ai import projects  # noqa: E402
from ryu_ai.tasks import TaskManager  # noqa: E402

projects._root = lambda: home / ".ryu"
tui._SETTINGS_PATH = home / ".ryu" / "tui_settings.json"

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
MSGS = int(sys.argv[2]) if len(sys.argv) > 2 else 400


def bulk(i):
    out = []
    for j in range(MSGS):
        out.append({"role": "user", "content": f"msg {j} " + "lorem ipsum " * 40})
        out.append({"role": "assistant", "content": [{"type": "text", "text": "reply " * 80}]})
    return out


async def main():
    app = tui.RyuTUI()
    async with app.run_test(size=(200, 60)) as pilot:
        await pilot.pause()
        for i in range(N):
            root = tmp / "ws" / f"p{i}"
            root.mkdir(parents=True)
            for k in range(40):
                (root / f"f{k}.py").write_text("x=1\n")
            tm = TaskManager(root)
            for t in range(30):
                tm.write_task_file(str(t + 1), f"task {t}", "desc " * 50, atomic=True)
            app.ryu.open_project(str(root)) if hasattr(app.ryu, "open_project") else None
            sess = app.ryu._session_for_root(root)
            if sess is not None:
                sess.messages.extend(bulk(i))
                sess.scrollback = [
                    {"kind": "message", "role": "assistant" if j % 2 else "user", "content": ("line of text " * 12 + "\n") * 20}
                    for j in range(MSGS)
                ]
        app.ryu.messages.extend(bulk(-1))
        await pilot.pause()
        ids = [s.id for s in app.ryu.sessions._sessions.values()] if hasattr(app.ryu.sessions, "_sessions") else []
        if os.environ.get("PROFILE"):
            import cProfile
            import pstats

            prof = cProfile.Profile()
            for k in range(4):
                await asyncio.sleep(2)
                prof.enable()
                app._switch_session(ids[k % len(ids)])
                prof.disable()
            pstats.Stats(prof).sort_stats("cumulative").print_stats(35)
            return
        if os.environ.get("SPLIT"):
            pane = app.query_one("#conversation", tui.ConversationPane)
            recs = list(app.ryu.sessions._sessions[ids[1]].scrollback)[-app._REBUILD_EAGER:]
            empty, built, cls, loaded, mounted = [], [], [], [], []
            for _ in range(5):
                t0 = time.perf_counter()
                blocks = [tui.MessageBlock("", "user") for _ in recs]
                t1 = time.perf_counter()
                for b in blocks:
                    b.remove_class("user")
                t2 = time.perf_counter()
                for b, r in zip(blocks, recs, strict=True):
                    b.add_class(r["role"])
                t3 = time.perf_counter()
                for b, r in zip(blocks, recs, strict=True):
                    b.load_text(r["content"])
                t4 = time.perf_counter()
                pane.remove_children()
                pane.mount(*blocks)
                t5 = time.perf_counter()
                await pilot.pause()
                built.append((t1 - t0) * 1000)
                cls.append((t3 - t2) * 1000)
                loaded.append((t4 - t3) * 1000)
                mounted.append((t5 - t4) * 1000)
                t6 = time.perf_counter()
                for b, r in zip(blocks, recs, strict=True):
                    b.load_text(r["content"])
                empty.append((time.perf_counter() - t6) * 1000)
            m = statistics.median
            print(f"split per {len(recs)} MessageBlocks (median of 5):")
            print(f"  (a) construct empty      {m(built):7.1f}ms")
            print(f"  (b) add_class pre-mount  {m(cls):7.1f}ms")
            print(f"  (b) mount (register+CSS) {m(mounted):7.1f}ms")
            print(f"  (c) load_text unmounted  {m(loaded):7.1f}ms")
            print(f"  (c) load_text mounted    {m(empty):7.1f}ms")
            return
        if os.environ.get("SLOW"):
            import logging

            loop = asyncio.get_running_loop()
            loop.set_debug(True)
            loop.slow_callback_duration = 0.1
            logging.basicConfig(level=logging.WARNING)
        import gc

        gc_log = []
        gc_t = [0.0]

        def gc_hook(phase, info):
            if phase == "start":
                gc_t[0] = time.perf_counter()
            else:
                gc_log.append((info["generation"], (time.perf_counter() - gc_t[0]) * 1000, info["collected"]))

        async def switch_pass():
            lags = []
            stop = False

            async def monitor():
                while not stop:
                    t = time.perf_counter()
                    await asyncio.sleep(0.005)
                    lags.append((time.perf_counter() - t) * 1000 - 5)

            mon = asyncio.get_running_loop().create_task(monitor())
            sw = []
            for k in range(12):
                if not ids:
                    break
                t0 = time.perf_counter()
                app._switch_session(ids[k % len(ids)])
                mid = time.perf_counter()
                await pilot.pause()
                sw.append(((mid - t0) * 1000, (time.perf_counter() - t0) * 1000))
            await asyncio.sleep(3)
            stop = True
            await mon
            lags.sort()
            sync = sorted(a for a, _ in sw) or [0.0]
            total = sorted(b for _, b in sw) or [0.0]
            return {
                "lag_p50": statistics.median(lags), "lag_p95": lags[int(len(lags) * 0.95)], "lag_max": lags[-1],
                "n": len(lags), "sync_p50": statistics.median(sync), "sync_max": sync[-1],
                "total_p50": statistics.median(total), "total_max": total[-1],
            }

        async def cold_pass():
            """Switch with every session's token memo cleared: the first look at a session."""
            sessions = list(app.ryu.sessions._sessions.values())
            count = app.ryu.api.count_tokens_estimate
            t0 = time.perf_counter()
            for s in sessions:
                count(s.messages)
            tok_ms = (time.perf_counter() - t0) * 1000
            lags, sync = [], []
            stop = False

            async def monitor():
                while not stop:
                    t = time.perf_counter()
                    await asyncio.sleep(0.005)
                    lags.append((time.perf_counter() - t) * 1000 - 5)

            mon = asyncio.get_running_loop().create_task(monitor())
            for k in range(len(ids)):
                await asyncio.sleep(0.6)
                for s in sessions:
                    s._token_memo = None
                t0 = time.perf_counter()
                app._switch_session(ids[(k + 1) % len(ids)])
                sync.append((time.perf_counter() - t0) * 1000)
                await pilot.pause()
            await asyncio.sleep(0.6)
            stop = True
            await mon
            sync.sort()
            lags.sort()
            print(f"cold switch (all {len(sessions)} memos cleared): sync p50={statistics.median(sync):.1f}ms max={sync[-1]:.1f}  "
                  f"lag max={lags[-1]:.1f}  [tokeniser alone, all sessions: {tok_ms:.1f}ms]")

        await cold_pass()
        PASSES = 3
        gc.callbacks.append(gc_hook)
        passes = []
        for p in range(PASSES):
            r = await switch_pass()
            passes.append(r)
            print(f"pass {p + 1}: lag p50={r['lag_p50']:.1f} p95={r['lag_p95']:.1f} max={r['lag_max']:.1f}  "
                  f"sync p50={r['sync_p50']:.1f} max={r['sync_max']:.1f}  layout p50={r['total_p50']:.1f} max={r['total_max']:.1f}")
        gc.callbacks.remove(gc_hook)

        def med(key):
            return statistics.median(r[key] for r in passes)

        print(f"loop lag during switches: p50={med('lag_p50'):.1f}ms p95={med('lag_p95'):.1f} max={med('lag_max'):.1f} n={sum(r['n'] for r in passes)}  (median of {PASSES} passes)")
        print(f"switch sync p50={med('sync_p50'):.1f}ms max={med('sync_max'):.1f}  incl. layout p50={med('total_p50'):.1f}ms max={med('total_max'):.1f}")
        slow_gc = sorted((g for g in gc_log if g[1] >= 20), key=lambda g: -g[1])
        top = ", ".join(f"gen{g}:{d:.0f}ms/{c}obj" for g, d, c in slow_gc[:4])
        print(f"gc during switches: collections={len(gc_log)} >=20ms={len(slow_gc)} worst=[{top}]")
        from ryu_ai.fleet_stats import TOOL

        for i, sid in enumerate(ids):
            for c in range(20):
                app.ryu.fleet_stats.record_call(sid, label=f"p{i}", cost=0.01 * (i + 1), input_tokens=2000, cache_read=40000, duration_s=5 + c)
        if ids:
            app.ryu.fleet_stats.set_phase(ids[0], TOOL, "bash")
        cost_panel = app.query_one("#cost-panel", tui.CostPanel)
        cost = []
        for _ in range(15):
            app.ryu.fleet_stats.record_call(ids[0] if ids else "0", cost=0.001)
            t0 = time.perf_counter()
            cost_panel.refresh_stats()
            cost.append((time.perf_counter() - t0) * 1000)
            await pilot.pause()
        cost.sort()
        print(f"{'CostPanel.refresh':22s} p50={statistics.median(cost):7.2f}ms  max={cost[-1]:7.2f}ms  (dirty every call)")
        names = ["_tick_header", "_refresh_panels", "_check_watches", "_check_jobs",
                 "_reload_file_tree", "_update_status", "_persist_scrollback"]
        print(f"projects={N} msgs/session={MSGS*2} sessions={len(app.ryu.sessions.snapshot(lambda m: 0))}")
        for name in names:
            fn = getattr(app, name)
            if name == "_persist_scrollback":
                app.ryu.messages.append({"role": "user", "content": "x"})
                fn = lambda: app._persist_scrollback(background=True)  # noqa: E731
            samples = []
            for _ in range(15):
                t0 = time.perf_counter()
                fn()
                samples.append((time.perf_counter() - t0) * 1000)
                await pilot.pause()
            samples.sort()
            print(f"{name:22s} p50={statistics.median(samples):7.2f}ms  max={samples[-1]:7.2f}ms  first={samples[0]:7.2f}")


asyncio.run(main())
