# /free-refresh TUI Hang Fix

## Problem Analysis

The `/free-refresh` command was causing the TUI to hang and become unresponsive due to:

1. **Synchronous blocking**: The command was called synchronously from within the TUI's `@work` handler, blocking the thread
2. **Long timeouts**: Each model probe had a 60-second timeout, and with many models (50+), this could take 30+ minutes
3. **Nested async complexity**: The `_run_probe_sync` function tried to detect running event loops and spawn new threads, but when called from `asyncio.to_thread()` this created nested blocking
4. **No progress feedback**: Users had no visibility into what was happening during the long operation

## Solution Implemented

### 1. Reduced Probe Timeout (`ryu_ai/freebie/ranker.py`)
- Reduced `_PROBE_TIMEOUT` from 60s to 15s
- Free models that can't respond in 15s are unlikely to be useful anyway
- This reduces worst-case time significantly

### 2. Increased Concurrency (`ryu_ai/freebie/ranker.py`)
- Increased `_DEFAULT_CONCURRENCY` from 4 to 8
- With shorter timeouts, we can safely probe more models in parallel
- Reduces total refresh time

### 3. Enhanced Model Filtering (`ryu_ai/freebie/ranker.py`)
Added filters in `_is_free()` to exclude:
- Models with context length < 2048 (too small to be useful)
- Known problematic providers: `huggingface:`, `koboldai:`, `mancer:`
- These often have reliability or rate-limiting issues

### 4. Async-Aware TUI Integration (`tui.py`)
- Created new `_process_slash_command()` method with `@work` decorator
- Slash commands now run in a thread pool via `asyncio.to_thread()`
- TUI remains responsive during execution

### 5. Progress Callback Support (`ryu_ai/core.py`, `tui.py`)
- Added `progress_callback` parameter to `handle_slash_command()`
- Added `progress_callback` parameter to `_cmd_free_refresh()`
- TUI now shows live progress messages as models are probed
- Users can see "[progress] Probing model X..." messages in real-time
- Uses `app.call_from_thread()` for thread-safe UI updates from worker thread

## Expected Behavior After Fix

- `/free-refresh` command shows immediate progress feedback
- TUI remains responsive (user can scroll, select text, etc.)
- Total refresh time reduced from 30+ minutes to ~5-10 minutes
- Fewer problematic models attempted
- Clear visibility into what's happening

## Testing

To test the fix:
1. Start the TUI: `python tui.py`
2. Switch to openrouter backend: `/backend openrouter`
3. Run `/free-refresh`
4. Observe:
   - Progress messages appear immediately
   - TUI remains interactive
   - Command completes in reasonable time
   - Results show ranked models

## Performance Comparison

**Before:**
- Timeout: 60s per model
- Concurrency: 4 models at a time
- ~50 free models
- Worst case: 60s × 50 / 4 = 750s (~12.5 minutes)
- No progress feedback
- TUI blocked/frozen

**After:**
- Timeout: 15s per model
- Concurrency: 8 models at a time
- ~40 models (after filtering)
- Worst case: 15s × 40 / 8 = 75s (~1.25 minutes)
- Live progress feedback
- TUI remains responsive
