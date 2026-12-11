#!/usr/bin/env python3
"""Keep macOS awake with `caffeinate` while monitoring a specific Google Colab tab in Chrome.

Hardened against Chrome background-tab throttling / brief Colab WebSocket reconnects:
- Only triggers completion when EITHER:
  (A) The exact final-model completion marker (`--target-text`) appears in the notebook output, OR
  (B) ALL cells report idle (`running=0, pending=0, shadowBusy=0`) AND total notebook output text
      has remained unchanged for `--stale-minutes` consecutive minutes (default: 25 min, > 3x epoch time).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

DEFAULT_NOTEBOOK_ID = "1yLzCRovV7ivTGuf-lPSpwIlcyJPxqBMF"
DEFAULT_TARGET_TEXT = "glm4_9b_centered_lora Full 5-Fold OOF BAcc"

JS_PROBE = r"""
(() => {
    const runningCells = document.querySelectorAll("div.cell.running").length;
    const pendingCells = document.querySelectorAll("div.cell.pending").length;
    const btns = Array.from(document.querySelectorAll("colab-run-button"));
    let shadowBusy = 0;
    for (const b of btns) {
        const sr = b.shadowRoot;
        if (!sr) continue;
        const html = sr.innerHTML;
        if (
            html.includes("Interrupt") ||
            html.includes("Cancel") ||
            html.includes("Stop") ||
            html.includes("spinner") ||
            html.includes("queued")
        ) {
            shadowBusy += 1;
        }
    }
    const allCells = Array.from(document.querySelectorAll("div.cell"));
    let combinedTail = "";
    for (let i = Math.max(0, allCells.length - 8); i < allCells.length; i++) {
        combinedTail += "\n" + (allCells[i].innerText || "").slice(-800);
    }
    let lastLine = "";
    const curCell = document.querySelector("div.cell.running");
    if (curCell) {
        const txt = (curCell.innerText || "").trim();
        const lines = txt.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
        if (lines.length > 0) {
            lastLine = lines[lines.length - 1].slice(0, 120);
        }
    }
    return JSON.stringify({
        runningCells,
        pendingCells,
        shadowBusy,
        totalCells: allCells.length,
        lastLine,
        combinedTail
    });
})()
"""


def query_colab_tab(notebook_id: str) -> dict | None:
    js_escaped = JS_PROBE.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    applescript = f'''
    tell application "Google Chrome"
        if not running then return "CHROME_NOT_RUNNING"
        repeat with w in windows
            repeat with t in tabs of w
                if URL of t contains "{notebook_id}" then
                    return execute t javascript "{js_escaped}"
                end if
            end repeat
        end repeat
        return "TAB_NOT_FOUND"
    end tell
    '''
    res = subprocess.run(["osascript", "-e", applescript], capture_output=True, text=True)
    if res.returncode != 0:
        return {"error": res.stderr.strip() or f"osascript exit {res.returncode}"}
    out = res.stdout.strip()
    if out in ("CHROME_NOT_RUNNING", "TAB_NOT_FOUND", ""):
        return {"error": out or "EMPTY_OUTPUT"}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"error": f"Invalid JSON: {out[:120]}"}


def notify_mac(title: str, message: str) -> None:
    msg_esc = message.replace('"', '\\"')
    title_esc = title.replace('"', '\\"')
    subprocess.run(
        ["osascript", "-e", f'display notification "{msg_esc}" with title "{title_esc}" sound name "Glass"'],
        check=False,
    )


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def main() -> None:
    parser = argparse.ArgumentParser(description="Caffeinate Mac until all Colab cells finish.")
    parser.add_argument("--notebook-id", default=DEFAULT_NOTEBOOK_ID)
    parser.add_argument("--target-text", default=DEFAULT_TARGET_TEXT, help="Exact marker confirming final model completed")
    parser.add_argument("--interval", type=int, default=30, help="Polling interval in seconds (default: 30)")
    parser.add_argument("--stale-minutes", type=float, default=25.0, help="Minutes of idle+unchanged output before stopping (default: 25)")
    parser.add_argument("--max-hours", type=float, default=14.0, help="Hard safety cap in hours (default: 14)")
    parser.add_argument("--no-sleep", action="store_true", help="Only stop caffeinate on completion; do not force immediate sleep")
    parser.add_argument("--once", action="store_true", help="Run a single status check and exit")
    args = parser.parse_args()

    if args.once:
        info = query_colab_tab(args.notebook_id)
        if info and "combinedTail" in info:
            has_target = args.target_text in info["combinedTail"]
            info = {k: v for k, v in info.items() if k != "combinedTail"}
            info["targetFound"] = has_target
        print(f"[{now_str()}] Probe result:", json.dumps(info, ensure_ascii=False))
        return

    caff = subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])
    print(f"[{now_str()}] Started caffeinate -dimsu (PID={caff.pid}, watcher PID={os.getpid()})")
    print(
        f"[{now_str()}] Watching Colab {args.notebook_id} every {args.interval}s | "
        f"target='{args.target_text}' | stale_fallback={args.stale_minutes}m | max={args.max_hours}h"
    )
    sys.stdout.flush()

    def cleanup(*_):
        if caff.poll() is None:
            caff.terminate()
        print(f"\n[{now_str()}] Stopped watcher & released caffeinate.")
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    t_start = time.time()
    max_secs = args.max_hours * 3600.0
    stale_secs = args.stale_minutes * 60.0
    last_hash = None
    last_change_t = time.time()
    idle_since_t = None

    while True:
        now = time.time()
        elapsed_h = (now - t_start) / 3600.0
        if (now - t_start) >= max_secs:
            print(f"[{now_str()}] Reached max safety cap ({args.max_hours}h). Releasing caffeinate.")
            notify_mac("Colab Watcher", f"Reached {args.max_hours}h cap; releasing caffeinate.")
            break

        info = query_colab_tab(args.notebook_id)
        if not info or "error" in info:
            err = info.get("error") if info else "unknown"
            print(f"[{now_str()}] ({elapsed_h:.2f}h) Warning: {err} (keeping awake)")
            sys.stdout.flush()
            time.sleep(args.interval)
            continue

        tail_text = info.get("combinedTail", "")
        cur_hash = hashlib.md5(tail_text.encode("utf-8", errors="ignore")).hexdigest()
        if cur_hash != last_hash:
            last_hash = cur_hash
            last_change_t = now

        running = int(info.get("runningCells", 0))
        pending = int(info.get("pendingCells", 0))
        shadow = int(info.get("shadowBusy", 0))
        last_line = info.get("lastLine", "")
        is_busy = (running > 0) or (pending > 0) or (shadow > 0)
        target_found = bool(args.target_text and args.target_text in tail_text)

        if target_found and not is_busy:
            print(f"[{now_str()}] ({elapsed_h:.2f}h) TARGET MARKER FOUND ('{args.target_text}') & all cells idle!")
            notify_mac("Colab Training Finished!", "All models (through Model 5) completed!")
            break

        if is_busy:
            idle_since_t = None
            tail = f" | {last_line}" if last_line else ""
            print(f"[{now_str()}] ({elapsed_h:.2f}h) ACTIVE: running={running}, queued={pending}, busy_btns={shadow}{tail}")
        else:
            if idle_since_t is None:
                idle_since_t = now
            idle_min = (now - idle_since_t) / 60.0
            stale_min = (now - last_change_t) / 60.0
            print(
                f"[{now_str()}] ({elapsed_h:.2f}h) IDLE_UI ({idle_min:.1f}m idle, {stale_min:.1f}m unchanged / "
                f"need {args.stale_minutes:.0f}m or target marker)"
            )
            if (now - idle_since_t) >= stale_secs and (now - last_change_t) >= stale_secs:
                print(f"[{now_str()}] Idle & output unchanged for {args.stale_minutes:.0f}m. Releasing caffeinate.")
                notify_mac("Colab Watcher", f"Colab idle for {args.stale_minutes:.0f}m; Mac sleep enabled.")
                break

        sys.stdout.flush()
        time.sleep(args.interval)

    if caff.poll() is None:
        caff.terminate()
        caff.wait(timeout=5)

    if not args.no_sleep:
        print(f"[{now_str()}] Putting Mac to sleep in 15 seconds (Ctrl+C to cancel)...")
        sys.stdout.flush()
        time.sleep(15)
        subprocess.run(["pmset", "sleepnow"], check=False)


if __name__ == "__main__":
    main()
