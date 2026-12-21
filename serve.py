"""Stamp WebSocket server: one connection, one task, always done."""
import asyncio
import json
import os
import traceback

import websockets

from harness import Model, Session, run_task


async def handle(ws):
    session = None
    runner = None
    try:
        async for raw in ws:
            try:
                frame = json.loads(raw)
            except Exception:
                continue
            if frame.get("type") == "task" and session is None:
                session = Session(ws, frame)
                runner = asyncio.create_task(_run(session, ws))
            elif session is not None:
                session.deliver(frame)
                if frame.get("type") == "cancel" and runner:
                    # Give run_task a brief chance to finalize, then force done.
                    try:
                        await asyncio.wait_for(asyncio.shield(runner), timeout=8)
                    except Exception:
                        runner.cancel()
                        await _send_done(ws, "Cancelled by evaluator; "
                                             "deliverables written so far are final.")
                        return
        if runner and not runner.done():
            runner.cancel()
    except websockets.ConnectionClosed:
        if runner and not runner.done():
            runner.cancel()


async def _run(session: Session, ws):
    try:
        summary = await run_task(session, Model())
    except asyncio.CancelledError:
        raise
    except Exception:
        traceback.print_exc()
        summary = "Stamp error after writing floor deliverables; see serve log."
    await _send_done(ws, summary)


async def _send_done(ws, summary: str):
    try:
        await ws.send(json.dumps({"type": "done", "final_message": summary[:8000]}))
    except Exception:
        pass


async def main():
    port = int(os.environ.get("PORT", "8000"))
    async with websockets.serve(handle, "0.0.0.0", port, max_size=16 * 1024 * 1024):
        print(f"stamp listening on 0.0.0.0:{port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
