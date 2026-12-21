"""Mock evaluator: task -> protocol actions -> done, no model env."""
import asyncio
import base64
import json
import os
import subprocess
import sys
import time

import websockets

PORT = 18765
files = {}


async def main():
    env = {**os.environ, "PORT": str(PORT)}
    env.pop("MODEL_BASE_URL", None); env.pop("MODEL_NAME", None)
    proc = subprocess.Popen(
        [sys.executable, "serve.py"], cwd=os.path.join(os.path.dirname(__file__), ".."),
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(50):
            try:
                ws = await websockets.connect(f"ws://127.0.0.1:{PORT}")
                break
            except Exception:
                await asyncio.sleep(0.2)
        else:
            raise RuntimeError("server never listened")
        async with ws:
            await ws.send(json.dumps({
                "type": "task", "protocol": 1, "session": "smoke",
                "instruction": "Write /app/hello.txt saying hello.",
                "workdir": "/app",
                "limits": {"agent_timeout_sec": 120, "exec_timeout_sec": 60,
                           "max_output_bytes": 100000, "max_write_bytes": 10000000},
                "mcp_servers": []}))
            deadline = time.time() + 30
            while time.time() < deadline:
                frame = json.loads(await asyncio.wait_for(ws.recv(), 30))
                t = frame.get("type")
                if t == "done":
                    print("DONE:", frame["final_message"][:200])
                    assert "/app/hello.txt" in files, files.keys()
                    print("SMOKE PASS", files["/app/hello.txt"][:80])
                    return
                if t in ("log", "usage"):
                    continue
                rid = frame["id"]
                if t == "exec":
                    out = "./notes.md\n---\n" if frame["command"].startswith("find") else ""
                    await ws.send(json.dumps({"type": "result", "id": rid,
                                              "exit_code": 0, "output": out,
                                              "truncated": False, "timed_out": False}))
                elif t == "write_file":
                    files[frame["path"]] = base64.b64decode(frame["content_b64"])
                    await ws.send(json.dumps({"type": "result", "id": rid,
                                              "ok": True, "size": len(files[frame["path"]])}))
                elif t == "read_file":
                    data = files.get(frame["path"])
                    await ws.send(json.dumps({"type": "result", "id": rid,
                                              "ok": data is not None,
                                              "content_b64": base64.b64encode(data or b"").decode(),
                                              "size": len(data or b""), "truncated": False}))
            raise RuntimeError("no done before deadline")
    finally:
        proc.terminate()


if __name__ == "__main__":
    asyncio.run(main())
