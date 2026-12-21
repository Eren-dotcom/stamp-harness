import asyncio
import base64
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import harness as H


def test_safe_eval_and_equation_gate():
    assert H.safe_eval("a*b/c", {"a": 10, "b": 3, "c": 2}) == 15
    try:
        H.safe_eval("__import__('os')", {})
        assert False
    except Exception:
        pass
    c = {"equations": [{"name": "load", "expression": "a*b",
                        "variables": {"a": 2, "b": 3}, "expected": 7}]}
    assert "recomputes 6" in H.equation_gate(c)[0]


def test_contract_lint_drops_uncited():
    c = H.parse_contract(json.dumps({
        "deliverables": [{"path": "out/report.md"}],
        "quantities": [{"name": "x", "value": 1},
                       {"name": "y", "value": 2,
                        "provenance": {"source_ref": "spec p.1"}}]}))
    assert [q["name"] for q in c["quantities"]] == ["y"]


def test_excerpt_budget_and_superseded_last():
    files = [{"path": "old_SUPERSEDED.md", "text": "x" * 5000},
             {"path": "spec.md", "text": "y" * 5000}]
    out = H.excerpt_budget(files, budget_chars=6000)
    assert out[0]["path"] == "spec.md" and sum(len(o["text"]) for o in out) <= 6100


def test_fallback_and_ledger():
    c = H.fallback_contract("Write /app/hello.txt and results/summary.md please")
    assert {d["path"] for d in c["deliverables"]} >= {"/app/hello.txt", "results/summary.md"}
    led = H.Ledger()
    assert led.take("contract") and not led.take("contract")
    assert led.take("finalize")


class FakeWS:
    def __init__(self):
        self.sent = []
    async def send(self, raw):
        self.sent.append(json.loads(raw))


class FakeSession(H.Session):
    def __init__(self):
        self.ws = FakeWS()
        self.task = {"instruction": "Write out/report.md with the load calc.",
                     "workdir": "/app", "limits": {"agent_timeout_sec": 3600}}
        self.workdir = "/app"
        import time
        self.deadline = time.time() + 3600
        self.cancelled = False
        self._pending = {}
        self.files = {"spec.md": b"Load = 10 kN. Factor 1.5."}
    async def exec(self, command, timeout_sec=300):
        if command.startswith("find"):
            return {"output": "./spec.md\n---\n", "exit_code": 0}
        return {"output": "@@FILE@@ spec.md\nLoad = 10 kN. Factor 1.5.\n",
                "exit_code": 0}
    async def read_file(self, path):
        return self.files.get(path)
    async def write_file(self, path, data):
        self.files[path] = data
        return True


class FakeModel(H.Model):
    def __init__(self):
        self.base_url, self.api_key, self.name = "http://x/v1", "k", "fake"
        self.calls = 0
    def chat(self, messages, tools=None, effort="low", max_tokens=16000):
        self.calls += 1
        usage = {"prompt_tokens": 100, "completion_tokens": 50}
        if tools is None:  # contract call
            return {"content": json.dumps({
                "deliverables": [{"path": "out/report.md", "format": "md",
                                  "required": ["Load"], "script_checked": True}],
                "equations": [{"name": "design load", "expression": "a*b",
                               "variables": {"a": 10, "b": 1.5}, "expected": 15,
                               "unit": "kN",
                               "provenance": {"derived_from": "spec load x factor"}}],
                "assumptions": []})}, usage
        if self.calls == 2:  # solve: write real deliverable via tool
            return {"content": "", "tool_calls": [{
                "id": "1", "function": {"name": "write_file", "arguments": json.dumps({
                    "path": "out/report.md",
                    "content": "# Report\nLoad: design load 15 kN (10 x 1.5, spec.md).\n"})}}]}, usage
        return {"content": "Done: out/report.md, load checked."}, usage


def test_run_task_end_to_end():
    session, model = FakeSession(), FakeModel()
    summary = asyncio.run(H.run_task(session, model))
    assert b"15 kN" in session.files["out/report.md"]
    assert "out/report.md (solved)" in summary
    assert "gate failures" not in summary.lower()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
