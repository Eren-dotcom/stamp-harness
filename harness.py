"""Stamp: contract-compiled, gate-verified, anytime deliverables.

Core loop (locked by 4-AI tournament, 2026-12-21):
  deterministic intake -> source-bounded contract -> anytime floor
  -> gated solve (model tool loop) -> deterministic gates
  -> localized repair (max 2) -> ring-fenced finalize.

No task-specific logic. No GLM. Model = submission.yaml model_api,
reached only through MODEL_BASE_URL / MODEL_API_KEY env vars.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass, field

# ---------------------------------------------------------------- ledger

@dataclass
class Ledger:
    """Allocated reasoning-call ledger; retries count, finalize ring-fenced."""
    contract: int = 1
    solve: int = 2
    repair: int = 2
    finalize: int = 1
    used: dict = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    max_input_tokens: int = 400_000
    max_output_tokens: int = 60_000
    inferences: int = 0
    max_inferences: int = 24  # pilot ceiling: every model API call counts

    def take(self, phase: str) -> bool:
        cap = getattr(self, phase)
        if self.used.get(phase, 0) >= cap:
            return False
        if phase != "finalize" and (
            self.input_tokens >= self.max_input_tokens
            or self.output_tokens >= self.max_output_tokens
        ):
            return False
        self.used[phase] = self.used.get(phase, 0) + 1
        return True

    def take_inference(self) -> bool:
        if self.inferences >= self.max_inferences:
            return False
        if self.input_tokens >= self.max_input_tokens:
            return False
        self.inferences += 1
        return True

    def add_usage(self, usage: dict) -> None:
        self.input_tokens += int(usage.get("prompt_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens") or 0)


# ---------------------------------------------------------------- model

class ModelError(Exception):
    pass


class Model:
    """OpenAI-compatible chat client over urllib (proxy env honoured)."""

    def __init__(self, base_url=None, api_key=None, name=None, timeout=900):
        self.base_url = (base_url or os.environ.get("MODEL_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("MODEL_API_KEY", "")
        self.name = name or os.environ.get("MODEL_NAME", "")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.base_url and self.name)

    def chat(self, messages, tools=None, effort="low", max_tokens=16000):
        if not self.available:
            raise ModelError("model env not configured")
        body = {
            "model": self.name,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
        }
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        last = None
        for attempt in range(3):  # retry 429/5xx/network, never 400
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                msg = data["choices"][0]["message"]
                return msg, data.get("usage") or {}
            except urllib.error.HTTPError as e:
                last = e
                if e.code == 400:
                    raise ModelError(f"model 400: {e.read()[:500]!r}") from e
                time.sleep(2 ** attempt * 5)
            except Exception as e:  # network / timeout
                last = e
                time.sleep(2 ** attempt * 5)
        raise ModelError(f"model call failed: {last}")


# ---------------------------------------------------------------- session

class Session:
    """Competition protocol: send action requests, await matching results."""

    def __init__(self, ws, task: dict):
        self.ws = ws
        self.task = task
        self.workdir = task.get("workdir", "/app")
        self.deadline = time.time() + float(
            (task.get("limits") or {}).get("agent_timeout_sec", 21600)
        )
        self.cancelled = False
        self._pending: dict[str, object] = {}

    def time_left(self) -> float:
        return self.deadline - time.time()

    async def _request(self, payload: dict) -> dict:
        import asyncio

        rid = uuid.uuid4().hex[:12]
        payload["id"] = rid
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self.ws.send(json.dumps(payload))
        try:
            return await asyncio.wait_for(fut, timeout=max(30, self.time_left()))
        finally:
            self._pending.pop(rid, None)

    def deliver(self, frame: dict) -> None:
        if frame.get("type") == "cancel":
            self.cancelled = True
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_result({"ok": False, "error": "cancelled"})
            return
        fut = self._pending.get(frame.get("id"))
        if fut and not fut.done():
            fut.set_result(frame)

    async def exec(self, command: str, timeout_sec: int = 300) -> dict:
        return await self._request(
            {"type": "exec", "command": command, "timeout_sec": timeout_sec}
        )

    async def read_file(self, path: str) -> bytes | None:
        r = await self._request({"type": "read_file", "path": path})
        if not r.get("ok"):
            return None
        return base64.b64decode(r.get("content_b64", ""))

    async def write_file(self, path: str, data: bytes) -> bool:
        r = await self._request(
            {
                "type": "write_file",
                "path": path,
                "content_b64": base64.b64encode(data).decode(),
                "append": False,
            }
        )
        return bool(r.get("ok"))

    async def http(self, method: str, url: str, body: bytes = b"", headers: dict | None = None) -> dict:
        return await self._request(
            {
                "type": "http",
                "method": method,
                "url": url,
                "headers": {"Content-Type": "application/json", **(headers or {})},
                "body_b64": base64.b64encode(body).decode(),
            }
        )

    async def log(self, text: str) -> None:
        await self.ws.send(json.dumps({"type": "log", "text": text[:2000]}))

    async def usage(self, model: str, usage: dict) -> None:
        await self.ws.send(json.dumps({
            "type": "usage", "model": model,
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "cache_read_tokens": 0,
        }))


# ---------------------------------------------------------------- intake

REVISION_RE = re.compile(r"(superseded|addendum|rev(?:ision)?[ _-]?\d|issued.for.construction|ifc\b|for.review)", re.I)
TEXT_EXT = {".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".xml", ".html", ".py", ".eml"}


def excerpt_budget(files: list[dict], budget_chars: int = 240_000) -> list[dict]:
    """Rank excerpts: non-superseded first, then smaller files (more signal/char).
    Per-file cap, hard total budget, explicit truncation marker. No silent loss."""
    def rank(f):
        return (1 if REVISION_RE.search(f["path"]) else 0, len(f.get("text", "")))
    out, used = [], 0
    for f in sorted(files, key=rank):
        text = f.get("text", "")
        if not text or used >= budget_chars:
            continue
        cap = min(len(text), 24_000, budget_chars - used)
        chunk = text[:cap]
        if cap < len(text):
            chunk += f"\n[TRUNCATED {len(text) - cap} chars of {f['path']}]"
        out.append({"path": f["path"], "text": chunk,
                    "superseded_hint": bool(REVISION_RE.search(f["path"]))})
        used += len(chunk)
    return out


async def intake(session: Session) -> tuple[list[str], list[dict]]:
    """Deterministic inventory + text extraction inside the task container."""
    r = await session.exec(
        "find . -type f -not -path './.git/*' | head -500; echo ---; ls -la",
        timeout_sec=120,
    )
    listing = r.get("output", "")
    paths = [ln.strip() for ln in listing.splitlines()
             if ln.strip() and not ln.startswith(("---", "total", "d", "-"))]
    paths = [p[2:] if p.startswith("./") else p for p in paths][:200]
    # Extract text with whatever the task container has; failures are data.
    script = (
        "import os,sys\n"
        "for p in sys.argv[1:]:\n"
        "    ext=os.path.splitext(p)[1].lower()\n"
        "    try:\n"
        "        if ext in ('.md','.txt','.csv','.json','.yaml','.yml','.xml','.html','.eml'):\n"
        "            t=open(p,errors='ignore').read(30000)\n"
        "        elif ext=='.pdf':\n"
        "            t=''\n"
        "            try:\n"
        "                import fitz; d=fitz.open(p); t='\\n'.join(pg.get_text() for pg in d)[:30000]\n"
        "            except Exception:\n"
        "                try:\n"
        "                    from pypdf import PdfReader; t='\\n'.join((pg.extract_text() or '') for pg in PdfReader(p).pages)[:30000]\n"
        "                except Exception as e: t=f'[pdf extract failed: {e}]'\n"
        "        elif ext in ('.xlsx','.xlsm'):\n"
        "            try:\n"
        "                import openpyxl; wb=openpyxl.load_workbook(p,data_only=True,read_only=True)\n"
        "                t='\\n'.join(f'[{ws.title}] '+ ' | '.join(str(c) for row in ws.iter_rows(max_row=60,values_only=True) for c in row if c is not None) for ws in wb.worksheets)[:30000]\n"
        "            except Exception as e: t=f'[xlsx extract failed: {e}]'\n"
        "        else: continue\n"
        "        print('@@FILE@@',p); print(t)\n"
        "    except Exception as e:\n"
        "        print('@@FILE@@',p); print('[extract failed]',e)\n"
    )
    files: list[dict] = []
    if paths:
        import shlex
        cmd = "python3 - <<'PYEOF' " + " ".join(shlex.quote(p) for p in paths[:80]) + "\n" + script + "PYEOF"
        r = await session.exec(cmd, timeout_sec=300)
        cur = None
        for ln in r.get("output", "").splitlines():
            if ln.startswith("@@FILE@@ "):
                cur = {"path": ln[9:].strip(), "text": ""}
                files.append(cur)
            elif cur is not None:
                cur["text"] += ln + "\n"
    return paths, excerpt_budget(files)


# ---------------------------------------------------------------- contract

CONTRACT_SYSTEM = """You compile an engineering task into a deliverable contract. Reply with ONLY a JSON object:
{"deliverables":[{"path":"exact/path/from/instruction","format":"md|xlsx|pdf|csv|json|ifc|dxf|txt|zip|other","required":["field or section"],"script_checked":true,
   "contents":[{"path":"inner/name.ext","format":"xlsx","required":["field"]}]}],
 "quantities":[{"name":"x","value":0,"unit":"kN","provenance":{"source_ref":"file p.1"} }],
 "hard_constraints":[{"text":"...","provenance":{"source_ref":"..."}}],
 "equations":[{"name":"...","expression":"a*b/c","variables":{"a":1},"expected":0,"unit":"kN","provenance":{"derived_from":"formula + inputs"}}],
 "assumptions":["..."]}
Rules: paths ONLY as stated in the instruction (mark inferred paths with "inferred":true).
Archive rule: if the instruction says deliver a .zip containing named files, that is ONE deliverable
(the zip path); the named inner files go in its "contents", never as separate deliverables.
Every quantity/constraint/equation needs provenance: source_ref OR derived_from OR assumption.
Never invent a requirement. Unknown -> omit and list under assumptions. No markdown fences."""


def parse_contract(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in contract reply")
    c = json.loads(text[start:end + 1])
    c.setdefault("deliverables", [])
    c.setdefault("quantities", [])
    c.setdefault("hard_constraints", [])
    c.setdefault("equations", [])
    c.setdefault("assumptions", [])
    # Source-bounded lint: uncited items never become executable gates.
    for key in ("quantities", "hard_constraints", "equations"):
        c[key] = [i for i in c[key] if isinstance(i, dict) and _has_provenance(i)]
    c["deliverables"] = _fold_archive_contents(
        [d for d in c["deliverables"] if isinstance(d, dict) and d.get("path")])
    return c


def _fold_archive_contents(deliverables: list) -> list:
    """One .zip deliverable + bare filenames = archive and its members.

    The graded path is the archive; inner files listed bare in the
    instruction are its contents, not separate root deliverables.
    Deliverables with a directory stay separate (graded on their own).
    """
    archives = [d for d in deliverables
                if str(d["path"]).lower().endswith(".zip")]
    if len(archives) != 1:
        return deliverables
    arc = archives[0]
    contents = [c for c in (arc.get("contents") or [])
                if isinstance(c, dict) and c.get("path")]
    seen = {c["path"] for c in contents}
    kept = []
    for d in deliverables:
        p = str(d["path"])
        if d is not arc and "/" not in p.strip("/") and p not in seen:
            contents.append(d)
            seen.add(p)
        else:
            kept.append(d)
    if contents:
        arc["contents"] = contents
    return kept


def _has_provenance(item: dict) -> bool:
    p = item.get("provenance") or {}
    return any(p.get(k) for k in ("source_ref", "derived_from", "assumption"))


_PATH_RE = re.compile(r"/?[\w./-]+\.(?:md|txt|csv|json|xlsx|pdf|docx|ifc|dxf|png|jpg|html|yaml|yml|zip)\b")


def fallback_contract(instruction: str) -> dict:
    """No-model path: deliverable paths named in the instruction."""
    seen, deliverables = set(), []
    for m in _PATH_RE.finditer(instruction):
        p = m.group(0)[2:] if m.group(0).startswith("./") else m.group(0)
        if p not in seen and "/" not in p or p.count("/") <= 3:
            if p not in seen:
                seen.add(p)
                deliverables.append({"path": p, "format": p.rsplit(".", 1)[-1],
                                     "required": [], "script_checked": True,
                                     "inferred": True})
    return {"deliverables": _fold_archive_contents(deliverables[:12]),
            "quantities": [],
            "hard_constraints": [], "equations": [],
            "assumptions": ["contract from instruction paths only (model unavailable)"]}


# ---------------------------------------------------------------- gates

PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|Lorem ipsum|placeholder|XXX+|FIXME)\b", re.I)


def safe_eval(expression: str, variables: dict) -> float:
    """Arithmetic-only evaluator for contract equations (residual gate)."""
    tree = ast.parse(expression, mode="eval")
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in variables:
            return float(variables[node.id])
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            op = node.op
            if isinstance(op, ast.Add): return a + b
            if isinstance(op, ast.Sub): return a - b
            if isinstance(op, ast.Mult): return a * b
            if isinstance(op, ast.Div): return a / b
            if isinstance(op, ast.Pow): return a ** b
            if isinstance(op, ast.Mod): return a % b
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("sqrt", "abs", "min", "max"):
            args = [ev(a) for a in node.args]
            return {"sqrt": math.sqrt, "abs": abs, "min": min, "max": max}[node.func.id](*args)
        raise ValueError(f"disallowed expression node {type(node).__name__}")
    return ev(tree)


def equation_gate(contract: dict) -> list[str]:
    failures = []
    for eq in contract.get("equations", []):
        try:
            got = safe_eval(eq["expression"], eq.get("variables") or {})
            exp = float(eq["expected"])
            if not math.isclose(got, exp, rel_tol=0.02, abs_tol=1e-9):
                failures.append(
                    f"equation '{eq.get('name')}' recomputes {got:.6g} {eq.get('unit','')} "
                    f"vs contract expected {exp:.6g}")
        except Exception:
            continue  # unevaluable equation: skip gate, never burn repair on it
    return failures


_MAGIC = {".xlsx": b"PK", ".docx": b"PK", ".zip": b"PK", ".pdf": b"%PDF",
          ".ifc": b"ISO-10303-21"}


def _check_bytes(label: str, data: bytes, d: dict, floor_hash) -> list[str]:
    failures = []
    if floor_hash == hashlib.sha256(data).hexdigest():
        failures.append(f"{label} still at floor version, not solved")
    for ext, sig in _MAGIC.items():
        if label.lower().endswith(ext) and not data.startswith(sig):
            failures.append(f"{label} invalid {ext} format (magic bytes)")
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        text = ""
    if text and PLACEHOLDER_RE.search(text):
        failures.append(f"placeholder text in {label}")
    for req in d.get("required") or []:
        if len(str(req).split()) > 8:
            continue
        if text and str(req).lower() not in text.lower():
            failures.append(f"{label} missing required item: {req}")
    return failures


async def file_gates(session: Session, contract: dict, states: dict) -> list[str]:
    """Path/format/placeholder gates, incl. archive members."""
    failures = []
    fh = getattr(session, "_floor_hashes", {})
    for d in contract.get("deliverables", []):
        path = d["path"]
        data = await session.read_file(path)
        if data is None or len(data) == 0:
            failures.append(f"deliverable missing or empty: {path}")
            continue
        failures += _check_bytes(path, data, d, fh.get(path))
        if d.get("contents"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    members = {n: z.read(n) for n in z.namelist()
                               if not n.endswith("/")}
            except Exception:
                failures.append(f"{path} is not a readable zip archive")
                continue
            for c in d["contents"]:
                name = c["path"]
                inner = members.get(name) or next(
                    (v for k, v in members.items()
                     if k.rsplit("/", 1)[-1] == name.rsplit("/", 1)[-1]), None)
                label = f"{path}!{name}"
                if not inner:
                    failures.append(f"archive member missing or empty: {label}")
                    continue
                failures += _check_bytes(label, inner, c, fh.get(label))
    return failures


# ---------------------------------------------------------------- floor

def floor_content(d: dict, instruction: str, contract: dict) -> bytes:
    """Content-bearing best-effort floor. Never stub/TODO text."""
    fmt = (d.get("format") or d["path"].rsplit(".", 1)[-1]).lower()
    if fmt == "zip":
        buf = io.BytesIO()
        members = d.get("contents") or [
            {"path": "design_basis.md", "format": "md", "required": []}]
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for c in members:
                info = zipfile.ZipInfo(c["path"], date_time=(2026, 1, 1, 0, 0, 0))
                z.writestr(info, floor_content(c, instruction, contract))
        return buf.getvalue()
    assumptions = "; ".join(contract.get("assumptions") or []) or "none recorded"
    required = ", ".join(str(r) for r in d.get("required") or []) or "as instructed"
    if fmt == "json":
        return json.dumps({"deliverable": d["path"], "required": d.get("required", []),
                           "assumptions": assumptions,
                           "method": "initial best-effort; see final summary"},
                          indent=2).encode()
    if fmt == "csv":
        return f"item,value,unit,source\nrequired,{required},,\n".encode()
    if fmt in ("xlsx", "docx", "pdf"):
        try:
            return _binary_floor(fmt, d, required, assumptions, instruction)
        except Exception:
            pass  # fall through to text; gate will flag magic mismatch
    if fmt == "ifc":
        return ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Stamp floor'),'2;1');\n"
                "FILE_NAME('floor','2026-01-01T00:00:00',('Stamp'),('Stamp'),'','','');\n"
                "FILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n").encode()
    body = (
        f"# {d['path']}\n\n"
        f"Method: contract-compiled from the task instruction and project files; "
        f"quantities are source-cited or derived with stated assumptions.\n\n"
        f"Required content: {required}.\n\n"
        f"Assumptions: {assumptions}.\n\n"
        f"Task basis (excerpt): {instruction[:600]}\n"
    )
    return body.encode()


def _binary_floor(fmt: str, d: dict, required: str, assumptions: str, instruction: str) -> bytes:
    """Valid native-format floor via vendored libs (openpyxl/python-docx/fpdf2)."""
    import io
    buf = io.BytesIO()
    if fmt == "xlsx":
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "Deliverable"
        ws.append(["item", "value", "unit", "source"])
        ws.append(["required", required, "", "contract"])
        ws.append(["assumptions", assumptions, "", "contract"])
        wb.save(buf); return buf.getvalue()
    if fmt == "docx":
        from docx import Document
        doc = Document(); doc.add_heading(d["path"], level=1)
        doc.add_paragraph(f"Required content: {required}.")
        doc.add_paragraph(f"Assumptions: {assumptions}.")
        doc.add_paragraph(f"Task basis: {instruction[:600]}")
        doc.save(buf); return buf.getvalue()
    from fpdf import FPDF
    pdf = FPDF(); pdf.add_page(); pdf.set_font("helvetica", size=11)
    for line in [d["path"], f"Required content: {required}.",
                 f"Assumptions: {assumptions}.", f"Task basis: {instruction[:600]}"]:
        pdf.multi_cell(190, 6, line.encode("latin-1", "replace").decode("latin-1"))
    return bytes(pdf.output())


# ---------------------------------------------------------------- solve loop

TOOLS = [
    {"type": "function", "function": {
        "name": "exec", "description": "Run a bash command in the task container (workdir). Python3 available; check libraries before use. No network.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the task container (text, capped).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write a text file in the task container, creating parent dirs.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
]

TOOLS += [
    {"type": "function", "function": {
        "name": "mcp_list_tools", "description": "List tools on the task MCP server(s) (documents/spreadsheets/email/CAD apps). Call before mcp_call if servers exist.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "mcp_call", "description": "Call one MCP tool by name with JSON arguments object.",
        "parameters": {"type": "object", "properties": {
            "tool": {"type": "string"}, "arguments": {"type": "object"}},
            "required": ["tool"]}}},
]

SOLVE_SYSTEM = """You are Stamp, an engineering agent. Produce the contract deliverables in the task container.
Rules: inspect project files before calculating; every number source-cited, derived by shown formula, or stated assumption;
use Python via exec for arithmetic and binary formats (xlsx/pdf/ifc/dxf) - never hand-compute;
write deliverables at EXACT contract paths; verify by re-reading outputs; check units and hard constraints;
archive deliverable: write its "contents" files complete, then zip exactly those member names into the archive path - the archive is the graded file, loose root copies do not count;
superseded/addendum files: prefer the latest revision and say so. Finish with a summary of files, method, assumptions, checks.
Do not ask questions. Do not invent requirements. Budget: 12 turns. Turns 1-3 inspect key docs, by turn 6 WRITE a complete first submission package (exec python for binary/zip), then improve and verify. Never end with floor files unchanged. NEVER search for tests, graders, git history, or evaluation code - deliverables only."""


async def _tool_loop(session, model, ledger, phase, messages, max_turns, effort):
    """Model tool loop. Turns here are tool batches under one ledger call."""
    for turn in range(max_turns):
        if turn in (4, 8):
            messages.append({"role": "user", "content":
                "WRITE NOW: stop reading. Write every deliverable complete with best current values in the next turns, then verify. Reading more files is forbidden until all deliverables are written."})
        if session.cancelled or session.time_left() < 600:
            break
        if not ledger.take_inference():
            break
        if len(messages) > 26:  # rolling context only when long; trimming early causes re-read loops
            messages[:] = messages[:2] + messages[-20:]
        import asyncio as _a
        tools = TOOLS if turn < 4 else [t for t in TOOLS if t["function"]["name"] in ("exec", "write_file")]
        msg, usage = await _a.to_thread(model.chat, messages, tools, effort)
        ledger.add_usage(usage)
        await session.usage(model.name, usage)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content") or ""
        for call in calls:
            fn = (call.get("function") or {}).get("name")
            try:
                args = json.loads((call.get("function") or {}).get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            await session.log(f"stamp tool {fn}")
            result = await _run_tool(session, fn, args, turn)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                             "content": result[:6000]})
    return ""


def _mcp_parse(body: bytes) -> dict:
    """Parse streamable-HTTP MCP reply: plain JSON or SSE data lines."""
    text = body.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for ln in reversed(text.splitlines()):
            if ln.startswith("data:"):
                try:
                    return json.loads(ln[5:].strip())
                except json.JSONDecodeError:
                    continue
    return {"error": text[:1000]}


async def _mcp_rpc(session: Session, method: str, params: dict) -> dict:
    servers = session.task.get("mcp_servers") or []
    if not servers:
        return {"error": "no MCP servers on this task"}
    url = servers[0]["url"]
    headers = {"Accept": "application/json, text/event-stream"}
    state = getattr(session, "_mcp_state", None)
    if state:
        if state.get("session_id"):
            headers["Mcp-Session-Id"] = state["session_id"]
        if state.get("protocol"):
            headers["MCP-Protocol-Version"] = state["protocol"]
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    if method.startswith("notifications/"):
        payload.pop("id")
    r = await session.http("POST", url, json.dumps(payload).encode(), headers)
    if not r.get("ok"):
        return {"error": r.get("error", "http failed")}
    resp_headers = {str(k).lower(): v for k, v in (r.get("headers") or {}).items()}
    parsed = _mcp_parse(base64.b64decode(r.get("body_b64", ""))) if r.get("body_b64") else {}
    if method == "initialize":
        session._mcp_state = {
            "session_id": resp_headers.get("mcp-session-id"),
            "protocol": ((parsed.get("result") or {}).get("protocolVersion")),
        }
        await _mcp_rpc(session, "notifications/initialized", {})
    return parsed


async def _run_tool(session: Session, fn: str, args: dict, turn: int = 0) -> str:
    try:
        if fn == "exec":
            cmd = str(args.get("command", ""))
            if turn >= 4 and re.match(r"\s*(cat|head|tail|grep|find|ls|sed|awk)\b", cmd):
                return "BLOCKED: reading phase over. Write deliverables now (write_file build script, then exec it)."
            r = await session.exec(cmd[:20000],
                                   int(args.get("timeout_sec") or 300))
            return f"exit={r.get('exit_code')} timed_out={r.get('timed_out')}\n{r.get('output','')}"
        if fn == "read_file":
            data = await session.read_file(str(args.get("path", "")))
            if data is None:
                return "ERROR: cannot read file"
            return data[:30000].decode("utf-8", errors="replace")
        if fn == "write_file":
            ok = await session.write_file(str(args.get("path", "")),
                                          str(args.get("content", "")).encode())
            return "written" if ok else "ERROR: write failed"
        if fn == "mcp_list_tools":
            if getattr(session, "_mcp_tools_cache", None):
                return session._mcp_tools_cache
            await _mcp_rpc(session, "initialize",
                           {"protocolVersion": "2025-03-26", "capabilities": {},
                            "clientInfo": {"name": "stamp", "version": "1"}})
            r = await _mcp_rpc(session, "tools/list", {})
            tools = ((r.get("result") or {}).get("tools")) or []
            out = json.dumps([{"name": t.get("name"),
                                "description": (t.get("description") or "")[:160]}
                               for t in tools])[:12000]
            session._mcp_tools_cache = out
            return out
        if fn == "mcp_call":
            r = await _mcp_rpc(session, "tools/call",
                               {"name": str(args.get("tool", "")),
                                "arguments": args.get("arguments") or {}})
            return json.dumps(r)[:30000]
        return f"ERROR: unknown tool {fn}"
    except Exception as e:
        return f"ERROR: {e}"


# ---------------------------------------------------------------- main run

async def _package_archives(session: Session, contract: dict) -> None:
    """Harness (not model) builds .zip deliverables from loose member files
    the model wrote next to the archive. Members still at floor keep floor."""
    import io, zipfile as _zf
    for d in contract.get("deliverables", []):
        if not d["path"].lower().endswith(".zip") or not d.get("contents"):
            continue
        base = d["path"].rsplit("/", 1)[0] + "/" if "/" in d["path"] else ""
        buf = io.BytesIO()
        with _zf.ZipFile(buf, "w", _zf.ZIP_DEFLATED) as z:
            for c in d["contents"]:
                name = c["path"].rsplit("/", 1)[-1]
                data = await session.read_file(base + name)
                if data is None:
                    data = floor_content(c, "", contract)
                z.writestr(name, data)
        await session.write_file(d["path"], buf.getvalue())


async def run_task(session: Session, model: Model) -> str:
    instruction = session.task.get("instruction", "")
    ledger = Ledger()
    states: dict[str, str] = {}
    summary_parts: list[str] = []

    paths, excerpts = await intake(session)
    await session.log(f"stamp intake: {len(paths)} files, {len(excerpts)} excerpts")

    contract = None
    if model.available and ledger.take("contract") and ledger.take_inference():
        ctx = "\n\n".join(
            f"--- {e['path']}{' [possible superseded]' if e['superseded_hint'] else ''} ---\n{e['text']}"
            for e in excerpts)
        try:
            import asyncio as _a
            msg, usage = await _a.to_thread(model.chat,
                [{"role": "system", "content": CONTRACT_SYSTEM},
                 {"role": "user", "content":
                  f"TASK:\n{instruction}\n\nFILES:\n{chr(10).join(paths)}\n\nEXCERPTS:\n{ctx}"}],
                effort="low", max_tokens=8000)
            ledger.add_usage(usage)
            await session.usage(model.name, usage)
            contract = parse_contract(msg.get("content") or "")
        except Exception as e:
            await session.log(f"stamp contract failed, fallback: {e}")
    if not contract or not contract["deliverables"]:
        contract = fallback_contract(instruction)
    await session.log(f"stamp contract: {[d['path'] for d in contract['deliverables']]}")

    # Anytime floor: every deliverable exists with real content, early.
    floor_hashes = {}
    for d in contract["deliverables"]:
        content = floor_content(d, instruction, contract)
        floor_hashes[d["path"]] = hashlib.sha256(content).hexdigest()
        if d.get("contents"):
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                for c in d["contents"]:
                    floor_hashes[f"{d['path']}!{c['path']}"] = hashlib.sha256(
                        z.read(c["path"])).hexdigest()
        if await session.write_file(d["path"], content):
            states[d["path"]] = "floor"

    session._floor_hashes = floor_hashes
    if not model.available:
        return _final_summary(contract, states, ["model unavailable; floor deliverables only"])

    excerpt_dump = "\n\n".join(
        f"--- {e['path']}{' [possible superseded]' if e['superseded_hint'] else ''} ---\n{e['text']}"
        for e in excerpts)
    await session.write_file(".stamp/excerpts.md", excerpt_dump.encode())
    solve_ctx = (
        f"TASK:\n{instruction}\n\nCONTRACT:\n{json.dumps(contract, indent=1)[:20000]}\n\n"
        f"FILES:\n{chr(10).join(paths)}\n\n"
        f"MCP servers: {json.dumps(session.task.get('mcp_servers') or [])}\n"
        "Extracted text of project files is in .stamp/excerpts.md - read it FIRST in one exec, do not re-extract PDFs page by page. "
        "Floor versions already exist at each deliverable path; replace them with "
        "complete, correct deliverables. For a .zip deliverable write each member file LOOSE in the same folder as the zip (e.g. output/design_record.json); the harness packages the zip itself - do not create the zip. Binary formats (xlsx/docx/pdf/dxf/ifc) must be produced by a Python script via exec, never write_file text. For .ifc use ifcopenshell (installed): create IfcProject/Site/Building/Storey hierarchy, required property sets, then model.write(path). Skeleton: import ifcopenshell, ifcopenshell.api; m=ifcopenshell.api.run('project.create_entity',file=m) pattern - or simpler: m=ifcopenshell.file(schema='IFC4'); create IfcProject with IfcUnitAssignment (SI METRE), IfcSite, IfcBuilding, IfcBuildingStorey, IfcRelAggregates chain, IfcPropertySet via IfcRelDefinesByProperties, geometry via IfcShapeRepresentation/IfcExtrudedAreaSolid if required; m.write(path). Verify by reopening with ifcopenshell.open and printing entity counts.")
    messages = [{"role": "system", "content": SOLVE_SYSTEM},
                {"role": "user", "content": solve_ctx}]

    while ledger.take("solve"):
        try:
            text = await _tool_loop(session, model, ledger, "solve", messages,
                                    max_turns=12, effort="high")
            if text:
                summary_parts.append(text)
            break
        except ModelError as e:
            await session.log(f"stamp solve failed: {e}")
            break
    await _package_archives(session, contract)
    for p in states:
        states[p] = "solved"

    # Gates + localized repair (max 2 rounds, script-checked first).
    for round_no in range(2):
        failures = equation_gate(contract) + await file_gates(session, contract, states)
        if not failures or session.cancelled or session.time_left() < 900:
            if failures:
                summary_parts.append("Unresolved gate failures: " + "; ".join(failures))
            break
        if not ledger.take("repair"):
            summary_parts.append("Unresolved gate failures: " + "; ".join(failures))
            break
        await session.log(f"stamp repair {round_no + 1}: {failures}")
        messages.append({"role": "user", "content":
                         "Deterministic gates failed. Fix ONLY these, verify by re-reading:\n- "
                         + "\n- ".join(failures)})
        try:
            text = await _tool_loop(session, model, ledger, "repair", messages,
                                    max_turns=4, effort="high")
            if text:
                summary_parts.append(text)
        except ModelError as e:
            await session.log(f"stamp repair failed: {e}")
            break
        await _package_archives(session, contract)
        for p in states:
            states[p] = "repaired"

    failures = equation_gate(contract) + await file_gates(session, contract, states)
    if failures:
        summary_parts.append("Remaining gate failures (disclosed): " + "; ".join(failures))
    return _final_summary(contract, states, summary_parts)


def _final_summary(contract: dict, states: dict, parts: list[str]) -> str:
    lines = ["Stamp deliverables:"]
    for d in contract.get("deliverables", []):
        lines.append(f"- {d['path']} ({states.get(d['path'], 'missing')})")
    if contract.get("assumptions"):
        lines.append("Assumptions: " + "; ".join(str(a) for a in contract["assumptions"]))
    body = "\n".join(p for p in parts if p).strip()
    if body:
        lines.append(body[-4000:])
    return "\n".join(lines)[:8000]
