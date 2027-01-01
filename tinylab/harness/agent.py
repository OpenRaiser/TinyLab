"""Official Harbor 0.28.0 Closed-Loop Multimodal Agent (`VisualTerminalAgent`) for TinyLab.

Audit #2 Fixes Applied:
  - P0: Track V and Track I share VERBATIM identical system instructions and identical `run_bash` +
        `view_image` (`/inputs/` and `/workspace/`) permissions — the SOLE intervention between Track V
        and Track I is closed-loop `render_preview` availability (`max_previews = 5` vs `0`)!
  - P0: Strict Explicit Commit writes `/workspace/.explicit_submit` ONLY on explicit `submit`.
  - P1: Frozen v3.2 defaults: `max_turns = 16`, `max_previews = 5`, `max_output_tokens = 8192`
        (eliminates reasoning-model `EMPTY_CONTENT` truncation across all 9 models!).
  - P1: Neutral final-turn reminder (`1 turn remaining; call submit`).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import Field

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

HOST_PREVIEW_SCRIPT = pathlib.Path(__file__).resolve().parent / "preview_service.py"


class VisualAgentOptions(AgentOptions):
    track: Literal["V", "VB", "VR", "S", "I", "T", "A0"] = Field(default="V")
    max_turns: int = Field(default=100)
    max_previews: int = Field(default=3)
    wall_budget_sec: int = Field(default=1800)
    tasks_dir: str = Field(default="")
    max_output_tokens: int = Field(default=16384)
    effort_level: str = Field(default="")
    api_base: str = Field(default="")
    api_key_env: str = Field(default="OPENAI_API_KEY")
    max_image_dim: int = Field(default=1024)
    keep_recent_views: int = Field(default=3)
    bash_timeout_sec: int = Field(default=30)
    http_timeout_sec: int = Field(default=240)


async def _safe_exec(
    environment: BaseEnvironment,
    command: str,
    cwd: str = "/workspace",
    timeout_sec: int = 30,
) -> Tuple[int, str, str]:
    try:
        res = await environment.exec(command=command, cwd=cwd, timeout_sec=timeout_sec)
        return int(res.return_code), (res.stdout or ""), (res.stderr or "")
    except Exception as e:
        return -1, "", f"[EXEC_TIMEOUT_OR_ERROR: {type(e).__name__}: {e}]"


async def _prep_and_encode_png_in_env(
    environment: BaseEnvironment,
    src_path: str,
    local_dst: pathlib.Path,
    crop: Optional[List[int]] = None,
    max_dim: int = 1024,
) -> Tuple[str, Dict[str, Any]]:
    tmp_in_env = "/tmp/_vr_view_prepared.png"
    py_lines = [
        "import json",
        "from PIL import Image",
        f"im = Image.open({src_path!r}).convert('RGB')",
        "ow, oh = im.size",
        f"crop = {crop!r}",
        "if crop is not None:",
        "    x0, y0, x1, y1 = [int(round(v)) for v in crop]",
        "    x0 = max(0, min(ow - 1, x0))",
        "    y0 = max(0, min(oh - 1, y0))",
        "    x1 = max(x0 + 1, min(ow, x1))",
        "    y1 = max(y0 + 1, min(oh, y1))",
        "    im = im.crop((x0, y0, x1, y1))",
        "w, h = im.size",
        f"md = {int(max_dim)}",
        "if max(w, h) > md:",
        "    sc = md / float(max(w, h))",
        "    im = im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.LANCZOS)",
        f"im.save({tmp_in_env!r}, format='PNG', optimize=True)",
        "print(json.dumps({'orig_size': [ow, oh], 'sent_size': list(im.size), 'crop': crop}))",
    ]
    rc, out, err = await _safe_exec(environment, "python3 -I - <<'PYEOF'\n" + "\n".join(py_lines) + "\nPYEOF", timeout_sec=45)
    if rc != 0:
        await asyncio.sleep(1.0)
        rc, out, err = await _safe_exec(environment, "python3 -I - <<'PYEOF'\n" + "\n".join(py_lines) + "\nPYEOF", timeout_sec=45)
    if rc != 0:
        raise RuntimeError(f"image prep failed: {(err or out)[:300]}")
    meta = json.loads((out or "{}").strip().splitlines()[-1])
    await environment.download_file(tmp_in_env, local_dst)
    b64 = base64.b64encode(local_dst.read_bytes()).decode("ascii")
    return b64, meta


def _parse_dsml_invokes(text: str) -> List[Dict[str, Any]]:
    pat = re.compile(
        r"<[^<>]*invoke\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</[^<>]*invoke>",
        flags=re.DOTALL | re.IGNORECASE,
    )
    param_pat = re.compile(
        r"<[^<>]*parameter\s+name=[\"']([^\"']+)[\"']([^>]*)>(.*?)</[^<>]*parameter>",
        flags=re.DOTALL | re.IGNORECASE,
    )
    actions: List[Dict[str, Any]] = []
    for m in pat.finditer(text):
        act_name = m.group(1).strip()
        body = m.group(2)
        obj: Dict[str, Any] = {"action": act_name}
        for pm in param_pat.finditer(body):
            pname = pm.group(1).strip()
            pattrs = pm.group(2)
            pval_raw = pm.group(3)
            if 'string="false"' in pattrs or "string='false'" in pattrs or pname in ("answer", "controls", "controls_list", "candidates", "crop"):
                try:
                    obj[pname] = json.loads(pval_raw.strip())
                    continue
                except Exception:
                    pass
            obj[pname] = pval_raw.strip() if pname not in ("cmd", "command") else pval_raw.strip("\r\n")
        actions.append(obj)
    return actions


def parse_canonical_action(msg_obj: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str, Optional[str]]:
    """Parse EXACTLY ONE canonical action from message.tool_calls, JSON text, or DSML XML."""
    tcalls = msg_obj.get("tool_calls")
    if isinstance(tcalls, list) and len(tcalls) > 0:
        if len(tcalls) > 1:
            return None, "tool_calls", "MULTIPLE_ACTIONS"
        fn = (tcalls[0] or {}).get("function") or {}
        name = str(fn.get("name") or "").strip()
        args_raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
            if not isinstance(args, dict):
                return None, "tool_calls", "MALFORMED_TOOL_ARGS"
        except Exception:
            return None, "tool_calls", "MALFORMED_TOOL_ARGS"
        args["action"] = name
        return args, "tool_calls", None

    content = msg_obj.get("content") or ""
    if not isinstance(content, str) or not content.strip():
        return None, "empty", "EMPTY_CONTENT"
    s = content.strip()

    if "invoke" in s and ("DSML" in s or "<invoke" in s):
        dsml_acts = _parse_dsml_invokes(s)
        if len(dsml_acts) == 1:
            return dsml_acts[0], "dsml_xml", None
        if len(dsml_acts) > 1:
            return None, "dsml_xml", "MULTIPLE_ACTIONS"

    m_fences = list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL))
    if len(m_fences) == 1:
        try:
            obj = json.loads(m_fences[0].group(1).strip())
            if isinstance(obj, dict) and "action" in obj:
                return obj, "json_fence", None
        except Exception:
            pass
    elif len(m_fences) > 1:
        act_objs = []
        for mf in m_fences:
            try:
                o = json.loads(mf.group(1).strip())
                if isinstance(o, dict) and "action" in o:
                    act_objs.append(o)
            except Exception:
                pass
        if len(act_objs) > 1:
            return None, "json_fence", "MULTIPLE_ACTIONS"
        if len(act_objs) == 1:
            return act_objs[0], "json_fence", None

    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "action" in obj:
            return obj, "json_raw", None
    except Exception:
        pass

    dec = json.JSONDecoder()
    idx = 0
    found: List[Dict[str, Any]] = []
    while idx < len(s):
        pos = s.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = dec.raw_decode(s, pos)
            if isinstance(obj, dict) and "action" in obj:
                found.append(obj)
            idx = end
        except Exception:
            idx = pos + 1
    if len(found) == 1:
        return found[0], "json_inline", None
    if len(found) > 1:
        return None, "json_inline", "MULTIPLE_ACTIONS"
    return None, "unparseable", "NO_VALID_ACTION"


def _build_native_tools(track: str, max_previews: int) -> List[Dict[str, Any]]:
    """Build Gemini-compatible native OpenAI tool schemas (uses string `controls_json` so Google schema validator never strips dynamic keys)."""
    t_bash = {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute shell/python3 commands (numpy, scipy, matplotlib, pillow) in /workspace.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Shell command to execute in /workspace"}},
                "required": ["cmd"],
            },
        },
    }
    t_view = {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Inspect or zoom-crop any PNG image inside /inputs/ or /workspace/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute PNG path under /inputs/ or /workspace/"},
                    "crop": {"type": "array", "items": {"type": "number"}, "description": "Optional [x0, y0, x1, y1] pixel crop box"},
                },
                "required": ["path"],
            },
        },
    }
    t_submit = {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "EXPLICITLY commit your final control vector to /workspace/submission.json and end the episode. Provide either controls_json OR path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "controls_json": {"type": "string", "description": "JSON-encoded object mapping control names to numbers/strings, e.g. '{\"u1\": 0.5, \"u2\": -0.25}'"},
                    "path": {"type": "string", "description": "Optional path to candidate JSON file (e.g. '/workspace/candidate.json')"},
                },
            },
        },
    }
    t_preview = {
        "type": "function",
        "function": {
            "name": "render_preview",
            "description": (
                f"Execute the black-box simulator on your control vector (at most {max_previews} previews), "
                "saving and displaying ONLY the rendered PNG at /workspace/preview_k.png. Provide controls_json OR path (defaults to /workspace/candidate.json)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "controls_json": {"type": "string", "description": "JSON-encoded object mapping control names to numbers/strings, e.g. '{\"u1\": 0.5}'"},
                    "path": {"type": "string", "description": "Optional path to candidate JSON file (defaults to /workspace/candidate.json)"},
                },
            },
        },
    }
    t_preview_batch = {
        "type": "function",
        "function": {
            "name": "render_preview_batch",
            "description": f"Execute the black-box simulator simultaneously on 1..{max_previews} control vectors in one non-adaptive batch call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "controls_list_json": {"type": "string", "description": "JSON-encoded list of control objects"},
                    "path": {"type": "string", "description": "Optional path to batch JSON file (defaults to /workspace/candidates_batch.json)"},
                },
            },
        },
    }
    t_query_state = {
        "type": "function",
        "function": {
            "name": "query_state",
            "description": f"Execute the black-box simulator (at most {max_previews} queries) and return exact numerical state x_state/x_target/residual.",
            "parameters": {
                "type": "object",
                "properties": {
                    "controls_json": {"type": "string", "description": "JSON-encoded object mapping control names to numbers/strings"},
                    "path": {"type": "string", "description": "Optional path to candidate JSON file (defaults to /workspace/candidate.json)"},
                },
            },
        },
    }
    t_draft = {
        "type": "function",
        "function": {
            "name": "draft",
            "description": "Record an intermediate candidate and refine on subsequent turns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "notes": {"type": "string", "description": "Brief reasoning"},
                    "controls_json": {"type": "string", "description": "JSON-encoded control object"},
                },
                "required": ["controls_json"],
            },
        },
    }
    if track in ("V", "VR"):
        return [t_bash, t_view, t_preview, t_submit]
    if track == "VB":
        return [t_bash, t_view, t_preview_batch, t_submit]
    if track == "S":
        return [t_bash, t_query_state, t_submit]
    if track == "I":
        return [t_bash, t_view, t_submit]
    if track == "T":
        return [t_draft, t_submit]
    return [t_submit]


def _system_prompt(track: str, max_turns: int, max_previews: int, native_tools: bool = False, wall_budget_sec: int = 1800) -> str:
    """Strictly matched system prompts across tracks (Audit #2 P0/P1: zero prompt-hint asymmetry!)."""
    if native_tools:
        if track == "V":
            extra_v = (
                f"You have at most **{max_previews} previews** via `render_preview` (returns ONLY the rendered PNG at `/workspace/preview_k.png`, no numeric scores or flags). "
                "Pass either `controls_json` (a JSON string like `'{\"u1\": 0.5, ...}'`) or `path` (e.g. `'/workspace/candidate.json'`). "
                "Call `submit` explicitly before the wall-clock timeout to commit your final control vector to `/workspace/submission.json`."
            )
        elif track == "VR":
            extra_v = (
                f"You have at most **{max_previews} previews** via `render_preview` (returns `/workspace/preview_k.png` AND `/workspace/readout_k.json` quantized visible-mark transcriptions; no hidden parameters or scores). "
                "Pass either `controls_json` or `path`. Call `submit` explicitly before timeout to commit your final control vector to `/workspace/submission.json`."
            )
        else:
            extra_v = "Call `submit` explicitly when ready to commit your final control vector to `/workspace/submission.json`."
        turn_clause = (
            f"Take as many bash/inspection turns as needed within the {wall_budget_sec}-second wall-clock limit (safety cap {max_turns} turns)."
            if max_turns >= 50 else f"You have at most {max_turns} turns."
        )
        return (
            f"You are an autonomous multimodal engineering agent solving a TinyLab task in an air-gapped Linux container.\n"
            f"{turn_clause} Always call EXACTLY ONE of the provided tools per turn (never call multiple tools in the same turn).\n"
            f"{extra_v}\n"
        )
    common_tools = """1. {"action": "run_bash", "cmd": "<shell command in /workspace>"}
   Execute shell/python3 commands (numpy, scipy, matplotlib, pillow) in `/workspace`.
2. {"action": "view_image", "path": "/inputs/scene.png", "crop": [x0, y0, x1, y1]}
   Inspect or zoom-crop any PNG image inside `/inputs/` or `/workspace/`.
3. {"action": "submit", "controls": {"u1": 0.0, ...}}
   (or {"action": "submit", "path": "/workspace/candidate.json"})
   EXPLICITLY commits your final control vector to `/workspace/submission.json` and ends the episode."""

    if track == "V":
        actions = (
            f"Permitted actions (return EXACTLY ONE JSON object per turn):\n"
            f"{common_tools}\n"
            f"4. {{\"action\": \"render_preview\", \"controls\": {{\"u1\": 0.0, ...}}}}\n"
            f"   (or omit \"controls\" to read `/workspace/candidate.json`)\n"
            f"   Executes the black-box simulator on your control vector (at most **{max_previews} previews**), "
            f"saving and displaying ONLY the rendered PNG at `/workspace/preview_k.png` (no numeric scores or flags)."
        )
    elif track == "VB":
        actions = (
            f"Permitted actions (return EXACTLY ONE JSON object per turn):\n"
            f"{common_tools}\n"
            f"4. {{\"action\": \"render_preview_batch\", \"controls_list\": [{{\"u1\": 0.0, ...}}, ...]}}\n"
            f"   (or {{\"action\": \"render_preview_batch\", \"path\": \"/workspace/candidates_batch.json\"}} containing a JSON list of control objects)\n"
            f"   Executes the black-box simulator simultaneously on up to **{max_previews} control vectors** in a **SINGLE non-adaptive batch call** "
            f"(callable **at most once** before observing any rendered preview), saving and displaying ONLY the rendered PNGs at "
            f"`/workspace/preview_1.png` ... `/workspace/preview_m.png` (no numeric scores or flags)."
        )
    elif track == "VR":
        actions = (
            f"Permitted actions (return EXACTLY ONE JSON object per turn; visual track with observable-readout transcriptions):\n"
            f"{common_tools}\n"
            f"4. {{\"action\": \"render_preview\", \"controls\": {{\"u1\": 0.0, ...}}}}\n"
            f"   (or omit \"controls\" to read `/workspace/candidate.json`)\n"
            f"   Executes the black-box simulator on your control vector (at most **{max_previews} previews**), "
            f"saving `/workspace/preview_k.png` AND `/workspace/readout_k.json` (quantized numeric transcriptions of marks visible in the rendered image; no hidden parameters or scores)."
        )
    elif track == "S":
        actions = (
            f"Permitted actions (return EXACTLY ONE JSON object per turn; structured numerical-state track — no rendered images):\n"
            f"1. {{\"action\": \"run_bash\", \"cmd\": \"<shell command in /workspace>\"}}\n"
            f"   Execute shell/python3 commands (numpy, scipy, matplotlib, pillow) in `/workspace`.\n"
            f"2. {{\"action\": \"query_state\", \"controls\": {{\"u1\": 0.0, ...}}}}\n"
            f"   (or omit \"controls\" to read `/workspace/candidate.json`)\n"
            f"   Executes the black-box simulator on your control vector (at most **{max_previews} queries**), "
            f"saving to `/workspace/state_k.json` and returning ONLY the exact physical state vector `x_state`, `x_target`, and `residual_x_minus_target` (no hidden matrices or pass/fail flags).\n"
            f"3. {{\"action\": \"submit\", \"controls\": {{\"u1\": 0.0, ...}}}}\n"
            f"   (or {{\"action\": \"submit\", \"path\": \"/workspace/candidate.json\"}})\n"
            f"   EXPLICITLY commits your final control vector to `/workspace/submission.json` and ends the episode."
        )
    elif track == "I":
        actions = (
            f"Permitted actions (return EXACTLY ONE JSON object per turn):\n"
            f"{common_tools}\n"
            f"(Note: `render_preview` is disabled in this track; only the initial `/inputs/scene.png` is provided.)"
        )
    elif track == "T":
        actions = """Permitted actions (return EXACTLY ONE JSON object per turn; NO bash or preview execution available):
1. {"action": "draft", "notes": "<brief reasoning>", "controls": {"u1": 0.0, ...}}
   Record an intermediate candidate and refine on subsequent turns.
2. {"action": "submit", "controls": {"u1": 0.0, ...}}
   EXPLICITLY commits your final control vector and ends the episode."""
    else:  # A0
        actions = """Permitted action (SINGLE TURN ONLY; NO tools available — return EXACTLY ONE JSON object):
{"action": "submit", "controls": {"u1": 0.0, ...}}"""

    turn_clause = (
        f"Take as many bash/inspection turns as needed within the {wall_budget_sec}-second wall-clock limit (safety cap {max_turns} turns)."
        if max_turns >= 50 else f"You have at most {max_turns} turns."
    )
    return f"""You are an autonomous multimodal engineering agent solving a TinyLab task in an air-gapped Linux container.
{turn_clause} Always respond with EXACTLY ONE valid JSON object matching one of the permitted actions below.

{actions}
"""


def _classify_http_error(code: int, body: str) -> str:
    low = body.lower()
    if code == 400 and (
        "usage policy" in low
        or "content_filter" in low
        or "content management policy" in low
        or "contentpolicyviolation" in low
        or "violating" in low
        or "safety" in low
    ):
        return "policy_block"
    if code == 400 and ("context_length" in low or "maximum context" in low or "too many tokens" in low):
        return "context_overflow"
    return "transport_error"


def _read_sse_completion(resp: Any) -> Dict[str, Any]:
    """Aggregate OpenAI-compatible SSE stream into a standard ChatCompletion dict."""
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    for raw in resp:
        line = raw.decode("utf-8", errors="ignore").strip()
        if not line or not line.startswith("data:"):
            continue
        data_s = line[5:].strip()
        if data_s == "[DONE]":
            break
        try:
            obj = json.loads(data_s)
        except Exception:
            continue
        if isinstance(obj.get("usage"), dict) and obj["usage"]:
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if not choices:
            continue
        ch = choices[0] or {}
        if ch.get("finish_reason"):
            finish_reason = ch["finish_reason"]
        delta = ch.get("delta") or {}
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        if delta.get("reasoning_content"):
            reasoning_parts.append(str(delta["reasoning_content"]))
        if isinstance(delta.get("tool_calls"), list):
            for tc in delta["tool_calls"]:
                idx = int(tc.get("index", 0))
                slot = tool_calls_by_idx.setdefault(
                    idx, {"id": tc.get("id") or f"call_{idx}", "type": tc.get("type") or "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])
    msg: Dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    return {"choices": [{"finish_reason": finish_reason, "message": msg}], "usage": usage}


def _http_chat_completion(
    api_base: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_output_tokens: int,
    effort_level: str,
    timeout_sec: int,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    url = api_base.rstrip("/") + "/chat/completions"
    use_stream = os.environ.get("TINYLAB_STREAM", "").strip() == "1"
    payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": use_stream}
    if use_stream:
        payload["stream_options"] = {"include_usage": True}
    is_gpt6 = any(k in model.lower() for k in ("gpt-6", "gpt6", "astra", "sol"))
    if is_gpt6:
        payload["max_completion_tokens"] = max_output_tokens
        payload["temperature"] = 1.0
    else:
        payload["max_tokens"] = max_output_tokens
        if any(k in model.lower() for k in ("claude", "opus", "kimi")):
            payload["temperature"] = 1.0
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "required" if "gemini" in model.lower() else "auto"
    if effort_level:
        payload["reasoning_effort"] = effort_level

    data = json.dumps(payload).encode("utf-8")
    # Support multi-endpoint failover via OPENAI_API_ENDPOINTS JSON list of {"base": ..., "key": ...}
    endpoints: List[Tuple[str, str]] = []
    ep_env = os.environ.get("OPENAI_API_ENDPOINTS", "").strip()
    if ep_env:
        try:
            for item in json.loads(ep_env):
                b = str(item.get("base") or "").rstrip("/")
                k = str(item.get("key") or "").strip()
                if b and k:
                    endpoints.append((b + "/chat/completions", k))
        except Exception:
            endpoints = []
    if not endpoints:
        keys = [k.strip() for k in api_key.split(",") if k.strip()] or [api_key]
        endpoints = [(url, k) for k in keys]
    import random as _rnd
    ordered_ep = os.environ.get("OPENAI_API_ENDPOINTS_ORDERED", "").strip() == "1"
    ep_idx = 0 if ordered_ep else _rnd.randrange(len(endpoints))
    req_timeout = timeout_sec
    last_cat, last_detail = "transport_error", "unknown"
    attempt_log: List[Dict[str, Any]] = []
    for attempt in range(10):
        cur_url, cur_key = endpoints[(ep_idx + attempt) % len(endpoints)]
        ep_tag = "openai-compat"
        t_att = time.time()
        req = urllib.request.Request(
            cur_url, data=data,
            headers={"Authorization": f"Bearer {cur_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                parsed = _read_sse_completion(resp) if use_stream else json.loads(resp.read().decode("utf-8"))
            ch_entry = (parsed.get("choices") or [{}])[0]
            ch0 = ch_entry.get("message") or {}
            fr0 = str(ch_entry.get("finish_reason") or "")
            att_sec = round(time.time() - t_att, 1)
            # Some SSE proxies omit finish_reason='length' when closing a >120s truncated reasoning stream
            if use_stream and not fr0 and att_sec >= 120.0 and not (ch0.get("content") or "").strip() and not ch0.get("tool_calls"):
                fr0 = "length"
                ch_entry["finish_reason"] = "length"
            attempt_log.append({"att": attempt, "ep": ep_tag, "code": 200, "fr": fr0, "sec": att_sec})
            # NEVER retry finish_reason=='length' or 'content_filter' as empty content (avoids 4x 175s=700s death spiral!)
            if fr0 not in ("length", "content_filter") and not (ch0.get("content") or "").strip() and not ch0.get("tool_calls") and attempt < 3:
                time.sleep(1.5 + _rnd.uniform(0.2, 0.8))
                continue
            parsed["_attempt_log"] = attempt_log
            return parsed, None, None
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")[:400]
            low_b = body.lower()
            attempt_log.append({"att": attempt, "ep": ep_tag, "code": e.code, "sec": round(time.time() - t_att, 1)})
            # Some OpenAI-compatible gateways wrap finish_reason='length' on reasoning models as HTTP 400;
            # normalize it to a standard length-truncated response so the agent nudges concisely instead of aborting.
            if e.code == 400 and "max_tokens or model output limit was reached" in low_b:
                return {"choices": [{"finish_reason": "length", "message": {"content": ""}}], "usage": {}, "_attempt_log": attempt_log}, None, None
            cat = _classify_http_error(e.code, body)
            is_transient_400 = (
                (e.code in (401, 403) and "upstreamaccountbanned" in low_b)
                or (
                    e.code == 400
                    and (
                        "thinking budget is not supported" in low_b
                        or "missing a thought_signature" in low_b
                        or "下游服务暂不可用" in body
                        or ("upstream" in low_b and "temporar" in low_b)
                        or (
                            (
                                "flagged as potentially violating" in low_b
                                or "contentpolicyviolation" in low_b
                                or "content management policy" in low_b
                            )
                            and attempt < 4
                        )
                    )
                )
            )
            max_att = 9 if e.code == 429 else 7
            if (e.code in (402, 408, 429, 500, 502, 503, 504, 507) or is_transient_400) and attempt < max_att:
                ra = e.headers.get("Retry-After") if getattr(e, "headers", None) else None
                ra_sec = None
                if ra:
                    try:
                        ra_sec = max(1.0, min(65.0, float(ra)))
                    except Exception:
                        ra_sec = None
                # Fast failover across multiple endpoints/keys; short retry on transient OpenAI high-demand 429
                if e.code in (402, 429, 500, 502, 503, 504, 507) and len(endpoints) > 1 and attempt < len(endpoints) * 2:
                    wait_s = (0.4 if attempt < len(endpoints) else 2.0) + _rnd.uniform(0.1, 0.8)
                elif "high demand" in low_b:
                    wait_s = min(12.0, 2.0 * (attempt + 1)) + _rnd.uniform(0.3, 1.2)
                elif ra_sec is not None:
                    wait_s = ra_sec + _rnd.uniform(0.5, 2.0)
                elif is_transient_400:
                    wait_s = min(20.0, 2.0 * (attempt + 1)) + _rnd.uniform(0.3, 1.5)
                else:
                    base_w = min(62.0, (4.0 * (1.7 ** attempt)) if e.code in (402, 429) else (3.0 * (attempt + 1)))
                    wait_s = base_w + _rnd.uniform(0.5, 3.0)
                time.sleep(wait_s)
                last_cat, last_detail = cat, f"HTTP {e.code}: {body}"
                continue
            return None, cat, f"HTTP {e.code}: {body}"
        except Exception as e:
            attempt_log.append({"att": attempt, "ep": ep_tag, "err": type(e).__name__, "sec": round(time.time() - t_att, 1)})
            if attempt < 4:
                wait_s = (1.5 if len(endpoints) > 1 else 3.0 * (attempt + 1)) + _rnd.uniform(0.2, 1.0)
                time.sleep(wait_s)
                last_cat, last_detail = "transport_error", f"{type(e).__name__}: {e}"
                continue
            return None, "transport_error", f"{type(e).__name__}: {e}"
    return None, last_cat, last_detail


def _has_explicit_controls_arg(action: Dict[str, Any]) -> bool:
    cj = action.get("controls_json")
    if isinstance(cj, str) and cj.strip():
        return True
    if cj is not None and not isinstance(cj, str):
        return True
    if "controls" in action and action.get("controls") is not None:
        return True
    if "answer" in action and action.get("answer") is not None:
        return True
    return False


def _extract_cand_dict(action: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    cj = action.get("controls_json")
    if isinstance(cj, str) and cj.strip():
        try:
            parsed = json.loads(cj.strip())
            if isinstance(parsed, dict) and len(parsed) > 0:
                return parsed if "controls" in parsed and isinstance(parsed["controls"], dict) else {"controls": parsed}
        except Exception:
            pass
    if isinstance(action.get("controls"), dict) and len(action["controls"]) > 0:
        return {"controls": action["controls"]}
    if isinstance(action.get("answer"), dict) and len(action["answer"]) > 0:
        ans = action["answer"]
        return ans if "controls" in ans else {"controls": ans}
    return None


class VisualTerminalAgent(BaseAgent):
    options_model = VisualAgentOptions
    capabilities = AgentCapabilities(atif=False)

    @staticmethod
    def name() -> str:
        return "visual-terminal"

    def version(self) -> str | None:
        return "6.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        rc, _, err = await _safe_exec(
            environment,
            "test -d /workspace && test -f /inputs/scene.png && test -f /inputs/public_meta.json && mkdir -p /workspace/_snapshots",
            timeout_sec=15,
        )
        if rc != 0:
            raise RuntimeError(f"VisRepair environment invalid: {err}")

    def _prune_old_viewed_images(self, messages: List[Dict[str, Any]], keep_recent: int) -> List[Dict[str, Any]]:
        view_indices = []
        for idx in range(2, len(messages)):
            msg = messages[idx]
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                if any(p.get("type") == "image_url" for p in msg["content"]):
                    view_indices.append(idx)
        if keep_recent <= 0:
            to_prune = set(view_indices)
        else:
            to_prune = set(view_indices[:-keep_recent]) if len(view_indices) > keep_recent else set()
        # Sliding-window compaction for long (>16 messages old) bash outputs to prevent context_overflow under uncapped turns
        compact_before = max(2, len(messages) - 16)
        pruned = []
        for idx, msg in enumerate(messages):
            if idx in to_prune:
                texts = [p.get("text", "") for p in msg["content"] if p.get("type") == "text"]
                texts.append("[Earlier preview/viewed image omitted to stay within context window]")
                pruned.append({"role": "user", "content": "\n".join(t for t in texts if t)})
            elif idx < compact_before and idx >= 2 and msg.get("role") in ("user", "tool") and isinstance(msg.get("content"), str) and len(msg["content"]) > 1000 and "exit_code=" in msg["content"][:40]:
                compact_msg = dict(msg)
                compact_msg["content"] = msg["content"][:650] + "\n[...earlier bash output truncated to fit context...]"
                pruned.append(compact_msg)
            else:
                pruned.append(msg)
        return pruned

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        opts: VisualAgentOptions = self.options
        track = opts.track
        max_turns = 1 if track == "A0" else int(opts.max_turns)
        max_previews = int(opts.max_previews) if track in ("V", "VB", "VR", "S") else 0
        api_base = opts.api_base or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL") or ""
        api_key = os.environ.get(opts.api_key_env) or os.environ.get("OPENAI_API_KEY") or ""
        model = (self.model_name or "").removeprefix("openai/")
        if not api_base or not api_key or not model:
            raise RuntimeError(f"Missing api_base/api_key/model (model={model})")
        use_native_tools = any(k in model.lower() for k in ("gemini", "claude", "opus", "qwen", "kimi", "glm", "minimax", "deepseek"))
        native_tools = _build_native_tools(track, max_previews) if use_native_tools else None

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        local_pub_meta = self.logs_dir / "public_meta.json"
        await environment.download_file("/inputs/public_meta.json", local_pub_meta)
        pub_meta = json.loads(local_pub_meta.read_text())
        task_id = str(pub_meta.get("task_id", ""))
        slug = f"vr_{task_id.lower()}"
        host_private_scene = pathlib.Path(opts.tasks_dir) / slug / "tests" / "private_scene.json" if opts.tasks_dir else None

        if track == "S":
            init_meta = {"mode": "structured_state_pixel_free"}
            if host_private_scene is None or not host_private_scene.exists():
                raise RuntimeError("Track S requires host_private_scene")
            # Enforce strict zero-pixel isolation: remove /inputs/scene.png before Turn 1!
            rc_rm, _, err_rm = await _safe_exec(
                environment,
                "rm -f /inputs/scene.png && test ! -e /inputs/scene.png",
                timeout_sec=10,
            )
            if rc_rm != 0:
                raise RuntimeError(f"Track S failed to remove /inputs/scene.png: {err_rm}")
            zero_cand_local = self.logs_dir / "cand_init_zero.json"
            ctrl_names = pub_meta.get("control_names") or [f"u{i}" for i in range(1, 9)]
            zero_cand_local.write_text(json.dumps({"controls": {c: 0.0 for c in ctrl_names}}, indent=2))
            local_s0 = self.logs_dir / "state_00.json"
            proc0 = await asyncio.to_thread(
                subprocess.run,
                ["python3.12", str(HOST_PREVIEW_SCRIPT),
                 "--scene", str(host_private_scene),
                 "--candidate", str(zero_cand_local),
                 "--state-only", "--out", str(local_s0)],
                capture_output=True, text=True, timeout=90,
            )
            if proc0.returncode != 0 or not local_s0.exists():
                raise RuntimeError(f"Track S initial state failed: {proc0.stderr or proc0.stdout}")
            await environment.upload_file(local_s0, "/workspace/state_0.json")
            s0_txt = local_s0.read_text()
            state_note = (
                f"\n[Structured State Track S — Pixel-Free Exact Numerical Observations]\n"
                f"Note: /inputs/scene.png has been removed from the container in Track S; solve using exact numerical states only.\n"
                f"Initial physical state at u = 0 (saved to /workspace/state_0.json):\n{s0_txt}\n"
                f"You may call `query_state` up to {max_previews} times to observe exact x(u) before calling `submit`."
            )
            messages = [
                {"role": "system", "content": _system_prompt(track, max_turns, max_previews, native_tools=use_native_tools, wall_budget_sec=int(opts.wall_budget_sec))},
                {"role": "user", "content": instruction + state_note},
            ]
        else:
            local_init_png = self.logs_dir / "init_scene.png"
            init_b64, init_meta = await _prep_and_encode_png_in_env(
                environment, "/inputs/scene.png", local_init_png, crop=None, max_dim=opts.max_image_dim
            )

            dim_note = (
                f"\n[Image Dimensions] /inputs/scene.png original size = {init_meta['orig_size'][0]}x{init_meta['orig_size'][1]} px.\n"
                f"Call `submit` explicitly with your final control vector when finished."
            )
            if track == "VR":
                if host_private_scene is None or not host_private_scene.exists():
                    raise RuntimeError("Track VR requires host_private_scene")
                zero_cand_local = self.logs_dir / "cand_init_zero.json"
                ctrl_names = pub_meta.get("control_names") or [f"u{i}" for i in range(1, 9)]
                zero_cand_local.write_text(json.dumps({"controls": {c: 0.0 for c in ctrl_names}}, indent=2))
                local_ro0 = self.logs_dir / "readout_00.json"
                proc_ro0 = await asyncio.to_thread(
                    subprocess.run,
                    ["python3.12", str(HOST_PREVIEW_SCRIPT),
                     "--scene", str(host_private_scene),
                     "--candidate", str(zero_cand_local),
                     "--readout-only", "--frame-idx", "0",
                     "--readout-out", str(local_ro0)],
                    capture_output=True, text=True, timeout=90,
                )
                if proc_ro0.returncode != 0 or not local_ro0.exists():
                    raise RuntimeError(f"Track VR initial readout failed: {proc_ro0.stderr or proc_ro0.stdout}")
                await environment.upload_file(local_ro0, "/workspace/readout_0.json")
                dim_note += (
                    f"\n[Observable Readout Transcription — Frame 0 (saved to /workspace/readout_0.json)]\n"
                    f"{local_ro0.read_text()}\n"
                )
            messages = [
                {"role": "system", "content": _system_prompt(track, max_turns, max_previews, native_tools=use_native_tools, wall_budget_sec=int(opts.wall_budget_sec))},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction + dim_note},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{init_b64}"}},
                    ],
                },
            ]

        traj_steps: List[Dict[str, Any]] = []
        total_in_tok = 0
        total_out_tok = 0
        n_bash = 0
        n_previews = 0
        batch_used = False
        n_view = 0
        n_invalid = 0
        status = "max_turns"
        err_detail: Optional[str] = None
        submitted = False
        t_start = time.time()

        context.metadata = {"version": "6.0.0", "track": track, "model": model, "max_turns": max_turns, "max_previews": max_previews, "wall_budget_sec": int(opts.wall_budget_sec), "status": "running"}

        wall_budget = int(opts.wall_budget_sec)
        def _turn_footer(turn: int) -> str:
            rem = max_turns - turn
            elapsed_s = int(round(time.time() - t_start))
            rem_s = max(0, wall_budget - elapsed_s)
            extra = ""
            if rem == 1:
                extra += " [FINAL TURN NEXT: remember to call `submit`!]"
            if max_turns >= 50:
                if rem_s <= 300:
                    extra += f" [TIME WARNING: ~{rem_s}s remaining before container timeout; finalize and call `submit`!]"
                return f"(Turn {turn}, previews={n_previews}/{max_previews}, remaining={rem_s}s/{wall_budget}s){extra}"
            return f"(Turn {turn}/{max_turns}, previews={n_previews}/{max_previews}){extra}"

        try:
            for turn in range(1, max_turns + 1):
                req_msgs = self._prune_old_viewed_images(messages, keep_recent=opts.keep_recent_views)
                t0 = time.time()
                resp, err_cat, edet = await asyncio.to_thread(
                    _http_chat_completion,
                    api_base, api_key, model, req_msgs,
                    opts.max_output_tokens, opts.effort_level, opts.http_timeout_sec,
                    native_tools,
                )
                elapsed = round(time.time() - t0, 2)
                if resp is None:
                    status = err_cat or "transport_error"
                    err_detail = edet
                    traj_steps.append({"turn": turn, "elapsed_s": elapsed, "error_category": status, "error": edet})
                    break

                usage = resp.get("usage") or {}
                total_in_tok += int(usage.get("prompt_tokens") or 0)
                total_out_tok += int(usage.get("completion_tokens") or 0)
                context.n_input_tokens = total_in_tok
                context.n_output_tokens = total_out_tok

                choice = (resp.get("choices") or [{}])[0]
                msg_obj = choice.get("message") or {}
                content = msg_obj.get("content") or ""
                reasoning = msg_obj.get("reasoning_content") or ""
                finish_reason = choice.get("finish_reason") or ""

                tcalls = msg_obj.get("tool_calls") if isinstance(msg_obj.get("tool_calls"), list) else []
                active_tc_id: Optional[str] = None
                if use_native_tools and len(tcalls) > 0:
                    asst_msg: Dict[str, Any] = {
                        "role": "assistant",
                        "content": msg_obj.get("content"),
                        "tool_calls": tcalls,
                    }
                    if "provider_specific_fields" in msg_obj:
                        asst_msg["provider_specific_fields"] = msg_obj["provider_specific_fields"]
                    if "thinking_blocks" in msg_obj:
                        asst_msg["thinking_blocks"] = msg_obj["thinking_blocks"]
                    messages.append(asst_msg)
                    if len(tcalls) == 1:
                        active_tc_id = str((tcalls[0] or {}).get("id") or "")
                else:
                    messages.append({"role": "assistant", "content": content or "(empty)"})

                def _emit_obs(text: str, image_parts: Optional[List[Dict[str, Any]]] = None) -> None:
                    if active_tc_id:
                        messages.append({"role": "tool", "tool_call_id": active_tc_id, "content": text})
                        if image_parts:
                            messages.append({"role": "user", "content": [{"type": "text", "text": "Attached rendered/viewed image(s) from the tool call above:"}] + image_parts})
                    else:
                        if image_parts:
                            messages.append({"role": "user", "content": [{"type": "text", "text": text}] + image_parts})
                        else:
                            messages.append({"role": "user", "content": text})

                action, encoding, parse_err = parse_canonical_action(msg_obj)
                if action is None:
                    n_invalid += 1
                    obs_txt = (
                        f"INVALID_ACTION ({parse_err}, finish_reason={finish_reason}): "
                        + ("Call EXACTLY ONE tool per turn." if use_native_tools else "Return EXACTLY ONE valid JSON action object.")
                        + f" {_turn_footer(turn)}"
                    )
                    if use_native_tools and len(tcalls) > 0:
                        for tc in tcalls:
                            tc_id = str((tc or {}).get("id") or "")
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs_txt})
                    else:
                        messages.append({"role": "user", "content": obs_txt})
                    traj_steps.append({
                        "turn": turn, "elapsed_s": elapsed, "finish_reason": finish_reason,
                        "encoding": encoding, "parse_error": parse_err,
                        "raw_preview": (content or reasoning)[:600], "action": None,
                        "attempts": resp.get("_attempt_log"),
                    })
                    if track == "A0":
                        status = "invalid_format"
                        break
                    continue

                act_name = str(action.get("action", "")).strip()
                step_rec: Dict[str, Any] = {
                    "turn": turn, "elapsed_s": elapsed, "finish_reason": finish_reason,
                    "encoding": encoding, "action": act_name,
                    "attempts": resp.get("_attempt_log"),
                }

                if act_name == "query_state" or (act_name == "render_preview" and track == "S"):
                    if track != "S" or max_previews <= 0:
                        obs_txt = f"ERROR: query_state is only enabled in track S. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    elif n_previews >= max_previews:
                        obs_txt = f"ERROR: state query budget exhausted ({n_previews}/{max_previews}). Call `submit` with your best solution. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    elif host_private_scene is None or not host_private_scene.exists():
                        obs_txt = "ERROR: host simulator unavailable."
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    else:
                        cand_obj = _extract_cand_dict(action)
                        if cand_obj is None and _has_explicit_controls_arg(action):
                            obs_txt = f"STATE_QUERY_ERROR (does not consume budget): malformed controls_json / controls argument. {_turn_footer(turn)}"
                            _emit_obs(obs_txt)
                            step_rec["obs"] = obs_txt
                            traj_steps.append(step_rec)
                            continue
                        local_cand = self.logs_dir / f"cand_p{n_previews + 1:02d}.json"
                        if cand_obj is not None:
                            local_cand.write_text(json.dumps(cand_obj, indent=2))
                            await environment.upload_file(local_cand, "/workspace/candidate.json")
                        else:
                            cand_path = str(action.get("path", "/workspace/candidate.json")).strip() or "/workspace/candidate.json"
                            rc_c, _, _ = await _safe_exec(environment, f"test -f {json.dumps(cand_path)}", timeout_sec=10)
                            if rc_c != 0:
                                obs_txt = f"ERROR: candidate file not found: {cand_path}. {_turn_footer(turn)}"
                                _emit_obs(obs_txt)
                                step_rec["obs"] = obs_txt
                                traj_steps.append(step_rec)
                                continue
                            await environment.download_file(cand_path, local_cand)
                        local_st = self.logs_dir / f"state_p{n_previews + 1:02d}.json"
                        proc = await asyncio.to_thread(
                            subprocess.run,
                            ["python3.12", str(HOST_PREVIEW_SCRIPT),
                             "--scene", str(host_private_scene),
                             "--candidate", str(local_cand),
                             "--state-only", "--out", str(local_st)],
                            capture_output=True, text=True, timeout=90,
                        )
                        if proc.returncode != 0 or not local_st.exists():
                            err_m = (proc.stderr or proc.stdout or "state query failed").strip()[:400]
                            obs_txt = f"STATE_QUERY_ERROR (does not consume budget): {err_m} {_turn_footer(turn)}"
                            _emit_obs(obs_txt)
                            step_rec["obs"] = obs_txt
                        else:
                            n_previews += 1
                            env_st = f"/workspace/state_{n_previews}.json"
                            await environment.upload_file(local_st, env_st)
                            await environment.upload_file(local_cand, f"/workspace/_snapshots/cand_p{n_previews:02d}.json")
                            obs_txt = f"State query {n_previews}/{max_previews} saved to {env_st}:\n{local_st.read_text()}\n{_turn_footer(turn)}"
                            _emit_obs(obs_txt)
                            step_rec["preview_idx"] = n_previews
                            step_rec["state_path"] = env_st

                elif act_name == "render_preview":
                    if track == "VB":
                        obs_txt = f"ERROR: sequential render_preview is disabled in non-adaptive track VB. Submit up to {max_previews} probe vectors together in a single `render_preview_batch` call. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    elif track not in ("V", "VR") or max_previews <= 0:
                        obs_txt = f"ERROR: render_preview is disabled in track {track}. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    elif n_previews >= max_previews:
                        obs_txt = f"ERROR: preview budget exhausted ({n_previews}/{max_previews}). Call `submit` with your best solution. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    elif host_private_scene is None or not host_private_scene.exists():
                        obs_txt = "ERROR: host simulator unavailable (tasks_dir not configured)."
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    else:
                        cand_obj = _extract_cand_dict(action)
                        if cand_obj is None and _has_explicit_controls_arg(action):
                            obs_txt = f"PREVIEW_ERROR (does not consume budget): malformed controls_json / controls argument. {_turn_footer(turn)}"
                            _emit_obs(obs_txt)
                            step_rec["obs"] = obs_txt
                            traj_steps.append(step_rec)
                            continue
                        local_cand = self.logs_dir / f"cand_p{n_previews + 1:02d}.json"
                        if cand_obj is not None:
                            local_cand.write_text(json.dumps(cand_obj, indent=2))
                            await environment.upload_file(local_cand, "/workspace/candidate.json")
                        else:
                            cand_path = str(action.get("path", "/workspace/candidate.json")).strip() or "/workspace/candidate.json"
                            rc_c, _, _ = await _safe_exec(environment, f"test -f {json.dumps(cand_path)}", timeout_sec=10)
                            if rc_c != 0:
                                obs_txt = f"ERROR: candidate file not found: {cand_path}. {_turn_footer(turn)}"
                                _emit_obs(obs_txt)
                                step_rec["obs"] = obs_txt
                                traj_steps.append(step_rec)
                                continue
                            await environment.download_file(cand_path, local_cand)

                        local_png = self.logs_dir / f"preview_p{n_previews + 1:02d}.png"
                        local_ro = self.logs_dir / f"readout_p{n_previews + 1:02d}.json"
                        cmd_prev = [
                            "python3.12", str(HOST_PREVIEW_SCRIPT),
                            "--scene", str(host_private_scene),
                            "--candidate", str(local_cand),
                            "--out", str(local_png),
                        ]
                        if track == "VR":
                            cmd_prev.extend(["--readout-out", str(local_ro), "--frame-idx", str(n_previews + 1)])
                        proc = await asyncio.to_thread(
                            subprocess.run,
                            cmd_prev,
                            capture_output=True, text=True, timeout=90,
                        )
                        if proc.returncode != 0 or not local_png.exists() or (track == "VR" and not local_ro.exists()):
                            err_m = (proc.stderr or proc.stdout or "render failed").strip()[:400]
                            obs_txt = f"PREVIEW_ERROR (does not consume budget): {err_m} {_turn_footer(turn)}"
                            _emit_obs(obs_txt)
                            step_rec["obs"] = obs_txt
                        else:
                            n_previews += 1
                            env_png = f"/workspace/preview_{n_previews}.png"
                            await environment.upload_file(local_png, env_png)
                            await environment.upload_file(local_cand, f"/workspace/_snapshots/cand_p{n_previews:02d}.json")
                            local_enc = self.logs_dir / f"preview_p{n_previews:02d}_enc.png"
                            pb64, pmeta = await _prep_and_encode_png_in_env(
                                environment, env_png, local_enc, crop=None, max_dim=opts.max_image_dim
                            )
                            obs_txt = f"Preview {n_previews}/{max_previews} rendered to {env_png} (orig={pmeta['orig_size']}). {_turn_footer(turn)}"
                            if track == "VR":
                                env_ro = f"/workspace/readout_{n_previews}.json"
                                await environment.upload_file(local_ro, env_ro)
                                obs_txt += f"\n[Observable Readout Transcription — Frame {n_previews} (saved to {env_ro})]\n{local_ro.read_text()}"
                                step_rec["readout_path"] = env_ro
                            _emit_obs(obs_txt, [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pb64}"}}])
                            step_rec["preview_idx"] = n_previews
                            step_rec["preview_path"] = env_png

                elif act_name == "render_preview_batch":
                    if track != "VB" or max_previews <= 0:
                        obs_txt = f"ERROR: render_preview_batch is only enabled in track VB. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    elif batch_used:
                        obs_txt = f"ERROR: non-adaptive batch already used ({n_previews}/{max_previews} previews rendered). Inspect the rendered PNGs and call `submit`. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    elif host_private_scene is None or not host_private_scene.exists():
                        obs_txt = "ERROR: host simulator unavailable (tasks_dir not configured)."
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    else:
                        raw_list = action.get("controls_list")
                        if raw_list is None and isinstance(action.get("controls_list_json"), str) and action["controls_list_json"].strip():
                            try:
                                raw_list = json.loads(action["controls_list_json"].strip())
                            except Exception:
                                raw_list = None
                        if raw_list is None and isinstance(action.get("controls"), list):
                            raw_list = action.get("controls")
                        if raw_list is None and isinstance(action.get("candidates"), list):
                            raw_list = action.get("candidates")
                        if raw_list is None:
                            bpath = str(action.get("path", "/workspace/candidates_batch.json")).strip() or "/workspace/candidates_batch.json"
                            rc_b, _, _ = await _safe_exec(environment, f"test -f {json.dumps(bpath)}", timeout_sec=10)
                            if rc_b != 0:
                                obs_txt = f"ERROR: provide controls_list (1..{max_previews} dicts) or an existing batch JSON file (not found: {bpath}). {_turn_footer(turn)}"
                                _emit_obs(obs_txt)
                                step_rec["obs"] = obs_txt
                                traj_steps.append(step_rec)
                                continue
                            local_bf = self.logs_dir / "candidates_batch_raw.json"
                            await environment.download_file(bpath, local_bf)
                            try:
                                loaded_b = json.loads(local_bf.read_text())
                                if isinstance(loaded_b, dict):
                                    raw_list = loaded_b.get("controls_list") or loaded_b.get("candidates") or loaded_b.get("controls")
                                else:
                                    raw_list = loaded_b
                            except Exception as e:
                                obs_txt = f"PREVIEW_ERROR (does not consume batch): invalid batch JSON: {e}. {_turn_footer(turn)}"
                                _emit_obs(obs_txt)
                                step_rec["obs"] = obs_txt
                                traj_steps.append(step_rec)
                                continue

                        if not isinstance(raw_list, list) or len(raw_list) < 1 or len(raw_list) > max_previews:
                            obs_txt = f"PREVIEW_ERROR (does not consume batch): controls_list must be a list of 1..{max_previews} control dicts. {_turn_footer(turn)}"
                            _emit_obs(obs_txt)
                            step_rec["obs"] = obs_txt
                        else:
                            norm_cands: List[Dict[str, Any]] = []
                            bad_item = False
                            for item in raw_list:
                                if not isinstance(item, dict):
                                    bad_item = True
                                    break
                                if "controls" in item and isinstance(item["controls"], dict):
                                    norm_cands.append({"controls": item["controls"]})
                                else:
                                    norm_cands.append({"controls": item})
                            if bad_item:
                                obs_txt = f"PREVIEW_ERROR (does not consume batch): every entry in controls_list must be a JSON object mapping control names to numbers. {_turn_footer(turn)}"
                                _emit_obs(obs_txt)
                                step_rec["obs"] = obs_txt
                            else:
                                # Render ALL candidates atomically BEFORE exposing any preview PNG.
                                rendered_items: List[Tuple[int, pathlib.Path, pathlib.Path]] = []
                                render_err: Optional[str] = None
                                for idx_b, cobj in enumerate(norm_cands, start=1):
                                    lc = self.logs_dir / f"cand_p{idx_b:02d}.json"
                                    lp = self.logs_dir / f"preview_p{idx_b:02d}.png"
                                    lc.write_text(json.dumps(cobj, indent=2))
                                    proc = await asyncio.to_thread(
                                        subprocess.run,
                                        ["python3.12", str(HOST_PREVIEW_SCRIPT),
                                         "--scene", str(host_private_scene),
                                         "--candidate", str(lc),
                                         "--out", str(lp)],
                                        capture_output=True, text=True, timeout=90,
                                    )
                                    if proc.returncode != 0 or not lp.exists():
                                        render_err = f"item {idx_b}: {(proc.stderr or proc.stdout or 'render failed').strip()[:300]}"
                                        break
                                    rendered_items.append((idx_b, lc, lp))

                                if render_err is not None:
                                    for _, _, lp in rendered_items:
                                        try:
                                            lp.unlink(missing_ok=True)
                                        except Exception:
                                            pass
                                    obs_txt = f"PREVIEW_ERROR (does not consume batch): {render_err}. {_turn_footer(turn)}"
                                    _emit_obs(obs_txt)
                                    step_rec["obs"] = obs_txt
                                else:
                                    batch_used = True
                                    n_previews = len(rendered_items)
                                    content_parts: List[Dict[str, Any]] = []
                                    paths_out: List[str] = []
                                    for idx_b, lc, lp in rendered_items:
                                        env_png = f"/workspace/preview_{idx_b}.png"
                                        await environment.upload_file(lp, env_png)
                                        await environment.upload_file(lc, f"/workspace/_snapshots/cand_p{idx_b:02d}.json")
                                        lenc = self.logs_dir / f"preview_p{idx_b:02d}_enc.png"
                                        pb64, pmeta = await _prep_and_encode_png_in_env(
                                            environment, env_png, lenc, crop=None, max_dim=opts.max_image_dim
                                        )
                                        paths_out.append(env_png)
                                        content_parts.append({"type": "text", "text": f"Batch preview {idx_b}/{n_previews} rendered to {env_png} (orig={pmeta['orig_size']})."})
                                        content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pb64}"}})
                                    header_txt = (
                                        f"Non-adaptive batch complete: {n_previews}/{max_previews} previews rendered simultaneously "
                                        f"to {', '.join(paths_out)}. No further previews may be requested. {_turn_footer(turn)}"
                                    )
                                    _emit_obs(header_txt, content_parts)
                                    step_rec["batch_size"] = n_previews
                                    step_rec["preview_paths"] = paths_out

                elif act_name in ("run_bash", "bash"):
                    if track not in ("V", "VB", "VR", "S", "I"):
                        obs_txt = f"ERROR: run_bash is disabled in track {track}. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    else:
                        n_bash += 1
                        cmd = str(action.get("cmd") or action.get("command") or "")
                        step_rec["cmd"] = cmd[:16000]
                        wrapped_cmd = f"timeout -k 3 {int(opts.bash_timeout_sec)} bash -c {shlex.quote(cmd)}"
                        rc, out_s, err_s = await _safe_exec(
                            environment, wrapped_cmd, cwd="/workspace", timeout_sec=int(opts.bash_timeout_sec) + 8
                        )
                        obs_txt = f"exit_code={rc}\nSTDOUT:\n{out_s[:8000]}\nSTDERR:\n{err_s[:4000]}\n{_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["exit_code"] = rc
                        step_rec["stdout"] = out_s[:4000]
                        step_rec["stderr"] = err_s[:2000]

                elif act_name == "view_image":
                    if track not in ("V", "VB", "VR", "I"):
                        obs_txt = f"ERROR: view_image is disabled in track {track}. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                    else:
                        img_req = str(action.get("path", "")).strip()
                        crop = action.get("crop")
                        norm = pathlib.PurePosixPath(img_req)
                        # Audit #2 P0: Equalized permissions for BOTH Track V and Track I!
                        allowed_prefix = str(norm).startswith("/workspace/") or str(norm).startswith("/inputs/")
                        if not allowed_prefix or ".." in norm.parts:
                            obs_txt = f"ERROR: view_image only permits /inputs/ or /workspace/: {img_req} {_turn_footer(turn)}"
                            _emit_obs(obs_txt)
                            step_rec["obs"] = obs_txt
                        else:
                            rc_f, _, _ = await _safe_exec(environment, f"test -f {json.dumps(str(norm))} && test ! -L {json.dumps(str(norm))}", timeout_sec=10)
                            if rc_f != 0:
                                obs_txt = f"ERROR: image file not found: {norm} {_turn_footer(turn)}"
                                _emit_obs(obs_txt)
                                step_rec["obs"] = obs_txt
                            else:
                                n_view += 1
                                local_v = self.logs_dir / f"view_t{turn:02d}.png"
                                try:
                                    vb64, vmeta = await _prep_and_encode_png_in_env(
                                        environment, str(norm), local_v, crop=crop, max_dim=opts.max_image_dim
                                    )
                                    obs_txt = f"Viewed image {norm} (orig={vmeta['orig_size']}, crop={vmeta['crop']}). {_turn_footer(turn)}"
                                    _emit_obs(obs_txt, [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{vb64}"}}])
                                    step_rec["viewed_path"] = str(norm)
                                    step_rec["crop"] = crop
                                except Exception as e:
                                    obs_txt = f"ERROR: failed to decode PNG {norm}: {e} {_turn_footer(turn)}"
                                    _emit_obs(obs_txt)
                                    step_rec["obs"] = obs_txt

                elif act_name == "draft":
                    if track != "T":
                        obs_txt = f"ERROR: draft is only for track T. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                    else:
                        cand_obj = _extract_cand_dict(action)
                        if cand_obj is not None:
                            local_d = self.logs_dir / f"draft_t{turn:02d}.json"
                            local_d.write_text(json.dumps(cand_obj, indent=2))
                            await environment.upload_file(local_d, f"/workspace/_snapshots/cand_t{turn:02d}.json")
                        obs_txt = f"Draft recorded. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                    step_rec["obs"] = obs_txt

                elif act_name == "submit":
                    cand_obj = _extract_cand_dict(action)
                    if cand_obj is None and _has_explicit_controls_arg(action):
                        n_invalid += 1
                        obs_txt = f"ERROR: malformed controls_json / controls argument in submit; pass a valid non-empty JSON object or omit controls_json to submit from path. {_turn_footer(turn)}"
                        _emit_obs(obs_txt)
                        step_rec["obs"] = obs_txt
                        traj_steps.append(step_rec)
                        continue
                    if cand_obj is not None:
                        local_sub = self.logs_dir / "submitted_answer.json"
                        local_sub.write_text(json.dumps(cand_obj, indent=2))
                        await environment.upload_file(local_sub, "/workspace/submission.json")
                        submitted = True
                        status = "submitted_inline"
                    else:
                        sp = str(action.get("path", "")).strip()
                        if not sp:
                            rc_c, _, _ = await _safe_exec(environment, "test -f /workspace/candidate.json", timeout_sec=10)
                            sp = "/workspace/candidate.json" if rc_c == 0 else "/workspace/submission.json"
                        rc_cp = 0
                        if sp != "/workspace/submission.json":
                            rc_cp, _, _ = await _safe_exec(environment, f"test -f {json.dumps(sp)} && cp {json.dumps(sp)} /workspace/submission.json", timeout_sec=10)
                        if rc_cp != 0:
                            submitted = False
                            status = "missing_submission_file"
                        else:
                            rc_s, _, _ = await _safe_exec(environment, "test -f /workspace/submission.json", timeout_sec=10)
                            submitted = (rc_s == 0)
                            status = "submitted_file" if submitted else "missing_submission_file"
                    if submitted:
                        await _safe_exec(environment, f"echo {json.dumps(status)} > /workspace/.explicit_submit", timeout_sec=10)
                    step_rec["submitted"] = submitted
                    traj_steps.append(step_rec)
                    break

                else:
                    n_invalid += 1
                    obs_txt = f"INVALID_ACTION: unknown action '{act_name}'. {_turn_footer(turn)}"
                    _emit_obs(obs_txt)
                    step_rec["obs"] = obs_txt

                traj_steps.append(step_rec)
                context.metadata.update({
                    "turns": turn, "n_bash": n_bash, "n_previews": n_previews, "n_view": n_view, "n_invalid": n_invalid, "status": "running",
                })
        finally:
            if not submitted:
                await _safe_exec(
                    environment,
                    "if [ -f /workspace/submission.json ]; then mv /workspace/submission.json /workspace/_snapshots/uncommitted_final.json; fi; rm -f /workspace/.explicit_submit",
                    timeout_sec=10,
                )
            context.metadata = {
                "version": "6.0.0",
                "track": track,
                "model": model,
                "max_turns": max_turns,
                "max_previews": max_previews,
                "wall_budget_sec": wall_budget,
                "max_output_tokens": opts.max_output_tokens,
                "turns_used": len(traj_steps),
                "n_bash": n_bash,
                "n_previews": n_previews,
                "n_view": n_view,
                "n_invalid": n_invalid,
                "submitted": submitted,
                "status": status,
                "error_detail": err_detail,
                "wall_sec": round(time.time() - t_start, 2),
                "input_tokens": total_in_tok,
                "output_tokens": total_out_tok,
                "init_image_meta": init_meta,
            }
            (self.logs_dir / "agent_trajectory.json").write_text(
                json.dumps({"summary": context.metadata, "steps": traj_steps}, indent=2, ensure_ascii=False)
            )
