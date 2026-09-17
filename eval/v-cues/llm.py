"""
Thin LLM wrapper used by mentor and actor.

Handles: image encoding to data URIs, message assembly, and robust calls
to an OpenAI-compatible endpoint via
eval.engine.api_caller.call_vision_api.

Two entry points:
    call_llm(system, user_text, image_paths=None, sampling=None) -> str
        For text-only responses (used by mentor, and by actor when tools=None).
    call_llm_fc(system, user_text, image_paths=None, tools=..., ...) -> Union[str, dict]
        For OpenAI function-calling. Returns dict when the assistant emitted a
        tool_call, str otherwise. Matches XSkill's api_model_caller path.
"""

import base64
import io
import os
import sys
from typing import Any, Dict, List, Optional, Union

from PIL import Image


# --------------------------------------------------------------------------
# make eval.engine.api_caller importable regardless of CWD
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EVAL_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

# Load engine/api_caller.py directly, bypassing engine/__init__.py which
# transitively imports qwen_vl_utils (not needed for the text-only path).
import importlib.util as _ilu  # noqa: E402
_API_CALLER_PATH = os.path.join(_EVAL_DIR, "engine", "api_caller.py")
_spec = _ilu.spec_from_file_location("_ours_api_caller", _API_CALLER_PATH)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]
call_vision_api = _mod.call_vision_api  # noqa: E402
get_last_api_usage = _mod.get_last_api_usage  # noqa: E402


DEFAULT_SAMPLING: Dict[str, Any] = {
    "temperature": 0.2,
    "top_p": 0.9,
    "max_tokens": 2048,
}


def _append_usage_log() -> None:
    usage = get_last_api_usage()
    if not usage:
        return
    usage_log_path = os.environ.get("PRISM_USAGE_LOG_PATH")
    if not usage_log_path:
        return
    import json
    entry = {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)),
    }
    with open(usage_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _pil_to_data_uri(img_path: str) -> str:
    img = Image.open(img_path)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _build_messages(
    system: str,
    user_text: str,
    image_paths: Optional[List[str]] = None,
    extra_history: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
    for p in image_paths or []:
        if not os.path.exists(p):
            continue
        user_content.append(
            {"type": "image_url", "image_url": {"url": _pil_to_data_uri(p)}}
        )
    # Claude/Bedrock rejects an empty system content block (HTTP 400); the
    # mentor calls with system="" (its instructions live in the user turn), so
    # only emit a system message when there is actual content.
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    if extra_history:
        msgs.extend(extra_history)
    msgs.append({"role": "user", "content": user_content})
    return msgs


def _extract_text(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        return response.get("content") or ""
    return str(response)


def call_llm(
    system: str,
    user_text: str,
    image_paths: Optional[List[str]] = None,
    model_name: Optional[str] = None,
    sampling: Optional[Dict[str, Any]] = None,
) -> str:
    """Text-only unified LLM call. Returns assistant text (may be empty on failure)."""
    model = model_name or os.environ.get("REASONING_MODEL_NAME") or os.environ.get("PRISM_MODEL")
    if not model:
        raise RuntimeError(
            "ours.llm: model not resolved — set REASONING_MODEL_NAME (or pass model_name)."
        )
    samp = dict(DEFAULT_SAMPLING)
    if sampling:
        samp.update(sampling)
    messages = _build_messages(system, user_text, image_paths)
    resp = call_vision_api(model, messages, samp, tools=None)
    _append_usage_log()
    return _extract_text(resp).strip()


def call_llm_fc(
    system: str,
    user_text: str,
    image_paths: Optional[List[str]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    extra_history: Optional[List[Dict[str, Any]]] = None,
    model_name: Optional[str] = None,
    sampling: Optional[Dict[str, Any]] = None,
) -> Union[str, Dict[str, Any]]:
    """Function-calling LLM call.

    Returns:
        - dict: assistant message with `tool_calls` field (and optional `content`)
        - str:  plain text content (when the assistant did not call a tool)
        - None / empty string on failure
    """
    model = model_name or os.environ.get("REASONING_MODEL_NAME") or os.environ.get("PRISM_MODEL")
    if not model:
        raise RuntimeError(
            "ours.llm: model not resolved — set REASONING_MODEL_NAME (or pass model_name)."
        )
    samp = dict(DEFAULT_SAMPLING)
    if sampling:
        samp.update(sampling)
    messages = _build_messages(system, user_text, image_paths, extra_history=extra_history)
    resp = call_vision_api(model, messages, samp, tools=tools)
    if isinstance(resp, dict) and resp.get("tool_calls"):
        return resp
    return _extract_text(resp).strip()


def call_llm_messages(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    model_name: Optional[str] = None,
    sampling: Optional[Dict[str, Any]] = None,
) -> Union[str, Dict[str, Any]]:
    """Function-calling call over a pre-assembled OpenAI messages list.

    Used by the actor when it owns the running `api_conversation_history`
    (assistant/tool alternation), aligned with XSkill's protocol. Caller
    is responsible for constructing / mutating the messages list; this
    helper is a thin passthrough that mirrors call_llm_fc's return shape.
    """
    model = model_name or os.environ.get("REASONING_MODEL_NAME") or os.environ.get("PRISM_MODEL")
    if not model:
        raise RuntimeError(
            "ours.llm: model not resolved — set REASONING_MODEL_NAME (or pass model_name)."
        )
    samp = dict(DEFAULT_SAMPLING)
    if sampling:
        samp.update(sampling)
    resp = call_vision_api(model, messages, samp, tools=tools)
    if isinstance(resp, dict) and resp.get("tool_calls"):
        return resp
    return _extract_text(resp).strip()


def image_path_to_data_uri(img_path: str) -> str:
    """Public helper — actor uses this to embed tool-returned images."""
    return _pil_to_data_uri(img_path)