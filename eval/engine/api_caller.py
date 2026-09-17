"""
API caller utilities for vision API inference.
"""

import os
import time
import random
import json
import requests

LAST_API_USAGE = {}


def get_last_api_usage():
    return LAST_API_USAGE.copy()


def _set_last_api_usage(usage):
    global LAST_API_USAGE
    LAST_API_USAGE = (usage or {}).copy()

NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404}

API_TIMEOUT = 240
BASE_WAIT_TIME = 1.0
MAX_WAIT_TIME = 15.0
ROUND_ROBIN_429_WAIT_MIN = 5.0
ROUND_ROBIN_429_WAIT_MAX = 10.0
HIGH_TOKEN_THRESHOLD = 25000
DEFAULT_MAX_RETRIES = 2


def _build_payload(model_name: str, messages: list, sampling_params: dict, tools: list = None):
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": sampling_params['temperature'],
        "top_p": sampling_params['top_p'],
        "max_tokens": sampling_params['max_tokens'],
    }

    if tools:
        payload["tools"] = tools
        if "o4-mini" not in model_name:
            payload["parallel_tool_calls"] = False

    return payload


def _add_reasoning_param(payload: dict, model_name: str, end_point: str = None):
    model_lower = model_name.lower()
    is_gemini_model = "gemini" in model_lower
    is_gpt_model = "gpt-5" in model_lower or "o1" in model_lower or "o3" in model_lower

    is_openrouter = False
    if end_point:
        is_openrouter = "openrouter" in end_point.lower()

    if is_gemini_model:
        if is_openrouter:
            reasoning_max_tokens = os.environ.get("REASONING_MAX_TOKENS")
            if reasoning_max_tokens and reasoning_max_tokens.lower() not in ["none", "false", ""]:
                payload["reasoning"] = {
                    "max_tokens": int(reasoning_max_tokens),
                    "exclude": False
                }
        else:
            reasoning_effort = os.environ.get("REASONING_EFFORT")
            if reasoning_effort and reasoning_effort.lower() not in ["none", "false", ""]:
                payload["reasoning_effort"] = reasoning_effort
    elif is_gpt_model:
        reasoning_effort = os.environ.get("REASONING_EFFORT")
        if reasoning_effort and reasoning_effort.lower() not in ["none", "false", ""]:
            payload["reasoning_effort"] = reasoning_effort


def _make_api_request(end_point: str, headers: dict, payload: dict, api_name: str = "API"):
    try:
        response = requests.post(end_point, headers=headers, json=payload, timeout=API_TIMEOUT)
        if response.status_code == 429:
            return response, "429"
        return response, None
    except requests.exceptions.Timeout:
        print(f"[{api_name}] API timeout")
        return None, "timeout"
    except requests.exceptions.RequestException as e:
        print(f"[{api_name}] API call failed: {e}")
        return None, "network"
    except Exception as e:
        print(f"[{api_name}] Unexpected error: {e}")
        return None, "other"


def _parse_api_response(response, api_name: str, attempt: int = 0, max_attempts: int = 1):
    if response.status_code != 200:
        try:
            error_info = response.json()
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API Error {response.status_code}{attempt_str}: {error_info}")
        except Exception:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API Error {response.status_code}{attempt_str}: {response.text}")
        is_429 = (response.status_code == 429)
        return None, is_429, "http_error"

    try:
        result = response.json()
    except json.JSONDecodeError as e:
        print(f"[{api_name}] Failed to parse JSON response: {e}")
        return None, False, "invalid_format"

    usage = result.get("usage", {})
    _set_last_api_usage(usage)

    if "choices" in result and result["choices"]:
        first_choice = result["choices"][0]
        if first_choice is None:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API returned None in choices[0]{attempt_str}")
            return None, False, "invalid_format"

        if not isinstance(first_choice, dict) or "message" not in first_choice:
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API response missing 'message' field in choices[0]{attempt_str}")
            print(f"[{api_name}] choices[0] content: {first_choice}")
            return None, False, "invalid_format"

        message = first_choice["message"]
        if message is None or not isinstance(message, dict):
            attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
            print(f"[{api_name}] API returned invalid message type{attempt_str}: {type(message)}")
            return None, False, "invalid_format"

        if "tool_calls" in message and message["tool_calls"]:
            return message, False, None

        content = message.get("content")
        if content and content.strip():
            if "reasoning_details" in message or "reasoning" in message:
                return message, False, None
            return content, False, None
        attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
        print(f"[{api_name}] API returned empty content{attempt_str}")
        if max_attempts > 1:
            try:
                print(f"[{api_name}] Empty message detail: {json.dumps(message, ensure_ascii=False)}")
            except Exception:
                print(f"[{api_name}] Empty message detail: {message}")
        return None, False, "empty_content"

    if "choices" in result and len(result["choices"]) == 0:
        attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
        print(f"[{api_name}] Model refused to generate (empty choices){attempt_str}")
        usage = result.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        print(f"[{api_name}] Usage: prompt_tokens={prompt_tokens}, completion_tokens={completion_tokens}")
        if "error" in result:
            print(f"[{api_name}] Error details: {result['error']}")
        if prompt_tokens > HIGH_TOKEN_THRESHOLD:
            print(f"[{api_name}] Warning: Very high prompt_tokens ({prompt_tokens}), may have hit token limit")
        print(f"[{api_name}] Possible causes: content filtering, safety policy, token limit, or model overload")
        return None, False, "empty_choices"

    attempt_str = f" on attempt {attempt + 1}/{max_attempts}" if max_attempts > 1 else ""
    print(f"[{api_name}] Invalid API response format{attempt_str}: {result}")
    return None, False, "invalid_format"


def _try_single_attempt(api_key: str, end_point: str, model_name: str, messages: list,
                        sampling_params: dict, api_name: str = "API", tools: list = None):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = _build_payload(model_name, messages, sampling_params, tools)
    _add_reasoning_param(payload, model_name, end_point)
    response, request_error = _make_api_request(end_point, headers, payload, api_name)

    if request_error == "429" or (response and response.status_code == 429):
        wait_time = ROUND_ROBIN_429_WAIT_MIN + random.uniform(0, ROUND_ROBIN_429_WAIT_MAX - ROUND_ROBIN_429_WAIT_MIN)
        print(f"[{api_name}] API rate limit hit (429), waiting {wait_time:.2f} seconds before trying other API")
        time.sleep(wait_time)
        return (None, True, f"{api_name}: HTTP 429 (rate limit)")

    if request_error:
        error_msg = f"{api_name}: {request_error}"
        print(f"[{api_name}] Request failed: {request_error}")
        return (None, False, error_msg)

    result, is_429, error_type = _parse_api_response(response, api_name, attempt=0, max_attempts=1)

    error_info = None
    if result is None:
        if error_type == "http_error":
            try:
                error_detail = response.json() if response else {}
                error_info = f"{api_name}: HTTP {response.status_code} - {error_detail.get('error', {}).get('message', str(error_detail))}"
            except Exception:
                error_info = f"{api_name}: HTTP {response.status_code}"
        elif error_type:
            error_info = f"{api_name}: {error_type}"

    return (result, is_429, error_info)


def _try_single_api(api_key: str, end_point: str, model_name: str, messages: list,
                    sampling_params: dict, max_retries: int, api_name: str = "API", tools: list = None):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = _build_payload(model_name, messages, sampling_params, tools)
    _add_reasoning_param(payload, model_name, end_point)

    for attempt in range(max_retries):
        response, request_error = _make_api_request(end_point, headers, payload, api_name)

        if request_error:
            if attempt < max_retries - 1:
                time.sleep(BASE_WAIT_TIME)
                continue
            return None

        if response.status_code == 429:
            wait_time = BASE_WAIT_TIME * (2 ** attempt) + random.uniform(0, 1)
            wait_time = min(wait_time, MAX_WAIT_TIME)
            print(f"[{api_name}] API rate limit hit on attempt {attempt + 1}/{max_retries}. Waiting {wait_time:.2f} seconds before retrying.")
            time.sleep(wait_time)
            continue

        result, is_429, error_type = _parse_api_response(response, api_name, attempt=attempt, max_attempts=max_retries)
        if result is not None:
            return result
        if error_type == "empty_choices":
            return None
        if error_type == "http_error" and response and response.status_code in NON_RETRYABLE_STATUS_CODES:
            return None
        if attempt < max_retries - 1:
            time.sleep(BASE_WAIT_TIME)
            continue
        return None

    return None


def call_vision_api(model_name: str, messages: list, sampling_params: dict, max_retries: int = None, tools: list = None):
    if max_retries is None:
        max_retries = DEFAULT_MAX_RETRIES

    api_key_1 = os.environ.get("REASONING_API_KEY")
    end_point_1 = os.environ.get("REASONING_END_POINT") or "https://api.openai.com/v1"
    if not api_key_1:
        raise ValueError("REASONING_API_KEY must be set.")

    api_key_2 = os.environ.get("REASONING_API_KEY_2")
    end_point_2 = os.environ.get("REASONING_END_POINT_2")

    def _ensure_chat_completions(ep):
        if ep and not ep.rstrip("/").endswith("/chat/completions"):
            return ep.rstrip("/") + "/chat/completions"
        return ep

    end_point_1 = _ensure_chat_completions(end_point_1)
    end_point_2 = _ensure_chat_completions(end_point_2)
    has_fallback = bool(api_key_2 and end_point_2)

    if has_fallback:
        print(f"[API Round-Robin] Starting round-robin polling with {max_retries} total attempts (shared between both APIs)")
        consecutive_429_count = 0
        all_errors = []

        for attempt in range(max_retries):
            result_1, is_429_1, error_1 = _try_single_attempt(api_key_1, end_point_1, model_name, messages,
                                                              sampling_params, api_name="Primary API", tools=tools)
            if result_1 is not None:
                return result_1
            if error_1:
                all_errors.append(f"Round {attempt + 1}: {error_1}")

            result_2, is_429_2, error_2 = _try_single_attempt(api_key_2, end_point_2, model_name, messages,
                                                              sampling_params, api_name="Fallback API", tools=tools)
            if result_2 is not None:
                return result_2
            if error_2:
                all_errors.append(f"Round {attempt + 1}: {error_2}")

            if is_429_1 and is_429_2:
                consecutive_429_count += 1
                extra_wait = min(consecutive_429_count * 5, 15)
                print(f"[API Round-Robin] Both APIs rate-limited (429), waiting {extra_wait} seconds before next round")
                if attempt < max_retries - 1:
                    time.sleep(extra_wait)
            else:
                consecutive_429_count = 0
                if attempt < max_retries - 1:
                    time.sleep(1)

        error_summary = "All API attempts failed (both primary and fallback)"
        if all_errors:
            error_summary += f". Errors: {'; '.join(all_errors)}"
        print(f"[API Round-Robin] {error_summary}")
        return f"Error: {error_summary}"

    print(f"[API] No fallback API configured, using primary API with {max_retries} retries")
    result = _try_single_api(api_key_1, end_point_1, model_name, messages, sampling_params,
                             max_retries, api_name="Primary API", tools=tools)
    if result is not None:
        return result
    print(f"[API] Primary API failed after {max_retries} attempts")
    return "Error: All API attempts failed (primary API only)"