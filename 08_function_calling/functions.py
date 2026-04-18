# functions.py
# Function Calling Helper Functions
# Pairs with functions.R
# Tim Fraser

# This script contains functions used for multi-agent orchestration with function calling in Python.

# 0. SETUP ###################################

## 0.1 Load Packages #################################

import requests  # for HTTP requests
import json      # for working with JSON
import pandas as pd  # for data manipulation
import sys       # for stack frame inspection
import time      # for simple polling/retry

# If you haven't already, install these packages...
# pip install requests pandas

## 0.2 Configuration #################################

# Default model and Ollama connection
DEFAULT_MODEL = "gemma3:4b"
PORT = 11434
OLLAMA_HOST = f"http://localhost:{PORT}"
CHAT_URL = f"{OLLAMA_HOST}/api/chat"
REQUEST_TIMEOUT = 300  # seconds; avoid hanging indefinitely on network/model issues
OLLAMA_TAGS_URL = f"{OLLAMA_HOST}/api/tags"


def ensure_ollama_available(max_wait_seconds: int = 15, poll_interval_seconds: float = 0.5) -> None:
    """
    Fail fast with a helpful message if Ollama isn't reachable.
    """
    deadline = time.time() + max_wait_seconds
    last_err = None
    while time.time() < deadline:
        try:
            r = requests.get(OLLAMA_TAGS_URL, timeout=5)
            if r.ok:
                return
        except Exception as e:
            last_err = e
        time.sleep(poll_interval_seconds)

    raise RuntimeError(
        "Ollama is not reachable at localhost:11434. "
        "Start it first with: `python 08_function_calling/01_ollama.py`.\n"
        f"Last error: {last_err}"
    )


def _ollama_error_text(response):
    try:
        return response.json().get("error", "") or response.text or ""
    except (ValueError, json.JSONDecodeError):
        return response.text or ""


def _tools_unsupported_by_model(error_text):
    e = (error_text or "").lower()
    return "does not support tools" in e or (
        "tool" in e and "not support" in e
    )


def _extract_json_object(text):
    """Find and parse the first JSON object in model output (allows extra prose or fences)."""
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response")
    return json.loads(text[start : end + 1])


def _parse_tool_call_from_content(content, allowed_names):
    data = _extract_json_object(content)
    name = data.get("name")
    args = data.get("arguments")
    if name not in allowed_names:
        raise ValueError(f"Unknown tool name {name!r}; expected one of {allowed_names}")
    if args is None:
        args = {}
    if isinstance(args, str):
        args = json.loads(args)
    return name, args


def _execute_tool_calls(tool_calls):
    """Mutate each tool_call with an 'output' key by running the named function from caller globals."""
    for tool_call in tool_calls:
        func_name = tool_call["function"]["name"]
        raw_args = tool_call["function"].get("arguments", {})
        func_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

        func = globals().get(func_name)
        if func is None:
            for depth in range(1, 6):
                try:
                    frame = sys._getframe(depth)
                    func = frame.f_globals.get(func_name)
                    if func is not None:
                        break
                except ValueError:
                    break
        if func:
            tool_call["output"] = func(**func_args)
        else:
            tool_call["output"] = None


def _agent_tools_json_fallback(messages, model, tools, output, all):
    """
    Models like gemma3:4b reject POST /api/chat with a tools array (400).
    Ask for a single JSON object {"name": ..., "arguments": {...}} and run the tool locally.
    """
    allowed = {t["function"]["name"] for t in tools}
    catalog = json.dumps(tools, indent=2)
    system = (
        "You must choose exactly one tool call and reply with ONLY one JSON object (no markdown fences).\n"
        'Shape: {"name": "<function_name>", "arguments": { ... }}\n'
        "The arguments object must match the tool's parameters.\n"
        "Available tools (JSON Schema style):\n"
        f"{catalog}"
    )
    fb_messages = [{"role": "system", "content": system}, *messages]
    body = {
        "model": model,
        "messages": fb_messages,
        "stream": False,
        "options": {"num_predict": 500},
    }
    response = requests.post(CHAT_URL, json=body, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    result = response.json()
    content = result.get("message", {}).get("content", "")
    try:
        name, func_args = _parse_tool_call_from_content(content, allowed)
    except (ValueError, json.JSONDecodeError, TypeError) as e:
        raise RuntimeError(
            f"JSON tool fallback failed to parse model output: {e}\nRaw content:\n{content}"
        ) from e

    tool_calls = [{"function": {"name": name, "arguments": func_args}}]
    _execute_tool_calls(tool_calls)
    result["message"]["tool_calls"] = tool_calls

    if all:
        return result
    if output == "tools":
        return tool_calls
    return tool_calls[-1].get("output", content)


# 1. AGENT FUNCTION ###################################

def agent(messages, model=DEFAULT_MODEL, output="text", tools=None, all=False):
    """
    Agent wrapper function that runs a single agent, with or without tools.
    
    Parameters:
    -----------
    messages : list
        List of message dictionaries with 'role' and 'content' keys.
        Must follow format: [{"role": "system", "content": "..."}, ...]
    model : str
        The model to be used for the agent (default: "gemma3:4b")
    output : str
        The output format (default: "text")
    tools : list, optional
        List of tool metadata dictionaries for function calling
    all : bool
        If True, return all responses. If False, return only the last response.
    
    Returns:
    --------
    str or list
        The agent's response(s)
    """
    
    # If the agent has NO tools, perform a standard chat
    if tools is None:
        ensure_ollama_available()
        body = {
            "model": model,
            "messages": messages,
            "stream": False,
            # Token cap makes runtime more predictable for students' machines.
            "options": {"num_predict": 500},
        }
        
        response = requests.post(CHAT_URL, json=body, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        result = response.json()
        
        return result["message"]["content"]
    else:
        # If the agent has tools, perform a tool call
        ensure_ollama_available()
        body = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"num_predict": 500},
        }
        
        response = requests.post(CHAT_URL, json=body, timeout=REQUEST_TIMEOUT)
        if not response.ok:
            err = _ollama_error_text(response)
            if response.status_code == 400 and _tools_unsupported_by_model(err):
                return _agent_tools_json_fallback(messages, model, tools, output, all)
            response.raise_for_status()

        result = response.json()

        # For any given tool call, execute the tool call
        if "tool_calls" in result.get("message", {}):
            tool_calls = result["message"]["tool_calls"]
            _execute_tool_calls(tool_calls)

        if all:
            return result
        else:
            # When output="tools", return the tool_calls list with outputs
            # When output="text", return the last tool call output or message content
            if "tool_calls" in result.get("message", {}):
                tool_calls = result["message"]["tool_calls"]
                if output == "tools":
                    return tool_calls
                else:
                    return tool_calls[-1].get("output", result["message"]["content"])
            return result["message"]["content"]


def agent_run(role, task, tools=None, output="text", model=DEFAULT_MODEL):
    """
    Run an agent with a specific role and task.
    
    Parameters:
    -----------
    role : str
        The system prompt defining the agent's role
    task : str
        The user message/task for the agent
    tools : list, optional
        List of tool metadata for function calling
    output : str
        Output format (default: "text")
    model : str
        Model to use (default: DEFAULT_MODEL)
    
    Returns:
    --------
    str
        The agent's response
    """
    
    # Define the messages to be sent to the agent
    messages = [
        {"role": "system", "content": role},
        {"role": "user", "content": task}
    ]
    
    # Run the agent
    resp = agent(messages=messages, model=model, output=output, tools=tools)
    return resp


# 2. DATA CONVERSION FUNCTION ###################################

def df_as_text(df):
    """
    Convert a pandas DataFrame to a markdown table string.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame to convert to text
    
    Returns:
    --------
    str
        A markdown-formatted table string
    """
    
    # Convert DataFrame to markdown table
    # pandas to_markdown() method creates markdown tables
    tab = df.to_markdown(index=False)
    return tab
