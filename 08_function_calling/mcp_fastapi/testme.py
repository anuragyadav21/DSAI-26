# testme.py
# Build and Test a Stateless MCP Server (Python)
# Pairs with mcp_plumber/testme.R
# Tim Fraser

# What is an MCP server?
#   MCP = Model Context Protocol — a standard that lets LLMs call external tools
#   over HTTP. Instead of defining tools locally, you host them as endpoints.
#   Any MCP-compatible client (Claude Desktop, Cursor, etc.) can discover and
#   call your tools automatically.
#
# This script walks through:
#   1. What the server looks like (server.py)
#   2. How to run it locally and test it by hand
#   3. How to connect it to an LLM via the Ollama API

# Start the server before running this script:
#   uvicorn server:app --port 8000 --reload
#   (from mcp_fastapi/), or: python runme.py

# 0. SETUP ###################################
print("# 0. SETUP ###################################")

print("Note: Run this script from the mcp_fastapi/ folder.")

# 0.1 Import Libraries #################################
import requests   # for HTTP requests — pip install requests
import json
import os
import runpy     # for executing another Python script
from dotenv import load_dotenv

# 0.2 Environment Variables #################################
# Load the env file to get the CONNECT_SERVER and CONNECT_API_KEY
load_dotenv()

## 0.3 Start Ollama Server (source 01_ollama.py) #################################

# Execute 01_ollama.py as if we were sourcing it in R.
# This will configure environment variables and start `ollama serve` in the background.
# Adjust if needed.
# ollama_script_path = os.path.join(os.getcwd(), "01_ollama.py")
# _ = runpy.run_path(ollama_script_path)

# 0.4 Set the server URL #################################
# Set the server URL
# You can use your local API (if you execut runme.py)
# SERVER = "http://127.0.0.1:8000/mcp"
# Or you can use my deployed API (or update to yours), assuming you provide a Posit Connect viewer API key.
SERVER = "http://127.0.0.1:8000/mcp"

# ── Helper: send one JSON-RPC request ───────────────────────

def mcp_request(method, params=None, id=1):
    body = {"jsonrpc": "2.0", "id": id, "method": method, "params": params or {}}
    resp = requests.post(SERVER, json=body, headers={"Authorization": f"Key {os.getenv('CONNECT_API_KEY')}"})
    resp.raise_for_status()
    return resp.json().get("result")

# 1. HANDSHAKE — initialize ##############################
print("# 1. HANDSHAKE — initialize ##############################")

# Every MCP session begins with an initialize call.
# The server responds with its name, version, and capabilities.

init = mcp_request("initialize", {
    "protocolVersion": "2025-03-26",
    "clientInfo":      {"name": "py-test-client", "version": "0.1.0"},
    "capabilities":    {}
})

print(f"Server: {init['serverInfo']['name']} v {init['serverInfo']['version']}")

# 2. DISCOVER TOOLS — tools/list #########################
print("# 2. DISCOVER TOOLS — tools/list #########################")

# Ask the server what tools it exposes.
tools = mcp_request("tools/list")
print("Available tools:")
for t in tools["tools"]:
    print(f"  - {t['name']}: {t['description']}")

# 3. CALL A TOOL — tools/call ############################
print("# 3. CALL A TOOL — tools/call ############################")

result = mcp_request("tools/call", {
    "name":      "summarize_dataset",
    "arguments": {"dataset_name": "iris"}
})

print(result["content"][0]["text"])


# 4. CONNECT AN LLM TO THE MCP SERVER ####################
print("# 4. CONNECT AN LLM TO THE MCP SERVER ####################")

# So far you've called the MCP server directly.
# Now let the LLM decide *when* to call it and with *what* arguments.
#
# Pattern:
#   a. Pull tool metadata from the server (tools/list)
#   b. Convert to Ollama's expected format
#   c. Pass to the chat API just like local tools
#   d. When the LLM returns a tool_call, POST it to tools/call yourself
#
# Step 4 needs Ollama listening (default http://127.0.0.1:11434). If it is not
# running, we skip 4c–4d instead of crashing with "connection refused".

# OLLAMA_HOST may be set to bind address (e.g. 0.0.0.0:11434); use a client-safe URL for requests.
_ollama_env = os.environ.get("OLLAMA_HOST", "").strip()
if _ollama_env and not _ollama_env.startswith("http"):
    _ollama_env = f"http://{_ollama_env}"
OLLAMA_BASE = (_ollama_env or "http://127.0.0.1:11434").rstrip("/")
CHAT_URL = f"{OLLAMA_BASE}/api/chat"
MODEL = "gemma3:4b"


def ollama_is_running():
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=2)
        return r.ok
    except requests.RequestException:
        return False


## 4a. Fetch tool metadata from the server ---------------
print("# 4a. FETCH TOOL METADATA FROM THE SERVER ####################")
tools_raw = mcp_request("tools/list")["tools"]

## 4b. Convert MCP format → Ollama format ----------------
# MCP uses inputSchema; Ollama uses parameters — they're the same structure.
print("# 4b. CONVERT MCP FORMAT → OLLAMA FORMAT ####################")


def mcp_to_ollama(tool):
    return {
        "type": "function",
        "function": {
            "name":        tool["name"],
            "description": tool["description"],
            "parameters":  tool["inputSchema"]
        }
    }

ollama_tools = [mcp_to_ollama(t) for t in tools_raw]


def _ollama_error_message(resp):
    try:
        return resp.json().get("error", "") or resp.text
    except (ValueError, json.JSONDecodeError):
        return resp.text


def _parse_tool_call_json(content):
    """Extract {\"name\": ..., \"arguments\": ...} from model text (handles optional ``` fences)."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    data = json.loads(text)
    return data["name"], data["arguments"]


def _chat_with_tools_or_fallback(messages):
    """
    Try native Ollama tool calling. Many models (e.g. gemma3:4b) return 400 with
    \"does not support tools\" — then use a JSON-only prompt and parse the reply.
    """
    body = {"model": MODEL, "messages": messages, "tools": ollama_tools, "stream": False}
    resp = requests.post(CHAT_URL, json=body)
    if resp.ok:
        return resp.json(), "native"

    err = _ollama_error_message(resp)
    unsupported = resp.status_code == 400 and (
        "does not support tools" in err.lower()
        or ("tool" in err.lower() and "not support" in err.lower())
    )
    if not unsupported:
        print(f"Ollama error ({resp.status_code}): {err}")
        resp.raise_for_status()

    # Fallback: no tools in API — ask for a single JSON object the client can execute
    fb_system = (
        "You can call one tool: summarize_dataset with argument dataset_name equal to "
        '"mtcars" or "iris". '
        "Reply with ONLY one JSON object, no markdown code fences, no other text. "
        'Format: {"name":"summarize_dataset","arguments":{"dataset_name":"mtcars"}}'
    )
    fb_messages = [
        {"role": "system", "content": fb_system},
        messages[0],
    ]
    body_fb = {"model": MODEL, "messages": fb_messages, "stream": False}
    resp2 = requests.post(CHAT_URL, json=body_fb)
    if not resp2.ok:
        print(f"Ollama error (fallback, {resp2.status_code}): {_ollama_error_message(resp2)}")
    resp2.raise_for_status()
    return resp2.json(), "fallback-json"


if not ollama_is_running():
    print(
        f"Skipping steps 4c–4d: no Ollama API at {OLLAMA_BASE} (connection refused or timeout).\n"
        "Start Ollama, then run this script again — or set OLLAMA_HOST if Ollama runs elsewhere."
    )
else:
    ## 4c. Ask the LLM a question that requires the tool -----
    print("# 4c. ASK THE LLM A QUESTION THAT REQUIRES THE TOOL ####################")
    messages = [{"role": "user", "content": "Give me a summary of the mtcars dataset."}]

    result_llm, tool_mode = _chat_with_tools_or_fallback(messages)
    if tool_mode == "native":
        print("(Used native Ollama tool_calls.)")
    else:
        print(
            "(Model does not support native tools in Ollama — used JSON tool-call fallback.)"
        )

    ## 4d. Execute the tool call against the MCP server ------
    print("# 4d. EXECUTE THE TOOL CALL AGAINST THE MCP SERVER ####################")

    tool_calls = result_llm.get("message", {}).get("tool_calls", [])
    func_name = None
    func_args = None

    if tool_calls:
        tc = tool_calls[0]
        func_name = tc["function"]["name"]
        raw_args = tc["function"]["arguments"]
        func_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    elif tool_mode == "fallback-json":
        content = result_llm.get("message", {}).get("content", "")
        try:
            func_name, func_args = _parse_tool_call_json(content)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"Could not parse tool JSON from model: {e}\nRaw:\n{content}")
            func_name = None

    if func_name and func_args is not None:
        mcp_result = mcp_request("tools/call", {"name": func_name, "arguments": func_args})
        print(f"LLM chose tool: {func_name}")
        print(mcp_result["content"][0]["text"])
    else:
        print("No tool call to execute — try another model or prompt.")
