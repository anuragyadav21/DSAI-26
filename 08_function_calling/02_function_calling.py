# 02_function_calling.py
# Basic Function Calling Example
# Pairs with 02_function_calling.R
# Tim Fraser

# This script demonstrates how to use function calling with an LLM in Python.
# Students will learn how to define functions as tools and execute tool calls.

# Further reading: https://docs.ollama.com/function-calling

# 0. SETUP ###################################

## 0.1 Load Packages #################################

import requests  # for HTTP requests
import json      # for working with JSON

# If you haven't already, install the requests package...
# pip install requests

## 0.2 Configuration #################################

# Select model of interest
# Native Ollama `tools` in the JSON body requires a model that supports tool calling.
# Models like gemma3:4b often return 400; this script falls back to a JSON-only tool reply.
MODEL = "gemma3:4b"

# Set the port where Ollama is running
PORT = 11434
OLLAMA_HOST = f"http://localhost:{PORT}"
CHAT_URL = f"{OLLAMA_HOST}/api/chat"


def _ollama_error_text(resp):
    try:
        return resp.json().get("error", "") or resp.text or ""
    except (ValueError, json.JSONDecodeError):
        return resp.text or ""


def _tools_unsupported(err):
    e = (err or "").lower()
    return "does not support tools" in e or ("tool" in e and "not support" in e)


def _extract_json_object(text):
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
        raise ValueError("No JSON object in model output")
    return json.loads(text[start : end + 1])


# 1. DEFINE A FUNCTION TO BE USED AS A TOOL ###################################

# Define a function to be used as a tool
# This function must be defined in the global scope so it can be called
def add_two_numbers(x, y):
    """
    Add two numbers together.
    
    Parameters:
    -----------
    x : float
        First number
    y : float
        Second number
    
    Returns:
    --------
    float
        Sum of x and y
    """
    return x + y


def multiply_numbers(x, y):
    return x * y


# 2. DEFINE TOOL METADATA ###################################

# Define the tool metadata as a dictionary
# This tells the LLM what the function does and what parameters it needs
tool_add_two_numbers = {
    "type": "function",
    "function": {
        "name": "add_two_numbers",
        "description": "Add two numbers",
        "parameters": {
            "type": "object",
            "required": ["x", "y"],
            "properties": {
                "x": {
                    "type": "number",
                    "description": "first number"
                },
                "y": {
                    "type": "number",
                    "description": "second number"
                }
            }
        }
    }
}

# Define the tool metadata for multiply_numbers
tool_multiply_numbers = {
    "type": "function",
    "function": {
        "name": "multiply_numbers",
        "description": "Multiply two numbers together",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"}
            },
            "required": ["x", "y"]
        }
    }
}

# Tools passed to the model (native API and JSON fallback catalog)
tools = [tool_add_two_numbers, tool_multiply_numbers]

# 3. CREATE CHAT REQUEST WITH TOOLS ###################################

# User question should invoke multiply_numbers (3 * 5 = 15)
messages = [
    {"role": "user", "content": "Multiply 3 and 5"}
]

# Build the request body with tools
body = {
    "model": MODEL,
    "messages": messages,
    "tools": tools,
    "stream": False
}

# Send the request
response = requests.post(CHAT_URL, json=body)
if response.ok:
    result = response.json()
elif response.status_code == 400 and _tools_unsupported(_ollama_error_text(response)):
    # No native tools: ask for one JSON object the client can run locally
    catalog = json.dumps(tools, indent=2)
    fb_system = (
        "You must reply with ONLY one JSON object (no markdown fences).\n"
        'Shape: {"name": "<add_two_numbers or multiply_numbers>", "arguments": {"x": <number>, "y": <number>}}\n'
        "Pick the tool that matches the user's question. Use the definitions below.\n"
        f"Tools:\n{catalog}"
    )
    fb_body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": fb_system},
            *messages,
        ],
        "stream": False,
    }
    response = requests.post(CHAT_URL, json=fb_body)
    response.raise_for_status()
    result = response.json()
    content = result.get("message", {}).get("content", "")
    try:
        parsed = _extract_json_object(content)
        name = parsed["name"]
        args = parsed["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        result = {
            "message": {
                "tool_calls": [
                    {"function": {"name": name, "arguments": args}}
                ]
            }
        }
    except (KeyError, ValueError, json.JSONDecodeError, TypeError) as e:
        raise RuntimeError(
            f"JSON tool fallback failed: {e}\nModel said:\n{content}"
        ) from e
else:
    print(_ollama_error_text(response))
    response.raise_for_status()
    result = response.json()

# 4. EXECUTE THE TOOL CALL ###################################

# Receive back the tool call
# The LLM will return a tool_calls array with the function name and arguments
if "tool_calls" in result.get("message", {}):
    tool_calls = result["message"]["tool_calls"]
    
    # Execute each tool call
    for tool_call in tool_calls:
        func_name = tool_call["function"]["name"]
        raw_args = tool_call["function"].get("arguments", {})
        # Ollama may return tool arguments either as a JSON string or as an already-parsed dict.
        # The R version uses native structured objects, so we mirror that behavior here.
        func_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        
        # Get the function from globals and execute it
        func = globals().get(func_name)
        if func:
            output = func(**func_args)
            print(f"Tool call result: {output}")
            tool_call["output"] = output
else:
    print("No tool calls in response")
