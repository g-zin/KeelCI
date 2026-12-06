"""Read-only stdio JSON-RPC 2.0 MCP sidecar for 04_cli_exitcode_router."""

from __future__ import annotations

import json
import sys
from typing import Any

SERVER_NAME = "exit-taxonomy"
TOOL_NAME = "get_exit_codes"
TOOL_SPEC: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": "Return KeelCI exit codes 0..6 and precedence ordering.",
    "annotations": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "inputSchema": {
        "type": "object",
        "properties": {"version": {"type": "string"}},
        "additionalProperties": False,
    },
}

PAYLOAD: dict[str, Any] = {
    "ok": True,
    "codes": {
        "OK": 0,
        "DRIFT_DETECTED": 1,
        "USAGE_CONFIG": 2,
        "CONTRACT_MISMATCH": 3,
        "INCONCLUSIVE": 4,
        "INFRA_ERROR": 5,
        "OVERFIT_WARNING": 6,
    },
    "precedence": [
        "USAGE_CONFIG",
        "INFRA_ERROR",
        "CONTRACT_MISMATCH",
        "OVERFIT_WARNING",
        "DRIFT_DETECTED",
        "INCONCLUSIVE",
        "OK",
    ],
}


def _validate_arguments(arguments: dict[str, Any]) -> str | None:
    schema = TOOL_SPEC.get("inputSchema", {})
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    for req_key in required:
        if req_key not in arguments:
            return f"Missing required argument: {req_key}"
    if schema.get("additionalProperties") is False:
        extra_keys = sorted(k for k in arguments if k not in properties)
        if extra_keys:
            return f"Unexpected arguments: {', '.join(extra_keys)}"
    for key, val in arguments.items():
        prop_schema = properties.get(key)
        if (
            isinstance(prop_schema, dict)
            and prop_schema.get("type") == "string"
            and not isinstance(val, str)
        ):
            return f"Invalid type for argument {key}: expected string"
    return None


def _handle_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method")
    if not isinstance(method, str):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request"},
        }
    if method == "notifications/initialized" or req_id is None:
        return None
    if method not in ("initialize", "ping", "tools/list", "tools/call"):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    raw_params = msg.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected object"},
        }

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": "1.0.0"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [TOOL_SPEC]}}

    raw_name = params.get("name")
    if not isinstance(raw_name, str) or raw_name not in (
        TOOL_NAME,
        f"mcp://{SERVER_NAME}/{TOOL_NAME}",
    ):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown tool: {raw_name}"},
        }
    raw_args = params.get("arguments")
    if raw_args is None:
        arguments: dict[str, Any] = {}
    elif isinstance(raw_args, dict):
        arguments = raw_args
    else:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid arguments: expected object"},
        }
    arg_error = _validate_arguments(arguments)
    if arg_error is not None:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": arg_error},
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "isError": False,
            "structuredContent": PAYLOAD,
            "content": [{"type": "text", "text": json.dumps(PAYLOAD)}],
        },
    }


def main() -> None:
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            resp: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        else:
            if not isinstance(msg, dict):
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request"},
                }
            else:
                resp = _handle_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
