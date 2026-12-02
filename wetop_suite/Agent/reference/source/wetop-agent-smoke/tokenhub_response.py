"""Streaming JSON responses for WET-OP robot inference."""
import http.client
import json
import re

MODEL = "gpt-6.2-astra"
HOST = "tokenhub.infplacex.com"


def http_failure(host, response):
    # Log short machine-readable error codes without saving a response body or headers.
    detail = []
    retry = response.getheader("Retry-After", "")
    if retry.isdecimal() and len(retry) <= 6:
        detail.append(f"retry after {retry}s")
    if "application/json" in response.getheader("Content-Type", ""):
        try:
            body = json.loads(response.read(8192))
        except (ValueError, OSError, http.client.HTTPException):
            body = {}
        error = body.get("error", body) if isinstance(body, dict) else {}
        if isinstance(error, dict):
            for field in ("type", "code"):
                code = error.get(field)
                if isinstance(code, str) and re.fullmatch(r"[A-Za-z][A-Za-z_]{0,48}", code):
                    detail.append(f"{field}={code}")
    reason = f" ({', '.join(detail)})" if detail else ""
    return RuntimeError(f"{host} HTTP {response.status}{reason}")


def complete(planner, instructions, content, max_output_tokens=1500, effort="low", *,
             host=HOST, model=MODEL, proxy=None, extra_headers=None, timeout_s=95, previous_messages=()):
    body = json.dumps({
        "model": model, "instructions": instructions, "input": [*previous_messages, {"role": "user", "content": content}],
        "stream": True, "store": False, "max_output_tokens": max_output_tokens, "reasoning": {"effort": effort},
    })
    planner.calls += 1
    conn = http.client.HTTPSConnection(*(proxy or (host,)), timeout=timeout_s)
    if proxy:
        conn.set_tunnel(host, 443)
    parts, usage = [], {}
    stage = "sending request"
    try:
        conn.request("POST", "/v1/responses", body, {"Authorization": "Bearer " + planner.key,
                     "Content-Type": "application/json", "Accept": "text/event-stream", **(extra_headers or {})})
        stage = "waiting for response headers"
        response = conn.getresponse()
        if response.status != 200:
            raise http_failure(host, response)
        stage = "reading response stream"
        complete = False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            item = line[6:].strip()
            if item == b"[DONE]":
                break
            event = json.loads(item)
            kind = event.get("type")
            if kind == "response.output_text.delta":
                parts.append(event.get("delta", ""))
            elif kind == "response.completed":
                complete = True
                usage = event.get("response", {}).get("usage") or {}
            elif kind in ("error", "response.failed", "response.incomplete"):
                raise RuntimeError(f"{host} returned {kind}")
        if not complete:
            raise RuntimeError(f"No completed response from {host}")
    except TimeoutError as error:
        raise TimeoutError(f"{host} timed out while {stage} ({timeout_s}s)") from error
    finally:
        conn.close()
    for key in planner.usage:
        planner.usage[key] += int(usage.get(key) or 0)
    text = "".join(parts).strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    return json.loads(text), usage
