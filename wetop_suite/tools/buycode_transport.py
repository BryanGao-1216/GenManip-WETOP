"""Streaming Responses transport used by the WET-OP Astra policy."""

import getpass
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit

BUYCODE_HOST = "api.buycode.tech"
BUYCODE_MODEL = "gpt-6-astra"
ENDPOINT = "/v1/responses"


class BuyCodeAccessError(RuntimeError):
    """A non-retryable provider error."""

    def __init__(self, status, code, detail, *, account_error):
        super().__init__(f"BuyCode HTTP {status} ({code}): {detail}")
        self.code = code
        self.account_error = account_error


def read_key():
    key = os.environ.get("BUYCODE_API_KEY")
    if key is None:
        if os.environ.get("DISPLAY") and shutil.which("zenity"):
            prompt = subprocess.run(
                ["zenity", "--password", "--title=BuyCode API Key · WET-OP Astra"],
                stdout=subprocess.PIPE,
                text=True,
                check=False,
            )
            key = prompt.stdout.strip() if prompt.returncode == 0 else ""
        elif sys.stdin.isatty():
            key = getpass.getpass("BuyCode API Key: ")
        else:
            raise ValueError("Set BUYCODE_API_KEY or run from an interactive terminal")
    if not key or not all(33 <= ord(c) <= 126 for c in key):
        raise ValueError("Empty or invalid BuyCode API key")
    return key


def connection(timeout):
    proxy = os.getenv("WETOP_BUYCODE_PROXY", "http://127.0.0.1:7897")
    if not proxy or proxy == "direct":
        return http.client.HTTPSConnection(BUYCODE_HOST, timeout=timeout)
    url = urlsplit(proxy)
    if url.scheme != "http" or not url.hostname or url.username or url.password:
        raise ValueError(
            "WETOP_BUYCODE_PROXY must be an http://host:port URL or direct"
        )
    conn = http.client.HTTPSConnection(url.hostname, url.port or 80, timeout=timeout)
    conn.set_tunnel(BUYCODE_HOST, 443)
    return conn


def record(path, item):
    with path.open("a", encoding="utf-8") as dest:
        dest.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def completed_response(res):
    if "application/json" in res.getheader("Content-Type", ""):
        doc = json.load(res)
    else:
        doc = {}
        items = {}
        for line in res:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                continue
            event = json.loads(data)
            kind = event.get("type")
            if kind == "response.output_item.done":
                items[event["output_index"]] = event["item"]
            elif kind == "response.completed":
                doc = event["response"]
                if not doc.get("output"):
                    doc["output"] = [items[i] for i in sorted(items)]
                break
            elif kind in ("error", "response.failed", "response.incomplete"):
                error = (
                    event.get("response", {}).get("error") or event.get("error") or {}
                )
                raise RuntimeError(
                    f"BuyCode stream {kind} ({error.get('code') or event.get('code') or kind})"
                )
    if doc.get("status") != "completed" or not doc.get("output"):
        raise RuntimeError("BuyCode returned no completed output")
    return doc


def response(
    key, payload, audit, label, *, request=None, step=None, retries=2, timeout_s=210
):
    packet = dict(
        payload,
        model=BUYCODE_MODEL,
        reasoning={"effort": "high"},
        store=False,
        stream=True,
    )
    body = json.dumps(
        packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    for attempt in range(retries + 1):
        event = {
            "label": label,
            "attempt": attempt + 1,
            "request": request,
            "step": step,
            "requested_model": BUYCODE_MODEL,
        }
        conn = connection(timeout_s)
        try:
            conn.request("POST", ENDPOINT, body, headers)
            res = conn.getresponse()
            event.update(http=res.status, request_id=res.getheader("x-request-id"))
            if res.status != 200:
                try:
                    err = json.loads(res.read(16384))
                    err = err.get("error", err) if isinstance(err, dict) else {}
                except ValueError:
                    err = {}
                if not isinstance(err, dict):
                    err = {}
                code = str(err.get("code") or err.get("type") or "unknown").replace(
                    key, "[redacted]"
                )[:100]
                detail = str(err.get("message") or "").replace(key, "[redacted]")[:350]
                event.update(code=code, detail=detail)
                account_error = res.status in (401, 402, 403) or any(
                    reason in (code + " " + detail).lower()
                    for reason in (
                        "credit_balance_exhausted",
                        "insufficient_quota",
                        "billing_hard_limit_reached",
                        "余额不足",
                    )
                )
                if account_error or res.status in (400, 404, 413, 422):
                    raise BuyCodeAccessError(
                        res.status, code, detail, account_error=account_error
                    )
                raise RuntimeError(f"BuyCode HTTP {res.status} ({code}): {detail}")
            doc = completed_response(res)
            event.update(
                status=doc["status"],
                response_id=doc.get("id"),
                served_model=doc.get("model"),
                usage=doc.get("usage"),
            )
        except BuyCodeAccessError:
            record(audit, event)
            raise
        except (RuntimeError, OSError, http.client.HTTPException, ValueError) as exc:
            event["failure"] = str(exc).replace(key, "[redacted]")[:350]
            record(audit, event)
            if attempt == retries:
                raise RuntimeError(
                    "BuyCode request failed: " + event["failure"]
                ) from None
        else:
            record(audit, event)
            return doc
        finally:
            conn.close()
        time.sleep(2 ** (attempt + 1))
