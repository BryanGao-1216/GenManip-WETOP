"""Streaming BuyCode Responses with text or tool-call output and a local audit trail."""
import http.client
import json
import time

BUYCODE_HOST = "api.buycode.tech"
BUYCODE_MODEL = "gpt-6-astra"


class BuyCodeAccessError(Exception):
    pass


def record(path, item):
    with path.open("a", encoding="utf-8") as dest:
        dest.write(json.dumps(item, ensure_ascii=False) + "\n")


def response(key, payload, audit, label, *, request=None, step=None, retries=2, timeout_s=210):
    packet = dict(model=BUYCODE_MODEL, reasoning={"effort":"high"}, store=False, stream=True, **payload)
    body = json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",",":")).encode()
    headers = {"Authorization":"Bearer "+key, "Content-Type":"application/json", "Accept":"text/event-stream"}
    for attempt in range(retries+1):
        event = {"label":label,"attempt":attempt+1,"request":request,"step":step,"requested_model":BUYCODE_MODEL}
        conn = http.client.HTTPSConnection("127.0.0.1", 7897, timeout=timeout_s)
        conn.set_tunnel(BUYCODE_HOST, 443)
        try:
            conn.request("POST", "/v1/responses", body, headers)
            res = conn.getresponse()
            event.update(http=res.status,request_id=res.getheader("x-request-id"))
            if res.status != 200:
                try:
                    failure = json.loads(res.read(16384))
                except (ValueError, UnicodeError):
                    failure = {}
                error = failure.get("error",failure) if isinstance(failure,dict) else {}
                if not isinstance(error,dict):
                    error = {}
                code = str(error.get("code") or error.get("type") or "unknown")[:100].replace(key,"[redacted]")
                detail = str(error.get("message",""))[:350].replace(key,"[redacted]")
                event.update(code=code,detail=detail)
                fatal = res.status in (400,401,402,403,404,413,422) or any(
                    word in (code+" "+detail).lower() for word in ("credit_balance_exhausted","insufficient_quota","余额不足"))
                error_type = BuyCodeAccessError if fatal else RuntimeError
                raise error_type(f"BuyCode HTTP {res.status} ({code}): {detail}")
            if "application/json" in res.getheader("Content-Type",""):
                doc = json.load(res)
            else:
                doc = None
                items = {}
                for line in res:
                    if not line.startswith(b"data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == b"[DONE]":
                        continue
                    msg = json.loads(raw)
                    kind = msg.get("type")
                    if kind == "response.output_item.done":
                        items[msg["output_index"]] = msg["item"]
                    elif kind == "response.completed":
                        doc = msg["response"]
                        if not doc.get("output") and items:
                            doc["output"] = [item for _,item in sorted(items.items())]
                        break
                    elif kind in ("error","response.failed","response.incomplete"):
                        error = (msg.get("response",{}).get("error") or msg.get("error") or {}) 
                        code = str(error.get("code") or msg.get("code") or kind)[:100]
                        event.update(code=code,status=kind)
                        raise RuntimeError(f"BuyCode stream {kind} ({code})")
            if not doc or doc.get("status") != "completed" or not doc.get("output"):
                raise RuntimeError("BuyCode returned no completed output")
            event.update(status=doc["status"],response_id=doc.get("id"),served_model=doc.get("model"),usage=doc.get("usage"))
            record(audit,event)
            return doc
        except BuyCodeAccessError:
            record(audit,event)
            raise
        except (RuntimeError,OSError,http.client.HTTPException,ValueError) as exc:
            event["failure"] = str(exc)[:350].replace(key,"[redacted]")
            record(audit,event)
            if attempt == retries:
                raise RuntimeError("BuyCode request failed: "+event["failure"]) from exc
        finally:
            conn.close()
        time.sleep(2**(attempt+1))


def output_json(doc):
    value = "".join(c["text"] for item in doc["output"] if item.get("type") == "message"
                    for c in item["content"] if c.get("type") == "output_text").strip()
    if value.startswith("```"):
        value = "\n".join(value.splitlines()[1:-1])
    return json.loads(value)
