"""Claude API call over plain HTTP with explicit retries."""
import json, os, random, time, urllib.error, urllib.request

RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}

class LLMError(RuntimeError):
    pass

def _post(body):
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                 "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())

def call_claude(system, user, schema, post=_post, attempts=5, sleep=time.sleep):
    body = {"model": os.getenv("RAG_MODEL", "claude-sonnet-5-6"), "max_tokens": 4000,
            "system": system, "messages": [{"role": "user", "content": user}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    for attempt in range(attempts):
        wait = None
        try:
            reply = post(body)
            break
        except urllib.error.HTTPError as e:
            if e.code not in RETRYABLE:
                raise LLMError(f"API error {e.code}: {e.read().decode(errors='replace')}") from e
            header = e.headers.get("retry-after") if e.headers else None
            wait = float(header) if header else None
            error = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            error = e
        if attempt == attempts - 1:
            raise LLMError(f"gave up after {attempts} attempts: {error}")
        sleep(wait if wait is not None else min(2 ** attempt, 30) + random.random())
    if reply.get("stop_reason") != "end_turn":
        raise LLMError(f"unusable response, stop_reason={reply.get('stop_reason')}")
    return "".join(b["text"] for b in reply["content"] if b["type"] == "text")
