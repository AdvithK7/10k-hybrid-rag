"""LLM calls over plain HTTP (Gemini or Claude) with explicit retries."""
import json, os, random, time, urllib.error, urllib.request

RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}

class LLMError(RuntimeError):
    pass

def _send(url, headers, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={**headers, "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())

def with_retries(send, attempts=5, sleep=time.sleep):
    for attempt in range(attempts):
        wait = None
        try:
            return send()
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

def _post(body):
    return _send("https://api.anthropic.com/v1/messages",
                 {"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                  "anthropic-version": "2023-06-01"}, body)

def call_claude(system, user, schema, post=_post, attempts=5, sleep=time.sleep):
    body = {"model": os.getenv("RAG_MODEL", "claude-sonnet-5-6"), "max_tokens": 4000,
            "system": system, "messages": [{"role": "user", "content": user}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    reply = with_retries(lambda: post(body), attempts, sleep)
    if reply.get("stop_reason") != "end_turn":
        raise LLMError(f"unusable response, stop_reason={reply.get('stop_reason')}")
    return "".join(b["text"] for b in reply["content"] if b["type"] == "text")

def _post_gemini(body):
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    return _send(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                 {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, body)

def call_gemini(system, user, schema, post=_post_gemini, attempts=5, sleep=time.sleep):
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json",
                                 "responseJsonSchema": schema, "maxOutputTokens": 4000}}
    reply = with_retries(lambda: post(body), attempts, sleep)
    candidate = (reply.get("candidates") or [{}])[0]
    if candidate.get("finishReason") != "STOP":
        raise LLMError(f"unusable response, finishReason={candidate.get('finishReason')}")
    return "".join(p.get("text", "") for p in candidate["content"]["parts"] if not p.get("thought"))

def call_llm(system, user, schema):
    """Use Gemini if its key is set, otherwise Claude."""
    call = call_gemini if os.getenv("GEMINI_API_KEY") else call_claude
    return call(system, user, schema)
