# app.py
import os
import re
import json
import time
import uuid
import asyncio
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime
from functools import partial

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, AnyUrl
from starlette.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api-tester")

# ========== Configuration ==========
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # change if you prefer
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "results")
HTTP_TIMEOUT = int(os.getenv("HTTP_TIMEOUT", "10"))  # seconds for API calls
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "10"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
CHUNK_PATHS = int(os.getenv("CHUNK_PATHS", "30"))  # how many paths per LLM chunk

if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY is not set. LLM generation will fail until set.")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== FastAPI App ==========
app = FastAPI(title="AI-driven OpenAPI Test Runner", version="1.0")

# ========== Request / Response Models ==========
class RunRequest(BaseModel):
    api_base_url: Optional[str]
    swagger_url: Optional[AnyUrl]
    # optional runtime overrides
    timeout_seconds: Optional[int] = HTTP_TIMEOUT
    run_negative_cases: Optional[bool] = True
    concurrency: Optional[int] = MAX_CONCURRENT_REQUESTS

class TestCase(BaseModel):
    method: str
    endpoint: str
    payload: Optional[Dict[str, Any]] = None
    expected_status: Optional[int] = 200
    headers: Optional[Dict[str, str]] = None
    name: Optional[str] = None
    depends_on: Optional[str] = None  # name/id of dependency

class TestResult(BaseModel):
    id: str
    name: Optional[str]
    method: str
    endpoint: str
    expected_status: int
    received_status: int
    passed: bool
    duration_ms: int
    error: Optional[str] = None
    response_body: Optional[Any] = None

# ========== Helpers: fetch OpenAPI spec ==========
async def try_fetch_spec(swagger_url: str, timeout: int = 10) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.get(swagger_url)
        r.raise_for_status()
        try:
            return r.json()
        except Exception as e:
            # maybe YAML? try to parse as text then YAML
            raise HTTPException(status_code=400, detail=f"Failed to parse JSON from {swagger_url}: {e}")

async def autodiscover_spec(base_url: str, timeout: int = 6) -> Optional[Dict[str, Any]]:
    # common OpenAPI endpoints
    candidates = [
        "/openapi.json",
        "/openapi.yaml",
        "/swagger.json",
        "/v3/api-docs",
        "/swagger/docs/v1",
        "/api-docs"
    ]
    async with httpx.AsyncClient(timeout=timeout) as client:
        for u in candidates:
            url = base_url.rstrip("/") + u
            try:
                r = await client.get(url)
                if r.status_code == 200:
                    try:
                        return r.json()
                    except Exception:
                        continue
            except Exception:
                continue
    return None

# ========== LLM client (OpenAI-compatible HTTP) ==========
def sanitize_json_text(text: str) -> str:
    """
    Attempts to extract the first JSON array/object in text.
    """
    # heuristics: find first { or [
    idx = None
    for i, ch in enumerate(text):
        if ch in ("{", "["):
            idx = i
            break
    if idx is None:
        # fallback: return raw
        return text
    # attempt to find matching braces with a simple counter
    stack = []
    start = idx
    for i in range(idx, len(text)):
        ch = text[i]
        if ch in ("{", "["):
            stack.append(ch)
        elif ch in ("}", "]") and stack:
            opening = stack.pop()
            if not stack:
                snippet = text[start:i + 1]
                return snippet
    # if failed, return whole text
    return text[idx:]

async def call_llm_generate_tests(prompt: str, temperature: float = 0.0, max_tokens: int = 1500) -> str:
    """
    Calls an OpenAI-compatible ChatCompletions endpoint.
    Returns the assistant reply text.
    """
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="LLM API key not configured.")
    url = f"{OPENAI_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": "You are an expert API test generator. Return JSON only."},
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
    # read last assistant message
    text = data["choices"][0]["message"]["content"]
    return text

# ========== Test generation logic ==========
def build_prompt_from_spec_chunk(spec_chunk: Dict[str, Any], run_negative: bool = True) -> str:
    """
    Builds a prompt for the LLM. Keep prompts concise and instruct JSON-only output.
    """
    # include only necessary parts: paths + summary info
    minimal = {"paths": spec_chunk.get("paths", {})}
    prompt = (
        "Given the following OpenAPI paths object, generate a JSON array of test cases.\n"
        "Each test case must be an object with fields: method, endpoint, payload (or null), expected_status (integer), headers (optional), name (optional), depends_on (optional).\n"
        "Include positive happy-path tests for each operation. Also include a few negative tests (missing required fields, wrong types) if run_negative is true.\n"
        "Return JSON ONLY (no commentary, no backticks). Example output:\n"
        '[{"method":"POST","endpoint":"/login","payload":{"email":"a@b.com","password":"pwd"},"expected_status":200,"name":"login-success"}, ...]\n\n'
        "OpenAPI paths object:\n"
        + json.dumps(minimal, default=str) +
        f"\n\nrun_negative_cases: {str(run_negative).lower()}\n\n"
        "Be conservative: limit tests to important cases. Avoid generating calls to external systems. Use plausible but harmless example data."
    )
    return prompt

async def generate_tests_from_spec(spec: Dict[str, Any], run_negative: bool = True) -> List[TestCase]:
    """
    Generate tests by chunking the paths if large, calling the LLM for each chunk,
    then aggregating and validating JSON output.
    """
    paths = spec.get("paths", {}) or {}
    if not paths:
        raise HTTPException(status_code=400, detail="No paths found in OpenAPI spec.")
    path_items = list(paths.items())
    chunks = [dict(paths=dict(path_items[i:i + CHUNK_PATHS])) for i in range(0, len(path_items), CHUNK_PATHS)]
    generated: List[TestCase] = []

    for idx, chunk in enumerate(chunks):
        prompt = build_prompt_from_spec_chunk(chunk, run_negative=run_negative)
        logger.info(f"LLM: calling for chunk {idx+1}/{len(chunks)} ({len(chunk['paths'])} paths)")
        # call LLM
        try:
            raw = await call_llm_generate_tests(prompt)
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=502, detail=f"LLM provider error: {e}")
        # sanitize JSON out of raw text
        json_text = sanitize_json_text(raw)
        try:
            parsed = json.loads(json_text)
            if not isinstance(parsed, list):
                raise ValueError("LLM returned JSON that is not a list.")
            for item in parsed:
                # minimal validation & normalization
                method = item.get("method", "GET").upper()
                endpoint = item.get("endpoint")
                if not endpoint:
                    continue
                expected = int(item.get("expected_status", 200))
                payload = item.get("payload", None)
                headers = item.get("headers", None)
                name = item.get("name", f"{method} {endpoint}")
                depends = item.get("depends_on")
                tc = TestCase(
                    method=method,
                    endpoint=endpoint,
                    payload=payload,
                    expected_status=expected,
                    headers=headers,
                    name=name,
                    depends_on=depends
                )
                generated.append(tc)
        except Exception as e:
            # log and raise so client can see LLM parsing failed
            logger.exception("Failed parsing LLM response")
            raise HTTPException(status_code=500, detail=f"Failed to parse LLM output: {e}\nRaw:\n{raw[:1000]}")
    # deduplicate by method+endpoint+payload signature
    unique = {}
    for t in generated:
        key = (t.method, t.endpoint, json.dumps(t.payload, sort_keys=True) if t.payload else "")
        if key not in unique:
            unique[key] = t
    return list(unique.values())

# ========== Test runner ==========
async def do_request(client: httpx.AsyncClient, base_url: str, test: TestCase, timeout: int) -> TestResult:
    start = time.time()
    url = base_url.rstrip("/") + test.endpoint if test.endpoint.startswith("/") else base_url.rstrip("/") + "/" + test.endpoint
    method = test.method.lower()
    headers = test.headers or {}
    try:
        func = getattr(client, method)
    except AttributeError:
        raise HTTPException(status_code=400, detail=f"Unsupported method {test.method}")
    received_status = -1
    body = None
    error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = await func(url, json=test.payload, headers=headers, timeout=timeout)
            received_status = r.status_code
            # try to parse JSON but fall back to text
            try:
                body = r.json()
            except Exception:
                body = r.text[:4000]
            break
        except Exception as exc:
            error = str(exc)
            await asyncio.sleep(0.5 * (attempt + 1))
            continue
    duration_ms = int((time.time() - start) * 1000)
    passed = (received_status == (test.expected_status or 200))
    tr = TestResult(
        id=str(uuid.uuid4()),
        name=test.name,
        method=test.method,
        endpoint=test.endpoint,
        expected_status=test.expected_status or 200,
        received_status=received_status,
        passed=passed,
        duration_ms=duration_ms,
        error=error,
        response_body=body
    )
    return tr

async def run_test_suite(base_url: str, tests: List[TestCase], concurrency: int = MAX_CONCURRENT_REQUESTS, timeout: int = HTTP_TIMEOUT) -> List[TestResult]:
    # Simple dependency resolution: if a test has depends_on name, run that first (linear)
    # For now, we will run tests with no depends concurrently; dependent tests run sequentially after their dependencies complete.
    # Build map of name -> test
    name_map = {t.name: t for t in tests if t.name}
    # group tests into independent + dependent
    independent = [t for t in tests if not t.depends_on]
    dependent = [t for t in tests if t.depends_on]

    sem = asyncio.Semaphore(concurrency)
    results: List[TestResult] = []

    async with httpx.AsyncClient() as client:
        async def sem_do(t: TestCase):
            async with sem:
                return await do_request(client, base_url, t, timeout)

        # run independent tests concurrently
        logger.info(f"Running {len(independent)} independent tests with concurrency={concurrency}")
        indep_tasks = [asyncio.create_task(sem_do(t)) for t in independent]
        if indep_tasks:
            done = await asyncio.gather(*indep_tasks)
            results.extend(done)

        # run dependent tests sequentially (resolve depends_on by name)
        # Simple approach: if dependency passed, run; otherwise still run but mark as possibly broken
        logger.info(f"Running {len(dependent)} dependent tests sequentially")
        for t in dependent:
            # if dependency exists and passed, run; else still run but you may inject data in future improvements
            dep_name = t.depends_on
            dep_passed = any(r.name == dep_name and r.passed for r in results)
            # (for more complex flows, we would capture response IDs/created resource ids and inject into payload)
            tr = await do_request(client, base_url, t, timeout)
            # attach meta: if dep didn't pass, mark as failed reason
            if dep_name and not dep_passed:
                if tr.passed:
                    # still mark passed, but warn
                    pass
                else:
                    tr.error = (tr.error or "") + f" | dependency {dep_name} did not pass"
            results.append(tr)
    return results

# ========== API endpoint ==========
@app.post("/run-tests")
async def run_tests(req: RunRequest):
    # validate input
    if not req.api_base_url and not req.swagger_url:
        raise HTTPException(status_code=400, detail="Either api_base_url or swagger_url must be provided.")

    # 1) get spec (prefer swagger_url, otherwise try autodiscover)
    spec = None
    if req.swagger_url:
        try:
            spec = await try_fetch_spec(str(req.swagger_url), timeout=10)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to fetch provided swagger_url: {e}")
    else:
        spec = await autodiscover_spec(req.api_base_url, timeout=6)
        if not spec:
            raise HTTPException(status_code=404, detail="Could not auto-discover OpenAPI spec at common endpoints. Provide swagger_url.")

    # 2) generate tests using LLM
    try:
        tests = await generate_tests_from_spec(spec, run_negative=req.run_negative_cases)
    except HTTPException as e:
        # bubble up LLM parse issues
        raise e
    except Exception as e:
        logger.exception("Test generation failed")
        raise HTTPException(status_code=500, detail=f"Test generation failed: {e}")

    if not tests:
        raise HTTPException(status_code=500, detail="No tests generated by LLM.")

    # 3) execute tests (use provided base_url if given; otherwise attempt to use servers[] from spec)
    base_url = req.api_base_url
    if not base_url:
        servers = spec.get("servers", [])
        if servers:
            base_url = servers[0].get("url")
    if not base_url:
        raise HTTPException(status_code=400, detail="No api_base_url provided and no servers[] entry found in spec.")

    # run
    concurrency = min(req.concurrency or MAX_CONCURRENT_REQUESTS, MAX_CONCURRENT_REQUESTS)
    try:
        results = await run_test_suite(base_url, tests, concurrency=concurrency, timeout=req.timeout_seconds or HTTP_TIMEOUT)
    except Exception as e:
        logger.exception("Running tests failed")
        raise HTTPException(status_code=500, detail=f"Running tests failed: {e}")

    # 4) persist and return
    out = {
        "status": "completed",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "api_base_url": base_url,
        "total_tests": len(tests),
        "results_summary": {
            "passed": sum(1 for r in results if r.passed),
            "failed": sum(1 for r in results if not r.passed)
        },
        "results": [r.dict() for r in results]
    }
    fname = os.path.join(OUTPUT_DIR, f"results_{int(time.time())}.json")
    with open(fname, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    logger.info(f"Saved results to {fname}")

    return JSONResponse(content=out)
