#!/usr/bin/env python3
"""
OpenAI Python SDK compatibility E2E test suite for ternary-swar-server.

Usage:
    pip install openai
    python tests/test_openai_compat.py --base-url http://127.0.0.1:8080/v1
"""

import argparse
import sys
from openai import BadRequestError, OpenAI


def main() -> int:
    parser = argparse.ArgumentParser(description="Test ternary-swar-server via OpenAI Python SDK")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="API base URL")
    parser.add_argument("--api-key", default="sk-local", help="Dummy API key")
    parser.add_argument("--model", default=None, help="Model ID (defaults to first from /v1/models)")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=120.0)

    # 1. GET /v1/models
    print("[1/6] Testing GET /v1/models ...")
    models = client.models.list()
    assert len(models.data) >= 1, "No models returned by /v1/models"
    model_id = args.model or models.data[0].id
    print(f"  OK: models={[m.id for m in models.data]} (using {model_id})")

    # 2. Non-streaming chat completion (greedy, temperature=0.0, usage check)
    print("[2/6] Testing POST /v1/chat/completions (non-stream, temperature=0.0) ...")
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": "You are a concise QA Reviewer. Reply in one short sentence."},
            {"role": "user", "content": "Say 'P100 OK'."},
        ],
        temperature=0.0,
        top_p=1.0,
        max_tokens=32,
    )
    assert resp.choices and resp.choices[0].message.role == "assistant"
    content = resp.choices[0].message.content or ""
    assert len(content.strip()) > 0, "Empty completion content"
    assert resp.usage is not None, "Missing usage field"
    assert resp.usage.prompt_tokens > 0
    assert resp.usage.completion_tokens > 0
    assert resp.usage.total_tokens == resp.usage.prompt_tokens + resp.usage.completion_tokens
    print(
        f"  OK: finish={resp.choices[0].finish_reason} "
        f"usage=({resp.usage.prompt_tokens}+{resp.usage.completion_tokens}={resp.usage.total_tokens}) "
        f"content={content[:80]!r}"
    )

    # 3. Non-streaming with sampling (temperature > 0, top_p < 1) + stop sequence
    print("[3/6] Testing POST /v1/chat/completions (temperature=0.4, top_p=0.9, stop) ...")
    resp_s = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3,"},
        ],
        temperature=0.4,
        top_p=0.9,
        max_tokens=48,
        stop=["7"],
        extra_body={"seed": 42},
    )
    content_s = resp_s.choices[0].message.content or ""
    assert "7" not in content_s, f"Stop sequence leaked into output: {content_s!r}"
    print(f"  OK: finish={resp_s.choices[0].finish_reason} content={content_s[:80]!r}")

    # 4. Streaming SSE chat completion with stream_options.include_usage=True
    print("[4/6] Testing POST /v1/chat/completions (stream=True + include_usage) ...")
    stream = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": "日本語で簡潔に答えてください。"},
            {"role": "user", "content": "Tesla P100 の特徴を一言で教えてください。"},
        ],
        temperature=0.0,
        max_tokens=64,
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = []
    finish_reason = None
    stream_usage = None
    for chunk in stream:
        if chunk.usage is not None:
            stream_usage = chunk.usage
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                chunks.append(delta.content)
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
    joined = "".join(chunks)
    assert len(joined.strip()) > 0, "Empty streamed content"
    assert "\ufffd" not in joined, f"Garbled UTF-8 detected: {joined!r}"
    assert finish_reason in ("stop", "length"), f"Unexpected finish_reason: {finish_reason}"
    assert stream_usage is not None and stream_usage.completion_tokens > 0, "Missing stream usage"
    print(
        f"  OK: chunks={len(chunks)} finish={finish_reason} "
        f"usage=({stream_usage.prompt_tokens}+{stream_usage.completion_tokens}={stream_usage.total_tokens}) "
        f"text={joined[:80]!r}"
    )

    # 5. response_format acceptance check (JSON prompt-guided)
    print("[5/6] Testing response_format={'type': 'json_object'} acceptance ...")
    resp_j = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": "Output valid JSON only with key 'ok' set to true."},
            {"role": "user", "content": "Check status."},
        ],
        temperature=0.0,
        max_tokens=48,
        response_format={"type": "json_object"},
    )
    print(f"  OK: content={(resp_j.choices[0].message.content or '')[:80]!r}")

    # 6. Error format check (invalid temperature -> OpenAI BadRequestError 400)
    print("[6/6] Testing OpenAI JSON error format (invalid temperature -> 400) ...")
    try:
        client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "hi"}],
            temperature=-0.5,
        )
        raise AssertionError("Expected BadRequestError for negative temperature")
    except BadRequestError as e:
        assert e.status_code == 400
        assert e.body and isinstance(e.body, dict)
        print(f"  OK: caught BadRequestError(400): {e.body}")

    print("\nALL 6 OPENAI COMPATIBILITY TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
