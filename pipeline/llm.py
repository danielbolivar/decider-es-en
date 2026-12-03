"""Tiny async client for a local llama.cpp server (OpenAI-compatible API)."""
from __future__ import annotations

import asyncio
import json
import math
import os

import httpx

URL = os.environ.get("LLM_URL", "http://127.0.0.1:8080")


class LLM:
    def __init__(self, url: str = URL, parallel: int = 4):
        self.url = url
        self.sem = asyncio.Semaphore(parallel)
        self.client = httpx.AsyncClient(timeout=600)

    async def chat(self, messages, temperature=0.9, max_tokens=800, **kw) -> str:
        async with self.sem:
            r = await self.client.post(f"{self.url}/v1/chat/completions", json={
                "messages": messages, "temperature": temperature, "max_tokens": max_tokens, **kw})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

    async def next_token_probs(self, prompt: str, n_probs: int = 20) -> dict[str, float]:
        """Probabilities of the next token after a raw prompt (already chat-templated)."""
        async with self.sem:
            r = await self.client.post(f"{self.url}/completion", json={
                "prompt": prompt, "n_predict": 1, "n_probs": n_probs, "temperature": 0, "cache_prompt": True,
                "post_sampling_probs": False})
            r.raise_for_status()
            j = r.json()
            top = j["completion_probabilities"][0]["top_logprobs"]
            return {t["token"]: math.exp(t["logprob"]) for t in top}

    async def apply_template(self, messages) -> str:
        async with self.sem:
            r = await self.client.post(f"{self.url}/apply-template", json={"messages": messages})
            r.raise_for_status()
            return r.json()["prompt"]


def parse_json_block(text: str):
    """Pull the first JSON array/object out of a model reply."""
    s = text.strip()
    if "```" in s:
        s = s.split("```")[1]
        if s.startswith("json"):
            s = s[4:]
    for o, c in (("[", "]"), ("{", "}")):
        i, j = s.find(o), s.rfind(c)
        if i != -1 and j > i:
            try:
                return json.loads(s[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None
