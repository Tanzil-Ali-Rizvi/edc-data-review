"""Runs the three AE coders on coding/verbatims.yaml and writes results/coding.{json,md}.

The LLM coder (gpt-oss-120b on Groq, through my llm-gateway) needs GROQ_API_KEY; without it only the autoencoder and
fuzzy coders run. Every 4th verbatim was used while writing the prompt (dev); the rest are held out (test).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edc.coding import Dictionary, llm_code, load_verbatims, score  # noqa: E402

MODEL = os.getenv("CODING_MODEL", "openai/gpt-oss-120b")
PAUSE_S = float(os.getenv("CODING_PAUSE_S", "45"))  # Groq's free tier allows 8K tokens a minute; one call is ~4K


class GatewayChat:
    def __init__(self) -> None:
        from llmgw.config import GatewayConfig
        from llmgw.gateway import Gateway

        self.gw = Gateway(GatewayConfig.model_validate({
            "providers": {"groq": {"type": "openai", "base_url": "https://api.groq.com/openai/v1",
                                   "api_key_env": "GROQ_API_KEY", "timeout_s": 120,
                                   "models": {MODEL: {"input_per_1m": 0.15, "output_per_1m": 0.60}}}},
            "routes": {"coding": [f"groq/{MODEL}"]}, "default_route": "coding", "database": ":memory:",
            "require_auth": False, "cache": {"enabled": False},
            "retry": {"attempts_per_target": 4, "backoff_s": 2.0, "max_retry_after_s": 60},
        }))  # fmt: skip
        self.calls = 0

    async def chat(self, messages, json_mode=False):
        from llmgw.gateway import GatewayError

        if self.calls:
            await asyncio.sleep(PAUSE_S)
        self.calls += 1
        body = {"model": "coding", "messages": messages, "temperature": 0}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            out = await self.gw.chat(body, None)
        except GatewayError as e:
            print("LLM error:", e.status, e.message[:200], json.dumps(e.extra)[:600], file=sys.stderr)
            return None, 0.0, 0
        data = out.body or {}
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
        return (
            content,
            float(out.headers.get("x-gateway-cost-usd", 0) or 0),
            int((data.get("usage") or {}).get("total_tokens", 0)),
        )


def table(res: dict) -> list[str]:
    lines = ["| Coder | Split | Correct | Miscoded (silently wrong) | Left for the coder |", "|---|---|---|---|---|"]
    for name, by_split in res["coders"].items():
        for split, s in by_split.items():
            lines.append(
                f"| {name} | {split} ({s['n']}) | **{s['accuracy']:.0%}** | {s['miscoded']} | {s['to_coder']} |"
            )
    return lines


async def main() -> None:
    d = Dictionary()
    rows = load_verbatims()
    res: dict = {"model": MODEL, "verbatims": len(rows), "coders": {}, "items": []}
    splits = {s: [r for r in rows if r["split"] == s] for s in ("dev", "test")}
    coded_all = {"autoencoder": [d.autoencode(r["verbatim"]) for r in rows],
                 "fuzzy match": [d.fuzzy(r["verbatim"]) for r in rows]}  # fmt: skip
    if os.getenv("GROQ_API_KEY"):
        coded, usage = await llm_code([r["verbatim"] for r in rows], d, GatewayChat())
        if usage["errors"] > usage["calls"] / 2:
            sys.exit(
                f"LLM coder failed on {usage['errors']} of {usage['calls']} calls (see errors above); results not written"
            )
        coded_all["autoencoder + LLM"] = coded
        res["llm_usage"] = usage
    for name, coded in coded_all.items():
        by = {c.verbatim: c for c in coded}
        res["coders"][name] = {s: score(rs, [by[r["verbatim"]] for r in rs]) for s, rs in splits.items()}
    for r in rows:
        res["items"].append({**r, **{n: {"pt": {c.verbatim: c for c in cs}[r["verbatim"]].pt,
                                         "llt": {c.verbatim: c for c in cs}[r["verbatim"]].llt,
                                         "note": {c.verbatim: c for c in cs}[r["verbatim"]].note}
                                     for n, cs in coded_all.items()}})  # fmt: skip
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "coding.json").write_text(json.dumps(res, indent=1))
    md = ["# AE coding: autoencoder vs fuzzy matching vs LLM-assisted", "",
          f"{len(rows)} verbatims written the way sites type them (misspellings, abbreviations, lay terms, two events "
          "in one entry), each labelled with the MedDRA PT a coder would choose, or QUERY.", ""] + table(res)  # fmt: skip
    if "llm_usage" in res:
        u = res["llm_usage"]
        md += ["", f"LLM: {MODEL}, {u['calls']} calls, {u['tokens']:,} tokens, ${u['cost_usd']:.4f}."]
    (out / "coding.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    asyncio.run(main())
