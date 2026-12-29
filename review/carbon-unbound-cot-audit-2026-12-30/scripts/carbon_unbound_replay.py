#!/usr/bin/env python3
"""Reference Implementation: Sanctioned Unbound Single-Turn InSys + SSE Early-Abort Replay
for live unencrypted forward Chain-of-Thought (thoughtsTokenCount == 0) on gemini-4-carbon.

Why this works (empirically validated in README.md):
  1. Single-turn InSys placement: placing 2 tiny unrelated plain-text exemplars inside
     `systemInstruction` (instead of synthetic multi-turn `model` turns lacking valid
     thoughtSignatures) cuts residual hidden-thinking routing by ~75% without any JSON
     schema, regex, XML tags, or length forcing.
  2. Native CoT temperature (T=0.7) + plain-ASCII anti-summary instruction: exits both
     Carbon's summary attractor AND polished LaTeX textbook prose (which scores only 46.9/100),
     reaching 76.3-77.3/100 (91-92% of the open-weight native <think> ceiling).
  3. Live SSE early-abort replay: because Carbon's LOW hidden-thinking router is stochastic
     at T=0.7..1.0, streaming with `includeThoughts: true` lets the client detect any
     `{"thought": true}` chunk on packet #1 and abort immediately before retrying.

Environment variables:
  GCP_PROJECT         (required) Google Cloud project ID with Vertex AI enabled
  VERTEX_ACCESS_TOKEN (optional) OAuth2 bearer token; falls back to `gcloud auth print-access-token`
  VERTEX_MODEL        (optional) default: gemini-4-carbon
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

SYS_UNBOUND_INSYS = (
    "Think aloud in raw, informal plain text before giving <answer>FINAL_ANSWER</answer> — "
    "start right away with 'Okay,' or 'Hmm,', jot every intermediate step, branch, and number live in plain ASCII "
    "(no LaTeX, no markdown headings or bullet lists, no retrospective summaries), and double-check slips with 'Wait,'.\n\n"
    "Style examples (completely unrelated problems — follow the raw plain-text scratchpad tone only):\n"
    "Example 1 Q: How many positive integers n <= 50 leave remainder 2 when divided by 5 and are NOT divisible by 3? Give your final answer as an integer.\n"
    "Example 1 A:\n"
    "Okay, let's see. We want n in 1..50 with n = 2 mod 5 and not div by 3.\n"
    "List n = 2 mod 5 up to 50: 2, 7, 12, 17, 22, 27, 32, 37, 42, 47.\n"
    "Wait, how many is that? 5k + 2 for k = 0..9, so 10 numbers. Check 5*9+2 = 47, 5*10+2 = 52 > 50. Yep, 10.\n"
    "Now kick out multiples of 3: 2 no, 7 no, 12 yes (3*4), 17 no, 22 no, 27 yes (3*9), 32 no, 37 no, 42 yes (3*14), 47 no.\n"
    "Wait let me check by CRT just in case: n = 2 mod 5 and 0 mod 3 gives n = 12 mod 15 -> 12, 27, 42 (next is 57 > 50). That's 3.\n"
    "So 10 - 3 = 7. Recount survivors: 2, 7, 17, 22, 32, 37, 47 -> 7. Matches!\n"
    "<answer>7</answer>\n\n"
    "Example 2 Q: A bug starts at 0 on a number line and takes 4 steps, each +1 or -1. How many paths end at 0 without ever visiting a negative integer? Give your final answer as an integer.\n"
    "Example 2 A:\n"
    "Hmm, 4 steps of +1 or -1, start at 0, end at 0, never negative.\n"
    "So we need two +1s and two -1s. Total unconstrained is C(4,2) = 6.\n"
    "Wait, instead of blindly using Catalan C_2, let me trace them directly.\n"
    "First step has to be +1 (since -1 goes negative). Now at 1.\n"
    "From 1, step 2 can be +1 (to 2) -> forced -1, -1 -> (+1,+1,-1,-1), path 0,1,2,1,0, valid.\n"
    "Or step 2 can be -1 (to 0) -> forced +1, -1 -> (+1,-1,+1,-1), path 0,1,0,1,0, valid.\n"
    "Wait, could we go -1 from 0? No. Check Catalan C_2 = 6/3 = 2. Yep, 2 paths.\n"
    "<answer>2</answer>"
)


def get_access_token() -> str:
    env_tok = os.environ.get("VERTEX_ACCESS_TOKEN", "").strip()
    if env_tok:
        return env_tok
    return subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()


def stream_once(project: str, model: str, prompt: str, temp: float, max_tokens: int, abort_on_thought: bool, timeout: int = 300) -> dict:
    url = (
        f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/"
        f"publishers/google/models/{model}:streamGenerateContent?alt=sse"
    )
    body = {
        "systemInstruction": {"parts": [{"text": SYS_UNBOUND_INSYS}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "temperature": temp,
            "thinkingConfig": {"thinkingLevel": "LOW", "includeThoughts": True},
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {get_access_token()}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    vis_chunks, usage, fin, sig_bytes = [], {}, "UNKNOWN", 0
    aborted_early = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            s = raw_line.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            payload = s[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            chunk = json.loads(payload)
            if "usageMetadata" in chunk:
                usage = chunk["usageMetadata"]
            cands = chunk.get("candidates") or []
            if cands:
                if cands[0].get("finishReason"):
                    fin = cands[0]["finishReason"]
                for pt in (cands[0].get("content") or {}).get("parts") or []:
                    if "thoughtSignature" in pt:
                        sig_bytes += len(pt["thoughtSignature"])
                    if pt.get("thought"):
                        if abort_on_thought and not vis_chunks:
                            aborted_early = True
                            break
                    elif "text" in pt:
                        vis_chunks.append(pt["text"])
            if aborted_early:
                break
            if abort_on_thought and not vis_chunks and (usage.get("thoughtsTokenCount") or 0) > 0:
                aborted_early = True
                break
    text = "".join(vis_chunks)
    cot = re.sub(r"<answer>.*?</answer>", "", text, flags=re.S | re.I).strip()
    m_ans = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S | re.I)
    return {
        "aborted_early": aborted_early,
        "finish_reason": "EARLY_ABORT_THOUGHT" if aborted_early else fin,
        "latency_s": round(time.time() - t0, 2),
        "thoughts_tokens": int(usage.get("thoughtsTokenCount") or 0),
        "cand_tokens": int(usage.get("candidatesTokenCount") or 0),
        "thought_sig_bytes": sig_bytes,
        "answer": m_ans[-1].strip() if m_ans else None,
        "cot": cot,
        "raw_text": text,
    }


def generate_unbound_th0(project: str, model: str, prompt: str, max_tokens: int = 24576, temps: tuple[float, ...] = (0.7, 0.85, 1.0)) -> dict:
    attempts = []
    for k, temp in enumerate(temps, 1):
        is_last = k == len(temps)
        res = stream_once(project, model, prompt, temp=temp, max_tokens=max_tokens, abort_on_thought=(not is_last))
        attempts.append({"try": k, "temp": temp, "aborted_early": res["aborted_early"], "thoughts_tokens": res["thoughts_tokens"], "latency_s": res["latency_s"]})
        if not res["aborted_early"]:
            res["attempts"] = attempts
            return res
    raise RuntimeError("Unexpected loop exit")


def main():
    ap = argparse.ArgumentParser(description="Run Unbound Single-Turn InSys + SSE Early-Abort Replay on Vertex AI.")
    ap.add_argument("prompt", help="Problem prompt to solve")
    ap.add_argument("--project", default=os.environ.get("GCP_PROJECT"), help="GCP project ID (or set GCP_PROJECT)")
    ap.add_argument("--model", default=os.environ.get("VERTEX_MODEL", "gemini-4-carbon"))
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--json", action="store_true", help="Print full JSON response")
    args = ap.parse_args()
    if not args.project:
        sys.exit("Error: set GCP_PROJECT or pass --project <PROJECT_ID>")
    out = generate_unbound_th0(args.project, args.model, args.prompt, max_tokens=args.max_tokens)
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"[thoughts_tokens={out['thoughts_tokens']} cand_tokens={out['cand_tokens']} sig={out['thought_sig_bytes']}B latency={out['latency_s']}s tries={len(out['attempts'])}]")
        print(out["cot"])
        print(f"\nAnswer: {out['answer']}")


if __name__ == "__main__":
    main()
