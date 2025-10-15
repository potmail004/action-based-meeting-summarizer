

import os
import sys
import json
import requests
from textwrap import dedent

HF_API = "https://api-inference.huggingface.co/models/"

DEFAULT_MODEL = os.environ.get("hugging face api", "meta-llama/Llama-3-8b-Instruct")

def build_prompt(processed):
    """
    Build a prompt instructing the LLM to:
      - produce an action-based summary
      - identify ACTION items with priority (High/Medium/Low)
      - include timestamps, speaker tags, and short context
      - output JSON containing 'summary' (short), 'actions' (list of actions with fields)
    """
    # include speaker-labeled transcript excerpt (to a reasonable char limit)
    speaker_texts = []
    for u in processed.get("utterances", []):
        # keep concise: start, speaker, text
        speaker_texts.append(f"[{u.get('start_hms')}] {u.get('speaker')}: {u.get('text')}")
    joined = "\n".join(speaker_texts)

    prompt = dedent(f"""
    You are a summarization assistant that MUST return a JSON object only (no other text).
    Input: A speaker-diarized transcript: lines with [timestamp] speaker: utterance

    Task:
    1) Produce a short concise meeting summary (2-4 sentences).
    2) Extract ACTION ITEMS. For each action item include:
        - id (integer),
        - action (short imperative sentence),
        - owner (who should do it, try to infer from speaker name if explicit; otherwise "TBD"),
        - due (if a date/time is mentioned, convert or keep as text; otherwise "TBD"),
        - priority (High / Medium / Low) — decide based on urgency/phrasing,
        - context (1-2 short sentences with surrounding text and timestamp).
    3) Also produce a short list of KEY DECISIONS (if any) and KEY TOPICS (3-6).
    4) If unsure about owner or due, use "TBD".
    5) Output strictly JSON like:
       {{
         "summary": "...",
         "actions": [ {{...}}, ... ],
         "decisions": [ "...", ... ],
         "topics": [ "...", ... ]
       }}

    Transcript:
    {joined}

    Rules:
     - Do not hallucinate facts. Only infer owners if the speaker explicitly says "I will" or "Paul will", etc.
     - Keep action items concise.
     - Prioritize actions: High = must be done immediately or before next meeting; Medium = important but not urgent; Low = informational or optional.

    Provide only the JSON object as described.
    """).strip()
    return prompt

def call_hf(prompt, model=DEFAULT_MODEL, max_tokens=512):
    token = os.environ.get("HUGGINGFACE_API_TOKEN")
    if not token:
        raise EnvironmentError("Set HUGGINGFACE_API_TOKEN environment variable.")
    url = HF_API + model
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": 0.1,
            "top_k": 50
        }
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    if resp.status_code != 200:
        raise RuntimeError(f"Hugging Face API error {resp.status_code}: {resp.text}")
    # HF might return a list of dicts or a plain string; handle both
    j = resp.json()
    # If HF returns a dict with 'generated_text' or list with generated_text
    if isinstance(j, dict) and "error" in j:
        raise RuntimeError(f"Hugging Face error: {j}")
    if isinstance(j, list) and len(j) and isinstance(j[0], dict) and "generated_text" in j[0]:
        out_text = j[0]["generated_text"]
    elif isinstance(j, dict) and "generated_text" in j:
        out_text = j["generated_text"]
    else:
        # sometimes HF returns plain text
        out_text = j if isinstance(j, str) else json.dumps(j)
    return out_text

def parse_json_like(text):
    """
    Try to extract JSON object from model response.
    Very simple: find first { and last } and json.loads.
    """
    try:
        first = text.index("{")
        last = text.rindex("}")
        maybe = text[first:last+1]
        return json.loads(maybe)
    except Exception as e:
        # fallback wrap in error message
        return {"error": "failed_to_parse_model_output", "raw": text}

def main(processed_path="outputs/processed_transcript.json"):
    with open(processed_path, "r", encoding="utf-8") as fh:
        processed = json.load(fh)
    prompt = build_prompt(processed)
    print("[+] Prompt built. Sending to Hugging Face model:", DEFAULT_MODEL)
    out_text = call_hf(prompt, model=os.environ.get("HUGGINGFACE_MODEL", DEFAULT_MODEL))
    parsed = parse_json_like(out_text)
    os.makedirs("outputs", exist_ok=True)
    out_file = "outputs/summary.json"
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(parsed, fh, indent=2, ensure_ascii=False)
    print("[+] Summary saved to", out_file)
    print("-----SUMMARY JSON-----")
    print(json.dumps(parsed, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "outputs/processed_transcript.json"
    main(p)
