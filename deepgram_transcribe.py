
import os
import sys
import json
import requests
from urllib.parse import urlencode

DEEPGRAM_BASE = "https://api.deepgram.com/v1/listen"

def transcribe_deepgram(audio_path, options=None, out_path="outputs/raw_deepgram.json"):
    key = os.environ.get("deepgram api")
    if not key:
        raise EnvironmentError("Set DEEPGRAM_API_KEY environment variable.")

    # default options; you can add more as needed
    params = {
        "diarize": "true",
        "punctuate": "true",
        "language": "en",
        # other options possible: "smart_format": "true", "utterances": "true", etc.
    }
    if options:
        params.update(options)

    url = f"{DEEPGRAM_BASE}?{urlencode(params)}"

    headers = {
        "Authorization": f"Bearer {key}",
        # Accept JSON
        "Accept": "application/json",
    }

    # send file as binary
    with open(audio_path, "rb") as f:
        # Use requests.post stream
        resp = requests.post(url, headers=headers, data=f)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Deepgram API error {resp.status_code}: {resp.text}")

    data = resp.json()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)

    print(f"[+] Raw Deepgram JSON saved to {out_path}")
    return data

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python deepgram_transcribe.py /path/to/audio.wav")
        sys.exit(1)
    audio_path = sys.argv[1]
    transcribe_deepgram(audio_path)
