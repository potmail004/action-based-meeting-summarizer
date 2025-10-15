

import sys
import json
import os
from datetime import timedelta

def secs_to_hms(seconds):
    ms = int(round(seconds * 1000))
    s = ms // 1000
    ms = ms % 1000
    return str(timedelta(seconds=s)) + f".{ms:03d}"

def process_deepgram(raw_json):
    """
    Returns a dict:
      {
        "utterances": [ {speaker, start, end, text, confidence}, ... ],
        "words": [ {word, start, end, speaker, confidence}, ... ],
        "full_text": "...."
      }
    """
    results = raw_json.get("results", {})
    channels = results.get("channels") or []
    # Deepgram may provide 'utterances' or speaker tags in alternatives words.
    utterances_out = []
    words_out = []
    full_text_parts = []
    if "utterances" in results and isinstance(results["utterances"], list) and results["utterances"]:
        for u in results["utterances"]:
            speaker = u.get("speaker", "speaker_0")
            start = u.get("start", 0.0)
            end = u.get("end", start)
            text = u.get("transcript", "").strip()
            conf = u.get("confidence", None)
            utterances_out.append({
                "speaker": speaker,
                "start": start,
                "end": end,
                "start_hms": secs_to_hms(start),
                "end_hms": secs_to_hms(end),
                "text": text,
                "confidence": conf
            })
            if text:
                full_text_parts.append(f"[{speaker} {secs_to_hms(start)}] {text}")
    if channels:
        for ch in channels:
            alts = ch.get("alternatives", [])
            if not alts:
                continue
            alt = alts[0]
            # full transcript fallback
            if "transcript" in alt and not full_text_parts:
                full_text_parts.append(alt["transcript"])
            for w in alt.get("words", []):
                words_out.append({
                    "word": w.get("word"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "start_hms": secs_to_hms(w.get("start", 0.0)) if w.get("start") is not None else None,
                    "end_hms": secs_to_hms(w.get("end", 0.0)) if w.get("end") is not None else None,
                    "speaker": w.get("speaker", None),
                    "confidence": w.get("confidence", None)
                })

    # If no utterances were found, try to build from words by speaker changes
    if not utterances_out and words_out:
        # group contiguous words by speaker
        current = None
        for w in words_out:
            spk = w.get("speaker", "speaker_0")
            if current is None:
                current = {
                    "speaker": spk,
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "words": [w["word"]],
                    "confidence": [w.get("confidence")]
                }
            elif spk == current["speaker"]:
                current["end"] = w.get("end")
                current["words"].append(w["word"])
                current["confidence"].append(w.get("confidence"))
            else:
                # flush
                utterances_out.append({
                    "speaker": current["speaker"],
                    "start": current["start"],
                    "end": current["end"],
                    "start_hms": secs_to_hms(current["start"] or 0.0),
                    "end_hms": secs_to_hms(current["end"] or 0.0),
                    "text": " ".join(current["words"]),
                    "confidence": (sum([c for c in current["confidence"] if c is not None]) / max(1, len(current["confidence"])))
                })
                current = {
                    "speaker": spk,
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "words": [w["word"]],
                    "confidence": [w.get("confidence")]
                }
        if current:
            utterances_out.append({
                "speaker": current["speaker"],
                "start": current["start"],
                "end": current["end"],
                "start_hms": secs_to_hms(current["start"] or 0.0),
                "end_hms": secs_to_hms(current["end"] or 0.0),
                "text": " ".join(current["words"]),
                "confidence": (sum([c for c in current["confidence"] if c is not None]) / max(1, len(current["confidence"])))
            })

    full_text = "\n".join(full_text_parts) if full_text_parts else ""
    return {
        "utterances": utterances_out,
        "words": words_out,
        "full_text": full_text
    }

def main(in_path):
    if not os.path.exists(in_path):
        raise FileNotFoundError(in_path)
    with open(in_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    processed = process_deepgram(raw)
    os.makedirs("outputs", exist_ok=True)
    out_file = "outputs/processed_transcript.json"
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(processed, fh, indent=2, ensure_ascii=False)
    print(f"[+] Processed transcript saved to {out_file}")
    print(f"[+] Utterances count: {len(processed['utterances'])}, Words: {len(processed['words'])}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python postprocess_transcript.py outputs/raw_deepgram.json")
        sys.exit(1)
    main(sys.argv[1])
