

import sys
import os
import subprocess
import json

def run_cmd(cmd_list):
    print("[run]", " ".join(cmd_list))
    res = subprocess.run(cmd_list, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        print("[!] Command failed:", res.returncode)
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError("Subprocess failed")
    return res.stdout

def find_single_audio_in_folder(folder="audio_in"):
    exts = [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"]
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder {folder} not found; create it and drop one audio file.")
    files = [os.path.join(folder, f) for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]
    if not files:
        raise FileNotFoundError("No audio files found in audio_in/. Drop a single audio file.")
    if len(files) > 1:
        print("[!] More than one file detected. Using the first file:", files[0])
    return files[0]

def main(audio_path=None):
    if audio_path is None:
        audio_path = find_single_audio_in_folder("audio_in")
    # Step 1: transcribe with Deepgram
    print("== STEP 1: Deepgram transcription ==")
    run_cmd([sys.executable, "deepgram_transcribe.py", audio_path])
    # Step 2: postprocess
    print("== STEP 2: Postprocess transcript ==")
    run_cmd([sys.executable, "postprocess_transcript.py", "outputs/raw_deepgram.json"])
    # Step 3: summarize via Hugging Face
    print("== STEP 3: Summarize with Hugging Face ==")
    run_cmd([sys.executable, "huggingface_summarize.py", "outputs/processed_transcript.json"])
    # Final: print brief result
    with open("outputs/summary.json", "r", encoding="utf-8") as fh:
        summary = json.load(fh)
    print("\n==== Final Summary (human readable) ====\n")
    print("SUMMARY:")
    print(summary.get("summary") if isinstance(summary, dict) else "No summary found")
    print("\nACTIONS:")
    for a in summary.get("actions", []) if isinstance(summary, dict) else []:
        print(f"- [{a.get('priority')}] {a.get('action')} (owner: {a.get('owner')} due: {a.get('due')})")
    print("\nDecisions:", summary.get("decisions", []))
    print("\nTopics:", summary.get("topics", []))
    print("\nOutputs saved in outputs/ directory.")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    main(path)
