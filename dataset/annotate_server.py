"""corpus-gen Stage 3: the LLM annotator runner — EXECUTES ON TETRAZERO.

Reads the master key from /home/william/LLMGateway/.env (the key never
leaves the box), calls the gateway's free OpenRouter model (hard-coded),
12 stories per call with a few-shot prompt, and writes per-chunk label
files.  Resumable: chunks with an existing output are skipped.

Usage (from the laptop):
  scp -r data/corpus/annotator_payload dataset/annotate_server.py tetrazero:~/corpus_annotator/
  ssh tetrazero 'bash -lc "cd ~/corpus_annotator && mkdir -p labels && python3 annotate_server.py --validate"'

Writes: labels/kit_chunk_*.json  — {"album/story_id": [idx, ...], ...}
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

WORK = Path.home() / "corpus_annotator"
PAYLOAD = WORK / "payload"
LABELS = WORK / "labels"
MODEL = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"
URL = "http://127.0.0.1:4000/v1/chat/completions"
MAX_STORIES_PER_CALL = 12
PAUSE_BETWEEN_CALLS = 3.0

PROMPT_HEADER = """You annotate vacation photo albums. Each photo has a generated caption with TITLE, GIST and SCENE fields. The album's KEY PHOTOS are the narrative-milestone shots: the culmination moments a viewer would single out (the vows, the toast, the summit, the finished dish, the group laughing together). Keys are rare: roughly 1-9 key photos per story of tens of photos.

Task: for each story below, output the indices (0-based, into that story's photos array) of the key photos. Judge each caption; the milestone is often the culmination of a sequence. Output STRICT JSON: {"<album>/<story_id>": [idx, ...], ...} and nothing else."""

EXAMPLE_HEADER = "\n\nReference examples (real albums, real key choices):"

STORIES_HEADER = "\n\nStories to annotate:\n"


def read_master_key() -> str:
    env = Path("/home/william/LLMGateway/.env")
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("LITELLM_MASTER_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("FAIL: LITELLM_MASTER_KEY not found in " + str(env))


def call_model(key: str, prompt: str) -> str:
    import urllib.request
    import urllib.error

    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 12000,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    })
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content")
            if not content:
                # reasoning-style models may put the answer in reasoning
                content = msg.get("reasoning") or msg.get("reasoning_content") or ""
            if not content.strip():
                (WORK / "last_response_debug.json").write_text(
                    json.dumps(data, ensure_ascii=False)[:8000], encoding="utf-8")
                raise ValueError("empty model content (response dumped to "
                                 "last_response_debug.json)")
            return content
        except Exception as e:  # noqa: BLE001 - retry any transport/model error
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"gateway call failed 3x: {last}")


def parse_labels(text: str) -> dict:
    """Extract the LAST balanced JSON object from the reply — the reasoning
    precedes it, and early fragments are not the answer."""
    objects: list[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    objects.append(text[start:i + 1])
    for candidate in reversed(objects):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and parsed:
                return parsed
        except Exception:
            continue
    raise ValueError("no parseable JSON object in reply")


def story_text(story: dict) -> str:
    out = [f'  "{story["album"]}/{story["story_id"]}":']
    for p in story["photos"]:
        scene = "; ".join(f"{k}: {v}" for k, v in p["SCENE"].items())
        out.append(f'    [{p["idx"]}] TITLE: {p["TITLE"]} | GIST: {p["GIST"]} | SCENE: {scene}')
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true",
                    help="annotate the kit chunks only (the agreement gate)")
    ap.add_argument("--max-calls", type=int, default=0,
                    help="stop after N calls (0 = unlimited)")
    args = ap.parse_args()

    key = read_master_key()
    LABELS.mkdir(parents=True, exist_ok=True)

    kit_chunks = sorted(glob.glob(str(PAYLOAD / "kit_chunk_*.json")))
    corpus_chunks = sorted(glob.glob(str(PAYLOAD / "corpus_chunk_*.json")))
    chunks = kit_chunks if args.validate else kit_chunks + corpus_chunks
    print(f"chunks to annotate: {len(chunks)}")

    # few-shot examples: real kit stories with their REAL key indices
    examples = []
    for path in kit_chunks[:1]:
        for story in json.loads(Path(path).read_text(encoding="utf-8")):
            if story.get("true_keys"):
                examples.append(story)
            if len(examples) >= 2:
                break
        if len(examples) >= 2:
            break
    example_block = EXAMPLE_HEADER + "\n" + "\n\n".join(
        story_text(s) + "\n  -> keys: " +
        json.dumps({s["album"] + "/" + s["story_id"]: s["true_keys"]})
        for s in examples)

    calls = 0
    for path in chunks:
        chunk = json.loads(Path(path).read_text(encoding="utf-8"))
        out = LABELS / (Path(path).stem + ".json")
        if out.exists():
            continue
        # sub-batches of 6 stories per call: the model reasons long and a
        # 12-story batch overruns the token budget before the JSON appears
        merged: dict = {}
        for sb in range(0, len(chunk), 6):
            sub = chunk[sb:sb + 6]
            prompt = PROMPT_HEADER + example_block + STORIES_HEADER + "\n".join(
                story_text(s) for s in sub) + "\n\nOutput the JSON object now."
            try:
                reply = call_model(key, prompt)
            except RuntimeError as e:
                print(f"chunk {Path(path).stem} sub{sb // 6}: SKIP ({e})",
                      flush=True)
                continue
            try:
                labels = parse_labels(reply)
            except Exception as e:
                print(f"chunk {Path(path).stem} sub{sb // 6}: parse error {e}; "
                      f"raw kept", flush=True)
                (LABELS / (Path(path).stem + f"_raw{sb // 6}.txt")).write_text(
                    (reply or "")[:8000], encoding="utf-8")
                continue
            merged.update(labels)
            calls += 1
            print(f"chunk {Path(path).stem} sub{sb // 6}: {len(labels)} stories",
                  flush=True)
            if args.max_calls and calls >= args.max_calls:
                print("max-calls reached; stopping", flush=True)
                return 0
            time.sleep(PAUSE_BETWEEN_CALLS)
        out.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
