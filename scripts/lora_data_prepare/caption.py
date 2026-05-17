import base64
import json
import os
import re
from pathlib import Path

from openai import OpenAI

INSTRUCTION = """Analyze the input audio and relative information (bpm, keyscale, timesignature) of the song to generate caption and lyrics.
Caption should describe the overall style and detailed structure of the song. lyrics should contain structured tags for intro, chorus, verse, bridge, etc.

**Caption Example:**
```text
A sophisticated cool jazz arrangement with a late-night lounge atmosphere. The track is built upon a classic jazz trio foundation of a walking upright bass, gentle brushed drums providing a steady swing rhythm, and elegant piano chords. A smooth, breathy female vocal in Japanese glides over the top, delivering a sultry and melodic performance. The arrangement is enriched by tasteful brass accents and a brief, melodic saxophone line that punctuates the choruses. The song concludes with a short, expressive piano solo that cascades down the keyboard before a final, resolving chord.
```
**Output Format:**
```json
{
    "caption": <str>,
    "lyrics": "[Intro] <str>, [Verse 1] <str>..."
}
```
"""

LABELS = []
DATA_URI_PREFIX = "data:;base64,"
MAX_DATA_URI_BYTES = 20 * 1024 * 1024

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


def encode_audio(audio_path: Path) -> str:
    with audio_path.open("rb") as audio_file:
        return base64.b64encode(audio_file.read()).decode("utf-8")


def estimate_data_uri_size(raw_size_bytes: int) -> int:
    base64_size = 4 * ((raw_size_bytes + 2) // 3)
    return len(DATA_URI_PREFIX) + base64_size


def encode_audio_with_limit(audio_path: Path) -> str | None:
    raw_size = audio_path.stat().st_size
    if estimate_data_uri_size(raw_size) <= MAX_DATA_URI_BYTES:
        return encode_audio(audio_path)
    print(f"Skipping {audio_path.name}: data URI exceeds limit.")
    return None


def load_labels(dataset_dir: Path) -> list[dict]:
    labels = []
    for json_path in sorted(dataset_dir.glob("*.json")):
        with json_path.open("r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
        label_data = {key: value for key, value in data.items() if key != "caption"}
        labels.append({"name": json_path.stem, "label": label_data})
    return labels


def load_audios(raw_audio_dir: Path) -> dict[str, str]:
    audio_map = {}
    for audio_path in sorted(raw_audio_dir.iterdir()):
        if audio_path.suffix.lower() != ".mp3":
            continue
        base64_audio = encode_audio_with_limit(audio_path)
        if not base64_audio:
            continue
        audio_map[audio_path.stem] = base64_audio
    return audio_map


def build_prompt(label_data: dict) -> str:
    label_json = json.dumps(label_data, ensure_ascii=False)
    return f"{INSTRUCTION}\n\nSong info (JSON): {label_json}\n\nReturn only the JSON object."


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\n", "", cleaned)
        cleaned = re.sub(r"```$", "", cleaned.strip())
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in completion content.")
    return json.loads(match.group(0))


def request_caption(prompt: str, base64_audio: str) -> dict:
    completion = client.chat.completions.create(
        model="qwen3.5-omni-plus",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": f"{DATA_URI_PREFIX}{base64_audio}",
                            "format": "mp3",
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            },
        ],
        modalities=["text"],
        stream=True,
        stream_options={"include_usage": True},
    )

    content_parts = []
    for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        delta_content = getattr(delta, "content", None)
        if delta_content is None and isinstance(delta, dict):
            delta_content = delta.get("content")
        if delta_content:
            content_parts.append(delta_content)

    return extract_json("".join(content_parts))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dataset_dir = (base_dir / ".." / "dataset").resolve()
    raw_audio_dir = (base_dir / ".." / "raw_audio").resolve()
    output_dir = (base_dir / ".." / "dataset_qwen").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    global LABELS
    LABELS = load_labels(dataset_dir)
    audio_map = load_audios(raw_audio_dir)

    for entry in LABELS:
        name = entry["name"]
        label_data = entry["label"]
        output_path = output_dir / f"{name}.json"
        if output_path.exists():
            print(f"Skipping {name}: output already exists.")
            continue
        base64_audio = audio_map.get(name)
        if not base64_audio:
            print(f"Skipping {name}: no matching mp3 found or audio too large.")
            continue

        prompt = build_prompt(label_data)
        result = request_caption(prompt, base64_audio)

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(result, file_handle, ensure_ascii=False, indent=2)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
