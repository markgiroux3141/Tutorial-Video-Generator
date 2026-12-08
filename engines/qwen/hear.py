"""What do the clips say? A screen for a sampling TTS, which may add, drop or repeat words.
Run by this folder's python:

    python hear.py --jobs hear.json [--device cpu]

hear.json: {"items": [{"id", "wav", "from_s"?, "to_s"?}]}. Prints and writes `<jobs>.out.json`:
{id: the words Whisper heard}. Whisper (openai/whisper-base.en, MIT) is a listener, not a
judge: it normalizes what it hears and may itself mishear a short clip; a mismatch is a reason
to listen, not a verdict.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = "openai/whisper-base.en"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    items = json.loads(Path(args.jobs).read_text(encoding="utf-8"))["items"]

    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from scipy.signal import resample_poly
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    folder = snapshot_download(REPO, local_files_only=True)
    proc = WhisperProcessor.from_pretrained(folder)
    model = WhisperForConditionalGeneration.from_pretrained(folder).to(args.device).eval()
    out = {}
    for item in items:
        x, sr = sf.read(item["wav"], dtype="float32", always_2d=True)
        x = x.mean(axis=1)[round(item.get("from_s", 0) * sr) : round(item.get("to_s", 1e9) * sr)]
        x = resample_poly(x, 16_000, sr).astype("float32")
        feats = proc(x, sampling_rate=16_000, return_tensors="pt").input_features.to(args.device)
        with torch.no_grad():
            ids = model.generate(feats, max_new_tokens=200, do_sample=False)
        out[item["id"]] = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        print(f"[hear] {item['id']}: {out[item['id']]}", flush=True)
    Path(args.jobs).with_suffix(".out.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
