"""Qwen3-TTS worker. Run by this folder's own python (engines/qwen/.venv), never imported by ytgen:

    python worker.py --jobs jobs.json [--device cuda:0]

jobs.json: {"items": [{"id", "kind", "text", "out", "seed", "language", ...}]} with, by kind:

    custom   a preset speaker, optionally directed: "speaker" (Aiden, Ryan, Vivian, ...), "instruct"
    design   a voice from a description, which may also say how to deliver the line: "instruct"
    clone    a voice from a reference clip: "ref" (a wav), "ref_text" (what it says)

Each item is generated alone, after seeding torch with its "seed", so a clip depends only on its
own job (never on what else was in the batch). Writes `out` (float32 wav at the model's rate)
and `<out>.json` (seconds, time taken, the model, peak GPU memory). One model is in memory at a
time; items are grouped by kind so each model loads once.

web: https://github.com/QwenLM/Qwen3-TTS (qwen-tts 0.1.1; checked 2026-12-08).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

MODELS = {
    "custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
}
# Sampling settings an item may override (the package's defaults otherwise).
SAMPLING = ("temperature", "top_k", "top_p", "repetition_penalty", "max_new_tokens")


def log(msg: str) -> None:
    print(f"[qwen] {msg}", flush=True)


def generate(model, item: dict):
    more = {k: item[k] for k in SAMPLING if k in item}
    language = item.get("language", "English")
    if item["kind"] == "custom":
        return model.generate_custom_voice(
            text=item["text"],
            speaker=item["speaker"],
            language=language,
            instruct=item.get("instruct") or None,
            **more,
        )
    if item["kind"] == "design":
        return model.generate_voice_design(
            text=item["text"], language=language, instruct=item["instruct"], **more
        )
    return model.generate_voice_clone(
        text=item["text"],
        language=language,
        ref_audio=item["ref"],
        ref_text=item["ref_text"],
        **more,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    items = json.loads(Path(args.jobs).read_text(encoding="utf-8"))["items"]
    unknown = {i["kind"] for i in items} - set(MODELS)
    if unknown:
        sys.exit(f"unknown kinds {sorted(unknown)}; known: {sorted(MODELS)}")

    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    on_gpu = args.device.startswith("cuda")
    if on_gpu and not torch.cuda.is_available():
        sys.exit("no CUDA device; pass --device cpu (slow)")
    dtype = torch.bfloat16 if on_gpu else torch.float32

    for kind, repo in MODELS.items():
        mine = [i for i in items if i["kind"] == kind]
        if not mine:
            continue
        t0 = time.perf_counter()
        log(f"loading {repo} on {args.device}")
        # The downloaded folder, not the repo's name: given a name, transformers 4.57 asks the
        # hub about it while loading the tokenizer, offline or not. (Given a folder it warns of
        # a "mistral regex" instead and changes nothing: this is no Mistral tokenizer.)
        folder = snapshot_download(repo, local_files_only=True)
        model = Qwen3TTSModel.from_pretrained(folder, device_map=args.device, dtype=dtype)
        log(f"loaded in {time.perf_counter() - t0:.1f} s")
        for item in mine:
            torch.manual_seed(int(item.get("seed", 0)))
            if on_gpu:
                torch.cuda.manual_seed_all(int(item.get("seed", 0)))
                torch.cuda.reset_peak_memory_stats()
            t1 = time.perf_counter()
            wavs, sr = generate(model, item)
            took = time.perf_counter() - t1
            wav = np.asarray(wavs[0], np.float32)
            out = Path(item["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, wav, sr, subtype="FLOAT")
            meta = {
                "id": item["id"],
                "model": repo,
                "seconds": len(wav) / sr,
                "elapsed_s": took,
                "device": args.device,
                "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if on_gpu else None,
            }
            Path(str(out) + ".json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")  # fmt: skip
            log(f"{item['id']}: {meta['seconds']:.1f} s of speech in {took:.1f} s")
        del model
        gc.collect()
        if on_gpu:
            torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
