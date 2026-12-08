"""When is each word said? Forced alignment of clips with their known text. Run by this folder's
python:

    python align.py --jobs align.json [--device cpu]

align.json: {"items": [{"id", "wav", "words": ["BLOW", "INTO", ...], "out"}]}: the words in
order, capitals and apostrophes only (the model's alphabet; numbers must be spelled out).
Writes each `out`: {"words": [[start_s, end_s, score], ...]}, one entry per word.

The text is given, so nothing is recognized: a wav2vec 2.0 model trained on LibriSpeech
(torchaudio's WAV2VEC2_ASR_BASE_960H bundle, MIT / CC-BY 4.0) scores every 20 ms frame against
the letters, and the best path through the known letters gives each word's frames
(`torchaudio.functional.forced_align`). `score` is the path's mean probability over the word: a
low one marks a word the voice did not say as written.
web: https://docs.pytorch.org/audio/stable/tutorials/ctc_forced_alignment_api_tutorial.html
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ALPHABET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    items = json.loads(Path(args.jobs).read_text(encoding="utf-8"))["items"]
    for item in items:
        bad = [w for w in item["words"] if not w or set(w) - ALPHABET]
        if bad:
            raise SystemExit(f"{item['id']}: not alignable (spell numbers out): {bad}")

    import soundfile as sf
    import torch
    import torchaudio
    import torchaudio.functional as F
    from scipy.signal import resample_poly

    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    weights = Path(os.environ.get("YTGEN_ALIGN_HOME", Path.home() / ".cache" / "ytgen_align"))
    weights.mkdir(parents=True, exist_ok=True)
    model = bundle.get_model(dl_kwargs={"model_dir": str(weights)}).to(args.device).eval()
    labels = bundle.get_labels()  # ('-', '|', 'E', 'T', ...): blank, the word boundary, letters
    index = {c: i for i, c in enumerate(labels)}
    for item in items:
        x, sr = sf.read(item["wav"], dtype="float32", always_2d=True)
        x = resample_poly(x.mean(axis=1), bundle.sample_rate, sr).astype("float32")
        with torch.inference_mode():
            emission, _ = model(torch.from_numpy(x)[None].to(args.device))
            emission = torch.log_softmax(emission, dim=-1)
        # "|WORD|WORD|": boundaries around every word let silences fall between words.
        text = "|" + "|".join(item["words"]) + "|"
        targets = torch.tensor([[index[c] for c in text]], dtype=torch.int32, device=args.device)
        aligned, scores = F.forced_align(emission, targets, blank=0)
        spans = F.merge_tokens(aligned[0], scores[0].exp())
        frame_s = len(x) / bundle.sample_rate / emission.shape[1]
        words, cur = [], []
        for span in spans:  # one span per target token, in order
            if labels[span.token] == "|":
                if cur:
                    n = sum(s.end - s.start for s in cur)
                    score = sum(s.score * (s.end - s.start) for s in cur) / max(n, 1)
                    words.append([round(cur[0].start * frame_s, 4), round(cur[-1].end * frame_s, 4),
                                  round(float(score), 3)])  # fmt: skip
                    cur = []
            else:
                cur.append(span)
        if len(words) != len(item["words"]):
            raise SystemExit(f"{item['id']}: {len(words)} words aligned of {len(item['words'])}")
        out = Path(item["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"words": words}), encoding="utf-8", newline="\n")
        low = [w for w, (_, _, s) in zip(item["words"], words, strict=True) if s < 0.5]
        print(f"[align] {item['id']}: {len(words)} words" + (f", unsure of {low}" if low else ""), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
