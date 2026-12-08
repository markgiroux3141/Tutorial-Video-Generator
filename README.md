# ytgen

Narrated, animated tutorials about Tutti's physically modelled instruments, built as code.

```sh
uv sync
uv run ytgen build episodes/hello     # -> build/hello/hello.mp4
```

An episode is a YAML list of scenes; each scene has narration (spoken by Kokoro-82M, locally),
a visual, and beats anchored to spoken words. See [docs/PLAN.md](docs/PLAN.md) and
[CLAUDE.md](CLAUDE.md).
