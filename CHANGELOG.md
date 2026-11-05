# Changelog

## 0.3.0

Replaced the previous code with a minimal implementation.

- Added a single-machine build path: capture, optional Router training, and table fitting.
- Rewrote the runtime in Python. It reads the published Routers and tables unchanged.
- Removed the experiment code, the quantized baselines and the native backend.
- Simplified the Hugging Face artifacts as `v2`. Router weights and table payloads did
  not change. Metadata files shrank to what the runtime reads, and `SHA256SUMS` lists
  the checksums of all files.
