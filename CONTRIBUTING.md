# Contributing to drowse

Bug reports, focused fixes, new model support, and documentation improvements are
all welcome. The repository supports Python 3.11–3.13 and builds with maturin: the
`drowse` package is pure Python plus one Rust extension, `drowse._core`
(`crates/`), so a source install needs a Rust toolchain
([rustup](https://rustup.rs)). There is no lockfile-based development workflow.

## Dev setup

```bash
git clone https://github.com/stdlogits/drowse
cd drowse
pip install -e ".[dev]"
```

An editable install builds `drowse._core` once. After changing Rust, rebuild it
with `maturin develop --uv -r` (or reinstall). Rust checks: `cargo fmt --all`,
`cargo clippy --workspace --all-targets -- -D warnings`, `cargo test
--workspace`; the browser build of the core is committed under
`crates/drowse-core-wasm/dist/` and refreshed with `scripts/build_core_wasm.sh`.

Use `[hf]` for streamed dataset-backed lens/SAE fitting, `[gguf]` for GGUF
export, `[research]` for the analysis examples, and `[notebook]` for the Plotly
notebook helpers. The base install includes the HTTP server and prebuilt
dashboard. Add `[sae]` for SAELens 6.x, `[mlx]` for the Apple Silicon backend
or `[remote]` for the remote dashboard proxy. `[cuda]` adds bitsandbytes and Hugging Face
`kernels`; `[flash]` adds the stable, tested FlashAttention path. Install
`.[cuda,flash]` for both. The CUDA and FlashAttention extras are Linux/CUDA-only.

## Running tests

```bash
pytest -q -m "not gpu"              # CI-equivalent CPU suite
pytest -q tests/                    # everything available on this machine
pytest -q tests/gpu/test_smoke.py   # real-model smoke tests
pytest -q -m mlx                    # live Apple Silicon MLX smoke test
```

Tests marked `gpu` need CUDA or Apple Silicon and may download model weights.
The `mlx` test also carries `gpu`. Install `.[dev,mlx]` and set
`DROWSE_TEST_MLX_MODEL` to an MLX checkpoint to run it.
CI runs the non-GPU suite on Python 3.13.

## Static checks

```bash
ruff check .
pyright
python -m build
```

`ruff check . --fix` applies safe automatic lint fixes. `pyright` covers the
package, tests, examples, and maintained scripts according to `pyproject.toml`.

## Working on the web UI

The dashboard source is a Svelte 5 and Vite app at the repo's top-level `webui/` directory. The committed `drowse/web/dist/` bundle is the source of truth that ships in the wheel.

```bash
cd webui
npm ci
npm run dev     # vite dev server on http://localhost:5173 with hot reload
npm run check   # svelte-check + theme-token validation
npm run build   # writes ../drowse/web/dist/
```

`npm run dev` proxies `/drowse`, `/v1`, and `/api` (including WebSockets) to
`http://localhost:8000`. Keep `drowse serve <model>` running in another shell.
The production bundle under `drowse/web/dist/` is committed package data, so UI
changes must include the rebuilt bundle. CI rebuilds it and fails on any diff.

## Web app (drowse.ai)

The hosted browser app lives in
[stdlogits/drowse.ai](https://github.com/stdlogits/drowse.ai). It takes this
repository as the npm package `@stdlogits/drowse` (the root `package.json`),
pinned to a release tag: it builds the dashboard source (`webui/src`) and loads
drowse-core's wasm build from it. A change to shared code lands here first and
reaches the site in the next release, when drowse.ai bumps its pin. Its own
checks run in that repository's CI.

Shared fixtures live in `tests/fixtures/`. For example, the Python and wasm
bindings both check `melatonin_wire.json`. After a deliberate wire change,
regenerate it with `python -m tests.support.wire_identity` and check both
bindings (see [tests](tests/AGENTS.md)).

## Adding a new model architecture

Start with `get_layers` in `drowse/model/arch.py`. It takes the first
nonempty `nn.ModuleList` along `_LAYER_PATHS`. Add a path only if the decoder
uses a new layout. Add the model type to `TESTED_ARCHS` once it has
end-to-end coverage. Other families load with a one-time warning.

If the model is quirky (multimodal text extraction, FP8 dequantization,
nonstandard tokenizer behavior), inspect the existing text-only multimodal path
and architecture-specific workarounds in `drowse/model/load.py`. Include a focused
accessor test and a real-model smoke result when possible.

## PRs

- If you're adding an architecture, include the exact model ID, device, dtype or
  quantization mode, and the commands you ran. A fit or generation using a bundled
  manifold is the most useful end-to-end proof.
- If you change a cross-cutting runtime contract, update `ARCHITECTURE.md` and the
  owning subtree `AGENTS.md` in the same change. Check CLI examples against live
  `drowse <verb> --help` output rather than copying an older command list.
- Please don't bump the version in your PR unless you want a new release; the PyPI publish workflow is triggered by a version update.

## Questions

Please reach out to me or open an issue. For anything security-sensitive, also see [SECURITY.md](SECURITY.md).
