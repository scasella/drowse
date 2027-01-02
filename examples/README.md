# drowse examples

These scripts exercise the Python API against a local Hugging Face model. The
generation examples need the base package and a CUDA or Apple Silicon MPS device:

```bash
pip install -e .
```

The representation-geometry investigation also needs the plotting and analysis
dependencies in the research extra:

```bash
pip install -e ".[research]"
```

The scripts default to `google/gemma-3-4b-it`. Use `--model` to change the architecture.

For a first controlled experiment, follow the [comparison walkthrough](../README.md#compare-replies-and-calibrate-steering).
The CLI, dashboard and `CalibrationSpec.example()` all start from the
[same ten cases](../drowse/data/formal-openings.json). Copy that JSON to try
your own task or use **Compare → Find strength → Save setup**.
To read saved results without loading weights, run
`drowse experiment report result.json --html result.html`.
For a reply comparison, add `--blind-html review.html` to invite a blind pick.

- **[`sweep_alpha.py`](sweep_alpha.py)**: extract a concept manifold, sweep its
  steering coefficient, and print deterministic generations.
- **[`ab_compare.py`](ab_compare.py)**: generate the same prompt with and without
  steering, then compare the final aggregate probe coordinates.
- **[`representation_geometry/`](representation_geometry/)**: a longer investigation rather than a single script. It authors templated discover manifolds over structured vocabularies (countries, years) and reads the geometry of the fitted layout — showing that country names come out lexical (no map), years come out ordered, and the framing of the question reshapes the manifold. The headline result reads a model's own sense of "now" — its training-cutoff horizon — out of the activation geometry, and corroborates it against the scorer's explicit `P(current year)`. See its [README](representation_geometry/README.md).
