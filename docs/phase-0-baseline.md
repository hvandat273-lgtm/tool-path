# Phase 0 — Baseline and Definition of Done

## Locked MVP scope

- Host: Photoshop 23.3+ on Windows.
- Local-only service at `127.0.0.1`; no cloud transport or telemetry.
- Product/hard-edge object first; auto, click and box prompts.
- Output: editable native `PathItem`, compound holes, clipping path,
  selection, SVG and JSON.
- Signed offset range: `-3..+3 px`; positive expands the foreground and
  negative contracts it.

## Dataset intake

Put source images outside Git under the relevant `datasets/<tier>/source/`
folder and add these committed sidecars for every benchmark sample:

```text
sample-id/
  metadata.json       # category, difficulty, source hash, expected topology
  ground-truth.svg    # Pen Tool-exported compound path
  ground-truth.png    # rasterized path/mask
  notes.md            # manual-edit time and known difficult areas
```

The initial gate is 100 representative images and 30–50 manually authored
ground-truth paths. No benchmark result should be described as production
quality until that gate exists.

## Definition of Done gates

1. Native paths remain editable after save/reopen in a manual Photoshop test.
2. A ring/handle fixture retains the hole as a subtractive subpath.
3. SVG uses identical document coordinates and `fill-rule="evenodd"`.
4. Vector validation reports no self-intersection on golden fixtures.
5. Easy fixtures meet the agreed boundary and anchor-count budget before the
   engine changes from fallback segmentation to a model-backed release.

## Baseline record

Use `docs/baseline-results.csv` (created from the template below) to record
the existing Auto Path/manual comparison. Metrics are deliberately blank: no
claims can be made without the user's image set.

```csv
sample_id,category,method,seconds,anchor_count,boundary_f1_2px,boundary_p95_px,topology_ok,notes
```
