# Stack QC execution path

`stack_qc` is an ordinary fetchez collection hook. There is no Stack QC
specific recipe class, plan or command: `globato run`, `fetchez run` and the
Python recipe API all run it the same way.

| Stage | Owner | What happens |
| --- | --- | --- |
| manifest, stream | stock fetchez + `side_stack_check` / `side_stack` | Sources are read and transformed by their module hooks and written as DEM-grid side-stacks, as for every module. |
| stream (with `qc_res`) | `hooks/filters/stack_qc.py:StackQCGrid` | Listed before `side_stack`: grids the filtered modules' points on the QC grid (`resampling.qc_grid`, shared with `stack_qc`), cached like side-stacks, recorded as `stack-qc-grid`. The entries then carry that FusionState, so `side_stack` (point streams only) leaves them alone. |
| collection (module) | `hooks/filters/stack_qc.py:StackQC.run` | Groups the module's entries (or, as a global hook, the named modules') and calls `prepare`. |
| | `qc/stack/preparation.py:collect_sources`, `cache_key` | Reads the QC grids (`stack-qc-grid` with `qc_res`, otherwise the DEM-grid `side-stack`) and checks they are on the expected grid; inventory and checksums; the key holds only the filter's inputs. Other modules' entries get their `side-stack` as `qc-side-stack`. |
| | `run_filter` → `processing.process` | Cached result, or the passes and restoration. On success it deletes the working DEMs no longer needed (unless `viz`, a `stack_qc_review` hook or `keep_working_surfaces` keeps them). |
| | `qc/stack/context.py:WorkingSurface` | Working DEMs, in process: `stacking.rebuild` (only changed blocks) into a MultiStack accumulator, then `ms_binary_cudem` in a scratch folder, with the module's shared cache for barriers and dist2coast. |
| | `source_windows.py`, `geometry.py`, `plane.py`, `sources.py`, `surveys.py`, `recovery.py`, `restoration.py` | The science. Tuning values come from `Settings`; defaults are the original constants. `geometry.py` holds the detection limits (`LEVELS`) and applies `threshold_scale` and the per-cell `depth_scale_crossover` factor. The geometry step runs its blocks in `workers` processes (results do not depend on the count). |
| | `write_accepted` | Accepted statistics aggregated per source to the DEM grid (`resampling.accepted_stream`) and written as a side-stack, recorded as the entry's `qc-side-stack` artifact. |
| collection (global) | `stack_combine` (`source_artifact: qc-side-stack`), `ms_binary_cudem`, ... | Unchanged. |
| final collection (added by `ensure-hook` with `viz: true`, or explicit) | `hooks/filters/stack_qc_review.py` | Review pages after the final DEM, from the cached results and working DEMs. |

Filtered entries need no special identity in `multi_stack` or provenance:
`stack_combine` registers each accepted side-stack by its own hash tag, which
combines the source side-stack's hash with the QC result signature.


## Shared contexts

The global collection barrier already waits for source streams. Select targets
with `modules`, additional fixed evidence with `add_ref_modules`, and invoke
`prepare` once. `SourcePool.records` remains target-only for mask writers;
`all_records` includes fixed references for evidence reads/indexes and survey
pooling. `WorkingSurface` includes both roles; reference mask flags are always
zero. Native reference publication reuses accepted-stream aggregation without a
mask. No engine loop, threshold or restoration implementation is changed.

See `docs/stack-qc-joint-context.md` for the full file map, ownership, synchronous
semantics, per-contribution provenance and cache constraints. New joint grid
production intentionally rematerializes streams; do not claim schema-only cache
hits safely bind all upstream transformation and datum dependencies.

With `viz: true`, the review is added by the Fetchez `ensure-hook` recipe
modifier (in `globato build` and the standard recipes), which appends
`stack_qc_review` to `global_hooks` when a `stack_qc` hook has `viz: true`.
An explicit `stack_qc_review` in the recipe is not duplicated. Direct
`run_fetchez` callers that skip recipe modifiers must list the review hook
themselves, and set `keep_working_surfaces: true` on `stack_qc` (without a
recipe plan, `stack_qc` cannot see the review hook).
