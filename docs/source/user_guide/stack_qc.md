# Stack QC — source quality control before stacking

Stack QC evaluates each source's gridded elevation contributions, removes
inconsistent cells, and restores original contributions supported by the
surrounding terrain and survey evidence. Source files are unchanged;
decisions are recorded as 0/1 masks on each source's grid.

`stack_qc` is a collection-stage hook for `side_stack` + `stack_combine`
recipes. List it in `global_hooks` with `modules:`, after `side_stack` and
before `stack_combine`. It filters the named modules' sources and records each
source's accepted measurements, on the DEM grid, as the entry's
`qc-side-stack` artifact. Entries of other modules get their own side-stack
there unchanged, so `stack_combine` reads `qc-side-stack` for everything. The
original side-stacks are left untouched.

To filter on a finer grid than the DEM (`qc_res`), add `stack_qc_grid` with
the same `modules`, `res`, `qc_res` and `crs`, before `side_stack`. During the
stream stage it grids those modules' points on the QC grid and caches that
like a side-stack. The entries then carry the QC-grid FusionState instead of
points, so `side_stack` (which only side-stacks point streams) leaves them
alone. This is the CRM layout (the `mrs-globato-stack-qc-crm` build preset, used with
the `crm-bathy-topo-stack-qc` bundle, whose multibeam has no `rq`):

```yaml
global_hooks:
  - name: side_stack_check
    args: {res: 1s, crs: "EPSG:4326+3855"}
  - name: stack_qc_grid
    args: {modules: mbdb, res: 1s, qc_res: 1/9s, crs: "EPSG:4326+3855"}
  - name: side_stack
    args: {res: 1s, crs: "EPSG:4326+3855"}
  - name: stack_qc
    args:
      modules: mbdb
      res: 1s
      crs: "EPSG:4326+3855"
      qc_res: 1/9s
      max_passes: 5
      stop_when_stable: false
      depth_scale_crossover: 700
      interpolation:
        steps: 3
        resolutions: 1s/3s/9s/15s
        weights: [0, 0, 0, 0]
        algos: raster_fill/raster_fill/raster_fill/interp_gmt:tension=1
        blend_dists: 32/16/8/4
        barrier: osm
  - name: stack_combine
    args: {res: 1s, crs: "EPSG:4326+3855", source_artifact: qc-side-stack}
```

For an explicit single-module recipe without `qc_res`, `stack_qc` can filter
DEM-grid side-stacks directly without `stack_qc_grid` (`mrs-globato-stack-qc-cudem`).
Joint contexts require `stack_qc_grid` even when the two resolutions are equal. `stack_qc`
refuses a recipe that stacked with `multi_stack`.

The optional `stack_qc_review` hook writes an HTML review with before/after
hillshades. Put it in `global_hooks` after the final interpolation (see
[Review pages](#review-pages-and-standalone-raster-viz)).

## How it works

Stack QC was built for multibeam bathymetry (`mbdb`), where many surveys of
mixed age and quality overlap, but it works on any module's side-stacks. For
the selected modules it:

1. **Grids each source file.** With `qc_res`, `stack_qc_grid` grids each file
   on a finer QC grid than the DEM (for CRMs, 1/9" for a 1" DEM), so the tests
   see the detail of the soundings.
2. **Builds a working DEM.** All selected sources, and any `add_ref_modules`
   references, are stacked and interpolated into one surface with the
   `interpolation` (or `working_hooks`) settings. The working DEM only guides
   the filter; it never enters the final DEM.
3. **Runs removal passes.** Each pass:
   - **Finds anomalies in the working DEM.** A cell is a candidate when it sits
     well off the median of its neighbourhood (both the 9x9 and 25x25 cell
     windows), or when it sits off the line between pairs of flanking cells on
     opposite sides (the "flank" test). The limits, in metres, are in
     [Detection limits](#detection-limits).
   - **Removes the source measurements there,** unless they are protected:
     independent surveys agree with the value, or a plane fitted to the nearby
     measured cells passes within `plane_tolerance`. Real slopes and sharp
     terrain are protected this way; a single survey's spike is not.
   - **Rebuilds the working DEM** without the removed measurements, so the next
     pass sees a cleaner surface and can find blunders the first one hid.

   Removals accumulate: a measurement removed in one pass stays removed.
   Passes stop at `max_passes`, or earlier with `stop_when_stable` once they
   stop changing the surface.
4. **Restores supported terrain** (`terrain_restoration`). Removed cells along
   ridges and valleys are put back when the surviving measurements on both
   sides trace the same feature and the original value fits it. Only original
   measurements are used as support, never interpolated values.
5. **Optionally drops redundant poor data** (`survey_exclusion`): cells of a
   poor-quality survey where other surveys already cover the same ground.
6. **Writes the accepted measurements** on the DEM grid as each entry's
   `qc-side-stack`. Modules that are not filtered pass through unchanged.

Results are cached (see [Caching](#caching)), so a rerun with the same inputs
and settings reuses the decisions.

### Detection limits

`aggressiveness` picks a row. `threshold_scale` multiplies the three distance
limits (9x9, 25x25, flank); flank similarity is not scaled.

| `aggressiveness` | 9x9 median | 25x25 median | flank | flank similarity |
| --- | --- | --- | --- | --- |
| 1 (light) | 5.0 m | 8.0 m | 10.0 m | 16 m |
| 2 (standard) | 3.5 m | 5.5 m | 7.0 m | 19 m |
| 3 (aggressive) | 2.625 m | 4.125 m | 5.25 m | 19 m |

A cell is a candidate when it is at least the 9x9 limit off the 9x9 median and
at least the 25x25 limit off the 25x25 median, or when at least two flank pairs
put it at least the flank limit off their line (and those flanks agree with
each other within the flank-similarity limit) while it is at least 3/4 of the
25x25 limit off the 25x25 median.

### Depth scaling

Fixed limits in metres suit shallow water, but deep-water multibeam is noisier
in absolute terms (its error grows with depth), so a 3.5 m limit removes good
soundings at 2,000 m. With `depth_scale_crossover` set, the three distance
limits are multiplied, cell by cell, by `max(1, depth / crossover)`, where
depth is the 9x9 median of the working DEM.

Shallower than the crossover nothing changes. Deeper, each limit is a fixed
fraction of the depth: (limit at that `aggressiveness`) / crossover. At the
standard level with a 700 m crossover the 9x9 limit is 3.5 m down to 700 m,
then 0.5% of the depth (7 m at 1,400 m, 10.5 m at 2,100 m). The
`mrs-globato-stack-qc-crm` and `mrs-globato-stack-qc-cudem` presets use 700 m.

## Shared context across modules

Use one global collection hook for all targets. The targets automatically supply
working-surface and survey evidence; `add_ref_modules` supplies additional fixed,
unfiltered evidence. For example, use these matching arguments on both grid and
QC hooks in an otherwise normal recipe:

```yaml
modules: [mbdb, csb]
add_ref_modules: [dav, nos_hydro]
res: 1s
qc_res: 1/9s
crs: "EPSG:4269+5703"
```

All target/reference modules must already be declared in the recipe with their
normal source transforms and weights. List `stack_qc_grid` before `side_stack`,
then `stack_qc` before `stack_combine` in `global_hooks`. Do not place
`side_stack_check` before the joint grid producer; it can replace current points
with an old side-stack. Modules outside these selections pass through final
stacking but do not influence QC. Overlapping target/reference roles are errors.

Each pass evaluates every target against the same parent state, then rebuilds
changed blocks for the next pass. References never receive rejection masks.
All targets share the invocation's method and pass settings (`max_passes`,
`stop_when_stable`). The detection and restoration rules are the same as for a
single module; adding evidence can change their decisions and needs its own
validation, apart from the single-module case.

Selectors also accept ordinary recipe-style mappings to distinguish provider
instances: `{module: dav, args: {survey_id: reference_2024}}`. Selector arguments
must match the actual invocation's attributes/arguments. Source weights enter
native FusionStates and within-survey pooling; independent survey votes retain
the original semantics. Module/source/invocation IDs, groups, roles, weights,
source hashes, outputs and target masks are recorded in a contribution JSON
artifact (`stack_qc_contributions`). Use the normal optional `provenance` hook
for pixel-level provenance products. References are retained in final assembly;
fine reference statistics are summed onto the DEM grid without filtering.

## Settings

Grid and working DEM:

| Setting | Default | Purpose |
| --- | --- | --- |
| `res` | `1s` | DEM grid of the accepted measurements; equal to the stack's `res` |
| `crs` | `EPSG:4326+3855` | Stack CRS; equal to the stack's `crs` |
| `modules` | all | Target names or recipe-style selectors; all targets also supply evidence |
| `add_ref_modules` | none | Additional unfiltered reference names/selectors, disjoint from targets |
| `qc_res` | none | Optional finer QC grid, `res / N` (e.g. `1/9s` for a 1s DEM) |
| `stack_strategy` | `mixed` | Working-DEM MultiStack strategy |
| `stack_weight_threshold` | `3/2/1/.75/.5/.4/.3/.2/.1` | Working-DEM MultiStack weight tiers |
| `interpolation` | CRM 1" ladder | `ms_binary_cudem` arguments for the working DEMs (short for one `ms_binary_cudem` in `working_hooks`) |
| `working_hooks` | `ms_binary_cudem` with `interpolation` | Hooks that build each working DEM, as `global_hooks` entries (`name`, `args`) |
| `source_artifact` | `side-stack` | Each entry's DEM-grid side-stack (filtered without `qc_res`; passed through for other modules) |
| `grid_artifact` | `stack-qc-grid` | With `qc_res`: each entry's QC-grid FusionState from `stack_qc_grid` |
| `output_artifact` | `qc-side-stack` | Where the accepted DEM-grid side-stacks are recorded |

`stack_qc_grid` takes `modules`, `add_ref_modules`, `res`, `qc_res` and `crs` (as `stack_qc`),
plus `artifact` (default `stack-qc-grid`), `cache_dir` and `compress` (default `true`).

The working DEMs are the surfaces each pass compares source cells with. They
are built from all selected targets and fixed references, in process: an
ordinary MultiStack, then the `working_hooks`, run as a fetchez child pipeline
of the build (by default one `ms_binary_cudem` with the `interpolation`
arguments). Write the hooks as you would for the final DEM grid; with
`qc_res`, every `resolutions` ladder is scaled down so its first tier is the
QC grid. The last hook's output is the working DEM, and hooks run in fetchez
stage order. Keep them in step with the final DEM's hooks if the filter should
see the same surface. Give `working_hooks` or `interpolation`, not both:

```yaml
- name: stack_qc
  args:
    modules: mbdb
    res: 1s
    qc_res: 1/9s
    working_hooks:
      - name: ms_binary_cudem
        args: {steps: 3, resolutions: 1s/3s/9s/15s, weights: [0, 0, 0, 0]}
      - name: raster_fill
        args: {max_dist: 30}
```

Use a weight of 0 for every working-DEM tier (one per tier), as the
`mrs-globato-stack-qc-*` presets do. Every measured cell then anchors every
tier. With nonzero tier weights the stack weights decide which cells anchor
the finer tiers, and low-weight blunders in deep water can survive filtering.
The final DEM's own tier weights are separate and unaffected.

Filtering:

| Setting | Values | Default | Purpose |
| --- | --- | --- | --- |
| `aggressiveness` | `1`, `2`, `3` | `2` | Which row of [detection limits](#detection-limits) to use: 1 light, 2 standard, 3 aggressive |
| `terrain_restoration` | `0`–`3` | `2` | Put back removed cells on supported ridges and valleys: 0 off, 1 conservative, 2 standard, 3 stronger |
| `max_passes` | `1`–`10` | `4` | Maximum removal passes |
| `stop_when_stable` | boolean | `true` | Stop before `max_passes` once passes stop changing the surface |
| `consensus` | boolean | `false` | Also remove cells where a survey disagrees with the other surveys there, even if the surface looks smooth |
| `survey_exclusion` | `off`, `near-complete`, `redundant` | `off` | Drop a poor survey's cells where other surveys cover the same ground. `near-complete`: only for poor surveys with at least 95% of their accepted cells covered. `redundant`: for any poor survey. Never removes the only data in an area |
| `stable_changed_fraction`, `stable_dem_change_m`, `stable_consecutive_passes` | numbers | `1e-5`, `0.05`, `2` | Stable means at most this fraction of measured cells newly removed, and the working DEM moved by at most this many metres, for this many passes in a row |

Detection and restoration tuning (defaults are the original constants):

| Setting | Default | Purpose |
| --- | --- | --- |
| `threshold_scale` | `1.0` | Multiply the three distance [detection limits](#detection-limits); above 1 removes less, below 1 more |
| `depth_scale_crossover` | `0` (off) | Depth in metres below which the limits grow with depth (see [Depth scaling](#depth-scaling)) |
| `median_windows` | `3/9/25` | Small/mid/large median windows, in QC cells |
| `flank_distances` | `4/6/9/12` | Flank distances, in QC cells |
| `plane_tolerance` | `1.75` | Metres a plane fitted to nearby measured cells may miss a flagged cell by and still protect it |
| `restoration_length_scale` | `1.0` | Multiply the distances restoration searches over |
| `restoration_fit_scale` | `1.0` | Multiply how closely a restored value must fit the traced feature |

Windows and flank distances are counted in grid cells, so the same values
cover nine times the ground on a 1" grid as on a 1/9" grid. In tests, filtering
directly on a 1" grid with the default constants removed real relief; either
filter on a finer `qc_res` or scale the thresholds up and the windows down.

Execution (results do not depend on these): `workers` (processes for the
parallel steps, default 4), `cache_dir` (default `<module cache>/stack_qc`),
`viz` (see [Review pages](#review-pages-and-standalone-raster-viz)) and
`keep_working_surfaces` (default `false`; see [Caching](#caching)).

## Caching

Each QC context's results are cached under `<cache_dir>/<key>/`. Keys bind
source contents and roles, per-source weights/invocations, region/grid, detection
and restoration settings, working interpolation and recursive QC code hashes.
Only changes outside the selected context can reuse decisions unchanged.
Existing pass-state and changed-block reuse remain in place. Final DEM tiers can
change without invalidating decisions when the working interpolation is unchanged.

The working DEMs (the baseline and one per pass) take most of the disk space.
A successful run deletes them once nothing reads them, keeping the masks, the
result record and the accepted side-stacks, so a rerun is still a cache hit.
They are kept when `viz` is set, when a `stack_qc_review` hook is in the
recipe (the review reads them), or with `keep_working_surfaces: true`. A failed
or interrupted run keeps everything.

Single-module QC grids (`stack_qc_grid` with one module) are cached like
side-stacks and reused across runs. As for side-stacks, their key includes the
source's CRS, its module hooks (such as a datum rule) and its weights, so
changing any of these rebuilds the grid. Joint
grids materialize current streams into private per-entry paths before exact-content
decision-cache lookup. This avoids stale hits for different upstream transforms,
raw source changes or weights, and prevents concurrent views from overwriting
each other's input grids. Warm joint runs can reuse QC decisions but still read,
transform and grid the source streams. A universal immutable source-grid cache
needs upstream payload/transform/datum fingerprints and is not enabled here.
If current points cannot reach `stack_qc_grid`, the hook fails rather than silently
filtering an old side-stack. See [architecture](https://github.com/continuous-dems/globato/blob/main/docs/stack-qc-joint-context.md)
for ownership and remaining reuse work.

## Choose the QC grid

First choose the normal final DEM grid (`stack_combine.res`, the first
`ms_binary_cudem.resolutions` increment, and `stack_qc.res`). Then either omit `qc_res` to use that
grid, or set it to an equal or finer **integer subdivision**:

**QC increment = final DEM increment / N, where N = 1, 2, 3, ...**

| Final grid | qc_res | Result |
| --- | --- | --- |
| Geographic 1s | `"1s"` | Same grid |
| Geographic 1s | `"1/2s"` | 2×2 QC cells per DEM cell |
| Geographic 1s | `"1/3s"` | 3×3 QC cells per DEM cell |
| Geographic 1s | `"1/9s"` | 9×9 QC cells per DEM cell |
| Geographic 1s | `"0.4s"` | Error: 1 / 0.4 = 2.5 is not an integer |
| Geographic 1s | `"2s"` | Error: QC is coarser than the DEM |
| Geographic | `3` | Error: arcsecond suffix required |
| Projected 30 metres | `3` | 10×10 QC cells per DEM cell |
| Projected 30 metres | `4` | Error: 30 / 4 = 7.5 is not an integer |

This is a rule, not a fixed menu of supported resolutions. Any positive integer
subdivision is allowed, subject to matching grid geometry and practical cost.

For geographic grids, always use an explicit arcsecond suffix, such as
`qc_res: "1/9s"`. Decimal arcseconds such as `"0.5s"` also work. Bare numbers are
rejected, even if their numerical ratio would fit. For projected grids, use a
number in the CRS's linear units: `qc_res: 3` means 3 metres in a metre-based
CRS, or 3 feet in a feet-based CRS. Units follow the **stack grid CRS**, not raw
source coordinates. `3m` and `3t` are rejected as ambiguous. Do not use `1_9`:
YAML can read it as 19. No metre-to-degree approximation is performed.

## Extents and alignment

The resolved final DEM grid owns the bounds and origin. Native Globato may round
an arbitrary requested AOI to whole final-grid cells. QC uses **those resolved
bounds**, rather than independently rounding the original AOI at the finer
resolution. Its working width and height are exactly N times the DEM grid's
width and height. `stack_qc_grid` and `stack_qc` compute this grid with the
same function, so the QC grids always match what `stack_qc` expects.

Both grids must share the same CRS and north-up orientation. The AOI reference
must match the stack's horizontal CRS. Source side-stacks must exactly match
the expected QC grid; every final DEM cell contains a whole N×N block of fine
cells. For factor two, cell **edges** nest; coarse and fine cell centres do not
coincide. The algorithm sums cell contributions and does not require shared
sample centres. It does not interpolate or warp misaligned masks to repair them.

Invalid units or ratios fail when the hook is created, before any data is
fetched. Actual side-stack geometry is checked before QC; an
incompatible artifact raises an error. Only floating-point serialization noise
is tolerated in the subdivision ratio; accepted increments are canonicalized
as final increment / N to avoid accumulated edge drift.

## How accepted measurements reach the DEM

QC and restoration operate on each source's QC-grid side-stack. Accepted
seven-band statistics are summed **per source** into complete DEM cells and
written as a side-stack on the DEM grid and recorded as the entry's
`qc-side-stack` artifact. `stack_combine` (with `source_artifact:
qc-side-stack`) reduces the accepted side-stacks with every other module's. One
survey may be rejected while an overlapping survey remains. Interpolated
working-DEM values never enter the stack.

A factor of nine means up to 81 times the working cells; finer QC costs more.

## Provenance

Give `provenance`, `source_masks` and `stack_provenance`
`source_artifact: qc-side-stack` so they run at the collection stage on the
stacked side-stacks and record the filtered coverage (`stack_provenance`
after `stack_combine`). At the stream stage they would see the sources before
filtering.

## Review pages and standalone Raster Viz

Set `viz: true` on `stack_qc` to automatically publish the review after the
recipe has built and cropped its final DEM. `globato build` and the standard
recipes include a Fetchez `ensure-hook` recipe modifier that appends
`stack_qc_review` to `global_hooks` whenever a `stack_qc` hook has `viz: true`,
so no review hook needs to be listed:

```yaml
- name: stack_qc
  args:
    # Keep the recipe's existing source/grid/method/interpolation settings.
    viz: true
```

The final collection hook reads cached QC results and the finished DEM. It writes
`stack_qc_review/<module>_<key>/review.html` and a portable schema-v1
`products.json` beside the final DEM. The catalog contains before/after measured
surfaces, the initial QC working interpolation, and the final combined DEM.
Per-pass figures remain in the HTML review. Filtering and the final DEM are
unchanged by publication. Raster Viz remains a separate consumer:

```bash
raster-viz /path/to/stack_qc_review/<module>_<key>/products.json --3d
```

To customize the review's input DEM, location or placement, an explicit
`stack_qc_review` in `global_hooks` overrides automatic publication. Place it
after the final interpolation and crop. Existing explicit recipes remain valid
and do not get a second automatic review. `viz: false` (the default) adds no
automatic review; an explicitly requested HTML review can still be used.

In your own recipe, add the same rule under `modifiers` to get the automatic
review:

```yaml
modifiers:
  - name: ensure-hook
    args:
      when: {hook: stack_qc, args: {viz: true}}
      ensure: {name: stack_qc_review, scope: global, position: append}
```

The review reads the QC working DEMs, so `stack_qc` keeps them in its cache
when `viz` is set or a `stack_qc_review` hook is in the recipe (see
[Caching](#caching)). A review of a run whose working DEMs were already
removed logs a warning and writes no pages; rerun with
`keep_working_surfaces: true` to review it. Reviews use only the receipts
recorded in their own build, never import Raster Viz, and log failures in
`review_ERROR.txt` without modifying the DEM.

## Limitations

Decisions apply to source grid cells, not individual sonar beams. Original
-sounding validation and memory/runtime on full tiles remain important checks.


## Named recipe entries

Data-module declarations may have an `id`, e.g. `id: nos_xyz` on a `nos_hydro`
XYZ declaration and `id: nos_bag` on a BAG declaration. Select these labels in
`modules` and `add_ref_modules`; use matching selections on `stack_qc_grid`.
Recipe entry IDs need Fetchez 0.13.0 or later
([Fetchez #526](https://github.com/continuous-dems/fetchez/pull/526)). Existing
provider/argument selectors remain valid. An ID only labels a declaration for
selection and provenance; it does not change the cache identity of the
processed source or its survey group.

For measured entry coverage, configure the normal `provenance` hook with
`source_artifact: qc-side-stack`, `group_by: instance_id`, and the final grid
`res`. Every module then needs an `id`. It emits a bitmap (at most 32
instances; use `source-masks` for more) and a JSON legend. With `viz: true` on `stack_qc`, an automatic final review hook publishes a schema-v1 `products.json` alongside its HTML review. The four
default products are before/after measured elevations, the initial QC working
DEM, and the final combined Globato DEM. Pass diagnostics remain in
`review.html`; publishing a catalog does not import or run Raster Viz. See
[entry selection](https://github.com/continuous-dems/globato/blob/main/docs/stack-qc-entry-selection.md) for full semantics.
