# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Expanded the shared `globato.elevation` subsystem as the foundation for elevation processing, accumulation, fusion and provenance across Globato.
- Added support for constructing a `FusionGrid` with an explicit processing CRS independently of the Region's horizontal CRS, including support for compound horizontal/vertical reference systems.
- Added serialized `FusionGrid` reconstruction through `FusionGrid.from_dict()`.
- Added a dedicated Stack QC working-state interface for incremental block reconstruction using the shared fusion storage and reduction APIs.
- Expanded regression coverage for subsystem integration, compound CRS handling, artifact preservation, sparse FusionState storage and exact numerical reconstruction.

### Changed

- Bump minimum Fetchez version to 0.14.5
- Generalized the `globato-dem` recipe schema to support alternative elevation producers, modeled and filtered stack selection, and custom artifact processing workflows. Retained validation of native processing order, grid settings, interpolation parameters and assembly/provenance consistency without requiring a specific DEM build method.
- Reorganized Globato into domain-oriented subsystems: `elevation`, `dem`, `bathy`, `coast_refine`, `qc`, `raster` and `viz`, replacing the former top-level hook, module, stream and recipe organization.
- Relocated elevation providers, point-stream readers, reader profiles, filters, fusion hooks and provenance functionality into `globato.elevation`.
- Consolidated DEM interpolation, build recipes, presets, modifiers and product-specific bundles into `globato.dem`.
- Separated general raster processing and visualization functionality from DEM-specific processing.
- Updated Fetchez extension registration, CLI integration, internal imports and tests to reflect the new package structure.
- Unified side-stack grid construction and point-stream accumulation around the canonical `FusionGrid`, including CRS-aware increment parsing.
- Migrated River Bathy weighted accumulation and combination to the native elevation fusion APIs, removing the need for an intermediate Fetchez accumulation pipeline.
- Migrated Coast Refine evidence accumulation to the shared `FusionAccumulator` and `FusionStore` interfaces, including completed-state validation where required.
- Updated Stack QC to reconstruct private working FusionStates independently of the MultiStack ingestion/resume lifecycle, preserving incremental block reuse and native reduction semantics.
- Updated Stack QC source-grid readers and test fixtures to conform to the shared FusionState schema and validation contracts.

### Fixed

- Fixed inconsistent CRS handling between side-stack grid resolution and point-stream accumulation when Regions use horizontal-only CRS definitions.
- Fixed unintended registration of fine-resolution Stack QC grids as ordinary DEM-grid `side-stack` artifacts.
- Fixed Stack QC incremental reconstruction incompatibilities with the completed-checkpoint requirements of native fusion accumulation.
- Fixed visualization and review test isolation following the relocation of scientific and processing components.
- Updated legacy regression tests to validate resolved grid geometry and numerical behavior rather than retired implementation details.

### Compatibility

- Python imports referencing the former `globato.hooks`, `globato.modules`, `globato.streams` and `globato.recipes` namespaces must be updated to their corresponding subsystem locations.
- River Bathy now publishes its modeled contribution and combined elevation products independently, preserving the original measured stack and FusionState. Recipes that previously relied on automatic replacement of `multi_stack` or `stack_combine` should explicitly select `river_stack` when producing a River-enhanced DEM.
- FusionState readers and consumers enforce the shared schema and spatial contracts. Custom scientific integrations and synthetic fixtures should use the native elevation APIs when creating or modifying FusionState artifacts.

## [0.6.2 - 12-29-2026]

### Added
- Introduce verified FusionState completion checkpoints using Fetchez artifact receipts.
- Add persistent working-state tracking, writer locking and explicit accumulator completion.
- Add `globato fusion validate --checkpoint` and lifecycle status inspection.
- Integrate Fetchez ArtifactCatalog, ArtifactCache and ArtifactReceipt into elevation processing.
- Support optional managed side-stack cache bundles with immutable generations, lineage companions and integrity verification.
- Add persistent completion receipts for fresh side-stack generation.
- Add `globato fusion validate --receipt`.
- Introduce a shared elevation provenance subsystem for observation coverage, spatial contribution tracking, persistent masks and provenance rendering.
- Add generation-based provenance tracking using authoritative fusion reduction decisions, including support for supercede.
- Add portable provenance manifests with mask integrity validation and lineage references.
- Add `globato fusion provenance build`, `info` and `render` commands.
- Support optional live provenance tracking in `multi_stack`, `stack_combine` and `fusion reduce`.
- Introduce shared elevation contribution, fusion and artifact identities using Fetchez's native identity functionality.
- Add versioned fusion lineage manifests recording operation inputs, settings and artifact dependencies.
- Add `globato fusion lineage` and optional lineage validation.
- Record consistency QC reference evidence and unchanged contribution decisions independently of observation provenance.
- Introduce `FusionCollection` for shared contribution selection, grouping, aggregation, reduction and independent reference construction.
- Add `globato fusion group` and `globato fusion consistency` commands.
- Expose collection consistency scoring and local finalized elevation quality factors through the public elevation fusion API.
- Introduced FusionAccumulator and FusionReduction.
- Migrated MultiStackAccumulator to the shared engine.
- Migrated side-stack accumulation and storage.
- Add fusion accumulate and fusion reduce commands to fusion cli.
- Add `dump` methods to pixels and state to dump fusion states as xyz points.
- Point `points2pixels` and `pixels2points` hooks to new elevation/fusion subsystem.
- Port point_pixesl to fusion.pixels retaining functionality using the new fusion system.
- Introduce a standalone elevation fusion subsystem (`globato.elevation.fusion`) as the foundation for consolidating elevation accumulation, storage, reduction and finalization functionality into a shared public API.
- Add the `globato fusion` CLI for independent inspection, validation, manipulation and finalization of FusionStates.
- Added the `fusion_consistency` collection-stage hook for observation-based quality control of SideStack FusionStates, using independent survey comparisons without generating interpolated reference DEMs.
- Added survey-aware internal and external consistency evaluation, including leave-one-out references, adaptive residual scoring, spatial support, and protection of internally corroborated observations.
- Added configurable relative, spatial, and extreme-disagreement evidence for conservative source-cell rejection, with optional hard filtering that preserves the original FusionState statistics of accepted cells.
- Added experimental dispersion-based consistency evidence and optional detailed per-source diagnostic rasters for investigating QC decisions.
- Added deterministic survey grouping and support for publishing filtered FusionStates as separate artifacts for downstream `stack_combine` processing.
- `stack_qc` hook: Stack QC source filtering and terrain restoration (from #285) as a collection-stage hook for `side_stack` + `stack_combine` recipes. It filters the named modules' measurements against working DEMs and records the accepted ones on the DEM grid as `qc-side-stack`, which `stack_combine` reads; other modules pass through unchanged. Each pass flags cells that disagree with the working DEM beyond the detection limits (`aggressiveness` levels 1-3, scaled by `threshold_scale`), keeps those supported by other surveys or a local plane fit, then restores supported ridges and valleys. `depth_scale_crossover` (off by default) widens the limits with depth below the crossover. The working DEMs come from `working_hooks` (default one `ms_binary_cudem` with the `interpolation` arguments), run as a fetchez child pipeline in the same process; they are deleted once a run no longer needs them (`keep_working_surfaces` keeps them). Results are cached on the inputs, settings and Stack QC code.
- `stack_qc_grid` hook: with a finer `qc_res`, grids the filtered modules' points on Stack QC's grid during the stream stage (recorded as `stack-qc-grid`) and sums the accepted cells back onto the DEM grid. Single-module grids are cached like side-stacks, keyed on the source's processing identity. Listed before `side_stack`, which then leaves those entries alone. Also needed for joint QC of several modules.
- `mrs-globato-stack-qc-crm` and `mrs-globato-stack-qc-cudem` build presets: `mrs-globato` (side-stacks) with `stack_qc` filtering multibeam (`mbdb`) in place of `fusion_consistency`, with `depth_scale_crossover: 700` (CRM: `stack_qc_grid` at 1/9" for the 1" DEM; CUDEM: on its own 1/9" grid). Working-DEM tier weights are 0, so every measured cell anchors every tier. Use them with a bundle whose `mbdb` has no `rq`, e.g. the new `crm-bathy-topo-stack-qc`. `mr-globato-crm`, `mr-globato-cudem` and `crm-bathy-topo` are unchanged.
- `stack_qc_review` hook: optional HTML review (before/after hillshades) of Stack QC results, written after the final DEM; recipes and `globato build` add it with fetchez's `ensure-hook` modifier.

### Changed

- Harden MultiStack resume, source registration and cancellation handling.
- Reject incomplete FusionStates during collection processing and completed artifact publication.
- Preserve contribution lineage across verified resumed accumulation.
- Require rebuilding interrupted states instead of silently reusing partially accumulated observations.
- Publish completed fusion, consistency QC and provenance artifacts through the Fetchez execution catalog.
- Consolidate temporary elevation workspaces using Fetchez artifact utilities.
- Preserve legacy cache compatibility while introducing managed cache generation.
- Prevent completed MultiStack publication when stream processing is incomplete or cancelled.
- Consolidate existing provenance hooks around shared elevation coverage, mask storage, tier tracking and rendering functionality.
- Reuse canonical FusionGrid and PointPixels interfaces throughout provenance processing.
- Retain legacy provenance formats and hook compatibility while introducing authoritative reduction tracking.
- Extend FusionCollection with identity-aware contribution descriptors and explicit identity conflict detection.
- Integrate operation lineage into fusion accumulation, side-stack generation, stack combination, consistency and finalization.
- Preserve existing cache identities and legacy artifact compatibility during the identity migration.
- Migrate stack combination and FusionState consistency QC to the shared collection and accumulation infrastructure.
- Consolidate MultiStack support and consistency weighting into the elevation subsystem.
- Reuse canonical FusionState arithmetic, finalization and storage throughout consistency processing while retaining existing scientific behavior and diagnostic schemas.
- Replaced `cap_globato` in tests/conftest with `reset_logging_infrastructre` (from fetchez) for loggin compatibility in tests.
- Updated tests that used `cap_globato` to use `caplog` directly.
- Updated the `globato-dem` recipe schema to support optional `fusion_consistency` and `stack_qc` stages, including validation of processing order and source/output artifact chaining.
- Refactored Fusion Consistency into separate processing, scientific scoring, grouping, and diagnostic components to simplify maintenance and testing.
- `multi_stack` dataset ids include an entry's `contribution_id` when it has one; ids of other entries are unchanged.

### Fixed
- Fixed build cli's default target_srs to be None so it doesn't override what is specified in the preset.
- Corrected `globato-dem` artifact-chain validation to avoid incorrectly comparing a QC stage's input artifact against its own output when validating sequential QC stages.
- `side_stack` added point chunks that revisit cells by overwriting them, losing earlier soundings; it now adds them. Its cache key also includes the source's processing identity (CRS, module hooks and their arguments, weights), so changing any of these rebuilds the side-stack (cache version 3, so older caches are rebuilt once). It also checks the input CRS and grid and publishes the cache file under a lock.
- `ms_binary_cudem` left the coarsest tier without a weight, and raised IndexError, when the given weights ended in 0 with fewer entries than tiers (e.g. `[0, 0, 0]` for four resolutions).
- `stack_combine` and `fusion-provenance` with `missing: error` failed when a Stack QC source had no points in the tile (no `qc-side-stack` was written for it). Stack QC now checks that such a grid really has no points and publishes an empty FusionState for it as `qc-side-stack` (the grid itself when it is already on the DEM grid), so consumers need nothing from Stack QC. A recorded QC grid whose file is missing is now an error instead of being treated as empty. `fusion-provenance` also rejected one file stacked as several contributions (e.g. lidar split by class or weight); each now gets its own source mask, identified by its side-stack hash.
- `fusion-provenance` gave every source that contributed nothing (a FusionState tagged `GLOBATO_POINT_COUNT=0`) an empty mask band in its VRT; the vector output already left them out. It now skips them, and refuses when every selected contribution is empty.
- The ATL03 reader uses the ATL24 granule built from the same ATL03 release whenever NASA has one. A cached ATL24 file from an older release was used without looking, so a cache filled before ATL24 version 3 (built from ATL03 007) kept supplying version 2 (built from 006). A granule from another release is still used when no matching one exists.
- The ATL03 reader's `confidence_levels` no longer drop photons that ATL24 labels as seafloor. The levels are ATL03's signal confidence for land, which is often low over water: off northwest Cuba, 21% of ATL24's seafloor photons were lost. `min_bathy_confidence` still applies to them.

## [0.6.1 - 12-03-2026]

### Fixed
- `stream-reproject` skipped the vertical shift for sources in a projected CRS (e.g. NOS BAGs in UTM, MLLW). Since 0.6.0 it builds the shift grid once a chunk has a point inside the grid's bounds, but it worked those bounds out in lon/lat while the points are in the source's own coordinates, so no point ever matched and the grid was never built. The bounds are now in the source's horizontal CRS, where Transformez puts the grid.

## [0.6.0 - 12-02-2026]

### Added
- Added support for Fetchez's `--set` and `--select` options in `globato build`, allowing individual DEM preset hooks to be customized directly from the CLI.
- Added resolution-aware DEM preset configuration utilities for automatically generating interpolation tiers, weights, and related processing settings.
- Added the `globato-dem` recipe validation schema to verify accumulation stages, interpolation settings, and artifact dependencies before execution.
- Added stable hook identifiers to the standard MR and MRS DEM presets for more reliable configuration overrides.
- Added multi_stack.yaml reader profile for reading multi_stack files.
- Added draft implementation of the new `fusion-provenance` hook for use in the new side-stack workflows.
- Added `globatize_sources` recipe modifier to set the res and dst_srs for modules in a recipe.
- Added the `globatize_sources` modifier as a default in `globato build`
- Added `sidestack` cli managment tool to the globato cli to inspect and clear existing sidestack files.
- A `py.typed` marker, so type checkers read globato's type annotations in code that uses it (#284). mypy now runs on every pull request, in a new "Typecheck" workflow.
- Added `stack_combine` to construct a MultiStack and its FusionState directly from completed side-stack artifacts, using the existing `MultiStackAccumulator` for reduction and finalization.
- Allow `stack_combine` to consume original or QC-adjusted side-stacks, with configurable handling of missing required artifacts.
- `source_masks`, `provenance` and `stack_provenance` take a `source_artifact` argument. With it they run at the collection stage and read each entry's FusionState side-stack artifact (original or QC-adjusted) instead of its stream, so they work in `side_stack` + `stack_combine` recipes and reflect collection-stage filtering.

### Changed
- Updated standard recipes to use newly named schemas from Fetchez as well as to use the strict option.
- Add hook ids to the injected hooks from the `buffer-and-cut` modifier.
- Cleanup existing standard recipes and add the new `globato-dem` schema.
- Use the new Fethcez preset overrides syntax in the mr_globato inherited presets (`mr-globato-crm` and `mr-globato-cudem`)
- Refactored `globato build` to discover and configure DEM-building methods directly from Fetchez YAML presets instead of dedicated build adapters.
- Simplified DEM workflow configuration using Fetchez's standard YAML override and recipe expansion functionality.
- Updated `mr-globato` and `mrs-globato` to support consistent preset-driven configuration while retaining their respective MultiStack and SideStack workflows.
- Automatically include DEM workflow validation in recipes generated or exported by `globato build`.
- Retained `mr-globato` as the default DEM build method.
- Simplify cache identities using Fetchez's `dataset_id()` and contribution metadata instead of a separate Globato identity implementation. Retain grid, CRS, FusionState schema, and cache hash validation.
- Updated globato build overrides to propagate resolution, CRS, and stacking configuration to `stack_combine`.
- Updated `globato build` to use `ignore-failures` instead of `fail-fast`
- Resolution lists and x/y increments now use fetchez's `parse_increment_list` and `parse_increment_pair`, so they accept parenthesized fractions like `(1/9)s/(1/3)s/1s`. This covers `ms_cudem` and `ms_binary_cudem` resolutions, the `globato run` and `wafflez` resolution rescaling, and `multi_stack`/`simple_stack` `res`. An invalid increment in these lists now raises ValueError. Requires the next fetchez release.

### Fixed
- `stream-reproject` built its vertical shift grid for every file, even when none of the file's points fell in the region. A wide-footprint source (e.g. an ENC chart or a long multibeam transit) over an inland tile with no VDatum coverage then failed with "Transformation failed to generate a shift grid", which now stops the whole run. The grid is now built only once a chunk has a point inside the grid's bounds. Until then chunks get only the horizontal transform, which matches the zero vertical shift they already got outside the grid.
- `Point2PixelStream`'s "Pixelated" log line had three placeholders and two arguments, so every point stream logged a `--- Logging error ---` traceback in place of its point count, and tests that capture INFO logs failed with `not enough arguments for format string`.
- The `glob_sdb` module failed with `ModuleNotFoundError: No module named 'globato.cli.recipe'` as soon as it started building its training DEM (#284). It now uses `fetchez.recipe.Recipe`.
- `GDALReader.get_read_window()` failed with `ModuleNotFoundError: No module named 'globato.streams.spatial'` whenever a region was set (#284). It now uses `fetchez.spatial.Region`, and takes the region as a `Region` or as `[w, e, s, n]` in lon/lat.

### Removed
- Removed the redundant DEM build adapter abstraction and associated CLI configuration logic in favor of standard Fetchez presets and overrides.

## [0.5.0 - 10-07-2026]

### Added
- `globato.read()` takes `ignore_failures` (#274). With fetchez's stream fix (fetchez #472), an error a reader raises while the stream is read, such as `AuxiliaryDataError`, is raised to the code iterating the stream; before, it was lost and the stream just ended early. `ignore_failures=True` keeps the old behavior: the error is logged and the stream ends early. Before this, `read()` had no way to set it.

### Fixed
- `ClaimGridFilter` and `WaterSurfaceFilter` work with numpy 2.0.0, which returns `np.unique(..., axis=0, return_inverse=True)`'s inverse with an extra dimension. `ClaimGridFilter` failed with "non-broadcastable output operand" and `WaterSurfaceFilter` with "object too deep for desired array". Other numpy versions are unaffected.

### Changed
- Updated `api.read` to use `fetchez.recipe.RecipeContext`.
- Updated `streams.base` to coincide with the recent updates to `fetchez.streams.base`, which is sub-classes.
- Use `fetchez.logging.configure_logging` in cli instead of old `fetchez.cli.setup_logging`
- Update fetchez.cli imports.
- A failure to fetch or apply an ICESat-2 ATL08 or ATL24 granule raises the new `AuxiliaryDataError` instead of reading the ATL03 granule without it (#273). Before, `ATL03Reader.fetch_atlxx()` logged a failed lookup or download at debug level and returned `None`, as for a granule that has no ATL08 or ATL24, and ignored the download status fetchez returned, handing back the path of a file that was missing or incomplete; an incomplete file left in the cache was then reused by every later read. Applying an ATL08 or ATL24 file that could not be read, or whose ATL24 photons did not line up with the ATL03 granule, logged a warning and went on. Either way the photons came out without ground and canopy (ATL08) or seafloor (ATL24) classes, which looks the same as a granule that has none. A granule for which no ATL08 or ATL24 exists at all is still read without it, as before. An unreadable copy in the cache is deleted and fetched again, with a warning. A failed lookup at NASA is only detected with a fetchez that raises on a failed CMR search (continuous-dems/fetchez#470); with older fetchez it still looks like a missing granule. `ATL03Reader(strict_aux=False)` turns the error off: each of these failures is logged as a warning and the granule is read without that product.
- Every dependency now has a minimum version that installs on Python 3.12, globato's oldest supported Python: the first release with Python 3.12 wheels for compiled packages, or a release from around Python 3.12's own (fall 2023) for pure-Python ones. `numpy>1.24` becomes `numpy>=1.26.0` and `shapely>=2.0.0` becomes `shapely>=2.0.3`, since the older releases have no Python 3.12 wheels. `shapely`, `pandas` (`>=2.1.2`), `h5py` (`>=3.11.0`) and `pyogrio` (`>=0.8.0`, up from `>=0.7.0`) are also a little past their first Python 3.12 wheels, since the earlier releases install alongside numpy 2 but fail to import. CI now also runs the tests with each dependency at its minimum, and on Python 3.14.

## [0.4.0 - 10-07-2026]

### Added
- `XYZReader` takes `keep_pos` and `keep_values` to keep only rows whose value in one column is in a given set.
- Add new modifier 'ensure-spatial-claim' to insert the globato 'spatial-claim' hook into global hooks when 'claim-grid-filter' is present.

### Fixed
- The `nos-xyz` profile drops soundings NOS marks inactive (`active` == 0); pass `keep_pos=None` to read them all.
- Add `is_globato_source` to utils.

### Changed
- Update cli to use modern fetchez imports.
- The base raster hook now hases it's _dst_fn to avoid collision in certain instances.
- Remove 'gui' from cli as it's still testing

## [0.3.9 - 10-02-2026]

### Added
- Add a Changelog
- `ATL03Reader` takes an `atl_version` option (e.g. `"007"`) and skips any ATL03 granule of a different release.
- Add `stack_provenance` metadata hook to resolve the participating sources in a resulting `source_masks` output.
- Added resumable per-source stack provenance state with bounded-memory disk storage and an optional in-memory backend.
- Added grouped provenance vector output and QGIS styling, including configurable metadata-based grouping such as module and source weight.
- Added regression coverage for stack/source provenance alignment, boundary-pixel behavior, resume state, storage-backend parity, and deterministic derived outputs.
- Added the ms_quality raster hook(s); `ms_consistency_weight` and `ms_support_weight`

### Changed

- Refactored `PointPixels` around an explicit, associative `FusionState` contract for point-to-pixel accumulation.
- Reworked `multi_stack` to consume and persist FusionState directly, separating source stacking strategy from point aggregation and enabling resumable/incremental accumulation.
- Added explicit FusionState finalization for weighted elevation, coordinates, uncertainty, and elevation dispersion.
- Replaced legacy `PointPixels` aggregation modes with focused `accumulate()`, `count()`, and `coverage()` operations.
- Updated provenance/source-mask generation to use the shared point-to-pixel coverage API.
- Added invariant tests for FusionState associativity, finalization, persistence/resume behavior, and MultiStack stacking strategies.
- Updated DEM-generation documentation and added detailed documentation for the PointPixels/FusionState architecture.
- Reverted the global-bato.yaml bundle's multibeam reference to use the rq hook's 'percent' mode instead of 'iho_2' which was removing too much data in deep water.
- `ATL03Reader` reads only the part of an ATL24 granule that overlaps the ATL03 file, rather than every photon of the beam. ATL24 granules are never subsetted, so with a spatially subsetted ATL03 file this was most of the cost of applying ATL24; reading such a granule now takes roughly 20-55% less time. An ATL24 file that is not stored in time order is still read in full, and an ATL03 file whose time range falls entirely outside an ATL24 beam (ATL24 keeps only photons over coastal water, so a beam can end well before the subset) reads nothing from that beam and leaves its bathymetry unclassified.
- `ATL03Reader` builds the Bing-building and OSM-landmask trees once per region per process and reuses them for every granule read over that region, instead of re-parsing every footprint file on each read; prebuilt trees can also be passed in (`bldg_tree=`, `land_tree=`). Over a city, the rebuild took minutes per granule.
- `ATL03Reader` tests photons against the landmask with prepared polygons. A coastline polygon of tens of thousands of vertices was walked in full for every photon, which took minutes per granule; it now takes well under a second, with the same result.
- `ATL03Reader` spreads per-segment values (geoid, tides, DEM height, photon ordinal) over photons with array operations rather than a Python lookup per photon, and looks ATL08 segments up by bisection.
- `ATL03Reader` reads only the stretch of an ATL08 granule whose segments the ATL03 file spans, found by bisection as for ATL24, instead of every classed photon of the beam.
- `ATL03Reader` tests a photon against the landmask and building masks only when the test could change what the reader yields: photons already in a water class are not tested against the landmask, photons in a water class are not tested against the building mask, and when reading with a class filter that wants none of the classes a mask (or a step after it) can assign, photons of classes the filter drops are not tested either (noise photons always are, since the steps after the landmask read a photon's signal flag from its class). Output-identical; on a granule over a city this was about a third of the time to read it.
- `ATL03Reader`'s building classifier takes its running ground level, range and thickness from one sort of each window instead of a pandas rolling pass per statistic, and groups its candidates with array operations; its outlier, nearshore, inland-water and reflectance steps work on the columns they use instead of copies of the whole frame. Output-identical.
- Provenance and source-mask generation now use the exact authoritative raster transform for point-to-pixel binning, avoiding downstream reconstruction of grid geometry from bounds and resolution.
- Stack provenance now derives final source masks from completed FusionState tier information, separating numerical stacking decisions from provenance bookkeeping.
- Provenance VRT bands, grouped vector features, and aggregated metadata are emitted deterministically regardless of source processing order.
- Final provenance products now expose consistent semantic metadata across disk and memory state backends while keeping temporary storage details internal.

- `RasterioReader` reads rasters stored in thin full-width strips (ASCII grids, untiled GeoTIFFs) in bands of whole strips holding about 500k cells (`STRIP_CHUNK_CELLS`), instead of one chunk per strip; a `usgs_ds702` ASCII grid came through as 1,400-3,000 chunks. Tiled files, strips that already hold that many cells, and an explicit `chunk_size` are unchanged. Same points, in fewer chunks.

### BUGFIX

- `ATL03Reader` used only the last Bing tile's footprints for the building mask when a region spanned several tiles; footprints from every tile are now used.
- `ATL03Reader` flagged the wrong photons as inside a building or on land. The hits of an `STRtree` query pair a photon index with a polygon index, and both were read as photon indices, so for every photon that hit a polygon, the photon whose row number matched the polygon's index was flagged too.
- Fixed bug in binary_cudem that would wipe background data in the fine tier with a large `blend_dist`
- `ATL03Reader` now picks the newest cached ATL24 granule when several versions of one track are in the cache, matching how search results were already ranked. Before, whichever file the directory listing returned first was used.
- `ATL03Reader` no longer pairs an ATL03 granule with an ATL08 granule of a different release. ATL08 indexes photons by their position in one specific ATL03 release, so a mismatched pair can misclassify photons without any error. ATL24 may still come from another release: its join checks every photon against `delta_time`, which is the same in every release.
- `ATL03Reader` now finds the ATL03 photon behind each ATL24 seafloor photon instead of matching on `delta_time` alone. ATL24 stores `delta_time` with less precision than ATL03, so the two were bit-equal for only about 1 photon in 10 and the other 90% of ATL24's bathymetry was dropped without a message. `delta_time` is also shared by every photon of a transmit pulse, so each match labelled the whole pulse as seafloor and gave all of its photons the same position and height. Photons are now located through ATL24's `index_ph`, which works on spatially subsetted ATL03 files too; the transmit pulse is matched to within 5 µs, so a last-bit difference in `delta_time` between ATL03 releases does not lose a photon; and a beam whose photons do not line up is left unclassified with a warning.
- `ATL03Reader` no longer places ATL24 bathymetry at ATL24's own latitude, longitude and height as they stand. ATL24 takes its geolocation from the ATL03 release it was built from (006 for ATL24 V002), and against ATL03 release 007 that puts every photon of a granule 0.05 to 1.7 m away horizontally and up to 3 cm vertically, by an amount that differs from granule to granule. Bathymetry photons therefore sat that far from the rest of the photons they were read with. The offset is now measured from the photons ATL24 does not refract, over a window of track centred on each bathymetry photon and widened until it holds enough of them, and removed, so a bathymetry photon keeps ATL24's refraction correction and is otherwise where its own ATL03 file has it. Only a beam with fewer than ten such photons in the whole file keeps ATL24's values as before.
- `MultiStack` no longer iterates or even knows about the `source_masks` hook or output.
- Fixed stack-provenance pixel misalignment at raster cell boundaries that could leave valid MultiStack cells uncredited or assign provenance to an adjacent cell.
- Fixed resumed stack provenance omitting sources whose persistent provenance state was created in an earlier run.
- Fixed temporary provenance-state/backend metadata leaking into finalized source-mask products.
- Fixed source masks retaining contributions that had been superseded by higher-priority data in mixed stacking.
