# Prepared River bathymetry

Use `globato river-source` to estimate riverbed elevations from an existing
measured raster, local NHD layers or a prepared hydrographic network, and
prepared masks or local classified OSM topology. The command runs offline and
publishes a modeled source for use in a separate DEM recipe. Prepare the
measured vertical datum first.

```bash
globato river-source river_inputs.json --out-dir river_run --cache-root ./cache
```

On success the command prints the path to `sources/river/river_source.json`
inside the output directory.

## Prepared inputs

The request is a JSON object with `"schema": "BathyPreparedInputs/v1"` and
`"provider": "river"`. File paths can be absolute or relative to the request.

| Field | Input |
| --- | --- |
| `measured_values` | Georeferenced measured bed and bank elevations in metres with explicit vertical-reference metadata. Use a finalized measured MultiStack or a prepared elevation raster with an optional second band named `model_weight`. |
| `protected_mask` | Measured support mask. A value of 1 makes a valid measured cell eligible as a model control. Required for a prepared elevation raster and optional for a finalized MultiStack. |
| `network` | Prepared River GeoPackage. Omit it when supplying local NHD inputs (see below). |
| `river_domain_mask`, `permission_mask` | River solve domain and permitted publication area. A value of 1 allows use. Omit both when supplying local `osm_topology`. |
| `aoi`, `source_aoi` | Export and prepared source bounds in west/east/south/north order, in geographic degrees separated by slashes. |
| `working_crs`, `resolution_m`, `vertical_epsg` | Projected metre grid, positive resolution in metres, and matching vertical datum. The default datum is NAVD88 (5703). |
| `solve_domain`, `seed_aoi` | Optional explicit solve bounds and network selection area. |
| `connected_water_mask`, `estuary_transition_mask` | Optional prepared connected water and transition masks. |
| `exclude_measured_from_source` | Publication rule. Defaults to true and excludes modeled values over the aligned measured support. Set false to allow overlap and let the receiving stack resolve it. |
| `river` | Optional scientific settings: `active_raster_halo_km`, `anchor_density_radius_m`, `scaffold_transition_m`, `depth`, and `depth_mode`. |

River defaults to `depth: 1.0` (metres below the estimated water surface)
and `depth_mode: auto`. No extra arguments are needed. Set the optional
`river` mapping under the `river_source` hook arguments or in a prepared request:

```yaml
river:
  depth: 2.5
  depth_mode: auto
```

- `auto`: use the existing observed-depth model where the connected component
  has accepted bed offsets; otherwise use the configured depth. If the whole
  solve has bed observations but all fail offset QC, decline rather than bypass QC.
- `fixed`: use the specified depth for the raw River bed model, ignoring measured
  depth anchors. The observed-offset artifact remains available for diagnostics.
- `measured`: do not use the configured depth; omit disconnected components
  without accepted offsets. Within supported components the existing
  observed-depth interpolation, extrapolation and scaffold remain in use.

Depth must be finite and between 0.10 and 50 m. The raw backbone is WSE minus
modeled depth; existing longitudinal, confluence and channel-surface methods
still apply. The assumed depth is not measured bathymetry or an accuracy
estimate. Centerline source labels and metrics distinguish its use. All modes
require measured water-surface support and obey existing publication masks,
including broad-estuary exclusion. Fixed mode does not overwrite the original measured
stack; the receiving Globato recipe determines admission using native weights.

For a finalized MultiStack, River reads band 1 for elevation and band 3 for
the finalized cell weight. A cell must have valid elevation and a positive
count in band 2. A supplied `protected_mask` further limits which cells are
available to the model. Supplied model weights must be finite and positive
on eligible measured cells. A finalized MultiStack can declare its vertical
reference through a recognized compound CRS with a metre-based height axis,
such as `EPSG:32619+5703`, or through explicit raster tags. A prepared
elevation raster requires these tags. Here are the values for NAVD88.

```text
VALUE_TYPE=elevation
UNITS=meters
SIGN_CONVENTION=relative_to_datum
VERTICAL_SEMANTICS=absolute_elevation
VERTICAL_DATUM=NAVD88
VERTICAL_DATUM_EPSG=5703
VERTICAL_REFERENCE_CONTRACT=RasterVerticalReference/v1
```

Store elevation and weight bands as unscaled physical values. River retains
eligible nearby depth observations and uses a separate view of the measured
raster for water-surface estimation from the banks. Prepared masks should
resolve the wet channel on the measurement grid. Expanding a coarse mask
onto a finer grid cannot identify subpixel bank or bed conditions.

The declared vertical reference must match `vertical_epsg`. Transform
measurements into the requested datum before generating the input raster.

Pass the measured-only stack before adding River or other modeled sources.
Use the finalized raster with elevation, count, and weight bands. The training
weights travel with the measured stack. The publication option
`exclude_measured_from_source` controls where River writes modeled values after
fitting. The measured input is read-only. Set the modeled
source contribution weight independently in the DEM recipe.

## Prepare a network from local NHD data

The command accepts either an existing `network` GeoPackage or local NHD
flowlines and areas. To use local data, replace `network` with the following
fields in your existing request. The measured input and either prepared
masks or local OSM topology are still required. This is a request fragment,
not a complete request.

```json
{
  "nhd_flowlines": "flowlines.geojson",
  "nhd_areas": "areas.geojson",
  "nhd_aoi": "-71.164484177/-70.745515823/42.7120337765/42.8779662235"
}
```

| Field | Requirement |
| --- | --- |
| `nhd_flowlines` | Local GeoJSON containing directed NHD reaches. Supply complete reaches with their original endpoint IDs, not pre-clipped pieces carrying unchanged IDs. |
| `nhd_areas` | Local GeoJSON containing NHD area polygons with an `FType` field. |
| `nhd_aoi` | Geographic west/east/south/north bounds enclosing `source_aoi`. |
| `nhd_snap_m` | Optional positive endpoint-bin size in metres (default 30). Used only to resolve missing source node IDs; it is not a search radius. |

Both files must have a CRS (GeoJSON defaults to WGS84). Common NHD field
names, including `FromNode`, `ToNode`, and `NHDPlusID`, are normalized to the
internal names. The prepared network uses the UTM zone and hemisphere of
the NHD AOI centre; Fetchez supplies the shared geometry and projection
utilities.

### What network preparation does

1. Clip reaches and area polygons to the network AOI. Select Stream/River
   polygons (NHD FType 460) for channel support using the existing NHDArea
   association rule. Other reaches may remain as topology-only connections.
2. Preserve source node IDs at intact endpoints. If an ID is missing, use
   the unique known ID in the same projected endpoint bin, or assign a
   geometric ID when no known ID is present. Distinct known IDs are never
   merged. Each cut endpoint receives a separate boundary ID.
3. Identify connected systems and select an outlet for each. Compute
   shortest network distances to the outlet and use them to orient reaches.
   Prefer explicit NHD terminal flags when choosing outlets; a fallback
   outlet is inferred rather than measured.
4. Annotate branch order, junctions and connected longitudinal profile
   segments for the existing River solver.
5. When connected water is available, check the selected outlet profile
   against it. River can reroute short dry sections between wet endpoints,
   keeping tributaries attached, and extend an existing channel polygon
   through adjacent connected water toward the mouth. A downstream reach
   gains support only if it crosses the extended polygon's interior.
   River recomputes distances along the adjusted network. The existing
   ocean, estuary and permission masks still govern prediction eligibility.

Ambiguous endpoint matches, self-intersecting reaches and multipart lines
that cannot be merged without reversing their parts are rejected. If no supported channel is
available, the request can return `not_applicable` instead.

### Limits of connected-water refinement

River follows the outlet profile through consecutive, forward-directed reaches
with one channel owner. It leaves unbracketed dry ends and internal ownership
gaps alone. It can extend the last supported polygon toward the mouth.
The following bounds are conservative heuristics for the tested coastal
channels. They are measured in the network's projected CRS.

| Decision | Purpose |
| --- | --- |
| Look for wet paths within 240 m of the profile and add water within 120 m of the routed line | Allow a detour while limiting expansion into nearby open water. |
| Consider dry spans from two grid cells to 800 m, including up to 40 m of wet line at each end when joining | Ignore pixel noise and avoid reconstructing long missing reaches. The 800 m limit applies to the bracketed span before joining. |
| Weight path length by `1 + 12 / (clearance + 2)` with clearance in metres | Favor cells away from banks while permitting narrow passages. |
| Accept lengths between 65% and 150% of the replaced interval and tributary moves up to 150 m | Reject large shortcuts, long detours and distant junctions. |

Raster reads use tiles of up to 2,048 by 2,048 cells. River joins wet
fragments across tile seams before checking channel ownership. A local
path search exceeding 500,000 cells logs a warning and leaves that span
unrouted to bound graph memory. Geometry changes can affect bank samples,
estuary detection and inferred bed elevations. Review the resulting network
when using substantially different channel sizes or resolutions.

### Inspect the generated network

When local preparation generates a network, River writes `network.gpkg` in
the run directory. Its three layers use the same projected CRS.
River preserves this file and any user-supplied network. When it adjusts
the internally prepared channel, the working geometry is in
`domain/wet_channel.gpkg` with automatic masks or `wet_channel.gpkg` with
prepared masks. A supplied `network` bypasses this adjustment.

| Layer | Contents |
| --- | --- |
| `graph_edges` | Directed flowlines, including topology-only links. `nhdarea_supported` identifies reaches traversing supported channel polygons. |
| `nhdarea_clip` | Stream/River polygons used to determine channel support. |
| `nhdarea_aoi` | All retained area polygons for geographic context. |

In `graph_edges`, `from_node` and `to_node` identify geometry endpoints;
`upstream_node_id` and `downstream_node_id` identify inferred flow direction.
`distance_to_outlet_*_m` decreases downstream, while
`station_downstream_*_m` increases downstream within each component. The
`*_from_m` and `*_to_m` suffixes refer to geometry endpoints. Direction
validity and trust flags distinguish usable outlet-based orientation from
orientation confirmed by both source node IDs. `profile_group_id` and
`parent_profile_group_id` identify the chains and downstream connections
used in profile fitting. `reach_id`, `source_levelpath_id` and the source-node
presence flags retain source identity and provenance.

The existing solver selects the canonical modeling network from these
layers, then uses the measured raster and either prepared or automatically
generated masks. Network preparation itself does not download data, estimate
riverbed elevations, or integrate them into a DEM.

## Prepare modeling masks from local OSM topology

Instead of the four prepared domain fields (`river_domain_mask`,
`permission_mask`, `connected_water_mask`, `estuary_transition_mask`), supply
these fields in the same request. Either a prepared network or local NHD
inputs can be used. No Coast Mask hook or online acquisition is required.

```json
{
  "osm_topology": "osm_barrier.geojson",
  "osm_resolution": 0.00008983111749910169,
  "osm_margin_cells": 72
}
```

| Field | Requirement |
| --- | --- |
| `osm_topology` | Local GeoJSON or single-layer GeoPackage containing classified water and land polygons, in EPSG:4326 or EPSG:4269. Use the `class` attribute from the topology output of `osm_landmask`, not a binary coastline. |
| `osm_resolution` | Positive geographic raster increment in degrees. |
| `osm_margin_cells` | Nonnegative integer number of cells surrounding `source_aoi` on the geographic water grid. Supply sufficient coverage for the river-to-ocean connection if present. |

The example grid reproduces the historical Merrimack experiment; it is not
an accuracy requirement or universal resolution. The projected River mask
uses `working_crs` and `resolution_m` on the outward-aligned source bounds.

1. Rasterize explicit water and land. Where classes overlap, land wins.
   Unknown cells remain excluded. Keep four-connected water components that
   touch the selected NHD channel. If any such component also contains
   explicit ocean, retain the coastal-connected components only. Otherwise
   use the channel-associated inland components; detached ocean does not
   force a coastal interpretation. These are raster connectivity decisions,
   not a guarantee of real hydraulic connectivity.
2. Rasterize the canonical NHD Stream/River polygons. On coastal systems,
   evaluate the outlet mainstem width using twice the distance to the nearest
   outside-channel cell, sampled along the flowline. The outlet sample must
   be within 200 m of mapped ocean or estuary evidence plus half a raster-cell diagonal.
3. Locate the first sustained widening to at least three times the upstream
   reference width. The reference is the median of the upstream half of the
   smoothed profile (500 m running-median window). Require at least 500 m
   of profile on each side and persistent downstream widening. Cut across
   the channel normal to the local mainstem and identify the downstream
   eight-connected component. Remove that estuary component and mark
   remaining channel cells within 500 m of it (straight-line raster
   distance, not along-stream distance) for the bank-support calculation.
   These are geometric heuristics, not measured tidal limits. A detected
   cut that cannot split the original outlet-connected channel component
   is an error, not an inland fallback. A bypass around the cut is not
   a successful partition.
4. Intersect the remaining channel with the selected explicit OSM water.
   Always exclude mapped ocean. A mapped estuary label alone is not a
   tidal-channel cutoff: retain an upstream mapped channel component only
   if at least 500 m of upstream non-estuary width reference and 500 m of
   sampled mapped channel support a confined channel. Its full component
   width must remain below three times that upstream reference; retain the
   geometric downstream cut and conservatively exclude broad or insufficiently
   sampled mapped components. This does not determine the head of tide, and
   classification can depend on available source extent.
   Automatic coastal preparation requires either a geometric partition or
   mapped estuary in the channel. Supply verified prepared inland masks when
   the coastal boundary is unresolved. Inland channels need no coastal cut.
   River also screens bed observations against classified water polygons on
   the measured grid.
   If no explicit wet component touches the NHD channel, or no eligible
   cells remain, the request fails with an error. In coastal mode, an OSM
   coverage gap can also exclude disconnected upstream wet components.
   The generated River mask is also the permission mask; measured overlap
   remains controlled by `exclude_measured_from_source`.

The two input choices are independent: prepared network or local NHD;
prepared masks or local OSM topology. Do not combine OSM settings with
prepared masks in one request. All paths may be relative to the request.

No elevation measurements, River fitting parameters, or DEM weights are
changed by this preparation. The ordinary interpolation barrier is unchanged.

The generated files have two different grid contracts:

| Mask | Grid and meaning |
| --- | --- |
| `osm_connected_water.tif` | Geographic OSM grid; selected explicitly wet components. |
| `marine_water.tif` | Geographic OSM grid; explicit ocean cells within those components, not the entire ocean-connected river. |
| `river_domain.tif` | Projected River grid; eligible NHD channel cells after water and estuary screening. |
| `estuary_clip_mask.tif` | Projected River grid; excluded downstream channel and unresolved or broad mapped estuary cells. |
| `estuary_transition_mask.tif` | Projected River grid; remaining channel within 500 m of the clipped component, before OSM screening. |

All five masks use binary values (1 denotes membership). The generated
river domain limits both guidance and publication; it does not assign weights.

## Scientific stages

1. **Select reaches and align the measurements.** Select the connected
   river component from the supplied network and build a projected working
   grid. Align measured elevations, their support, and their weights to it.
   The working extent can be larger than the requested export area.
2. **Estimate water-surface elevation (WSE).** Sample measured bank
   elevations on cross sections normal to the channel, fit a longitudinal
   profile along the directed river, and reconcile the profiles at junctions.
3. **Estimate depth and form the bed profile.** At stations with bed
   observations, subtract the measured bed elevation from fitted WSE to
   estimate depth. Screen the observed depths and use them to model depth
   along the river. The initial centerline bed is fitted WSE minus modeled
   depth. Within a profile bracketed by accepted bed controls, the backbone
   blends toward a broad longitudinal bed trend where nearby controls provide
   sparse support. The adjustment tapers to zero at either end of the measured
   span. The existing depth model handles upstream and downstream extrapolation.
   The measured elevations and weights remain available as input observations.
   A run without accepted bed controls still declines to publish River guidance.
4. **Grid and publish the supported bed.** Extend the centerline solution
   into its associated channel areas. Export to the requested grid and keep
   cells where the solution is valid and the publication masks allow it.
   Apply the measured-cell exclusion if enabled.

## Outputs and reuse

| Output | What to inspect |
| --- | --- |
| `sources/river/river_source_*.tif` | Modeled bed elevations in metres relative to the declared vertical datum. Unpublished cells are NoData. |
| `sources/river/river_support_*.tif` | Binary mask on the same grid. A value of 1 marks a published bed elevation. |
| `sources/river/river_source.json` | Modeled-source role, grid, vertical datum, supported cell count, raster filenames and checksums, and model provenance. |
| `prepared_run.json` | Input and output receipts, result status, stage summaries, and paths to diagnostics. |
| `network.gpkg` | Generated only for the local NHD input route; inspect its three layers in a GIS. |
| `domain/` | Automatic masks: `osm_connected_water.tif`, `marine_water.tif`, `river_domain.tif`, `estuary_clip_mask.tif`, `estuary_transition_mask.tif`. |

Use the existing `local_fs`, raster reader, and `side_stack` tools to load the
modeled elevation in a DEM recipe. Align it to the receiving grid and datum
and choose its weight and stack strategy there.
See [DEM generation](dem_generation.md).
The science diagnostics can report confidence separately from the binary
publication mask. Treat that confidence as advisory.

Start with an empty output directory. With a fresh output directory, River can
reuse compatible intermediate scientific products from `--cache-root` and
export again. With the same output directory, `--resume` verifies the input
identity, model and domain versions, and the elevation, support, and source
record receipts (including the generated network and automatic domain masks
when requested) before
reusing a successful publication. Use a fresh output
directory when the inputs or versions change or an output receipt is missing.
A request with no applicable River support exits successfully with
`not_applicable` in the run report. If a local network was generated before
this outcome, its receipt is still recorded and checked on resume. If
preparation found no usable network, no network output is required.
Invalid inputs and execution errors exit with a nonzero status.

## Changing the River model

Follow the stage order in `src/globato/bathy/science/river/run.py`. The
settings exposed by the prepared request are in `river/configuration.py`.
Most modeling changes belong in one module under `river/science/`.

| To change | Start with | Inspect |
| --- | --- | --- |
| Bank sampling or the water-surface elevation (WSE) fit | `wse_bank_support.py` for bank observations, `wse_profiles.py` for the longitudinal fit, and `wse_confluences.py` for junction continuity | `wse` stage metrics and the fitted WSE in the centerline solution |
| Depth below the water surface | `measurements.py` for observed depths and `modeled_offsets.py` for depths between or beyond observations | `measured_bed`, `observed_offsets`, and `modeled_offsets` metrics |
| The bed profile or the gridded channel shape | `backbone.py` combines water-surface elevations and depths along the centerline. `surface_interpolation.py` extends the bed into the channel. | `backbone` and `surface` metrics, the centerline solution, and the bed raster |

In `prepared_run.json`, look under `details.metrics` for the stage summaries
and the `scientific_outputs` paths. The River science GeoPackage includes a
`centerline_solution` layer for comparing fitted profiles and a
`measured_bed` layer for the sampled measurements. In the centerline
solution, compare `wse_proxy_z_m`, `offset_modeled_m`, and
`bed_backbone_z_m` along each reach. The published support raster shows
where the source provides elevations to a downstream recipe.

Run the same prepared request before and after a science change. Use separate
output directories and fresh cache directories for the comparison. Start
with the tests in `tests/river_bathy/test_prepared_river_source.py`, then compare the
affected stage metrics, bed elevations, and supported area on a field case.
When committing a change that invalidates cached scientific products, bump
`RIVER_SCIENTIFIC_PRODUCTS` in `src/globato/bathy/science/shared/identity.py`.
For a change that invalidates the cached canonical domain, bump
`RIVER_CANONICAL_DOMAIN` there.

## Generate guidance in a recipe

Place `river_source` after `multi_stack` or after the pair `side_stack` and
`stack_combine`, before interpolation. It needs one finalized measured
MultiStack. Repeated references to that file are fine. A missing or invalid
declared stack, or two different finalized stacks, stops the run.

River reads the elevations, counts and weights described above. Without a
contribution weight it returns the original entries and leaves the measured
stack, fusion state and Ordinary interpolation unchanged. Omit the hook to disable River.

To replay a finished stack, replace the path below with a real input.
Use the same hook block in a stacking recipe.

```yaml
region: "-71.1399993195/-70.77/42.7300133627/42.8599992939"
modules:
  - module: local_fs
    args:
      path: /absolute/path/to/measured.tif
global_hooks:
  - name: river_source
    args: {}
```

Run `globato run recipe.yaml --outdir ./river_review --shared-cache ./cache`.
The recipe region defines the export. `source_aoi` defaults to that region
in geographic degrees and must enclose it. No geospatial arguments are required:
River selects the UTM zone of the source AOI centre using the existing NHD
CRS-selection utility, uses a 10 m working grid, and derives the geographic OSM
increment (0.00008983111749910169 degrees at 10 m, scaled with `resolution_m`).
The OSM margin defaults to 72 cells. For specialized cases, override
`working_crs`, `resolution_m`, `osm_resolution`, or `osm_margin_cells` explicitly.
River inherits the measured stack's vertical reference from its compound CRS
or explicit elevation-reference tags. It requires a recognized metre-height
vertical CRS. Missing or conflicting metadata fails before ancillary acquisition;
River does not transform or assume a datum. If supplied, `vertical_epsg` is an
assertion that must match the measured stack, not a datum override. Set the
target reference in the parent recipe and transform measurements before stacking.
The working CRS must be horizontal and two-dimensional. All resolved values
are recorded in `river_request`. These defaults apply to the recipe hook,
not the standalone prepared-input JSON contract.
The solve bounds and seed follow the prepared-input rules above. The recipe
defaults to `exclude_measured_from_source: false` to retain modeled overlap
for later use. The standalone command still defaults to true.

Fetchez 0.14.0 or newer acquires NHDPlus HR flowlines and areas with
`arcgis_features` and requests classified `osm_landmask` topology with
`allow_fallback: false`. The NHD bounds default to a 2 km halo around
`source_aoi`. Supply `nhd_aoi` to override them. To work offline, supply
absolute paths for both `nhd_flowlines` and `nhd_areas`, plus `osm_topology`.
Either the NHD pair or OSM can also be supplied independently. A valid inland
response can lack coastline. If background classification needs GMRT, the
elevation must be finite. Acquisition errors stop the hook.

To reuse a completed Coast Refine group, run `river_source` after
`coast_mask_refine` and measured stacking. Set `coast_mask_group` to the
published name in place of `osm_topology`. For example, if the group is
named `coastline` and covers the source area without a margin, use

```yaml
- name: river_source
  args:
    coast_mask_group: coastline
    osm_margin_cells: 0
```

River reads the group's classified `refined_topology.gpkg` directly. The
publication must match the measured grid CRS (EPSG:4269 or EPSG:4326)
and cover the measured grid and source area including the requested margin.
Keep enough water extent to capture the outlet. An unknown group or
insufficient coverage stops the run. River does not fetch a replacement
coastline. NHD inputs and the existing estuary checks still apply.

When River runs, the catalog receives `river_request` and `river_run` on success.
A ready result also publishes `river_source`, `river_support` and
`river_source_record`. For `not_applicable`, inspect the reason in
`prepared_run.json`. Without a weight, no guidance enters the DEM.

`output` defaults to `river` under the tile directory. Its sibling
`river-inputs` holds resolved requests and ancillary work. Use a separate
output per tile. When the hook executes again, it verifies the completed
run before reuse. Changed inputs, damaged products or incomplete runs need
a fresh output directory. For VRT measurements this check reads the pixels
as well as the descriptor. Keep backing files stable throughout a run.

Fetchez refresh updates discovery. Existing acquired files may still be
reused. For fresh data without replacing prior downloads, use new output
and shared-cache directories. Explicit recipe-context overwrite can replace
acquired files. It does not reset the prepared output. CLI batch resume
can skip a completed tile entirely. Use `--no-resume` to execute it again.

## Use River in a DEM

Set a positive `weight` on `river_source` to contribute a modeled elevation
where River has support. Put measured provenance hooks before River. Then
focus on `multi_stack` and run the usual interpolation hook. For example,
append these global hooks to a recipe whose point streams are already in
NAD83 and NAVD88 metres in the Merrimack area.

```yaml
global_hooks:
  - name: multi_stack
    args:
      res: 0.0000308641975308642
      crs: EPSG:5498
      strategy: mixed
      weight_threshold: "0.1/0.25/0.5/1/2"
      output: "%tile_dir%/measured.tif"
  - name: river_source
    args:
      weight: 0.5
  - name: focus_sink
    args: {target: multi_stack}
  - name: ms_binary_cudem
    args:
      resolutions: [0.0000308641975308642, 0.0000925925925925926, 0.0002777777777777778, 0.0008333333333333334, 0.0025, 0.004166666666666667]
      steps: 5
      weights: [0.5, 0.5, 0.5, 0.25, 0.1]
      blend_dists: [64, 32, 16, 8, 4, 2]
      algos: [raster_fill, raster_fill, raster_fill, raster_fill, raster_fill, "raster_fill:max_dist=100"]
      previous_tier_resampling: cubic_spline
      barrier: osm
      bathy_max_z: "ocean:-0.01,river:None,lake:None,wetland:None,estuary:0"
      inland_decay_dist: 0
      output: "%tile_dir%/dem.tif"
```

Run with `globato run recipe.yaml --outdir ./tile --shared-cache ./cache`.
The numbers above illustrate a particular comparison. Choose weights and
tiers for your sources. The River weight applies once per supported cell.
It is independent of the training weights and model confidence.

| Configuration | Input to interpolation |
| --- | --- |
| Hook omitted or `weight: 0` | Original stack. No River acquisition or fitting. |
| Weight omitted | Original stack. Generate guidance only. |
| Positive weight, no applicable channel or no eligible destination cells | Original stack. |
| Positive weight and support | Separate combined stack. |

Both `multi_stack` and `side_stack` followed by `stack_combine` supply the
required measured stack and its `fusion-state` artifact. When replaying a
local stack, declare its original state with the module hook
`{name: set-entry, args: {key: artifacts, value: {fusion-state: /absolute/path/measured.fusion.tif}}}`.
Use a north-up, square-cell GeoTIFF for interpolation. A missing, ambiguous
or mismatched state on a ready source fails the run.

River samples the published elevation by nearest neighbor on the measured
grid. It checks support, connected water, channel permission, the estuary
cut and classified water on that grid. Land, unknown cells, open ocean and excluded broad estuary cannot supply
River points. Confined tidal channels that pass the domain checks may supply points. Set `exclude_measured_from_source: true`
to prevent all measured overlap on both grids.

The child recipe reads the aligned raster into a fresh `side_stack`.
`stack_combine` combines the measured FusionState first and River second.
The strategy and thresholds default to those of the measured stack.
Override `strategy` or `weight_threshold` on `river_source` to change only
this second combination. With the example's `mixed` policy, weight 0.5
fills gaps, replaces lower tiers, blends with weights from 0.5 up to
but excluding 1, and preserves higher tiers. A mean strategy can blend
every overlap. Interpolation has its own tier settings and can propagate
changes beyond the source footprint.

Each combination writes a fresh `admission-*/admission.json` under the
River output. It records the weight, policy, measured-cell exclusion setting,
supported cell count, source record, native side-stack receipt and paths to
measured, modeled and combined products. The catalog
publishes these as `river_admission`, `measured_stack`, `measured_fusion_state`,
`river_aligned`, `river_side_stack`, `river_stack` and `river_fusion_state`.
The downstream entry keys `multi_stack` and `fusion-state` now reference the
combined pair. Use `focus_sink` with `target: multi_stack` for either stacking
path. If `stack_combine` produced the measured stack, its existing focus
target also follows the combined stack. Read observation counts from the
measured stack because combined counts can include a model contribution.
