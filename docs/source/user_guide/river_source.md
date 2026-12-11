# Prepared River bathymetry

Use `globato river-source` to estimate riverbed elevations from an existing
measured raster, a prepared hydrographic network, and prepared masks. The
command runs offline and publishes a modeled source for use in a separate DEM
recipe. Prepare the network, masks, and vertical datum before running it.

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
| `network` | Prepared GeoPackage with `graph_edges`, `nhdarea_clip`, and `nhdarea_aoi` layers. Edges carry the directed River topology and the `nhdarea_supported` flag. |
| `river_domain_mask`, `permission_mask` | River solve domain and permitted publication area. A value of 1 allows use. |
| `aoi`, `source_aoi` | Export and prepared source bounds in west/east/south/north order, in geographic degrees separated by slashes. |
| `working_crs`, `resolution_m`, `vertical_epsg` | Projected metre grid, positive resolution in metres, and matching vertical datum. The default datum is NAVD88 (5703). |
| `solve_domain`, `seed_aoi` | Optional explicit solve bounds and network selection area. |
| `connected_water_mask`, `estuary_transition_mask` | Optional prepared connected water and transition masks. |
| `exclude_measured_from_source` | Publication rule. Defaults to true and excludes modeled values over the aligned measured support. Set false to allow overlap and let the receiving stack resolve it. |
| `river` | Optional scientific settings: `active_raster_halo_km`, `anchor_density_radius_m`, and `scaffold_transition_m`. |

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
   depth. The backbone stage applies profile and junction constraints.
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
record receipts before reusing a successful publication. Use a fresh output
directory when the inputs or versions change or an output receipt is missing.
A request with no applicable River support exits successfully with
`not_applicable` in the run report. Invalid inputs and execution errors exit
with a nonzero status.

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
with the tests in `tests/test_prepared_river_source.py`, then compare the
affected stage metrics, bed elevations, and supported area on a field case.
When committing a change that invalidates cached scientific products, bump
`RIVER_SCIENTIFIC_PRODUCTS` in `src/globato/bathy/science/shared/identity.py`.
For a change that invalidates the cached canonical domain, bump
`RIVER_CANONICAL_DOMAIN` there.
