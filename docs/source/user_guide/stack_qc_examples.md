# Stack QC examples

The repository contains four complete recipes in `examples/stack_qc/`:

| Recipe | Source QC and final DEM grid |
| --- | --- |
| `redondo_1_9.yaml` | Redondo, 1/9 arcsecond |
| `redondo_1s.yaml` | Redondo, 1 arcsecond |
| `la_canyons_1_9.yaml` | LA Canyons, 1/9 arcsecond |
| `la_canyons_1s.yaml` | LA Canyons, 1 arcsecond |

All use NAD83 geographic bounds (EPSG:4269) and the same filter settings. They omit optional qc_res so QC follows each final grid. Use separate
output folders and stock Fetchez, with the normal Globato command:

```bash
globato run examples/stack_qc/redondo_1s.yaml \
  --outdir /path/to/redondo_1s --shared-cache /path/to/data --fail-fast
```

To evaluate finer QC on the 1s final grid, copy a 1s recipe, add
`qc_res: "1/9s"` to its module's stack_qc args, and add `stack_qc_grid` with
the same res, qc_res and crs to the module's hooks (a module's hooks run before
the global `side_stack`). Keep stack_combine and the final interpolation
settings unchanged. See the Stack QC user guide for units,
integer nesting, processing bounds and optional coverage consumers.
