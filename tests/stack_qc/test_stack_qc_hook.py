"""stack_qc as a standard collection hook in the ordinary fetchez pipeline.

Side-stacks are made by the normal stream stage, stack_qc records filtered
copies as ``qc-side-stack``, and stack_combine assembles the stack from them.
No external data service is used.
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from fetchez.core import run_fetchez
from fetchez.hooks.focus import FocusSink
from fetchez.modules import FetchModule
from fetchez.spatial import Region

from globato.qc.hooks.stack_qc import StackQC, StackQCGrid
from globato.qc.hooks.stack_qc_review import StackQCReview
from globato.dem.hooks.binary_cudem import BinaryCudemStepDown
from globato.elevation.hooks.fusion.multi_stack import MultiStackHook
from globato.elevation.hooks.fusion.side_stack import SideStackCheck, SideStackGenerate
from globato.elevation.hooks.fusion.stack_combine import StackCombine
from globato.qc.stack import geometry, io
from globato.qc.stack.settings import Settings


INTERPOLATION = dict(
    steps=1,
    resolutions="3/9",
    weights=[0.5],
    algos="raster_fill/raster_fill",
    barrier=None,
    inland_decay_dist=0,
)


class FixtureMB(FetchModule):
    name = "mbdb"

    def __init__(self, path, **kw):
        self.path = path
        kw.setdefault("use_cache", False)
        super().__init__(**kw)

    def run(self):
        self.results = [
            dict(
                url=Path(self.path).as_uri(),
                dst_fn=self.path,
                data_type="xyz",
                src_srs="EPSG:32611",
                survey_id="synthetic-acquisition",
            )
        ]
        return self

    def fetch_entry(self, entry, **kw):
        assert Path(entry["dst_fn"]).is_file()
        return 0


def points(tmp_path):
    y, x = np.indices((64, 64))
    xx = 350000.0 + x * 3 + 1.5
    yy = 3750000.0 - y * 3 - 1.5
    z = -100.0 + x * 0.01 + y * 0.01
    z[32, 32] += 100.0  # one spike
    path = tmp_path / "points.xyz"
    if not path.exists():
        np.savetxt(path, np.column_stack((xx.ravel(), yy.ravel(), z.ravel())))
    return path


def build(
    tmp_path,
    *,
    qc_args=None,
    weight=1.0,
    final_weights=(0.5,),
    tag="a",
    review=False,
    context=None,
):
    """One side_stack -> stack_qc (module hook) -> stack_combine build.

    With ``review``, ``stack_qc_review`` runs at the finalize stage of the same
    execution, as ``ensure-hook`` adds it in a recipe.
    """
    region = Region(350000.0, 350192.0, 3749808.0, 3750000.0, srs="EPSG:32611")
    args = dict(
        res="3",
        crs="EPSG:32611",
        stack_strategy="mean",
        stack_weight_threshold="1",
        max_passes=1,
        stop_when_stable=False,
        terrain_restoration=0,
        interpolation=INTERPOLATION,
        cache_dir=str(tmp_path / "qc"),
        workers=1,
    )
    if review:
        # Run directly, not from a recipe plan, stack_qc cannot see the review
        # hook, so ask it to keep the surfaces the review reads.
        args["keep_working_surfaces"] = True
    qc = StackQC(**dict(args, **(qc_args or {})))
    mod = FixtureMB(
        str(points(tmp_path)),
        src_region=region,
        outdir=str(tmp_path / "source_cache"),
        weight=weight,
        hook=[qc],
    )
    mod.run()
    out = tmp_path / tag
    out.mkdir(exist_ok=True)
    final = BinaryCudemStepDown(
        **dict(INTERPOLATION, weights=list(final_weights)),
        output=str(out / "dem.tif"),
    )
    hooks = [
        SideStackCheck(res="3", crs="EPSG:32611"),
        SideStackGenerate(res="3", crs="EPSG:32611"),
        StackCombine(
            res="3",
            crs="EPSG:32611",
            strategy="mean",
            source_artifact="qc-side-stack",
            output=str(out / "stack.tif"),
        ),
    ]
    hooks += [FocusSink(target="multi_stack"), final]
    if review:
        hooks.append(StackQCReview(dem=str(out / "dem.tif")))
    return run_fetchez(
        [mod], threads=1, global_hooks=hooks, ignore_failures=False, context=context
    )


def results(tmp_path):
    return sorted((tmp_path / "qc").glob("*/result_*.json"))


def test_hook_filters_spike_and_feeds_stack_combine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = points(tmp_path).read_bytes()
    out = build(tmp_path)
    dem = Path(out[0][1]["dst_fn"])
    with rasterio.open(dem) as ds:
        assert ds.count == 1
        assert float(ds.read(1, masked=True).max()) < -90.0  # spike removed
    (report,) = results(tmp_path)
    report = io.read(report)
    assert report["rejected_source_cells"] >= 1
    assert points(tmp_path).read_bytes() == original
    # The filtered side-stack is a new artifact; the original is untouched.
    accepted = list((tmp_path / "qc").glob("*/accepted_*/*.tif"))
    assert len(accepted) == 1
    artifacts = out[0][1]["artifacts"]
    assert artifacts["qc-side-stack"] == str(accepted[0])
    assert Path(artifacts["side-stack"]).is_file()
    assert artifacts["side-stack"] != str(accepted[0])


def test_cached_result_is_reused_and_unrelated_changes_do_not_refilter(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    build(tmp_path, tag="a")
    (first,) = results(tmp_path)
    stamp = first.stat().st_mtime_ns
    # Same filter, different final DEM tiers: no new filter run.
    build(tmp_path, final_weights=(0.25,), tag="b")
    assert results(tmp_path) == [first]
    assert first.stat().st_mtime_ns == stamp
    assert len(list((tmp_path / "qc").glob("*/SOURCES.json"))) == 1


@pytest.mark.parametrize(
    "change",
    [
        dict(qc_args=dict(threshold_scale=2.0)),
        dict(qc_args=dict(median_windows="3/5/9")),
        dict(weight=0.5),
    ],
)
def test_filter_settings_or_module_weight_refilter(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    build(tmp_path, tag="a")
    build(tmp_path, tag="b", **change)
    assert len(list((tmp_path / "qc").glob("*/SOURCES.json"))) == 2


def test_more_passes_reuse_earlier_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build(tmp_path, tag="a")
    build(tmp_path, tag="b", qc_args=dict(max_passes=2))
    # Same key (passes are not part of it), a second result file, one entry.
    assert len(results(tmp_path)) == 2
    assert len(list((tmp_path / "qc").glob("*/SOURCES.json"))) == 1


def test_hook_refuses_a_multi_stack_pipeline(tmp_path):
    region = Region(350000.0, 350192.0, 3749808.0, 3750000.0, srs="EPSG:32611")
    qc = StackQC(res="3", crs="EPSG:32611", interpolation=INTERPOLATION)
    mod = FixtureMB(str(points(tmp_path)), src_region=region, outdir=str(tmp_path))
    entry = dict(artifacts=dict(multi_stack="stack.tif"))
    with pytest.raises(ValueError, match="stack_combine"):
        qc.run([(mod, entry)])


def test_global_hook_filters_only_named_modules(tmp_path):
    qc = StackQC(
        res="3", crs="EPSG:32611", interpolation=INTERPOLATION, modules="other"
    )
    region = Region(350000.0, 350192.0, 3749808.0, 3750000.0, srs="EPSG:32611")
    mod = FixtureMB(str(points(tmp_path)), src_region=region, outdir=str(tmp_path))
    entries = [(mod, dict(artifacts=dict(multi_stack="stack.tif")))]
    assert qc.run(entries) is entries  # mbdb is not named, so nothing runs


def test_qc_res_scales_the_working_ladder_and_must_nest():
    qc = StackQC(res="1s", qc_res="1/9s")
    fine = 1 / 3600 / 9
    assert qc.qc_increment == pytest.approx(fine)
    assert qc.working_hooks()[0]["args"]["resolutions"][0] == pytest.approx(fine)
    assert qc.working_hooks()[0]["args"]["resolutions"][1] == pytest.approx(
        3 / 3600 / 9
    )
    with pytest.raises(ValueError, match="nest"):
        StackQC(res="1s", qc_res="0.4s")
    assert StackQC(res="1s").qc_increment is None


def test_tuning_arguments_reach_settings():
    qc = StackQC(
        threshold_scale=2,
        median_windows="3/3/5",
        flank_distances="2/3/4",
        plane_tolerance=3.5,
        restoration_length_scale=9,
        restoration_fit_scale=2,
    )
    s = qc.settings
    assert s.median_windows == (3, 3, 5) and s.flank_distances == (2, 3, 4)
    assert s.detection_levels()[2]["local9"] == geometry.LEVELS[2]["local9"] * 2
    assert s.plane_tolerance_m == 3.5
    with pytest.raises(ValueError):
        StackQC(median_windows="3/4/5")


def test_default_settings_keep_the_original_constants():
    s = Settings()
    assert s.detection_levels() is geometry.LEVELS
    assert geometry.halo(s.median_windows, s.flank_distances) == 13


def test_parallel_geometry_matches_serial(tmp_path):
    from globato.qc.stack import source_windows

    rng = np.random.default_rng(3)
    z = np.cumsum(rng.normal(0, 1, (700, 650)), axis=0).astype("float32")
    z[rng.random(z.shape) < 0.01] += 50
    z[:20, :20] = np.nan
    path = tmp_path / "dem.tif"
    profile = dict(
        driver="GTiff",
        width=z.shape[1],
        height=z.shape[0],
        count=1,
        dtype="float32",
        nodata=np.nan,
        crs="EPSG:32611",
        transform=rasterio.transform.from_origin(0, 0, 3, 3),
    )
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(z, 1)
    serial = source_windows.geometry(path, tmp_path / "s", [2], workers=1)
    parallel = source_windows.geometry(path, tmp_path / "p", [2], workers=3)
    for level in serial:
        np.testing.assert_array_equal(
            np.asarray(serial[level]), np.asarray(parallel[level])
        )


def test_review_writes_page_after_final_dem(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    build(tmp_path, review=True)
    pages = list((tmp_path / "a" / "stack_qc_review").glob("*/review.html"))
    assert len(pages) == 1
    assert not list((tmp_path / "a" / "stack_qc_review").glob("*/review_ERROR.txt"))


def test_review_without_results_does_nothing(tmp_path):
    pytest.importorskip("matplotlib")
    entries = [(None, dict(dst_fn=str(tmp_path / "x.tif")))]
    assert StackQCReview().run(entries) is entries


def _fine_qc(tmp_path, **kw):
    ladder = dict(INTERPOLATION, resolutions="9/27")
    return ladder, StackQC(
        **dict(
            dict(
                modules="mbdb",
                res="9",
                qc_res="3",
                crs="EPSG:32611",
                stack_strategy="mean",
                stack_weight_threshold="1",
                max_passes=1,
                stop_when_stable=False,
                terrain_restoration=0,
                interpolation=ladder,
                cache_dir=str(tmp_path / "qc"),
                workers=1,
            ),
            **kw,
        )
    )


def test_finer_qc_grid_filters_then_delivers_on_the_dem_grid(tmp_path, monkeypatch):
    """The CRM layout: stack_qc_grid grids mbdb on the QC grid during the stream
    stage, side_stack leaves those entries alone, and stack_qc delivers on the
    DEM grid."""
    monkeypatch.chdir(tmp_path)
    region = Region(350000.0, 350189.0, 3749811.0, 3750000.0, srs="EPSG:32611")
    ladder, qc = _fine_qc(tmp_path)
    assert qc.working_hooks()[0]["args"]["resolutions"] == [3.0, 9.0]
    mod = FixtureMB(
        str(points(tmp_path)),
        src_region=region,
        outdir=str(tmp_path / "source_cache"),
    )
    mod.run()
    hooks = [
        SideStackCheck(res="9", crs="EPSG:32611"),
        StackQCGrid(modules="mbdb", res="9", qc_res="3", crs="EPSG:32611"),
        SideStackGenerate(res="9", crs="EPSG:32611"),
        qc,
        StackCombine(
            res="9",
            crs="EPSG:32611",
            strategy="mean",
            source_artifact="qc-side-stack",
            output=str(tmp_path / "stack.tif"),
        ),
        FocusSink(target="multi_stack"),
        BinaryCudemStepDown(**ladder, output=str(tmp_path / "dem.tif")),
    ]
    out = run_fetchez([mod], threads=1, global_hooks=hooks, ignore_failures=False)
    (report,) = results(tmp_path)
    report = io.read(report)
    assert report["rejected_source_cells"] >= 1
    (item,) = io.read(report["manifest"])["masks"].values()
    with rasterio.open(item["mask"]) as mask:
        assert mask.res == (3.0, 3.0)  # filtered on the QC grid
    artifacts = out[0][1]["artifacts"]
    print(artifacts)
    assert "side-stack" not in artifacts  # side_stack left mbdb alone
    with rasterio.open(artifacts["stack-qc-grid"]) as original:
        assert original.res == (3.0, 3.0)  # the QC grid
    with rasterio.open(artifacts["qc-side-stack"]) as accepted:
        assert accepted.res == (9.0, 9.0)  # delivered on the DEM grid
        assert accepted.tags()["GLOBATO_STACK_QC_SIGNATURE"] == report["signature"]
    with rasterio.open(out[0][1]["dst_fn"]) as dem:
        assert dem.res == (9.0, 9.0)
        assert float(dem.read(1, masked=True).max()) < -90.0


def test_finer_qc_grid_needs_stack_qc_grid(tmp_path, monkeypatch):
    """Without stack_qc_grid the hook says what to add."""
    monkeypatch.chdir(tmp_path)
    region = Region(350000.0, 350189.0, 3749811.0, 3750000.0, srs="EPSG:32611")
    _, qc = _fine_qc(tmp_path)
    mod = FixtureMB(
        str(points(tmp_path)), src_region=region, outdir=str(tmp_path / "src")
    )
    mod.run()
    hooks = [
        SideStackCheck(res="9", crs="EPSG:32611"),
        SideStackGenerate(res="9", crs="EPSG:32611"),
        qc,
    ]
    with pytest.raises(Exception, match="add stack_qc_grid"):
        run_fetchez([mod], threads=1, global_hooks=hooks, ignore_failures=False)


def test_unfiltered_modules_pass_their_side_stack_through(tmp_path):
    """Entries of modules stack_qc does not filter keep their side-stack as
    output_artifact, so stack_combine reads one artifact name for everything."""
    qc = StackQC(res="3", crs="EPSG:32611", interpolation=INTERPOLATION, modules="mbdb")
    region = Region(350000.0, 350192.0, 3749808.0, 3750000.0, srs="EPSG:32611")
    other = FixtureMB(str(points(tmp_path)), src_region=region, outdir=str(tmp_path))
    other.name = "other"
    entry = dict(artifacts={"side-stack": "other.tif"})
    qc.run([(other, entry)])
    assert entry["artifacts"]["qc-side-stack"] == "other.tif"


def test_stack_qc_only_runs_at_the_collection_stage():
    assert StackQC(res="3", crs="EPSG:32611").stage == "collection"
    with pytest.raises(ValueError, match="collection stage"):
        StackQC(res="3", crs="EPSG:32611", stage="manifest")


def test_review_finds_results_after_focus_sink_dropped_them(tmp_path, monkeypatch):
    """focus_sink keeps one entry's artifacts; the review finds QC results in the
    execution's artifact catalog, and only in its own execution's."""
    pytest.importorskip("matplotlib")
    from fetchez.core import FetchContext

    monkeypatch.chdir(tmp_path)
    context = FetchContext()
    build(tmp_path, context=context, qc_args=dict(keep_working_surfaces=True))
    assert len(context.artifacts.find("stack_qc")) == 1
    dem = tmp_path / "a" / "dem.tif"
    focused = [(None, dict(dst_fn=str(dem), artifacts={"multi_stack": "x.tif"}))]
    pages = tmp_path / "a" / "stack_qc_review"

    other = StackQCReview(dem=str(dem))
    other.context = FetchContext()
    other.run(focused)
    assert not list(pages.glob("*/review.html"))

    review = StackQCReview(dem=str(dem))
    review.context = context
    review.run(focused)
    assert len(list(pages.glob("*/review.html"))) == 1


def test_entries_without_contribution_keep_their_historical_dataset_id():
    entry = dict(url="https://example.org/a.fbt", checksum="abc")
    assert MultiStackHook._dataset_id(entry, 1.0) == "abc|w=1.0"


def test_second_build_reuses_the_cached_qc_grid(tmp_path, monkeypatch):
    """The QC grid is cached like a side-stack; a rebuild reads it, not the points."""
    monkeypatch.chdir(tmp_path)
    region = Region(350000.0, 350189.0, 3749811.0, 3750000.0, srs="EPSG:32611")

    def run():
        mod = FixtureMB(
            str(points(tmp_path)), src_region=region, outdir=str(tmp_path / "src")
        )
        mod.run()
        grid = StackQCGrid(modules="mbdb", res="9", qc_res="3", crs="EPSG:32611")
        out = run_fetchez([mod], threads=1, global_hooks=[grid], ignore_failures=False)
        return out[0][1]["artifacts"]["stack-qc-grid"]

    first = run()
    stamp = Path(first).stat().st_mtime_ns
    assert run() == first
    assert Path(first).stat().st_mtime_ns == stamp


def test_qc_grid_cache_follows_source_processing(tmp_path, monkeypatch):
    """A changed module hook (e.g. a datum rule) or weight must not reuse the
    cached QC grid."""
    from fetchez.hooks import FetchHook

    class Datum(FetchHook):
        name = "fixture_datum"
        stage = "manifest"

        def __init__(self, srs="EPSG:32611", **kwargs):
            super().__init__(**kwargs)
            self.srs = srs

        def run(self, entries):
            return entries

    monkeypatch.chdir(tmp_path)
    region = Region(350000.0, 350189.0, 3749811.0, 3750000.0, srs="EPSG:32611")

    def run(srs="EPSG:32611", weight=1.0):
        mod = FixtureMB(
            str(points(tmp_path)),
            src_region=region,
            outdir=str(tmp_path / "src"),
            weight=weight,
            hook=[Datum(srs=srs)],
        )
        mod.run()
        grid = StackQCGrid(modules="mbdb", res="9", qc_res="3", crs="EPSG:32611")
        out = run_fetchez([mod], threads=1, global_hooks=[grid], ignore_failures=False)
        return out[0][1]["artifacts"]["stack-qc-grid"]

    first = run()
    assert run() == first
    assert run(srs="EPSG:4979") != first
    assert run(weight=0.5) != first


def test_stack_qc_grid_refuses_entries_without_points_or_cache(tmp_path):
    region = Region(350000.0, 350189.0, 3749811.0, 3750000.0, srs="EPSG:32611")
    mod = FixtureMB(str(points(tmp_path)), src_region=region, outdir=str(tmp_path))
    entry = dict(
        url="file:///x.xyz",
        dst_fn=str(tmp_path / "x.xyz"),
        stream_type="raster-stream",
        stream=iter(()),
    )
    grid = StackQCGrid(modules="mbdb", res="9", qc_res="3", crs="EPSG:32611")
    with pytest.raises(ValueError, match="before side_stack"):
        grid.run([(mod, entry)])


def test_working_hooks_scale_every_ladder_and_drop_outputs():
    hooks = [
        dict(
            name="ms_binary_cudem",
            args=dict(resolutions="1s/3s", weights=[0.5], output="x.tif"),
        ),
        dict(name="raster_fill", args=dict(max_dist=30)),
    ]
    qc = StackQC(res="1s", crs="EPSG:4326+3855", qc_res="1/9s", working_hooks=hooks)
    first, second = qc.working_hooks()
    assert first["name"] == "ms_binary_cudem" and "output" not in first["args"]
    assert first["args"]["resolutions"] == pytest.approx([1 / 32400, 3 / 32400])
    assert second == dict(name="raster_fill", args=dict(max_dist=30))
    assert hooks[0]["args"]["output"] == "x.tif"  # the caller's list is unchanged


def test_interpolation_is_short_for_one_binary_cudem_working_hook():
    interpolation = dict(resolutions="3/9", weights=[0.5])
    short = StackQC(res="3", crs="EPSG:32611", interpolation=interpolation)
    long = StackQC(
        res="3",
        crs="EPSG:32611",
        working_hooks=[dict(name="ms_binary_cudem", args=interpolation)],
    )
    assert short.working_hooks() == long.working_hooks()
    with pytest.raises(ValueError, match="not both"):
        StackQC(
            res="3",
            crs="EPSG:32611",
            interpolation=interpolation,
            working_hooks=long.working_hooks(),
        )


@pytest.mark.parametrize(
    "hooks, match",
    [
        ([], "at least one"),
        ([dict(args={})], "needs a name"),
        ([dict(name="raster_fill", extra=1)], "unexpected keys"),
        ([dict(name="raster_fill", args=[1])], "mapping"),
    ],
)
def test_working_hooks_reject_malformed_entries(hooks, match):
    with pytest.raises(ValueError, match=match):
        StackQC(res="3", crs="EPSG:32611", working_hooks=hooks)


def test_working_hooks_are_part_of_the_working_identity():
    stack = MultiStackHook(res="3", crs="EPSG:32611")
    base = [dict(name="ms_binary_cudem", args=dict(resolutions="3/9", weights=[0.5]))]
    a = StackQC(res="3", crs="EPSG:32611", working_hooks=base)
    b = StackQC(
        res="3",
        crs="EPSG:32611",
        working_hooks=[*base, dict(name="raster_fill", args=dict(max_dist=30))],
    )
    assert a.working_identity(stack) != b.working_identity(stack)


@pytest.mark.parametrize("fine", [False, True], ids=["shared-grid", "fine-qc-grid"])
def test_native_stack_qc_publishes_empty_sources_for_strict_assembly(
    tmp_path, monkeypatch, fine
):
    from fetchez.recipe import Recipe

    monkeypatch.chdir(tmp_path)
    measured = points(tmp_path)
    reference = tmp_path / "reference.xyz"
    reference.write_text("350001.5 3749998.5 -100\n")
    unfiltered = tmp_path / "unfiltered.xyz"
    unfiltered.write_text("350004.5 3749995.5 -100\n")
    empty_target = tmp_path / "empty-target.xyz"
    empty_ref = tmp_path / "empty-reference.xyz"
    # for path in (empty_target, empty_ref):
    #     path.write_text("351000 3749998.5 -100\n")
    empty_target.write_text("351000 3749998.5 -100\n")
    empty_ref.write_text("351003 3749998.5 -100\n")
    grid = dict(res="9" if fine else "3", crs="EPSG:32611")
    strategy = "mean" if fine else "mixed"
    selectors = dict(modules="target", add_ref_modules="reference")
    input_artifact = "fine-grid" if fine else "side-stack"
    output_artifact = "accepted-grid" if fine else "qc-side-stack"

    def run(name, include_empty):
        out = tmp_path / name
        out.mkdir()
        modules = []
        for id_, path, empty in (
            ("target", measured, empty_target),
            ("reference", reference, empty_ref),
            ("unfiltered", unfiltered, None),
        ):
            paths = [str(path)]
            if include_empty and empty:
                paths.append(str(empty))
            modules.append(
                dict(
                    module="local_fs",
                    id=id_,
                    args=dict(paths=paths, data_type="xyz"),
                )
            )
        hooks = [
            dict(name="set-srs", args=dict(srs=grid["crs"])),
            dict(name="side_stack_check", args=grid),
        ]
        if fine:
            hooks.append(
                dict(
                    name="stack_qc_grid",
                    args=dict(grid, **selectors, qc_res="3", artifact=input_artifact),
                )
            )
        hooks += [
            dict(name="side_stack", args=grid),
            dict(
                name="stack_qc",
                args=dict(
                    grid,
                    **selectors,
                    qc_res="3" if fine else None,
                    grid_artifact=input_artifact,
                    output_artifact=output_artifact,
                    interpolation=dict(
                        INTERPOLATION, resolutions="9/27" if fine else "3/9"
                    ),
                    stack_strategy=strategy,
                    max_passes=1,
                    terrain_restoration=0,
                    cache_dir=str(tmp_path / "qc"),
                    workers=1,
                ),
            ),
            dict(
                name="stack_combine",
                args=dict(
                    grid,
                    strategy=strategy,
                    source_artifact=output_artifact,
                    missing="error",
                    output=str(out / "stack.tif"),
                ),
            ),
            dict(
                name="fusion_provenance",
                args=dict(
                    source_artifact=output_artifact,
                    missing="error",
                    state_dir=str(out / "provenance"),
                    output=str(out / "sources.vrt"),
                ),
            ),
        ]
        return (
            Recipe.from_dict(
                dict(
                    region=[350000, 350207, 3749793, 3750000],
                    region_srs=grid["crs"],
                    execution=dict(threads=1, ignore_failures=False),
                    modules=modules,
                    global_hooks=hooks,
                )
            )
            .compile()
            .execute()
        )

    control = run("control", include_empty=False)
    observed = run("with-empty", include_empty=True)
    if not fine:
        stamps = {p: p.stat().st_mtime_ns for p in results(tmp_path)}
        run("replay", include_empty=True)
        assert {p: p.stat().st_mtime_ns for p in results(tmp_path)} == stamps

    by_source = {Path(entry["dst_fn"]): entry for _, entry in observed}
    for path in (empty_target, empty_ref):
        entry = by_source[path]
        assert entry["url"] == path.as_uri()
        assert entry["status"] == 0
        with rasterio.open(entry["artifacts"][input_artifact]) as ds:
            assert ds.tags()["GLOBATO_POINT_COUNT"] == "0"
            assert not ds.read(2).any()
        # Stack QC publishes an ordinary empty FusionState on the DEM grid: the
        # QC grid itself when it is the DEM grid, else a new empty one.
        published = entry["artifacts"][output_artifact]
        if not fine:
            assert published == str(Path(entry["artifacts"][input_artifact]).resolve())
        with (
            rasterio.open(published) as ds,
            rasterio.open(control[0][1]["artifacts"]["fusion-state"]) as dem,
        ):
            assert ds.tags()["GLOBATO_POINT_COUNT"] == "0"
            assert (ds.width, ds.height, ds.transform) == (
                dem.width,
                dem.height,
                dem.transform,
            )
            assert not ds.read().any()
    artifacts = by_source[unfiltered]["artifacts"]
    assert artifacts[output_artifact] == artifacts["side-stack"]
    for name in ("fusion-state", "multi_stack"):
        with (
            rasterio.open(control[0][1]["artifacts"][name]) as a,
            rasterio.open(observed[0][1]["artifacts"][name]) as b,
        ):
            assert a.profile == b.profile
            assert a.descriptions == b.descriptions
            np.testing.assert_array_equal(a.read(), b.read())
            np.testing.assert_array_equal(a.read_masks(), b.read_masks())
            assert a.count == 7
            assert (a.read(2) > 0).any()
            if name == "multi_stack":
                assert (a.read(1) == a.nodata).any()

    def provenance(name):
        manifest = io.read(tmp_path / name / "provenance" / "manifest.json")
        return sorted(record["source_id"] for record in manifest["sources"])

    assert len(provenance("control")) == 3
    # Empty sources get no provenance mask.
    assert provenance("with-empty") == provenance("control")

    if not fine:
        # A populated target with a side-stack still needs its QC output.
        by_source[measured]["artifacts"].pop(output_artifact)
        with pytest.raises(ValueError, match="Missing required"):
            StackCombine._sources(observed, output_artifact, "error")
