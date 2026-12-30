"""fusion_provenance treats missing artifacts the way stack_combine does."""

import pytest

from globato.elevation.hooks.provenance.fusion_provenance import FusionProvenance


class Module:
    name = "mbdb"


def entries(tmp_path):
    accepted = tmp_path / "accepted.tif"
    accepted.write_bytes(b"")
    return [
        # A Stack QC target with data: its accepted side-stack.
        (
            Module(),
            {
                "dst_fn": "a.fbt",
                "url": "https://example.org/a.fbt",
                "artifacts": {"stack-qc-grid": "a.npz", "qc-side-stack": str(accepted)},
            },
        ),
        # A Stack QC target with no measurements in the region: QC grid only.
        (
            Module(),
            {
                "dst_fn": "b.fbt",
                "url": "https://example.org/b.fbt",
                "artifacts": {"stack-qc-grid": "b.npz"},
            },
        ),
    ]


def test_target_without_measurements_is_skipped(tmp_path):
    hook = FusionProvenance(
        source_artifact="qc-side-stack", missing="error", state_dir=tmp_path
    )
    selected = hook._selected(entries(tmp_path))
    assert len(selected) == 1


def test_side_stack_without_output_is_an_error(tmp_path):
    hook = FusionProvenance(
        source_artifact="qc-side-stack", missing="error", state_dir=tmp_path
    )
    items = entries(tmp_path)
    items[1][1]["artifacts"]["side-stack"] = "b_sidestack.tif"
    with pytest.raises(ValueError, match="Missing 'qc-side-stack'"):
        hook._selected(items)
