"""
globato.elevation.fusion.collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ordered collections of materialized FusionStates, not an identity registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping
from types import MappingProxyType
from contextlib import ExitStack, contextmanager

from .storage import FusionStore, staged_output
from .operations import _distinct_output, _input_budget, combine
from .accumulator import FusionAccumulator
from .recovery import require_completed_state
from .lineage import (
    input_reference,
    make_lineage,
    write_lineage,
    remove_artifact,
    lineage_path,
    read_lineage,
)


@dataclass(frozen=True)
class FusionContribution:
    """A materialized contribution and caller-supplied grouping metadata."""

    path: Path
    group: str | None = None
    metadata: Mapping = field(default_factory=dict, compare=False)
    contribution_id: str | None = None
    source_id: str | None = None
    dataset_id: str | None = None
    artifact_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path).resolve())
        if self.group is None:
            object.__setattr__(self, "group", f"source:{self.path}")
        elif not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("Contribution group must be a nonempty string")

        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        for name in ("source_id", "dataset_id", "contribution_id", "artifact_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string")


class FusionCollection:
    """A fixed ordered set of paths on one exact grid.

    Repeated resolved paths are collapsed in first-occurrence order; conflicting
    group assignments are rejected. Distinct hard links are rejected rather than
    assumed to represent independent observations. Repeated declared identities
    across distinct paths require explicit resolution; no content equivalence is inferred.
    """

    def __init__(self, contributions, *, grid=None):
        members = []
        seen = {}
        inodes = set()
        declared = {}
        bound_paths = set()
        for item in contributions:
            member = (
                item
                if isinstance(item, FusionContribution)
                else FusionContribution(item)
            )
            if member.path in seen:
                if seen[member.path].group != member.group or any(
                    getattr(member, key) is not None
                    and getattr(member, key) != getattr(seen[member.path], key)
                    for key in (
                        "contribution_id",
                        "artifact_id",
                        "source_id",
                        "dataset_id",
                    )
                ):
                    raise ValueError(
                        f"Conflicting groups or identities for {member.path}"
                    )

                continue

            require_completed_state(member.path)
            stat = member.path.stat()
            inode = (stat.st_dev, stat.st_ino)
            if inode in inodes:
                raise ValueError(f"Duplicate hard-linked contribution: {member.path}")

            try:
                with FusionStore.open(member.path, grid=grid) as store:
                    if grid is None:
                        grid = store.grid

                    values = {}
                    bound = (
                        read_lineage(member.path)
                        if lineage_path(member.path).exists()
                        else None
                    )
                    for attr, tag in (
                        ("contribution_id", "GLOBATO_CONTRIBUTION_ID"),
                        ("artifact_id", "GLOBATO_ARTIFACT_ID"),
                        ("source_id", "GLOBATO_SOURCE_ID"),
                        ("dataset_id", "GLOBATO_DATASET_ID"),
                    ):
                        tagged = (
                            (bound.get(attr) if bound is not None else None)
                            if attr in ("artifact_id", "contribution_id")
                            else store.tags.get(tag) or None
                        )
                        explicit = getattr(member, attr)
                        if explicit and tagged and explicit != tagged:
                            raise ValueError(f"Conflicting declared {attr}")

                        values[attr] = explicit or tagged

                    if bound:
                        bound_paths.add(member.path)
                        observations = [
                            ref
                            for ref in bound["inputs"]
                            if ref.get("role") == "observations"
                        ]
                        if len(observations) == 1:
                            for attr in ("source_id", "dataset_id"):
                                if not values[attr]:
                                    values[attr] = observations[0].get(attr)

                    member = replace(member, **values)

            except ValueError as exc:
                raise ValueError(
                    f"Incompatible FusionState artifact {member.path}: {exc}"
                ) from exc

            for attr in ("artifact_id", "contribution_id"):
                value = getattr(member, attr)
                if value and (attr, value) in declared:
                    raise ValueError(
                        f"Repeated declared {attr}: {value}; explicit resolution required"
                    )

                if value:
                    declared[attr, value] = member.path

            inodes.add(inode)
            seen[member.path] = member
            members.append(member)
        if not members:
            raise ValueError("At least one contribution is required")

        self.members = tuple(members)
        self.grid = grid
        self._by_path = seen
        self._bound_paths = frozenset(bound_paths)
        self._order = {member.path: i for i, member in enumerate(self.members)}

    @property
    def paths(self):
        return tuple(member.path for member in self.members)

    def groups(self):
        groups = {}
        for member in self.members:
            groups.setdefault(member.group, []).append(member)

        return {key: tuple(values) for key, values in groups.items()}

    def subset(self, members):
        """Select known contributions by descriptor or path, in parent order."""
        selected = {}
        for item in members:
            path = (
                item.path
                if isinstance(item, FusionContribution)
                else Path(item).resolve()
            )
            member = self._by_path.get(path)
            if member is None or (
                isinstance(item, FusionContribution)
                and (
                    item.group != member.group
                    or any(
                        getattr(item, key) is not None
                        and getattr(item, key) != getattr(member, key)
                        for key in (
                            "contribution_id",
                            "artifact_id",
                            "source_id",
                            "dataset_id",
                        )
                    )
                )
            ):
                raise ValueError("Subset must contain known contributions")

            selected[path] = member

        ordered = sorted(selected.values(), key=lambda member: self._order[member.path])
        return FusionCollection(ordered, grid=self.grid)

    def lineage_inputs(self, *, role="observations", include_groups=False):
        refs = []
        for member in self.members:
            require_completed_state(member.path)
            ref = input_reference(member.path, role=role)
            if (
                member.path in self._bound_paths
                and ref["identity_basis"] != "manifest_bound"
            ):
                raise ValueError(f"Contribution lineage disappeared: {member.path}")

            for attr in ("source_id", "dataset_id", "contribution_id", "artifact_id"):
                value = getattr(member, attr)
                if value:
                    if ref.get(attr) and ref[attr] != value:
                        raise ValueError(
                            f"Contribution identity changed: {member.path}"
                        )

                    ref[attr] = value

            if ref.get("artifact_id") and ref["identity_basis"] in (
                "legacy_fingerprint",
                "unbound_tags_fingerprint",
            ):
                ref["identity_basis"] = "caller_declared"

            if include_groups:
                ref["group"] = member.group

            refs.append(ref)
        return refs

    def aggregate(
        self, output, *, overwrite=False, max_open=None, role="collection-global"
    ):
        """Add sufficient statistics, never apply priority policies."""
        _distinct_output(output, self.paths)
        references = self.lineage_inputs()
        with staged_output(output, overwrite=overwrite) as tmp:
            combine(self.paths, tmp, overwrite=True, max_open=max_open)
            with FusionStore.open(tmp, "r+", grid=self.grid) as store:
                store.update_tags(GLOBATO_FUSION_ROLE=role)

            write_lineage(
                tmp,
                make_lineage(
                    self.grid, "aggregate", references, settings={"role": role}
                ),
            )

        return Path(output)

    def reduce_into(
        self, accumulator, *, max_open=None, registration_key=None, check_cancelled=None
    ):
        """Apply policy in member order with bounded input handles.

        Caller owns the working accumulator and publication. Each artifact is
        a complete contribution; windows do not overlap within an artifact.
        """
        if accumulator.resumed_existing:
            raise ValueError(
                "Collection reduction requires a fresh accumulator; rebuild from completed contributions"
            )

        errors = self.grid.compatibility_errors(accumulator.grid)
        if errors:
            raise ValueError("; ".join(errors))

        _distinct_output(accumulator.state_fn, self.paths)
        budget = _input_budget(max_open)
        if accumulator.observer is not None:
            keys = [
                m.contribution_id or m.artifact_id or str(m.path) for m in self.members
            ]
            if len(set(keys)) != len(keys):
                raise ValueError("Conflicting provenance membership keys")

        try:
            with accumulator.mutation():
                for offset in range(0, len(self.members), budget):
                    if check_cancelled is not None:
                        check_cancelled()

                    batch = self.members[offset : offset + budget]
                    for member in batch:
                        require_completed_state(member.path)

                    with ExitStack() as stack:
                        readers = [
                            stack.enter_context(
                                FusionStore.open(m.path, grid=self.grid)
                            )
                            for m in batch
                        ]
                        for window in accumulator.store.windows():
                            if check_cancelled is not None:
                                check_cancelled()

                            current = accumulator.store.read(window)
                            changed = False
                            for member, reader in zip(batch, readers):
                                key = (
                                    member.contribution_id
                                    or member.artifact_id
                                    or str(member.path)
                                )
                                accumulator.require_observer_identity(key)
                                result = accumulator.reduce_state(
                                    current.data, reader.read(window).data
                                )
                                changed |= bool(result.accepted.any())
                                accumulator.notify_reduction(key, window, result)

                            if changed:
                                accumulator.store.write(current, window)

                        if check_cancelled is not None:
                            check_cancelled()

                        if registration_key is not None:
                            for member, reader in zip(batch, readers):
                                accumulator.mark_registered(
                                    registration_key(member, reader.tags)
                                )
        except BaseException:
            accumulator.update_failed = True
            if accumulator.observer is not None:
                accumulator.observer_failed = True

            raise

    def reduce(
        self,
        output,
        *,
        strategy="mixed",
        weight_threshold="1",
        overwrite=False,
        max_open=None,
        compress="lzw",
        tags=None,
        registration_key=None,
        observer=None,
    ):
        _distinct_output(output, self.paths)
        references = self.lineage_inputs()
        with staged_output(output, overwrite=overwrite) as tmp:
            with FusionAccumulator(
                self.grid,
                tmp,
                strategy=strategy,
                weight_threshold=weight_threshold,
                overwrite=True,
                compress=compress,
                tags=tags,
                observer=observer,
            ) as accumulator:
                self.reduce_into(
                    accumulator, max_open=max_open, registration_key=registration_key
                )
                settings = dict(
                    strategy=accumulator.strategy, weight_tiers=accumulator.wts.tolist()
                )

            write_lineage(
                tmp, make_lineage(self.grid, "reduce", references, settings=settings)
            )

        return Path(output)

    def check_outputs(self, outputs, *, overwrite=False):
        """Reject input/output aliasing and duplicate destinations before writing."""
        occupied_paths = set(self.paths)
        occupied_inodes = set()
        for path in self.paths:
            stat = path.stat()
            occupied_inodes.add((stat.st_dev, stat.st_ino))

        for output in outputs:
            path = Path(output)
            canonical = path.resolve()
            if canonical in occupied_paths:
                raise ValueError(
                    f"Output must differ from all inputs and other outputs: {path}"
                )

            occupied_paths.add(canonical)
            if path.exists():
                stat = path.stat()
                inode = (stat.st_dev, stat.st_ino)
                if inode in occupied_inodes:
                    raise ValueError(
                        f"Output must differ from all inputs and other outputs: {path}"
                    )

                occupied_inodes.add(inode)
                if not overwrite:
                    raise FileExistsError(path)

    @contextmanager
    def references(
        self,
        global_output,
        group_outputs,
        *,
        keep=False,
        overwrite=False,
        max_open=None,
    ):
        """Build additive global and group references with known membership.

        Single-member groups borrow their original artifact. Only generated
        references are removed on exit. Paths must be distinct from every input.
        Callers supply a private workspace when concurrent runs are possible.
        With overwrite=True, replaced references also disappear on exit unless kept.
        """
        groups = self.groups()
        needed = {key for key, members in groups.items() if len(members) > 1}
        if set(group_outputs) != needed:
            raise ValueError("Group outputs must match non-singleton groups")

        targets = [
            Path(global_output),
            *(Path(group_outputs[key]) for key in groups if key in needed),
        ]
        self.check_outputs(targets, overwrite=overwrite)
        created = []
        try:
            self.aggregate(global_output, overwrite=overwrite, max_open=max_open)
            created.append(Path(global_output))
            group_paths = {}
            for key, members in groups.items():
                if len(members) == 1:
                    group_paths[key] = members[0].path
                else:
                    path = Path(group_outputs[key])
                    self.subset(members).aggregate(
                        path, overwrite=overwrite, max_open=max_open
                    )
                    created.append(path)
                    group_paths[key] = path

            yield CollectionReferences(
                Path(global_output), MappingProxyType(group_paths)
            )
        finally:
            if not keep:
                for path in reversed(created):
                    remove_artifact(path)


@dataclass(frozen=True)
class CollectionReferences:
    """Paths to additive references; borrowed singleton paths are never deleted."""

    global_path: Path
    group_paths: Mapping[str, Path]
