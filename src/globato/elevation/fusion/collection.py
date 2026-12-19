"""
globato.elevation.fusion.collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ordered collections of materialized FusionStates, not an identity registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from types import MappingProxyType
from contextlib import ExitStack, contextmanager

from .storage import FusionStore, staged_output
from .operations import _distinct_output, _input_budget, combine
from .accumulator import FusionAccumulator


@dataclass(frozen=True)
class FusionContribution:
    """A materialized contribution and caller-supplied grouping metadata."""

    path: Path
    group: str | None = None
    metadata: Mapping = field(default_factory=dict, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path).resolve())
        if self.group is None:
            object.__setattr__(self, "group", f"source:{self.path}")
        elif not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("Contribution group must be a nonempty string")

        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


class FusionCollection:
    """A fixed ordered set of paths on one exact grid.

    Repeated resolved paths are collapsed in first-occurrence order; conflicting
    group assignments are rejected. Distinct hard links are rejected rather than
    assumed to represent independent observations. No source identity inference.
    """

    def __init__(self, contributions, *, grid=None):
        members = []
        seen = {}
        inodes = set()
        for item in contributions:
            member = (
                item
                if isinstance(item, FusionContribution)
                else FusionContribution(item)
            )
            if member.path in seen:
                if seen[member.path].group != member.group:
                    raise ValueError(f"Conflicting groups for {member.path}")
                continue

            stat = member.path.stat()
            inode = (stat.st_dev, stat.st_ino)
            if inode in inodes:
                raise ValueError(f"Duplicate hard-linked contribution: {member.path}")

            try:
                with FusionStore.open(member.path, grid=grid) as store:
                    if grid is None:
                        grid = store.grid
            except ValueError as exc:
                raise ValueError(
                    f"Incompatible FusionState artifact {member.path}: {exc}"
                ) from exc

            inodes.add(inode)
            seen[member.path] = member
            members.append(member)

        if not members:
            raise ValueError("At least one contribution is required")

        self.members = tuple(members)
        self.grid = grid
        self._by_path = seen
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
                isinstance(item, FusionContribution) and item != member
            ):
                raise ValueError("Subset must contain known contributions")

            selected[path] = member

        ordered = sorted(selected.values(), key=lambda member: self._order[member.path])
        return FusionCollection(ordered, grid=self.grid)

    def aggregate(
        self, output, *, overwrite=False, max_open=None, role="collection-global"
    ):
        """Add sufficient statistics, never apply priority policies."""
        _distinct_output(output, self.paths)
        with staged_output(output, overwrite=overwrite) as tmp:
            combine(self.paths, tmp, overwrite=True, max_open=max_open)
            with FusionStore.open(tmp, "r+", grid=self.grid) as store:
                store.update_tags(GLOBATO_FUSION_ROLE=role)

        return Path(output)

    def reduce_into(self, accumulator, *, max_open=None, registration_key=None):
        """Apply policy in member order with bounded input handles.

        Caller owns the working accumulator and publication. Each artifact is
        a complete contribution; windows do not overlap within an artifact.
        """
        errors = self.grid.compatibility_errors(accumulator.grid)
        if errors:
            raise ValueError("; ".join(errors))

        _distinct_output(accumulator.state_fn, self.paths)
        budget = _input_budget(max_open)
        with accumulator.lock:
            for offset in range(0, len(self.members), budget):
                batch = self.members[offset : offset + budget]
                with ExitStack() as stack:
                    readers = [
                        stack.enter_context(FusionStore.open(m.path, grid=self.grid))
                        for m in batch
                    ]
                    for window in accumulator.store.windows():
                        current = accumulator.store.read(window)
                        changed = False
                        for reader in readers:
                            result = accumulator.reduce_state(
                                current.data, reader.read(window).data
                            )
                            changed |= bool(result.accepted.any())

                        if changed:
                            accumulator.store.write(current, window)

                    if registration_key is not None:
                        for member, reader in zip(batch, readers):
                            accumulator.mark_registered(
                                registration_key(member, reader.tags)
                            )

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
    ):
        _distinct_output(output, self.paths)
        with staged_output(output, overwrite=overwrite) as tmp:
            with FusionAccumulator(
                self.grid,
                tmp,
                strategy=strategy,
                weight_threshold=weight_threshold,
                overwrite=True,
                compress=compress,
                tags=tags,
            ) as accumulator:
                self.reduce_into(
                    accumulator, max_open=max_open, registration_key=registration_key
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
                    path.unlink(missing_ok=True)


@dataclass(frozen=True)
class CollectionReferences:
    """Paths to additive references; borrowed singleton paths are never deleted."""

    global_path: Path
    group_paths: Mapping[str, Path]
