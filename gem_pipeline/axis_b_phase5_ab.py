"""Provenance-bound utilities for the Axis-B Phase-5 counterbalanced A/B."""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import copy
import hashlib
import heapq
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from typing import Any, Mapping, Sequence

import torch

from checkpoint_metadata import (
    CheckpointMetadataError,
    load_checkpoint_consumer_bundle,
    snapshot_regular_file,
    training_state_path,
)
from tokenizer import ReasoningTokenizer
from train_evolved_weights import _validate_prebuilt_axis_b_manifest
import validity_breadth_matrix as validity_matrix
try:
    from .authority_json import strict_json_loads
except ImportError:  # Direct execution from the component directory.
    from authority_json import strict_json_loads


REPAIR_READY_SPLIT_SCHEMA = validity_matrix.REPAIR_READY_SPLIT_SCHEMA
REPAIR_READY_SPLIT_CONTRACT = validity_matrix.REPAIR_READY_SPLIT_CONTRACT


def _source_identity(row: Mapping[str, Any]) -> tuple[int, int, int]:
    values = (row["topic"], row["idx"], row["tier"])
    if not all(isinstance(value, int) and not isinstance(value, bool)
               for value in values):
        raise ValueError("source identity fields must be integers")
    topic, index, tier = values
    return topic, index, tier


def _rank(seed: int, identity: tuple[int, int, int]) -> str:
    payload = json.dumps(
        [seed, *identity], separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _group_inventory(
    provenance: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[tuple[int, int, int], list[int]],
    list[str],
    Counter[str],
    dict[tuple[int, int, int], Counter[str]],
]:
    if not provenance:
        raise ValueError("Axis-B split requires accepted provenance")
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    modes: list[str] = []
    for index, row in enumerate(provenance):
        if not isinstance(row, Mapping):
            raise ValueError(f"Axis-B provenance row {index + 1} is malformed")
        try:
            identity = _source_identity(row)
            mode = row["mode"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Axis-B provenance row {index + 1} is malformed") from exc
        if (any(value < 0 for value in identity)
                or not isinstance(mode, str) or not mode):
            raise ValueError(f"Axis-B provenance row {index + 1} is malformed")
        groups[identity].append(index)
        modes.append(mode)
    totals = Counter(modes)
    if any(count < 2 for count in totals.values()):
        raise ValueError(
            "Axis-B held split requires at least two rows in every failure mode")
    group_modes = {
        identity: Counter(modes[index] for index in indices)
        for identity, indices in groups.items()
    }
    return groups, modes, totals, group_modes


def select_grouped_holdout(
    provenance: Sequence[Mapping[str, Any]],
    *,
    fraction: float,
    seed: int,
) -> dict[str, Any]:
    """Split whole source groups while retaining every failure mode in both arms.

    A source group is one ``(topic, idx, tier)`` positive and all of its emitted
    mutation modes. Keeping groups intact prevents a held mutation from sharing
    its positive program and reasoning with a training mutation.
    """
    if (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError("Axis-B split seed must be a nonnegative integer")
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0.0 < fraction < 1.0):
        raise ValueError("Axis-B holdout fraction must be finite and in (0, 1)")
    groups, modes, totals, group_modes = _group_inventory(provenance)
    candidates = sorted(groups, key=lambda identity: (_rank(seed, identity), identity))
    selected: set[tuple[int, int, int]] = set()
    held_counts: Counter[str] = Counter()
    targets = {
        mode: max(1, min(count - 1, math.ceil(count * float(fraction))))
        for mode, count in totals.items()
    }
    for mode in sorted(totals):
        for identity in candidates:
            if held_counts[mode] >= targets[mode]:
                break
            if identity in selected or group_modes[identity][mode] == 0:
                continue
            additions = group_modes[identity]
            if any(held_counts[name] + count >= totals[name]
                   for name, count in additions.items()):
                continue
            selected.add(identity)
            held_counts.update(additions)
        if held_counts[mode] < targets[mode]:
            raise ValueError(
                f"Axis-B cannot form a group-disjoint holdout for mode {mode}")

    held_indices = sorted(
        index for identity in selected for index in groups[identity])
    held_set = set(held_indices)
    train_indices = [index for index in range(len(provenance))
                     if index not in held_set]
    train_groups = {_source_identity(provenance[index]) for index in train_indices}
    held_groups = {_source_identity(provenance[index]) for index in held_indices}
    if train_groups & held_groups:
        raise RuntimeError("Axis-B split leaked a source group across train and holdout")
    train_counts = Counter(modes[index] for index in train_indices)
    if set(train_counts) != set(totals) or set(held_counts) != set(totals):
        raise RuntimeError("Axis-B split lost failure-mode coverage")
    return {
        "schema": "axis-b-grouped-split-v1",
        "seed": seed,
        "requested_holdout_fraction": float(fraction),
        "train_indices": train_indices,
        "holdout_indices": held_indices,
        "train_rows": len(train_indices),
        "holdout_rows": len(held_indices),
        "train_groups": len(train_groups),
        "holdout_groups": len(held_groups),
        "train_mode_counts": dict(sorted(train_counts.items())),
        "holdout_mode_counts": dict(sorted(held_counts.items())),
    }


def _response_code(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be nonempty text")
    marker = "</think>\n"
    if value.count(marker) != 1:
        raise ValueError(f"{label} must contain one closed think-v1 envelope")
    code = value.split(marker, 1)[1]
    if not code.strip() or "<think>" in code or "</think>" in code:
        raise ValueError(f"{label} has an invalid strict-C response body")
    return code


class _RepairGeometryCompletionInfeasible(ValueError):
    """A valid repair assignment cannot complete one exact held geometry."""


def _complete_repair_ready_groups(
    provenance: Sequence[Mapping[str, Any]],
    *,
    required_groups: set[tuple[int, int, int]],
    preferred_groups: set[tuple[int, int, int]],
    target_rows: int,
    target_groups: int,
    fraction: float,
    seed: int,
) -> dict[str, Any]:
    """Complete 36 repair groups to exact held geometry without mode loss."""
    if len(required_groups) != validity_matrix.REPAIR_ROWS:
        raise ValueError("Axis-B repair-ready split requires 36 distinct repair groups")
    if (isinstance(target_rows, bool) or not isinstance(target_rows, int)
            or isinstance(target_groups, bool) or not isinstance(target_groups, int)
            or target_rows < 1 or target_groups < 1):
        raise ValueError("Axis-B exact split targets must be positive integers")
    if (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError("Axis-B split seed must be a nonnegative integer")
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0.0 < fraction < 1.0):
        raise ValueError("Axis-B holdout fraction must be finite and in (0, 1)")

    groups, modes, totals, group_modes = _group_inventory(provenance)
    if not required_groups <= set(groups):
        raise ValueError("Axis-B repair groups are absent from parent provenance")
    if target_groups >= len(groups) or target_rows >= len(provenance):
        raise ValueError("Axis-B exact split must retain nonempty training data")
    required_rows = sum(len(groups[identity]) for identity in required_groups)
    filler_groups = target_groups - len(required_groups)
    filler_rows = target_rows - required_rows
    if filler_groups < 0 or filler_rows < 0:
        raise _RepairGeometryCompletionInfeasible(
            "Axis-B repair groups exceed exact held geometry")

    mode_order = sorted(totals)
    required_counts: Counter[str] = Counter()
    for identity in required_groups:
        required_counts.update(group_modes[identity])
    if any(required_counts[mode] >= totals[mode] for mode in mode_order):
        raise _RepairGeometryCompletionInfeasible(
            "Axis-B repair groups exhaust a training failure mode")

    candidates = sorted(
        (identity for identity in groups if identity not in required_groups),
        key=lambda identity: (_rank(seed, identity), identity),
    )

    def path_rank(
        path: tuple[tuple[int, int, int], ...],
    ) -> tuple[int, tuple[tuple[str, tuple[int, int, int]], ...]]:
        return (
            sum(identity not in preferred_groups for identity in path),
            tuple((_rank(seed, identity), identity) for identity in path),
        )

    initial_counts = tuple(required_counts[mode] for mode in mode_order)
    states: dict[
        tuple[int, int, tuple[int, ...]],
        tuple[tuple[int, int, int], ...],
    ] = {(0, 0, initial_counts): ()}
    for identity in candidates:
        size = len(groups[identity])
        additions = tuple(group_modes[identity][mode] for mode in mode_order)
        for (count, rows, held_counts), selected in list(states.items()):
            if count >= filler_groups or rows + size > filler_rows:
                continue
            updated = tuple(
                held_counts[index] + additions[index]
                for index in range(len(mode_order))
            )
            if any(updated[index] >= totals[mode]
                   for index, mode in enumerate(mode_order)):
                continue
            key = (count + 1, rows + size, updated)
            candidate_path = (*selected, identity)
            prior = states.get(key)
            if prior is None or path_rank(candidate_path) < path_rank(prior):
                states[key] = candidate_path

    completions = [
        selected
        for (count, rows, held_counts), selected in states.items()
        if count == filler_groups and rows == filler_rows
        and all(value > 0 for value in held_counts)
    ]
    if not completions:
        raise _RepairGeometryCompletionInfeasible(
            f"Axis-B cannot complete repair groups to the exact "
            f"{target_rows}-row/{target_groups}-group geometry")
    fillers = min(completions, key=path_rank)
    held_groups = required_groups | set(fillers)
    held_indices = sorted(
        index for identity in held_groups for index in groups[identity])
    held_set = set(held_indices)
    train_indices = [index for index in range(len(provenance))
                     if index not in held_set]
    train_groups = {_source_identity(provenance[index]) for index in train_indices}
    train_counts = Counter(modes[index] for index in train_indices)
    held_counts = Counter(modes[index] for index in held_indices)
    if train_groups & held_groups:
        raise RuntimeError("Axis-B split leaked a source group across train and holdout")
    if len(held_indices) != target_rows or len(held_groups) != target_groups:
        raise RuntimeError("Axis-B repair-ready split lost exact held geometry")
    if set(train_counts) != set(totals) or set(held_counts) != set(totals):
        raise RuntimeError("Axis-B repair-ready split lost failure-mode coverage")
    return {
        "schema": REPAIR_READY_SPLIT_SCHEMA,
        "selection_contract": REPAIR_READY_SPLIT_CONTRACT,
        "seed": seed,
        "requested_holdout_fraction": float(fraction),
        "target_holdout_rows": target_rows,
        "target_holdout_groups": target_groups,
        "train_indices": train_indices,
        "holdout_indices": held_indices,
        "train_rows": len(train_indices),
        "holdout_rows": len(held_indices),
        "train_groups": len(train_groups),
        "holdout_groups": len(held_groups),
        "train_mode_counts": dict(sorted(train_counts.items())),
        "holdout_mode_counts": dict(sorted(held_counts.items())),
    }


def _bounded_size_count_vectors(
    capacities: Mapping[int, int],
    *,
    total: int,
) -> list[tuple[tuple[int, int], ...]]:
    """Enumerate exact bounded group-count vectors in canonical order."""
    sizes = tuple(sorted(capacities))
    vectors: list[tuple[tuple[int, int], ...]] = []

    def visit(position: int, remaining: int,
              counts: list[tuple[int, int]]) -> None:
        if position == len(sizes):
            if remaining == 0:
                vectors.append(tuple(counts))
            return
        size = sizes[position]
        limit = min(capacities[size], remaining)
        for count in range(limit + 1):
            counts.append((size, count))
            visit(position + 1, remaining - count, counts)
            counts.pop()

    if total >= 0:
        visit(0, total, [])
    vectors.sort(key=lambda vector: (
        sum(size * count for size, count in vector),
        tuple(count for _size, count in vector),
    ))
    return vectors


def _has_exact_size_subset(
    capacities: Mapping[int, int],
    *,
    total_groups: int,
    total_rows: int,
) -> bool:
    """Return whether bounded whole-group sizes meet both exact totals."""
    if total_groups < 0 or total_rows < 0:
        return False
    states = {(0, 0)}
    for size in sorted(capacities):
        updated: set[tuple[int, int]] = set()
        for groups, rows in states:
            limit = min(capacities[size], total_groups - groups)
            for count in range(limit + 1):
                candidate = (groups + count, rows + size * count)
                if candidate[1] <= total_rows:
                    updated.add(candidate)
        states = updated
    return (total_groups, total_rows) in states


def _repair_geometry_category_profiles(
    *,
    group_sizes: Mapping[str, int],
    candidate_group_ids: set[str],
    preferred_group_ids: set[str],
    target_rows: int,
    target_groups: int,
    churn_lower_bound: int,
    minimum_selected_additions: int,
) -> list[dict[tuple[str, int], int]]:
    """Enumerate every assignment-size profile compatible with exact geometry."""
    if churn_lower_bound < 0 or minimum_selected_additions < 0:
        return []
    if minimum_selected_additions > churn_lower_bound:
        return []
    preferred_all = Counter(
        group_sizes[group] for group in preferred_group_ids)
    added_all = Counter(
        size for group, size in group_sizes.items()
        if group not in preferred_group_ids)
    preferred_candidates = Counter(
        group_sizes[group] for group in candidate_group_ids
        if group in preferred_group_ids)
    added_candidates = Counter(
        group_sizes[group] for group in candidate_group_ids
        if group not in preferred_group_ids)
    sizes = sorted({*preferred_all, *added_all})
    for size in sizes:
        preferred_all.setdefault(size, 0)
        added_all.setdefault(size, 0)
        preferred_candidates.setdefault(size, 0)
        added_candidates.setdefault(size, 0)

    baseline_rows = sum(
        group_sizes[group] for group in preferred_group_ids)
    removed_groups = (
        len(preferred_group_ids) + churn_lower_bound - target_groups)
    filler_groups = target_groups - validity_matrix.REPAIR_ROWS
    if removed_groups < 0 or filler_groups < 0:
        return []

    profiles: list[dict[tuple[str, int], int]] = []
    for selected_additions in range(
            minimum_selected_additions, churn_lower_bound + 1):
        selected_preferred = validity_matrix.REPAIR_ROWS - selected_additions
        filler_additions = churn_lower_bound - selected_additions
        if selected_preferred < 0 or filler_additions > filler_groups:
            continue
        added_vectors = _bounded_size_count_vectors(
            added_candidates, total=selected_additions)
        preferred_vectors = _bounded_size_count_vectors(
            preferred_candidates, total=selected_preferred)
        for added_vector in added_vectors:
            selected_added = dict(added_vector)
            available_added = {
                size: added_all[size] - selected_added.get(size, 0)
                for size in sizes
            }
            if any(value < 0 for value in available_added.values()):
                continue
            filler_vectors = _bounded_size_count_vectors(
                available_added, total=filler_additions)
            for preferred_vector in preferred_vectors:
                selected_preferred_counts = dict(preferred_vector)
                available_preferred = {
                    size: preferred_all[size]
                    - selected_preferred_counts.get(size, 0)
                    for size in sizes
                }
                if any(value < 0 for value in available_preferred.values()):
                    continue
                geometry_possible = False
                for filler_vector in filler_vectors:
                    added_rows = sum(
                        size * count for size, count in added_vector)
                    added_rows += sum(
                        size * count for size, count in filler_vector)
                    removed_rows = baseline_rows + added_rows - target_rows
                    if _has_exact_size_subset(
                            available_preferred,
                            total_groups=removed_groups,
                            total_rows=removed_rows):
                        geometry_possible = True
                        break
                if not geometry_possible:
                    continue
                profile = {
                    ("added", size): count
                    for size, count in added_vector if count
                }
                profile.update({
                    ("preferred", size): count
                    for size, count in preferred_vector if count
                })
                profiles.append(profile)
    return profiles


class _RepairGeometryFrontierInfeasible(ValueError):
    """One exact churn frontier has no repair-ready held projection."""


def _search_repair_ready_geometry(
    provenance: Sequence[Mapping[str, Any]],
    axis_rows: Sequence[Mapping[str, Any]],
    group_identities: Mapping[str, tuple[int, int, int]],
    *,
    preferred_group_ids: set[str],
    preferred_groups: set[tuple[int, int, int]],
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
    target_rows: int,
    target_groups: int,
    fraction: float,
    seed: int,
    churn_lower_bound: int,
    repair_candidates: Mapping[
        str, Mapping[str, Mapping[str, Any]]
    ] | None = None,
    repair_ranks: Mapping[tuple[str, str], tuple[Any, ...]] | None = None,
) -> tuple[list[Mapping[str, Any]], dict[str, Any], set[str]]:
    """Jointly find a minimum-churn repair matching and exact held geometry."""
    if (repair_candidates is None) != (repair_ranks is None):
        raise ValueError("repair geometry search needs candidates and ranks together")
    if repair_candidates is None or repair_ranks is None:
        repair_candidates, repair_ranks = validity_matrix.repair_pool_candidates(
            axis_rows,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len,
        )
    provenance_groups, _modes, _totals, _group_modes = _group_inventory(
        provenance)
    group_sizes: dict[str, int] = {}
    for identity, indices in provenance_groups.items():
        group_id = validity_matrix.source_group_id(*identity)
        if group_identities.get(group_id) != identity:
            raise ValueError("repair group identity does not match provenance")
        group_sizes[group_id] = len(indices)
    if set(group_identities) != set(group_sizes):
        raise ValueError("repair group identities do not cover parent provenance")
    if not preferred_group_ids <= set(group_sizes):
        raise ValueError("preferred repair groups are absent from parent provenance")
    expected_preferred_groups = {
        group_identities[group] for group in preferred_group_ids}
    if preferred_groups != expected_preferred_groups:
        raise ValueError("preferred repair identities do not match group ids")
    candidate_group_ids = {
        group for mode in validity_matrix.FAILURE_MODES
        for group in repair_candidates.get(mode, {})
    }
    if not candidate_group_ids <= set(group_sizes):
        raise ValueError("repair candidate groups are absent from parent provenance")
    unrestricted = validity_matrix._minimum_cost_repair_groups(
        repair_candidates, repair_ranks, preferred_group_ids)
    unrestricted_group_ids = {
        group for groups in unrestricted.values() for group in groups}
    minimum_selected_additions = sum(
        group not in preferred_group_ids for group in unrestricted_group_ids)
    profiles = _repair_geometry_category_profiles(
        group_sizes=group_sizes,
        candidate_group_ids=candidate_group_ids,
        preferred_group_ids=preferred_group_ids,
        target_rows=target_rows,
        target_groups=target_groups,
        churn_lower_bound=churn_lower_bound,
        minimum_selected_additions=minimum_selected_additions,
    )
    group_categories = {
        group: (
            "preferred" if group in preferred_group_ids else "added",
            group_sizes[group],
        )
        for group in candidate_group_ids
    }
    for profile in profiles:
        attempts: list[
            tuple[int, int, int, tuple[str, ...], frozenset[str]]
        ] = [(0, 0, 0, (), frozenset())]
        seen_exclusions = {frozenset()}
        matching_exclusions: dict[
            tuple[tuple[str, tuple[str, ...]], ...],
            list[frozenset[str]],
        ] = {}
        while attempts:
            _priority, _preferred_drops, _depth, _order, excluded = \
                heapq.heappop(attempts)
            eligible_candidates = {
                mode: {
                    group: row
                    for group, row in repair_candidates.get(mode, {}).items()
                    if group not in excluded
                }
                for mode in validity_matrix.FAILURE_MODES
            }
            try:
                selected_groups = validity_matrix._minimum_cost_repair_groups(
                    eligible_candidates,
                    repair_ranks,
                    preferred_group_ids,
                    group_categories=group_categories,
                    required_category_counts=profile,
                )
            except validity_matrix._RepairGroupAssignmentInfeasible:
                continue
            signature = tuple(
                (mode, tuple(selected_groups[mode]))
                for mode in validity_matrix.FAILURE_MODES)
            prior_exclusions = matching_exclusions.setdefault(signature, [])
            if any(prior <= excluded for prior in prior_exclusions):
                continue
            prior_exclusions[:] = [
                prior for prior in prior_exclusions if not excluded < prior]
            prior_exclusions.append(excluded)
            selected = [
                eligible_candidates[mode][group]
                for mode in validity_matrix.FAILURE_MODES
                for group in selected_groups[mode]
            ]
            selected_group_ids = tuple(sorted({
                str(row["group_id"]) for row in selected}))
            try:
                required_groups = {
                    group_identities[str(row["group_id"])] for row in selected}
                candidate_split = _complete_repair_ready_groups(
                    provenance,
                    required_groups=required_groups,
                    preferred_groups=preferred_groups,
                    target_rows=target_rows,
                    target_groups=target_groups,
                    fraction=fraction,
                    seed=seed,
                )
            except _RepairGeometryCompletionInfeasible:
                candidate_split = None
            if candidate_split is not None:
                candidate_group_ids = {
                    validity_matrix.source_group_id(
                        *_source_identity(provenance[index]))
                    for index in candidate_split["holdout_indices"]
                }
                added = candidate_group_ids - preferred_group_ids
                if len(added) == churn_lower_bound:
                    return selected, candidate_split, added

            # Within one exact size category, identity-specific mode coverage
            # can still rule out the minimum-cost assignment. Any successful
            # alternative must omit at least one selected source group, so the
            # finite exclusion replay remains complete without a frontier cap.
            for group in selected_group_ids:
                child = frozenset((*excluded, group))
                if child in seen_exclusions:
                    continue
                seen_exclusions.add(child)
                ordered = tuple(sorted(child))
                preferred_drops = sum(
                    value in preferred_group_ids for value in child)
                heapq.heappush(
                    attempts,
                    (len(child) + preferred_drops, preferred_drops,
                     len(child), ordered, child),
                )
    raise _RepairGeometryFrontierInfeasible(
        "Axis-B repair-ready exact split is infeasible at churn "
        f"{churn_lower_bound}")


def _prove_minimum_repair_ready_geometry(
    provenance: Sequence[Mapping[str, Any]],
    axis_rows: Sequence[Mapping[str, Any]],
    group_identities: Mapping[str, tuple[int, int, int]],
    *,
    preferred_group_ids: set[str],
    preferred_groups: set[tuple[int, int, int]],
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
    target_rows: int,
    target_groups: int,
    fraction: float,
    seed: int,
    churn_initial_lower_bound: int,
    repair_candidates: Mapping[
        str, Mapping[str, Mapping[str, Any]]
    ] | None = None,
    repair_ranks: Mapping[tuple[str, str], tuple[Any, ...]] | None = None,
) -> tuple[
    list[Mapping[str, Any]], dict[str, Any], set[str], int, list[int]
]:
    """Return the first feasible exact churn frontier and its proof trail."""
    if (isinstance(churn_initial_lower_bound, bool)
            or not isinstance(churn_initial_lower_bound, int)
            or churn_initial_lower_bound < 0):
        raise ValueError("Axis-B initial churn lower bound must be nonnegative")
    if (isinstance(target_rows, bool) or not isinstance(target_rows, int)
            or isinstance(target_groups, bool)
            or not isinstance(target_groups, int)
            or target_rows < 1 or target_groups < 1):
        raise ValueError("Axis-B exact split targets must be positive integers")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError("Axis-B repair seq_len must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Axis-B split seed must be a nonnegative integer")
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0.0 < fraction < 1.0):
        raise ValueError("Axis-B holdout fraction must be finite and in (0, 1)")
    if (repair_candidates is None) != (repair_ranks is None):
        raise ValueError("repair geometry search needs candidates and ranks together")
    if repair_candidates is None or repair_ranks is None:
        repair_candidates, repair_ranks = validity_matrix.repair_pool_candidates(
            axis_rows,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len,
        )
    infeasible_churn_levels: list[int] = []
    # A target_groups-sized holdout cannot contain more than target_groups
    # groups that were absent from the baseline. This is the exact finite
    # frontier, not a resource safety cap.
    for churn in range(churn_initial_lower_bound, target_groups + 1):
        try:
            selected, split, added = _search_repair_ready_geometry(
                provenance,
                axis_rows,
                group_identities,
                preferred_group_ids=preferred_group_ids,
                preferred_groups=preferred_groups,
                tokenizer=tokenizer,
                tokenizer_sha256=tokenizer_sha256,
                seq_len=seq_len,
                target_rows=target_rows,
                target_groups=target_groups,
                fraction=fraction,
                seed=seed,
                churn_lower_bound=churn,
                repair_candidates=repair_candidates,
                repair_ranks=repair_ranks,
            )
        except _RepairGeometryFrontierInfeasible:
            infeasible_churn_levels.append(churn)
            continue
        if len(added) != churn:
            raise RuntimeError("Axis-B repair geometry lost exact churn")
        return selected, split, added, churn, infeasible_churn_levels
    raise ValueError(
        "Axis-B could not prove a repair-ready exact split across every "
        f"churn frontier from {churn_initial_lower_bound} through "
        f"{target_groups}")


def select_repair_ready_grouped_holdout(
    pairs: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
    fraction: float,
    seed: int,
    target_rows: int = validity_matrix.AXIS_B_ROWS,
    target_groups: int = validity_matrix.AXIS_B_GROUPS,
) -> dict[str, Any]:
    """Select an exact held split that can supply the full repair matrix."""
    if len(pairs) != len(provenance):
        raise ValueError("Axis-B parent pairs and provenance have different lengths")
    if (not isinstance(tokenizer_sha256, str) or len(tokenizer_sha256) != 64
            or any(char not in "0123456789abcdef" for char in tokenizer_sha256)):
        raise ValueError("Axis-B repair tokenizer SHA-256 is malformed")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError("Axis-B repair seq_len must be a positive integer")

    axis_rows: list[dict[str, Any]] = []
    group_identities: dict[str, tuple[int, int, int]] = {}
    seen_provenance: set[tuple[int, int, int, str]] = set()
    for index, (raw_pair, raw_provenance) in enumerate(zip(pairs, provenance)):
        if not isinstance(raw_pair, Mapping) or not isinstance(raw_provenance, Mapping):
            raise ValueError(f"Axis-B parent row {index + 1} is malformed")
        identity = _source_identity(raw_provenance)
        mode = raw_provenance.get("mode")
        if any(value < 0 for value in identity) \
                or mode not in validity_matrix.FAILURE_MODES:
            raise ValueError(f"Axis-B parent row {index + 1} has an invalid mode")
        provenance_key = (*identity, str(mode))
        if provenance_key in seen_provenance:
            raise ValueError("Axis-B parent contains duplicate group/mode provenance")
        seen_provenance.add(provenance_key)
        if set(raw_pair) != {"prompt", "chosen", "rejected"}:
            raise ValueError(f"Axis-B parent row {index + 1} keys are malformed")
        prompt = raw_pair.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"Axis-B parent row {index + 1} prompt is malformed")
        reference = _response_code(
            raw_pair.get("chosen"), f"Axis-B parent row {index + 1}.chosen")
        rejected = _response_code(
            raw_pair.get("rejected"), f"Axis-B parent row {index + 1}.rejected")
        group_id = validity_matrix.source_group_id(*identity)
        prior = group_identities.setdefault(group_id, identity)
        if prior != identity:
            raise RuntimeError("Axis-B canonical group ID aliases provenance")
        axis_rows.append({
            "case_id": (
                f"axis-b-t{identity[0]}-i{identity[1]}-c{identity[2]}-{mode}"),
            "mode": mode,
            "group_id": group_id,
            "reference_code": reference,
            "rejected_code": rejected,
            "parent_index": index,
        })

    baseline = select_grouped_holdout(
        provenance, fraction=fraction, seed=seed)
    preferred_groups = {
        _source_identity(provenance[index])
        for index in baseline["holdout_indices"]
    }
    preferred_group_ids = {
        validity_matrix.source_group_id(*identity) for identity in preferred_groups}
    audit = validity_matrix.audit_repair_pool(
        axis_rows,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
    )
    if audit["matrix_ready"] is not True:
        raise ValueError(
            "Axis-B parent cannot supply a repair-ready held split: "
            + json.dumps(audit, sort_keys=True))
    baseline_axis_rows = [
        row for row in axis_rows if str(row["group_id"]) in preferred_group_ids]
    baseline_audit = validity_matrix.audit_repair_pool(
        baseline_axis_rows,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
    )
    churn_initial_lower_bound = max(
        int(baseline_audit["distinct_group_match_deficit"]),
        target_groups - len(preferred_groups),
        0,
    )

    selected, split, _added, churn_proved_minimum, \
        infeasible_churn_levels = _prove_minimum_repair_ready_geometry(
        provenance,
        axis_rows,
        group_identities,
        preferred_group_ids=preferred_group_ids,
        preferred_groups=preferred_groups,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
        target_rows=target_rows,
        target_groups=target_groups,
        fraction=fraction,
        seed=seed,
        churn_initial_lower_bound=churn_initial_lower_bound,
    )
    held_set = set(split["holdout_indices"])
    if any(int(row["parent_index"]) not in held_set for row in selected):
        raise RuntimeError("Axis-B repair sources escaped the held split")
    held_group_ids = {
        validity_matrix.source_group_id(
            *_source_identity(provenance[index]))
        for index in split["holdout_indices"]
    }
    baseline_sha256 = hashlib.sha256(json.dumps(
        baseline, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    split["repair_selection"] = {
        "contract": REPAIR_READY_SPLIT_CONTRACT,
        "preference_contract": validity_matrix.REPAIR_READY_PREFERENCE_CONTRACT,
        "baseline_split_sha256": baseline_sha256,
        "baseline_pool_audit": baseline_audit,
        "churn_initial_lower_bound": churn_initial_lower_bound,
        "infeasible_churn_levels": infeasible_churn_levels,
        "churn_proved_minimum": churn_proved_minimum,
        "churn_optimal": True,
        "baseline_holdout_groups": len(preferred_group_ids),
        "retained_baseline_groups": len(held_group_ids & preferred_group_ids),
        "added_groups": len(held_group_ids - preferred_group_ids),
        "removed_groups": len(preferred_group_ids - held_group_ids),
        "tokenizer_sha256": tokenizer_sha256,
        "seq_len": seq_len,
        "reasoning_headroom": validity_matrix.REPAIR_REASONING_HEADROOM,
        "selected_case_ids": [str(row["case_id"]) for row in selected],
        "selected_group_ids": [str(row["group_id"]) for row in selected],
        "selected_mode_counts": {
            mode: validity_matrix.REPAIRS_PER_MODE
            for mode in validity_matrix.FAILURE_MODES
        },
        "parent_pool_audit": audit,
    }
    return split


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        for row in rows
    )


def _max_pair_tokens(rows: Sequence[Mapping[str, Any]], tokenizer) -> int:
    largest = 0
    for index, row in enumerate(rows, start=1):
        values = tuple(row.get(key) for key in ("prompt", "chosen", "rejected"))
        if not all(isinstance(value, str) for value in values):
            raise ValueError(f"Axis-B preference pair {index} is malformed")
        prompt, chosen, rejected = values
        largest = max(
            largest,
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(chosen)),
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(rejected)),
        )
    return largest


def derive_grouped_artifacts(
    pairs: Sequence[Mapping[str, Any]],
    parent_manifest: Mapping[str, Any],
    *,
    parent_manifest_sha256: str,
    tokenizer,
    fraction: float,
    seed: int,
    repair_ready: bool = False,
    tokenizer_sha256: str | None = None,
    seq_len: int | None = None,
) -> dict[str, Any]:
    """Derive exact training and held bytes from one authenticated parent."""
    provenance = parent_manifest.get("accepted_provenance")
    if not isinstance(provenance, list) or len(provenance) != len(pairs):
        raise ValueError("Axis-B parent provenance does not match preference pairs")
    if (not isinstance(parent_manifest_sha256, str)
            or len(parent_manifest_sha256) != 64
            or any(char not in "0123456789abcdef" for char in parent_manifest_sha256)):
        raise ValueError("Axis-B parent manifest SHA-256 is malformed")
    budget = parent_manifest.get("token_budget_binding")
    source_bindings = parent_manifest.get("source_bindings")
    if not isinstance(budget, Mapping) or not isinstance(source_bindings, Mapping):
        raise ValueError("Axis-B parent manifest lacks required bindings")
    if repair_ready:
        if (not isinstance(tokenizer_sha256, str)
                or isinstance(seq_len, bool) or not isinstance(seq_len, int)
                or tokenizer_sha256 != budget.get("tokenizer_sha256")
                or seq_len != budget.get("seq_len")):
            raise ValueError("Axis-B repair-ready split tokenizer binding is stale")
        split = select_repair_ready_grouped_holdout(
            pairs,
            provenance,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len,
            fraction=fraction,
            seed=seed,
        )
    else:
        split = select_grouped_holdout(provenance, fraction=fraction, seed=seed)
    train_pairs = [pairs[index] for index in split["train_indices"]]
    holdout_pairs = [pairs[index] for index in split["holdout_indices"]]
    train_provenance = [provenance[index] for index in split["train_indices"]]
    holdout_provenance = [provenance[index] for index in split["holdout_indices"]]
    train_bytes = _jsonl_bytes(train_pairs)
    holdout_bytes = _jsonl_bytes(holdout_pairs)
    lineage = {
        "kind": (
            "axis_b_phase5_grouped_split_v2" if repair_ready
            else "axis_b_phase5_grouped_split_v1"),
        "parent_manifest_sha256": parent_manifest_sha256,
        "parent_output_sha256": parent_manifest.get("output_sha256"),
        "split": split,
    }
    # The treatment consumer validates the derived corpus under the same
    # schema-v3 positive and source authority as its authenticated parent.
    # Preserve every parent field, including future authority extensions, and
    # replace only values whose bytes or membership changed in this subset.
    train_manifest = copy.deepcopy(dict(parent_manifest))
    train_manifest.update({
        "output_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "pair_count": len(train_pairs),
        "accepted_provenance": train_provenance,
        "token_budget_binding": {
            **dict(budget),
            "max_accepted_tokens": _max_pair_tokens(train_pairs, tokenizer),
        },
        "derivation": lineage,
    })
    holdout_manifest = {
        "schema": "axis-b-phase5-holdout-v1",
        "output_sha256": hashlib.sha256(holdout_bytes).hexdigest(),
        "pair_count": len(holdout_pairs),
        "accepted_provenance": holdout_provenance,
        "token_budget_binding": {
            **dict(budget),
            "max_accepted_tokens": _max_pair_tokens(holdout_pairs, tokenizer),
        },
        "derivation": lineage,
    }
    return {
        "split": split,
        "train_pairs": train_pairs,
        "train_bytes": train_bytes,
        "train_manifest": train_manifest,
        "holdout_pairs": holdout_pairs,
        "holdout_bytes": holdout_bytes,
        "holdout_manifest": holdout_manifest,
    }


ROOT = Path(__file__).resolve().parents[1]
AUTHORITATIVE_HOST = "slate"
AUTHORITATIVE_CUDA_NAME = "Tesla V100"
AUTHORITATIVE_CUDA_COUNT = 2


def _parse_seeds(text: str) -> tuple[int, int]:
    try:
        values = tuple(int(value) for value in text.split(","))
    except ValueError as exc:
        raise ValueError("--seeds must contain two comma-separated integers") from exc
    if len(values) != 2 or any(value < 0 for value in values):
        raise ValueError("--seeds must contain two nonnegative integers")
    if values[0] == values[1]:
        raise ValueError("--seeds must be distinct for counterbalanced replication")
    return values


def _require_sha256(label: str, expected: str, actual: str | None) -> None:
    if (not isinstance(expected, str) or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)):
        raise ValueError(f"{label} expected SHA-256 must be lowercase hexadecimal")
    if actual != expected:
        raise ValueError(f"{label} SHA-256 does not match the required input")


def _arm_command(
    args: argparse.Namespace,
    *,
    arm: str,
    seed: int,
    output: Path,
    train_pairs: Path,
    train_manifest: Path,
) -> list[str]:
    command = [
        args.python, "-u", "gem_pipeline/train_evolved_weights.py",
        "--base-weights", str(Path(args.base_weights).resolve()),
        "--tokenizer", str(Path(args.tokenizer).resolve()),
        "--c-evolved", str(Path(args.c_evolved).resolve()),
        "--eng-evolved", str(Path(args.eng_evolved).resolve()),
        "--out", str(output),
        "--seed", str(seed),
        "--deterministic",
    ]
    if arm == "control":
        command.append("--skip-default-preference-refinement")
    elif arm == "treatment":
        command.extend([
            "--strict-c-valid-over-invalid-pairs", str(train_pairs),
            "--use-prebuilt-strict-c-valid-over-invalid",
            "--strict-c-valid-over-invalid-manifest", str(train_manifest),
        ])
    else:
        raise ValueError(f"unknown Axis-B arm: {arm}")
    return command


def _eval_command(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    holdout_pairs: Path,
    holdout_manifest: Path,
    output: Path,
) -> list[str]:
    return [
        args.python, "-u", "gem_pipeline/evaluate_axis_b_preferences.py",
        "--checkpoint", str(checkpoint),
        "--tokenizer", str(Path(args.tokenizer).resolve()),
        "--pairs", str(holdout_pairs),
        "--manifest", str(holdout_manifest),
        "--output", str(output),
    ]


def build_execution_plan(
    args: argparse.Namespace,
    *,
    run_dir: Path,
    split: Mapping[str, Any],
    parent_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    seeds = _parse_seeds(args.seeds)
    train_pairs = run_dir / "axis_b.train.jsonl"
    train_manifest = run_dir / "axis_b.train.manifest.json"
    holdout_pairs = run_dir / "axis_b.holdout.jsonl"
    holdout_manifest = run_dir / "axis_b.holdout.manifest.json"
    orders = (("control", "treatment"), ("treatment", "control"))
    repetitions = []
    for replicate, (seed, order) in enumerate(zip(seeds, orders), 1):
        arms = []
        for arm in order:
            stem = f"replicate-{replicate}.seed-{seed}.{arm}"
            checkpoint = run_dir / f"{stem}.pt"
            evaluation = run_dir / f"{stem}.evaluation.json"
            arms.append({
                "arm": arm,
                "checkpoint": str(checkpoint),
                "checkpoint_sidecar": training_state_path(checkpoint),
                "training_log": str(run_dir / f"{stem}.train.log"),
                "evaluation": str(evaluation),
                "evaluation_log": str(run_dir / f"{stem}.evaluation.log"),
                "train_command": _arm_command(
                    args, arm=arm, seed=seed, output=checkpoint,
                    train_pairs=train_pairs, train_manifest=train_manifest),
                "evaluation_command": _eval_command(
                    args, checkpoint=checkpoint, holdout_pairs=holdout_pairs,
                    holdout_manifest=holdout_manifest, output=evaluation),
            })
        repetitions.append({
            "replicate": replicate,
            "seed": seed,
            "order": list(order),
            "arms": arms,
        })
    base_evaluation = run_dir / "unchanged-base.evaluation.json"
    return {
        "schema": "axis-b-phase5-execution-plan-v1",
        "status": "prepared",
        "execution_authority": args.execution_authority,
        "run_dir": str(run_dir),
        "inputs": dict(parent_bindings),
        "split": dict(split),
        "artifacts": {
            "train_pairs": str(train_pairs),
            "train_manifest": str(train_manifest),
            "holdout_pairs": str(holdout_pairs),
            "holdout_manifest": str(holdout_manifest),
            "final_report": str(run_dir / "axis_b.phase5.report.json"),
        },
        "unchanged_base": {
            "checkpoint": str(Path(args.base_weights).resolve()),
            "evaluation": str(base_evaluation),
            "evaluation_log": str(run_dir / "unchanged-base.evaluation.log"),
            "evaluation_command": _eval_command(
                args, checkpoint=Path(args.base_weights).resolve(),
                holdout_pairs=holdout_pairs,
                holdout_manifest=holdout_manifest, output=base_evaluation),
        },
        "repetitions": repetitions,
    }


def _write_new(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _run_logged(command: Sequence[str], log_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with log_path.open("xb") as log:
        result = subprocess.run(
            list(command), cwd=ROOT, env=env, stdout=log,
            stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        raise RuntimeError(
            f"Axis-B command failed ({result.returncode}): {' '.join(command)}\n"
            + "\n".join(tail))


def _load_sidecar(path: str) -> Mapping[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("run_config"), Mapping):
        raise RuntimeError(f"Axis-B checkpoint sidecar is malformed: {path}")
    return payload


def consolidate_report(plan: Mapping[str, Any]) -> dict[str, Any]:
    base = strict_json_loads(
        Path(plan["unchanged_base"]["evaluation"]).read_bytes(),
        label="unchanged-base Axis-B evaluation",
    )
    if base.get("schema") != "axis-b-preference-evaluation-v2":
        raise RuntimeError("unchanged-base Axis-B evaluation schema is invalid")
    expected_holdout_sha = plan["inputs"].get("derived_holdout_sha256")
    expected_holdout_manifest_sha = plan["inputs"].get(
        "derived_holdout_manifest_sha256")
    expected_tokenizer_sha = plan["inputs"].get("tokenizer_sha256")
    expected_train_sha = plan["inputs"].get("derived_train_sha256")
    expected_train_manifest_sha = plan["inputs"].get(
        "derived_train_manifest_sha256")
    expected_base_sha = plan["inputs"].get("base_checkpoint_sha256")

    def validate_evaluation(evaluation, label):
        if evaluation.get("schema") != "axis-b-preference-evaluation-v2":
            raise RuntimeError(f"{label} Axis-B evaluation schema is invalid")
        if evaluation.get("pairs_sha256") != expected_holdout_sha:
            raise RuntimeError(f"{label} Axis-B evaluation holdout is stale")
        if evaluation.get("manifest_sha256") != expected_holdout_manifest_sha:
            raise RuntimeError(f"{label} Axis-B evaluation manifest is stale")
        if evaluation.get("tokenizer_sha256") != expected_tokenizer_sha:
            raise RuntimeError(f"{label} Axis-B evaluation tokenizer is stale")
        runtime = evaluation.get("runtime")
        if (not isinstance(runtime, Mapping)
                or runtime.get("deterministic_algorithms") is not True
                or runtime.get("cublas_workspace_config") != ":4096:8"
                or runtime.get("cudnn_benchmark") is not False):
            raise RuntimeError(f"{label} Axis-B evaluation runtime is stale")
        summary = evaluation.get("summary")
        if (not isinstance(summary, Mapping)
                or summary.get("pairs") != plan["split"]["holdout_rows"]):
            raise RuntimeError(f"{label} Axis-B evaluation pair count is stale")
        expected_modes = plan["split"].get("holdout_mode_counts")
        by_mode = evaluation.get("by_mode")
        if (not isinstance(expected_modes, Mapping)
                or not isinstance(by_mode, Mapping)
                or set(by_mode) != set(expected_modes)):
            raise RuntimeError(f"{label} Axis-B evaluation modes are stale")
        for mode, count in expected_modes.items():
            mode_summary = by_mode.get(mode)
            if (not isinstance(mode_summary, Mapping)
                    or mode_summary.get("pairs") != count):
                raise RuntimeError(
                    f"{label} Axis-B evaluation mode {mode!r} count is stale")

    validate_evaluation(base, "unchanged-base")
    if base.get("checkpoint_sha256") != expected_base_sha:
        raise RuntimeError("unchanged-base Axis-B checkpoint is stale")
    repetitions = []
    shared_run_contract = None
    for repetition in plan["repetitions"]:
        results = {}
        for arm in repetition["arms"]:
            evaluation = strict_json_loads(
                Path(arm["evaluation"]).read_bytes(),
                label=f"Axis-B {arm['arm']} evaluation",
            )
            validate_evaluation(evaluation, arm["arm"])
            sidecar = _load_sidecar(arm["checkpoint_sidecar"])
            run_config = sidecar["run_config"]
            expected_posture = (
                "omitted_phase5_control" if arm["arm"] == "control"
                else "prebuilt_manifest_bound")
            if run_config.get("default_preference_posture") != expected_posture:
                raise RuntimeError(f"Axis-B {arm['arm']} posture is stale")
            if run_config.get("training_seed") != repetition["seed"]:
                raise RuntimeError(f"Axis-B {arm['arm']} seed is stale")
            if (run_config.get("deterministic_algorithms") is not True
                    or run_config.get("cublas_workspace_config") != ":4096:8"
                    or run_config.get("cudnn_benchmark") is not False):
                raise RuntimeError(
                    f"Axis-B {arm['arm']} deterministic posture is stale")
            expected_pairs = 0 if arm["arm"] == "control" else plan["split"]["train_rows"]
            if run_config.get("preference_pair_count") != expected_pairs:
                raise RuntimeError(f"Axis-B {arm['arm']} preference count is stale")
            expected_updates = expected_pairs
            if run_config.get("preference_update_count") != expected_updates:
                raise RuntimeError(f"Axis-B {arm['arm']} preference updates are stale")
            preference_inputs = run_config.get("preference_inputs")
            if arm["arm"] == "control":
                if preference_inputs != []:
                    raise RuntimeError("Axis-B control consumed preference inputs")
            else:
                if (not isinstance(preference_inputs, list)
                        or len(preference_inputs) != 1
                        or preference_inputs[0].get("sha256") != expected_train_sha
                        or preference_inputs[0].get("manifest_sha256")
                        != expected_train_manifest_sha
                        or preference_inputs[0].get("pairs") != expected_pairs):
                    raise RuntimeError("Axis-B treatment preference binding is stale")
            if run_config.get("base_checkpoint_sha256") != expected_base_sha:
                raise RuntimeError(f"Axis-B {arm['arm']} base checkpoint is stale")
            source_digests = {
                row.get("role"): row.get("sha256")
                for row in run_config.get("source_inputs", [])
                if isinstance(row, Mapping)
            }
            if source_digests != {
                "strict_c": plan["inputs"].get("c_evolved_sha256"),
                "english": plan["inputs"].get("eng_evolved_sha256"),
            }:
                raise RuntimeError(f"Axis-B {arm['arm']} evolved inputs are stale")
            comparable = dict(run_config)
            for key in (
                "preference_inputs", "preference_pair_count",
                "preference_update_count", "default_preference_posture",
                "training_seed",
            ):
                comparable.pop(key, None)
            canonical_contract = json.dumps(
                comparable, sort_keys=True, separators=(",", ":"))
            if shared_run_contract is None:
                shared_run_contract = canonical_contract
            elif canonical_contract != shared_run_contract:
                raise RuntimeError("Axis-B arms have different non-treatment run contracts")
            if evaluation.get("checkpoint_sha256") != sidecar.get("checkpoint_sha256"):
                raise RuntimeError(f"Axis-B {arm['arm']} evaluation checkpoint is stale")
            results[arm["arm"]] = {
                "checkpoint": arm["checkpoint"],
                "checkpoint_sha256": sidecar.get("checkpoint_sha256"),
                "evaluation": arm["evaluation"],
                "evaluation_sha256": hashlib.sha256(
                    Path(arm["evaluation"]).read_bytes()).hexdigest(),
                "summary": evaluation["summary"],
                "by_mode": evaluation["by_mode"],
            }
        control = results["control"]["summary"]
        treatment = results["treatment"]["summary"]
        control_by_mode = results["control"]["by_mode"]
        treatment_by_mode = results["treatment"]["by_mode"]
        repetitions.append({
            "replicate": repetition["replicate"],
            "seed": repetition["seed"],
            "order": repetition["order"],
            "arms": results,
            "treatment_minus_control": {
                "preference_accuracy": (
                    treatment["preference_accuracy"] - control["preference_accuracy"]),
                "mean_margin": treatment["mean_margin"] - control["mean_margin"],
            },
            "treatment_minus_control_by_mode": {
                mode: {
                    "preference_accuracy": (
                        treatment_by_mode[mode]["preference_accuracy"]
                        - control_by_mode[mode]["preference_accuracy"]),
                    "mean_margin": (
                        treatment_by_mode[mode]["mean_margin"]
                        - control_by_mode[mode]["mean_margin"]),
                }
                for mode in sorted(control_by_mode)
            },
        })
    regressed_modes = sorted({
        mode
        for repetition in repetitions
        for mode, delta in repetition["treatment_minus_control_by_mode"].items()
        if (delta["preference_accuracy"] < 0.0
            or delta["mean_margin"] < 0.0)
    })
    return {
        "schema": "axis-b-phase5-report-v2",
        "status": (
            "measured_no_automatic_promotion"
            if plan.get("execution_authority") == "authoritative_slate"
            else "diagnostic_measured_no_authority"),
        "plan": plan,
        "unchanged_base": {
            "evaluation": plan["unchanged_base"]["evaluation"],
            "evaluation_sha256": hashlib.sha256(Path(
                plan["unchanged_base"]["evaluation"]).read_bytes()).hexdigest(),
            "summary": base["summary"],
        },
        "repetitions": repetitions,
        "interpretation": {
            "aggregate_gain_sufficient_for_promotion": False,
            "all_modes_non_regressing": not regressed_modes,
            "regressed_modes": regressed_modes,
        },
    }


def _git_state() -> dict[str, Any]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True)
    return {"head": head, "clean": not bool(status), "status": status.splitlines()}


def _assert_git_unchanged(expected: Mapping[str, Any]) -> None:
    current = _git_state()
    if (current["head"] != expected.get("head")
            or current["status"] != expected.get("status")):
        raise RuntimeError("Axis-B authority code changed during execution")


def _assert_authoritative_runtime(args: argparse.Namespace) -> dict[str, Any]:
    host = socket.gethostname().split(".", 1)[0].lower()
    if args.execution_authority == "authoritative_slate":
        expected_host = AUTHORITATIVE_HOST
        expected_cuda_name = AUTHORITATIVE_CUDA_NAME
        expected_cuda_count = AUTHORITATIVE_CUDA_COUNT
    else:
        expected_host = args.diagnostic_host
        expected_cuda_name = args.diagnostic_cuda_name
        expected_cuda_count = args.diagnostic_cuda_count
    if host != expected_host.lower():
        raise RuntimeError(
            f"Axis-B execution requires host {expected_host}; got {host}")
    processes = subprocess.run([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
    ], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if processes.returncode:
        raise RuntimeError("Axis-B could not verify GPU process inventory")
    active_pids = sorted({line.strip() for line in processes.stdout.splitlines()
                          if line.strip() and line.strip().isdigit()})
    if active_pids:
        raise RuntimeError(
            f"Axis-B authoritative execution requires idle GPUs; active PIDs={active_pids}")
    if (not torch.cuda.is_available()
            or torch.cuda.device_count() != expected_cuda_count):
        raise RuntimeError("Axis-B authoritative execution requires CUDA")
    inventory = subprocess.run([
        "nvidia-smi", "--query-gpu=name", "--format=csv,noheader",
    ], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if inventory.returncode:
        raise RuntimeError("Axis-B could not verify GPU inventory")
    devices = [line.strip() for line in inventory.stdout.splitlines() if line.strip()]
    if len(devices) != expected_cuda_count:
        raise RuntimeError("Axis-B authoritative GPU inventory count is stale")
    if not all(expected_cuda_name.lower() in name.lower() for name in devices):
        raise RuntimeError(
            f"Axis-B execution requires {expected_cuda_name}; got {devices}")
    return {
        "authority": args.execution_authority,
        "host": host, "cuda_devices": devices, "active_compute_pids": [],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare or run the counterbalanced Axis-B Phase-5 A/B.")
    parser.add_argument("--base-weights", required=True)
    parser.add_argument("--expected-base-sha256", required=True)
    parser.add_argument("--expected-base-sidecar-sha256", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--expected-tokenizer-sha256", required=True)
    parser.add_argument("--c-evolved", required=True)
    parser.add_argument("--expected-c-evolved-sha256", required=True)
    parser.add_argument("--eng-evolved", required=True)
    parser.add_argument("--expected-eng-evolved-sha256", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--expected-pairs-sha256", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seeds", default="7,11")
    parser.add_argument("--python", default=".venv/bin/python")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--run", action="store_true",
                           help="Authoritative execution on hard-coded clean idle Slate/two-V100.")
    execution.add_argument("--diagnostic-run", action="store_true",
                           help="Execute on explicitly named CUDA hardware; report grants no authority.")
    parser.add_argument("--diagnostic-host")
    parser.add_argument("--diagnostic-cuda-name")
    parser.add_argument("--diagnostic-cuda-count", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.diagnostic_run:
        if (not args.diagnostic_host or not args.diagnostic_cuda_name
                or args.diagnostic_cuda_count is None
                or args.diagnostic_cuda_count < 1):
            raise ValueError(
                "--diagnostic-run requires diagnostic host, CUDA name, and positive count")
        args.execution_authority = "diagnostic_no_authority"
    else:
        args.execution_authority = "authoritative_slate"
    run_dir = Path(args.run_dir).resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite Axis-B run directory: {run_dir}")
    git_state = _git_state()
    if args.run and not git_state["clean"]:
        raise RuntimeError("Axis-B authoritative execution requires a clean Git worktree")
    execute = args.run or args.diagnostic_run
    runtime = _assert_authoritative_runtime(args) if execute else None
    with load_checkpoint_consumer_bundle(
            args.base_weights, args.tokenizer, {}) as bundle:
        if bundle.snapshot.tokenizer_sha256 is None:
            raise CheckpointMetadataError("Axis-B base bundle lost tokenizer digest")
        source_sidecar_path = training_state_path(args.base_weights)
        _require_sha256(
            "base checkpoint", args.expected_base_sha256,
            bundle.snapshot.checkpoint_sha256)
        _require_sha256(
            "tokenizer", args.expected_tokenizer_sha256,
            bundle.snapshot.tokenizer_sha256)
        if (not isinstance(bundle.snapshot.run_config, Mapping)
                or bundle.snapshot.run_config.get("stage") != "english_continuation"):
            raise CheckpointMetadataError(
                "Axis-B Phase-5 base must have stage='english_continuation'")
        tokenizer = ReasoningTokenizer.from_bytes(
            bundle.snapshot.read_tokenizer_bytes(), source=f"snapshot of {args.tokenizer}")
        with snapshot_regular_file(args.pairs, label="Axis-B parent pairs") as pair_snapshot, \
             snapshot_regular_file(args.manifest, label="Axis-B parent manifest") as manifest_snapshot, \
             snapshot_regular_file(args.c_evolved, label="Axis-B strict-C evolved source") as c_snapshot, \
             snapshot_regular_file(args.eng_evolved, label="Axis-B English evolved source") as eng_snapshot, \
             snapshot_regular_file(source_sidecar_path,
                                   label="Axis-B base checkpoint sidecar") as sidecar_snapshot:
            with pair_snapshot.open_binary() as handle:
                pair_bytes = handle.read()
            with c_snapshot.open_binary() as handle:
                c_bytes = handle.read()
            with eng_snapshot.open_binary() as handle:
                eng_bytes = handle.read()
            with sidecar_snapshot.open_binary() as handle:
                sidecar_bytes = handle.read()
            with bundle.snapshot.open_checkpoint() as handle:
                checkpoint_bytes = handle.read()
            tokenizer_bytes = bundle.snapshot.read_tokenizer_bytes()
            pairs = [
                strict_json_loads(
                    line, label=f"Axis-B parent pair line {line_number}")
                for line_number, line in enumerate(pair_bytes.splitlines(), 1)
                if line.strip()
            ]
            with manifest_snapshot.open_binary() as handle:
                manifest_bytes = handle.read()
            manifest = strict_json_loads(
                manifest_bytes, label="Axis-B parent manifest")
            _require_sha256(
                "base checkpoint sidecar", args.expected_base_sidecar_sha256,
                sidecar_snapshot.sha256)
            _require_sha256(
                "strict-C evolved source", args.expected_c_evolved_sha256,
                c_snapshot.sha256)
            _require_sha256(
                "English evolved source", args.expected_eng_evolved_sha256,
                eng_snapshot.sha256)
            _require_sha256(
                "parent preference corpus", args.expected_pairs_sha256,
                pair_snapshot.sha256)
            _require_sha256(
                "parent preference manifest", args.expected_manifest_sha256,
                manifest_snapshot.sha256)
            _validate_prebuilt_axis_b_manifest(
                io.StringIO(manifest_bytes.decode("utf-8")),
                preference_sha256=pair_snapshot.sha256,
                pair_count=len(pairs),
                tokenizer_sha256=bundle.snapshot.tokenizer_sha256,
                token_budget=int(bundle.architecture["seq_len"]) - 32,
                preference_pairs=pairs,
                tokenizer=tokenizer,
            )
            derived = derive_grouped_artifacts(
                pairs, manifest,
                parent_manifest_sha256=manifest_snapshot.sha256,
                tokenizer=tokenizer,
                fraction=args.fraction,
                seed=args.split_seed,
                repair_ready=True,
                tokenizer_sha256=bundle.snapshot.tokenizer_sha256,
                seq_len=int(bundle.architecture["seq_len"]),
            )
            train_manifest_bytes = _json_bytes(derived["train_manifest"])
            holdout_manifest_bytes = _json_bytes(derived["holdout_manifest"])
            parent_bindings = {
                "git": git_state,
                "runtime": runtime,
                "base_checkpoint": str(Path(args.base_weights).resolve()),
                "base_checkpoint_sha256": bundle.snapshot.checkpoint_sha256,
                "base_sidecar_sha256": bundle.snapshot.sidecar_sha256,
                "tokenizer": str(Path(args.tokenizer).resolve()),
                "tokenizer_sha256": bundle.snapshot.tokenizer_sha256,
                "c_evolved": str(Path(args.c_evolved).resolve()),
                "c_evolved_sha256": c_snapshot.sha256,
                "eng_evolved": str(Path(args.eng_evolved).resolve()),
                "eng_evolved_sha256": eng_snapshot.sha256,
                "parent_pairs": str(Path(args.pairs).resolve()),
                "parent_pairs_sha256": pair_snapshot.sha256,
                "parent_manifest": str(Path(args.manifest).resolve()),
                "parent_manifest_sha256": manifest_snapshot.sha256,
                "derived_train_sha256": hashlib.sha256(
                    derived["train_bytes"]).hexdigest(),
                "derived_train_manifest_sha256": hashlib.sha256(
                    train_manifest_bytes).hexdigest(),
                "derived_holdout_sha256": hashlib.sha256(
                    derived["holdout_bytes"]).hexdigest(),
                "derived_holdout_manifest_sha256": hashlib.sha256(
                    holdout_manifest_bytes).hexdigest(),
            }
            staged_dir = run_dir / "inputs"
            staged_base = staged_dir / "base.pt"
            staged_tokenizer = staged_dir / "tokenizer.json"
            staged_c = staged_dir / "strict_c.evolved.json"
            staged_eng = staged_dir / "english.evolved.json"
            execution_args = copy.copy(args)
            execution_args.base_weights = str(staged_base)
            execution_args.tokenizer = str(staged_tokenizer)
            execution_args.c_evolved = str(staged_c)
            execution_args.eng_evolved = str(staged_eng)
            plan = build_execution_plan(
                execution_args, run_dir=run_dir, split=derived["split"],
                parent_bindings=parent_bindings)
            plan["artifacts"].update({
                "staged_base_checkpoint": str(staged_base),
                "staged_base_sidecar": training_state_path(staged_base),
                "staged_tokenizer": str(staged_tokenizer),
                "staged_c_evolved": str(staged_c),
                "staged_eng_evolved": str(staged_eng),
            })
            run_dir.mkdir(parents=True)
            staged_dir.mkdir()
            artifacts = plan["artifacts"]
            _write_new(staged_base, checkpoint_bytes)
            _write_new(Path(training_state_path(staged_base)), sidecar_bytes)
            _write_new(staged_tokenizer, tokenizer_bytes)
            _write_new(staged_c, c_bytes)
            _write_new(staged_eng, eng_bytes)
            _write_new(Path(artifacts["train_pairs"]), derived["train_bytes"])
            _write_new(Path(artifacts["train_manifest"]), train_manifest_bytes)
            _write_new(Path(artifacts["holdout_pairs"]), derived["holdout_bytes"])
            _write_new(Path(artifacts["holdout_manifest"]), holdout_manifest_bytes)
            _write_new(run_dir / "plan.json", _json_bytes(plan))
            pair_snapshot.assert_unchanged()
            manifest_snapshot.assert_unchanged()
            c_snapshot.assert_unchanged()
            eng_snapshot.assert_unchanged()
            sidecar_snapshot.assert_unchanged()
    if execute:
        _assert_git_unchanged(plan["inputs"]["git"])
        _assert_authoritative_runtime(args)
        _run_logged(
            plan["unchanged_base"]["evaluation_command"],
            Path(plan["unchanged_base"]["evaluation_log"]))
        _assert_git_unchanged(plan["inputs"]["git"])
        _assert_authoritative_runtime(args)
        for repetition in plan["repetitions"]:
            for arm in repetition["arms"]:
                _run_logged(arm["train_command"], Path(arm["training_log"]))
                _assert_git_unchanged(plan["inputs"]["git"])
                _assert_authoritative_runtime(args)
                _run_logged(arm["evaluation_command"], Path(arm["evaluation_log"]))
                _assert_git_unchanged(plan["inputs"]["git"])
                _assert_authoritative_runtime(args)
        plan["status"] = (
            "completed_authoritative" if args.run else "completed_diagnostic")
        report = consolidate_report(plan)
        _write_new(Path(plan["artifacts"]["final_report"]), _json_bytes(report))
    print(json.dumps({
        "status": plan["status"], "run_dir": str(run_dir),
        "train_rows": plan["split"]["train_rows"],
        "holdout_rows": plan["split"]["holdout_rows"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CheckpointMetadataError, FileExistsError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
