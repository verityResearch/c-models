"""Bounded epoch/cursor ownership around the optional ZeRO SFT backend."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import random
from typing import Any

import torch

from main import SFTBatch, SFTGOLoss
from zero3_backend import Zero3SFTBackend, Zero3WindowUpdate
from zero3_training_checkpoint import (
    restore_training_checkpoint, run_scheduled_window, save_training_checkpoint,
)
from zero3_training_inputs import PreparedSFTWindows
from zero3_training_state import (
    Zero3RunBinding, capture_rng, check_binding, restore_rng,
    set_next_learning_rate, validate_progress,
)


@dataclass(frozen=True)
class Zero3LoopUpdate:
    """One consumed window; its optimizer outcome may still be empty or skipped."""
    epoch: int
    position: int
    source_batch_index: int
    update: Zero3WindowUpdate


class Zero3SFTLoop:
    """Own one prepared batch plan, shuffle RNG and finite epoch cursor.

    This is not a launcher or admission authority. The caller holds independently
    admitted source/lineage receipts and owns authorization, the input context,
    process group and backend destruction. No existing trainer selects this loop.
    After any failure discard both loop and backend; do not retry a partial step.
    """

    def __init__(self, backend: Zero3SFTBackend, criterion: SFTGOLoss,
                 binding: Zero3RunBinding, prepared: PreparedSFTWindows):
        self.backend, self.criterion, self.binding, self.prepared = backend, criterion, binding, prepared
        self._failed = False
        self._used = False
        self._epoch = self._position = 0
        self._order: list[int] = []
        self._row_order: list[int] = []
        self._rng = random.Random(prepared.shuffle_seed)
        try:
            prepared.assert_ready()
            if prepared._claimed or backend._counts != (0, 0, 0):
                raise ValueError("loop requires unclaimed preparation and a fresh backend")
            identity = check_binding(backend, criterion, binding)
            batches = prepared.batches
            expected = identity["provenance"]
            if (expected["corpus_sha256"] != prepared.corpus_sha256
                    or expected["tokenizer_sha256"] != prepared.tokenizer_sha256
                    or expected["prepared_batches_sha256"] != prepared.preparation_sha256
                    or identity["data"]["rows"] != prepared.row_count
                    or identity["data"]["windows_per_epoch"] != len(batches)
                    or identity["model"]["vocab_size"] != prepared.tokenizer.vocab_size
                    or identity["model"]["seq_len"] != batches.seq_len
                    or identity["deepspeed"]["gradient_accumulation_steps"] != batches.batch_size
                    or criterion.alpha_diff != batches.alpha_diff
                    or criterion.num_groups != batches.num_groups):
                raise ValueError("run binding differs from the actual prepared inputs or batching")
            prepared._claimed = True
            self._shuffle_epoch()
            set_next_learning_rate(backend, binding)
        except BaseException:
            self._poison()
            raise

    def _poison(self) -> None:
        self._failed = True
        self.backend._failed = True

    def _shuffle_epoch(self) -> None:
        batches = self.prepared.batches
        batches.shuffle_rows(self._rng)
        self._capture_plan()
        self._order = list(range(len(batches)))
        self._rng.shuffle(self._order)
        self._position = 0
        self._assert_ready(full_cursor_check=True)

    def _capture_plan(self) -> None:
        batches = self.prepared.batches
        self._row_order = batches.row_order_state()
        self._row_order_object = batches._row_order
        self._batch_plan_object = batches._batch_plan

    @property
    def complete(self) -> bool:
        return (self._epoch == self.binding.value["data"]["epochs"] - 1
                and self._position == len(self._order))

    def progress(self) -> dict[str, Any]:
        """Return a detached cursor suitable for the application checkpoint."""
        return {"epoch": self._epoch, "next_window": self._position,
                "order": list(self._order), "row_order": list(self._row_order)}

    def _assert_ready(self, *, full_cursor_check: bool = False) -> None:
        if self._failed:
            raise RuntimeError("training loop failed; reconstruct before reuse")
        self.prepared.assert_ready()
        identity = check_binding(self.backend, self.criterion, self.binding)
        batches = self.prepared.batches
        # Public reshuffle/restore rebuilds the plan. Do not copy/sort an entire
        # corpus permutation around every window; these objects have one owner.
        if (batches._row_order is not self._row_order_object
                or batches._batch_plan is not self._batch_plan_object
                or len(batches) != identity["data"]["windows_per_epoch"]):
            raise RuntimeError("prepared row order changed outside the loop")
        if not (0 <= self._position <= len(self._order)
                and self.backend._counts[0] <= self._epoch * len(self._order) + self._position):
            raise RuntimeError("engine updates exceed the owned consumed-window cursor")
        if full_cursor_check:
            if batches.row_order_state() != self._row_order:
                raise RuntimeError("prepared row contents changed outside the loop")
            validate_progress(self.progress(), self.binding, self.backend._counts, self._rng.getstate())

    def step(self) -> Zero3LoopUpdate | None:
        """Consume at most one window, returning None only after every epoch."""
        try:
            self._assert_ready()
            if self.complete:
                return None
            if self._position == len(self._order):
                self._epoch += 1
                self._shuffle_epoch()
            source_index = self._order[self._position]
            with torch.device("cpu"):
                batch = self.prepared.batches[source_index]
            # The lazy cache owns its tensors. Isolate even CPU updates from it.
            device = torch.device(self.backend.engine.device)
            optional = {item.name: None if (value := getattr(batch, item.name)) is None
                else value.detach().to(device=device, copy=True) for item in fields(SFTBatch)
                if item.name not in ("input_ids", "labels")}
            moved = SFTBatch(input_ids=batch.input_ids.detach().to(device=device, copy=True),
                labels=batch.labels.detach().to(device=device, copy=True), **optional)
            update = run_scheduled_window(self.backend, self.criterion, self.binding, moved)
            result = Zero3LoopUpdate(self._epoch, self._position, source_index, update)
            self._position += 1
            self._used = True
            self._assert_ready()
            return result
        except BaseException:
            self._poison()
            raise

    def save(self, directory: Path, *, max_shard_bytes: int, max_state_bytes: int) -> str:
        """Save at the consumed-window boundary; preserve all failed output paths."""
        try:
            self._assert_ready(full_cursor_check=True)
            digest = save_training_checkpoint(self.backend, self.criterion, self.binding,
                self.progress(), self._rng, directory, max_shard_bytes=max_shard_bytes,
                max_state_bytes=max_state_bytes)
            self._assert_ready(full_cursor_check=True)
            return digest
        except BaseException:
            self._poison()
            raise

    def restore(self, directory: Path, *, expected_sha256: str,
                max_shard_bytes: int, max_state_bytes: int) -> None:
        """Restore once into a fresh loop, including the prepared row plan."""
        before = None
        device = torch.device(self.backend.engine.device)
        try:
            self._assert_ready()
            if self._used:
                raise ValueError("restore requires a fresh unused loop")
            before = capture_rng(self._rng, device)
            restored = restore_training_checkpoint(self.backend, self.criterion, self.binding,
                self._rng, directory, expected_sha256=expected_sha256,
                max_shard_bytes=max_shard_bytes, max_state_bytes=max_state_bytes)
            if restored.data_order.row_order is None:
                raise ValueError("prepared SFT checkpoint requires its complete row order")
            self.prepared.batches.restore_row_order(restored.data_order.row_order)
            self._capture_plan()
            self._order = list(restored.data_order.order)
            self._epoch, self._position = restored.epoch, restored.next_window
            self._used = True
            self._assert_ready(full_cursor_check=True)
        except BaseException as error:
            self._poison()
            if before is not None:
                try:
                    restore_rng(before, self._rng, device)
                except BaseException as rollback:
                    error.add_note(f"Loop RNG rollback failed; discard the process: {rollback!r}")
            raise
