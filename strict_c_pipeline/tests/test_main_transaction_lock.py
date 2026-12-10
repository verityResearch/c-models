import asyncio
import subprocess
import threading

import pytest

import batch_correct
import main


def _assert_other_thread_cannot_acquire(lock_factory, output):
    """Probe real contention without mistaking supported reentrancy for unlock."""
    outcome = []

    def contend():
        try:
            with lock_factory(output, blocking=False):
                outcome.append("acquired")
        except BaseException as exc:  # propagate the contender's exact result
            outcome.append(exc)

    thread = threading.Thread(target=contend, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "destination-lock contender deadlocked"
    assert len(outcome) == 1
    assert isinstance(outcome[0], RuntimeError)
    assert "another writer" in str(outcome[0])


def test_main_holds_destination_lock_and_releases_before_batch_correction(
    monkeypatch, tmp_path
):
    output = tmp_path / "dataset.json"
    events = []

    async def fake_generation(args, api_key, generator_url):
        del api_key, generator_url
        _assert_other_thread_cannot_acquire(
            main.verified_dataset_transaction_lock, args.output
        )
        events.append("generation-locked")
        return True

    def fake_batch_correction(args, generator_url, api_key):
        del generator_url
        assert api_key == "test-key"
        # Batch correction must start only after the parent releases its lock;
        # the child entry point then acquires this destination independently.
        with main.verified_dataset_transaction_lock(
            args.output, blocking=False
        ):
            events.append("batch-after-unlock")
        return 0

    monkeypatch.setattr(main, "_main_locked", fake_generation)
    monkeypatch.setattr(main, "_run_batch_correction", fake_batch_correction)

    asyncio.run(main.main([
        "--api-key", "test-key",
        "--output", str(output),
        "--batch-correct",
    ]))

    assert events == ["generation-locked", "batch-after-unlock"]


def test_batch_correction_failure_propagates_after_generation_unlock(
    monkeypatch, tmp_path
):
    output = tmp_path / "dataset.json"

    async def fake_generation(_args, _api_key, _generator_url):
        return True

    def fail_after_unlock(args, _generator_url, _api_key):
        with main.verified_dataset_transaction_lock(
            args.output, blocking=False
        ):
            pass
        return 7

    monkeypatch.setattr(main, "_main_locked", fake_generation)
    monkeypatch.setattr(main, "_run_batch_correction", fail_after_unlock)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(main.main([
            "--api-key", "test-key",
            "--output", str(output),
            "--batch-correct",
        ]))

    assert exc_info.value.code == 7


def test_batch_correction_child_receives_cli_api_key_via_environment(
    monkeypatch, tmp_path
):
    args = main._parse_args([
        "--api-key", "cli-only-key",
        "--output", str(tmp_path / "dataset.json"),
        "--batch-correct",
    ])
    observed = {}

    def fake_run(command, *, env):
        observed["command"] = command
        observed["env"] = env
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)

    main._run_batch_correction(args, args.base_url, "cli-only-key")

    assert observed["env"]["OPENAI_API_KEY"] == "cli-only-key"
    assert "cli-only-key" not in observed["command"]


def test_concurrent_main_transactions_preserve_both_updates(monkeypatch, tmp_path):
    output = tmp_path / "dataset.json"
    start = threading.Event()
    read_rendezvous = threading.Barrier(2)
    errors = []

    async def append_one(args, api_key, generator_url):
        del api_key, generator_url
        rows = main.load_existing_dataset(args.output)
        # Without the production lock both writers reach this barrier after
        # reading [], then replace each other. With the lock, the first wait
        # times out and publishes before the second writer can read.
        try:
            read_rendezvous.wait(timeout=0.25)
        except threading.BrokenBarrierError:
            pass
        rows.append({"value": args.generator_model})
        main.write_verified_samples(args.output, rows)

    def worker(value):
        try:
            start.wait(timeout=5)
            asyncio.run(main.main([
                "--api-key", "test-key",
                "--output", str(output),
                "--generator-model", value,
            ]))
        except BaseException as exc:  # propagate thread failures to pytest
            errors.append(exc)

    monkeypatch.setattr(main, "_main_locked", append_one)
    threads = [
        threading.Thread(target=worker, args=(value,), daemon=True)
        for value in ("writer-a", "writer-b")
    ]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive(), "contending main transaction deadlocked"

    assert errors == []
    assert {row["value"] for row in main.load_existing_dataset(str(output))} == {
        "writer-a",
        "writer-b",
    }


def test_batch_correct_owns_independent_destination_transaction(
    monkeypatch, tmp_path
):
    output = tmp_path / "dataset.json"
    entered = []

    async def fake_correction(args, api_key):
        del api_key
        _assert_other_thread_cannot_acquire(
            batch_correct.verified_dataset_transaction_lock, args.output
        )
        entered.append(args.output)

    monkeypatch.setattr(batch_correct, "_main_locked", fake_correction)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    asyncio.run(batch_correct.main(["--output", str(output)]))

    assert entered == [str(output)]


def test_batch_correct_missing_api_key_returns_failure(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(batch_correct, "load_dotenv", lambda: None)

    rc = asyncio.run(batch_correct.main([
        "--output", str(tmp_path / "dataset.json")
    ]))

    assert rc == 1
