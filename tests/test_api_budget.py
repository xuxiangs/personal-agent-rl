import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from pa_rl.runtime.api_budget import (
    BudgetedChat,
    BudgetExceeded,
    BudgetLedger,
    freeze_for_transfer,
)


def test_budget_reservations_are_shared_and_persisted(tmp_path):
    path = tmp_path / "budget.json"
    ledger = BudgetLedger(path, 30)
    first = ledger.reserve(12, "user")
    ledger.settle(first, 3, {"prompt_tokens": 10, "completion_tokens": 1})
    ledger.reserve(20, "judge")
    ledger.close()
    restored = BudgetLedger(path, 30)
    with pytest.raises(BudgetExceeded, match="cannot cover"):
        restored.reserve(8, "user")
    restored.reserve(7, "user")
    assert restored.state["spent_cny"] == 3
    restored.close()


def test_budget_parallel_reservations_cannot_overspend(tmp_path):
    ledger = BudgetLedger(tmp_path / "budget.json", 30)

    def reserve(_):
        try:
            ledger.reserve(10, "user")
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        assert sum(executor.map(reserve, range(20))) == 3
    ledger.close()


def test_budget_rejects_second_writer_and_limit_changes(tmp_path):
    path = tmp_path / "budget.json"
    ledger = BudgetLedger(path, 30)
    with pytest.raises(FileExistsError, match="budget.json.lock"):
        BudgetLedger(path, 30)
    ledger.close()
    with pytest.raises(ValueError, match="limit differs"):
        BudgetLedger(path, 31)
    assert not path.with_suffix(".json.lock").exists()


def test_budget_handoff_prevents_independent_local_spending(tmp_path):
    path = tmp_path / "budget.json"
    ledger = BudgetLedger(path, 30)
    ledger.reserve(2, "user")
    ledger.close()
    record = freeze_for_transfer(path, "remote-host")
    assert record["status"] == "local_spending_frozen"
    with pytest.raises(RuntimeError, match="frozen for transfer"):
        BudgetLedger(path, 30)
    remote = tmp_path / "remote-budget.json"
    remote.write_bytes(path.read_bytes())
    imported = BudgetLedger(remote, 30)
    with pytest.raises(BudgetExceeded, match="cannot cover"):
        imported.reserve(29, "judge")
    imported.close()


def test_budget_blocks_future_calls_after_usage_overrun(tmp_path):
    path = tmp_path / "budget.json"
    ledger = BudgetLedger(path, 30)
    key = ledger.reserve(1, "user")
    with pytest.raises(BudgetExceeded, match="budget blocked"):
        ledger.settle(key, 2, {})
    with pytest.raises(BudgetExceeded, match="blocked pending"):
        ledger.reserve(1, "judge")
    ledger.close()
    with pytest.raises(BudgetExceeded, match="blocked pending"):
        BudgetLedger(path, 30)


def test_chat_failure_preserves_reservation_and_redacts_error(tmp_path):
    from openai import OpenAIError

    ledger = BudgetLedger(tmp_path / "budget.json", 30)

    def failure(**kwargs):
        raise OpenAIError("secret credential in a provider error")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=failure))
    )
    spec = {
        "model": "fixed-test",
        "max_tokens": 16,
        "input_usd_per_million": 0.4,
        "output_usd_per_million": 1.6,
        "usd_to_cny": 7.3,
        "billing_multiplier": 2,
    }
    chat = BudgetedChat(spec, ledger, "user", client=client)
    with pytest.raises(RuntimeError, match="reservation retained") as error:
        chat.generate([{"role": "user", "content": "Test"}])
    assert "secret" not in str(error.value)
    record = json.loads(ledger.path.read_text())
    assert len(record["requests"]) == 1
    assert next(iter(record["requests"].values()))["status"] == "reserved"
    ledger.close()


@pytest.mark.parametrize(
    "limit,status,header,expected_calls",
    [
        (30, 500, None, 2),
        (0.02, 500, None, 1),
        (30, 401, None, 1),
        (30, 429, "120", 1),
        (30, 500, None, 3),
        (30, 429, "25", 2),
    ],
)
def test_budgeted_retries_preserve_failures_and_obey_limits(
    tmp_path, monkeypatch, limit, status, header, expected_calls
):
    from openai import OpenAIError

    ledger = BudgetLedger(tmp_path / "budget.json", limit)
    calls = []
    delays = []
    monkeypatch.setattr("pa_rl.runtime.api_budget.time.sleep", delays.append)

    def request(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1 or expected_calls == 3:
            error = OpenAIError("secret provider detail")
            error.status_code = status
            error.response = SimpleNamespace(
                headers={"retry-after": header} if header else {}
            )
            raise error
        return SimpleNamespace(
            model_dump=lambda: {
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
                "model": "fixed-test",
                "id": "test",
            }
        )

    spec = {
        "base_url": "https://example.invalid/v1",
        "model": "fixed-test",
        "max_tokens": 16,
        "input_usd_per_million": 0.4,
        "output_usd_per_million": 1.6,
        "usd_to_cny": 7.3,
        "billing_multiplier": 2,
        "max_attempts": 3,
        "retry_delay_seconds": 10,
    }
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=request))
    )
    chat = BudgetedChat(spec, ledger, "user", client=client)
    try:
        if expected_calls == 2:
            assert (
                chat.generate([{"role": "user", "content": "Test"}])["message"][
                    "content"
                ]
                == "OK"
            )
            assert delays == [max(10, float(header or 0))]
        else:
            with pytest.raises(
                (BudgetExceeded, RuntimeError),
                match="cannot cover|reservation retained",
            ) as error:
                chat.generate([{"role": "user", "content": "Test"}])
            assert "secret" not in str(error.value)
        records = list(ledger.state["requests"].values())
        assert len(calls) == expected_calls
        assert records[0]["status"] == "reserved"
        assert records[0]["failure"]["http_status"] == status
        if expected_calls == 2:
            assert records[1]["status"] == "settled"
        if expected_calls == 3:
            assert delays == [10, 20]
            assert len(records) == 3
            assert all(record["status"] == "reserved" for record in records)
    finally:
        ledger.close()


@pytest.mark.parametrize("disabled", [None, False, True])
def test_thinking_mode_is_explicit_and_preserves_budget(tmp_path, disabled):
    ledger = BudgetLedger(tmp_path / "budget.json", 30)
    calls = []

    def request(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            model_dump=lambda: {
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
                "model": "fixed-test",
                "id": "test",
            }
        )

    spec = {
        "base_url": "https://example.invalid/v1",
        "model": "fixed-test",
        "max_tokens": 16,
        "input_usd_per_million": 0.3,
        "output_usd_per_million": 1.2,
        "usd_to_cny": 7.3,
        "billing_multiplier": 2,
    }
    if disabled is not None:
        spec["disable_thinking"] = disabled
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=request))
    )
    try:
        chat = BudgetedChat(spec, ledger, "user", client=client)
        assert (
            chat.generate([{"role": "user", "content": "Test"}])["message"]["content"]
            == "OK"
        )
        if disabled:
            assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
        else:
            assert "extra_body" not in calls[0]
        assert ledger.state["spent_cny"] == pytest.approx(chat.cost(10, 2))
        assert len(ledger.state["requests"]) == 1
        with pytest.raises(ValueError, match="disable_thinking must be a boolean"):
            BudgetedChat(
                {**spec, "disable_thinking": "false"}, ledger, "user", client=client
            )
    finally:
        ledger.close()
