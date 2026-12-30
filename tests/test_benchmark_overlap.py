import json
from hashlib import sha256

import pytest

from pa_rl.data.benchmark_overlap import (
    APIGEN,
    DomainIndex,
    audit,
    call_arguments,
    canonical_call,
    is_write,
    main,
    overlap_level,
)

RETAIL_DB = {
    "users": {
        "ana_lee_1001": {
            "name": {"first_name": "Ana", "last_name": "Lee"},
            "address": {"zip": "10001"},
            "email": "ana.lee@example.com",
        },
        "bo_kim_2002": {
            "name": {"first_name": "Bo", "last_name": "Kim"},
            "address": {"zip": "20002"},
            "email": "bo.kim@example.com",
        },
    },
    "orders": {
        "#W1": {"user_id": "ana_lee_1001"},
        "#W2": {"user_id": "ana_lee_1001"},
        "#W3": {"user_id": "bo_kim_2002"},
    },
}
AIRLINE_DB = {
    "users": {
        "cy_roe_3003": {
            "name": {"first_name": "Cy", "last_name": "Roe"},
            "address": {"zip": "30003"},
            "email": "cy.roe@example.com",
        }
    },
    "reservations": {"ABC123": {"user_id": "cy_roe_3003"}},
}
CANCEL_W1 = ("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"})
RETURN_W2 = ("return_delivered_order_items", {"order_id": "#W2", "item_ids": ["7"]})


def task(task_id, reason, actions):
    return {
        "id": task_id,
        "user_scenario": {
            "instructions": {"reason_for_call": reason, "known_info": None}
        },
        "evaluation_criteria": {
            "actions": [
                {"name": name, "arguments": arguments} for name, arguments in actions
            ]
        },
    }


def conversation(row, domain, user_text, calls, encode=False):
    marker = "get_order_details" if domain == "retail" else "get_reservation_details"
    return {
        "id": f"{APIGEN}:rev:{row}",
        "source": {"dataset": APIGEN},
        "tools": [{"function": {"name": marker}}],
        "messages": [
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments) if encode else arguments,
                        }
                    }
                    for name, arguments in calls
                ],
            },
        ],
    }


def write_fixture(tmp_path, train, validation):
    root, sft = tmp_path / "benchmark", tmp_path / "sft"
    files = {}
    retail_tasks = [
        task(
            "0", "Cancel order #W1 and return an item from #W2.", [CANCEL_W1, RETURN_W2]
        ),
        task(
            "1",
            "You are Bo Kim and want to check an order.",
            [
                (
                    "find_user_id_by_name_zip",
                    {"first_name": "Bo", "last_name": "Kim", "zip": "20002"},
                )
            ],
        ),
    ]
    airline_tasks = [
        task(
            "0",
            "Cancel reservation ABC123.",
            [("cancel_reservation", {"reservation_id": "ABC123"})],
        )
    ]
    for domain, tasks, splits, db in (
        ("retail", retail_tasks, {"train": ["1"], "test": ["0"]}, RETAIL_DB),
        ("airline", airline_tasks, {"train": [], "test": ["0"]}, AIRLINE_DB),
    ):
        for name, content in (
            ("tasks.json", tasks),
            ("split_tasks.json", splits),
            ("db.json", db),
        ):
            relative = f"data/tau2/domains/{domain}/{name}"
            path = root / "raw" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = json.dumps(content).encode()
            path.write_bytes(raw)
            files[relative] = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    (root / "source-manifest.json").write_text(
        json.dumps(
            {"source": "fixture", "revision": "r1", "license": "MIT", "files": files}
        ),
        encoding="utf-8",
    )
    sft.mkdir()
    manifest = {"format": "public_sft_manifest_v1", "files": {}}
    for split, rows in (("train", train), ("validation", validation)):
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (sft / f"{split}.jsonl").write_bytes(raw)
        manifest["files"][f"{split}.jsonl"] = sha256(raw).hexdigest()
    (sft / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, sft


def test_write_tools_and_canonical_calls():
    assert is_write("cancel_pending_order") and is_write("book_reservation")
    assert not any(
        is_write(name)
        for name in (
            "get_order_details",
            "find_user_id_by_email",
            "search_direct_flight",
            "list_all_airports",
            "calculate",
            "think",
            "transfer_to_human_agents",
        )
    )
    assert canonical_call("t", {"b": 1, "a": [2]}) == canonical_call(
        "t", {"a": [2], "b": 1}
    )
    assert canonical_call("t", {"a": [1, 2]}) != canonical_call("t", {"a": [2, 1]})
    assert call_arguments('{"order_id": "#W1"}') == {"order_id": "#W1"}
    with pytest.raises(TypeError, match="decode to an object"):
        call_arguments("[]")


def test_profiles_resolve_users_through_records_emails_and_names():
    index = DomainIndex(RETAIL_DB, "retail")
    by_record = index.profile(["My order #W3 is late, unrelated #W9."], [])
    assert by_record["users"] == {"bo_kim_2002"} and by_record["records"] == {"#W3"}
    by_email = index.profile(
        [], [("find_user_id_by_email", {"email": "ANA.LEE@example.com"})]
    )
    by_name = index.profile(
        [],
        [
            (
                "find_user_id_by_name_zip",
                {"first_name": "ana", "last_name": "LEE", "zip": "10001"},
            )
        ],
    )
    assert by_email["users"] == by_name["users"] == {"ana_lee_1001"}
    assert not by_email["writes"] and not by_email["targets"]
    writes = index.profile(
        [],
        [CANCEL_W1, ("modify_user_address", {"user_id": "bo_kim_2002", "zip": "1"})],
    )
    assert writes["targets"] == {
        ("cancel_pending_order", "#W1"),
        ("modify_user_address", "bo_kim_2002"),
    }
    assert writes["users"] == {"ana_lee_1001", "bo_kim_2002"}


def test_overlap_levels_increase_with_shared_evidence():
    index = DomainIndex(RETAIL_DB, "retail")
    reference = index.profile(
        ["Cancel #W1 and return from #W2."], [CANCEL_W1, RETURN_W2]
    )
    other_reason = ("cancel_pending_order", {"order_id": "#W1", "reason": "mistake"})
    cases = [
        (index.profile(["Order #W3 please."], []), 0),
        (index.profile(["I am ana_lee_1001."], []), 1),
        (index.profile(["Where is #W2?"], []), 2),
        (index.profile([], [other_reason]), 3),
        (index.profile([], [CANCEL_W1]), 4),
        (index.profile([], [RETURN_W2, CANCEL_W1]), 5),
    ]
    assert [overlap_level(reference, candidate) for candidate, _ in cases] == [
        level for _, level in cases
    ]
    no_writes = index.profile(["Tell me about #W1."], [])
    assert overlap_level(no_writes, cases[-1][0]) == 2


def test_audit_reports_tasks_and_exclusion_candidates_per_split(tmp_path):
    train = [
        conversation(1, "retail", "Please cancel #W1.", [CANCEL_W1], encode=True),
        conversation(2, "retail", "Return from #W2.", [RETURN_W2, CANCEL_W1]),
        conversation(3, "airline", "My reservation is ABC123.", []),
    ]
    validation = [conversation(4, "retail", "I am bo_kim_2002.", [])]
    root, sft = write_fixture(tmp_path, train, validation)
    report = audit(root, sft)
    retail, airline = report["domains"]["retail"], report["domains"]["airline"]
    assert report["benchmark"]["revision"] == "r1"
    assert report["unclassified_conversations"] == 0
    assert retail["conversations"] == {"train": 2, "validation": 1}
    test = retail["summary"]["test"]
    assert test["tasks"] == 1 and test["tasks_without_write_actions"] == 0
    assert test["tasks_at_or_above_level"]["train"] == {
        "same_user": 1,
        "same_record": 1,
        "write_same_target": 1,
        "write_exact": 1,
        "full_solution": 1,
    }
    assert set(test["tasks_at_or_above_level"]["validation"].values()) == {0}
    assert retail["exclusion_candidates"]["test"] == {
        "write_same_target": [f"{APIGEN}:rev:1", f"{APIGEN}:rev:2"],
        "write_exact": [f"{APIGEN}:rev:1", f"{APIGEN}:rev:2"],
        "full_solution": [f"{APIGEN}:rev:2"],
    }
    solved = next(row for row in retail["tasks"] if row["task_id"] == "0")
    assert solved["overlap"]["train"] == {
        "level": 5,
        "level_name": "full_solution",
        "conversations_at_level": 1,
        "conversations": [f"{APIGEN}:rev:2"],
    }
    lookup = retail["summary"]["train"]
    assert lookup["tasks_without_write_actions"] == 1
    assert lookup["tasks_at_or_above_level"]["validation"]["same_user"] == 1
    assert lookup["tasks_at_or_above_level"]["validation"]["same_record"] == 0
    assert not any(retail["exclusion_candidates"]["train"].values())
    assert airline["summary"]["test"]["tasks_at_or_above_level"]["train"] == {
        "same_user": 1,
        "same_record": 1,
        "write_same_target": 0,
        "write_exact": 0,
        "full_solution": 0,
    }


def test_audit_checks_hashes_and_refuses_to_overwrite_a_report(tmp_path):
    root, sft = write_fixture(tmp_path, [], [])
    output = tmp_path / "reports/overlap.json"
    arguments = [
        "--benchmark-root",
        str(root),
        "--sft",
        str(sft),
        "--output",
        str(output),
    ]
    main(arguments)
    assert json.loads(output.read_text(encoding="utf-8"))["format"] == (
        "benchmark_overlap_audit_v1"
    )
    with pytest.raises(FileExistsError):
        main(arguments)
    tasks = root / "raw/data/tau2/domains/retail/tasks.json"
    tasks.write_bytes(tasks.read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash differs"):
        audit(root, sft)


def test_exclusion_selects_report_ids_for_the_audited_dataset(tmp_path):
    from pa_rl.training.sft_data import benchmark_exclusion

    train = [
        conversation(1, "retail", "Please cancel #W1.", [CANCEL_W1]),
        conversation(2, "retail", "Return from #W2.", [RETURN_W2, CANCEL_W1]),
        conversation(3, "airline", "My reservation is ABC123.", []),
    ]
    root, sft = write_fixture(tmp_path, train, [])
    output = tmp_path / "overlap.json"
    main(["--benchmark-root", str(root), "--sft", str(sft), "--output", str(output)])
    dataset = sha256((sft / "manifest.json").read_bytes()).hexdigest()
    spec = {
        "report": str(output),
        "benchmark_splits": ["test"],
        "level": "full_solution",
    }
    excluded, record = benchmark_exclusion(spec, dataset)
    assert excluded == {f"{APIGEN}:rev:2"}
    assert record == {
        "report_sha256": sha256(output.read_bytes()).hexdigest(),
        "benchmark": {"source": "fixture", "revision": "r1", "license": "MIT"},
        "benchmark_splits": ["test"],
        "level": "full_solution",
        "candidate_conversations": 1,
    }
    assert benchmark_exclusion({**spec, "level": "write_exact"}, dataset)[0] == {
        f"{APIGEN}:rev:1",
        f"{APIGEN}:rev:2",
    }
    train_only = {**spec, "benchmark_splits": ["train"], "level": "write_same_target"}
    assert benchmark_exclusion(train_only, dataset)[0] == frozenset()
    assert benchmark_exclusion(None, dataset) == (frozenset(), None)
    with pytest.raises(ValueError, match="different SFT dataset"):
        benchmark_exclusion(spec, "0" * 64)
    with pytest.raises(ValueError, match="level must be"):
        benchmark_exclusion({**spec, "level": "same_user"}, dataset)
    with pytest.raises(ValueError, match="benchmark_splits"):
        benchmark_exclusion({**spec, "benchmark_splits": []}, dataset)
    with pytest.raises(ValueError, match="requires report"):
        benchmark_exclusion({"report": str(output)}, dataset)
