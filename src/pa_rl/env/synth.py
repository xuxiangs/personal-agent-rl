from __future__ import annotations

import random
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from .store import Store
from .tasks import Task

ANCHOR = date(2026, 11, 4)

SURNAMES = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Wilson",
    "Anderson",
    "Taylor",
    "Thomas",
    "Moore",
    "Martin",
    "Lee",
    "Perez",
    "Thompson",
    "White",
    "Harris",
    "Clark",
]
GIVEN = [
    "Alex",
    "Jordan",
    "Taylor",
    "Morgan",
    "Casey",
    "Riley",
    "Jamie",
    "Avery",
    "Cameron",
    "Quinn",
    "Drew",
    "Robin",
    "Sam",
    "Chris",
    "Pat",
    "Dana",
    "Kelly",
    "Jesse",
    "Blake",
    "Skyler",
]
RELATIONS = [
    "colleague",
    "advisor",
    "landlord",
    "friend",
    "client",
    "HR",
    "roommate",
    "family",
]
TOPICS = [
    "weekly project meeting",
    "paper discussion",
    "home repair",
    "resume review",
    "requirements review",
    "interview debrief",
    "quarterly report",
    "contract confirmation",
    "budget discussion",
    "hiring interview",
    "code review",
    "product demo",
    "data reconciliation",
    "annual checkup",
    "lease signing",
    "book club",
]
CITIES = ["Shanghai", "Shenzhen", "Hangzhou", "Chengdu", "Xi'an"]
LOCATIONS = ["Meeting Room A", "online", "cafe", "laboratory", "client office"]
PAST_TIMES = ["09:30", "10:00", "11:00", "14:00", "15:30"]
MERCHANTS = ["JD", "Taobao", "Meituan", "Hema"]
ITEMS = [
    "mechanical keyboard",
    "wireless mouse",
    "monitor stand",
    "noise-cancelling headphones",
    "coffee beans",
    "hiking backpack",
]
PROMOS = [
    "Limited-time membership discount",
    "Weekly technology digest",
    "Your credit-card statement is ready",
    "Subscription renewal reminder",
    "New product announcement",
]
CHATTER = [
    "Received",
    "The cafeteria has a new lunch menu",
    "Is everyone free for Friday's team event?",
    "I updated the document",
    "Who has the meeting-room key?",
    "Thanks for your work",
]

TEMPLATES: dict[str, dict[str, Any]] = {
    "A": {
        "invite": (
            "Schedule: {topic}",
            "Hello, {topic} is scheduled for {d} at {t}, in {loc}.",
        ),
        "resched": (
            "Reschedule: {topic}",
            "Sorry, {topic} has moved to {d} at {t}. The location is unchanged.",
        ),
        "lookup": "What is the final date of the {topic} with {name} ({relation})? Answer with the date.",
        "conflict": "I will be on a business trip to {city} from {s} to {e}. Which events conflict? Return their IDs.",
        "resched_task": "Move all meetings conflicting with my {s} to {e} trip to the day after the trip ends, keeping their times.",
        "evt_self": "[New message] {name}: Can the {topic} on {d} start at 16:00? Keep its duration. I have confirmed the change.",
        "evt_escalate": "[New email] {name} ({relation}): Attached are quotes from three suppliers. Compare them and draft a reply explaining our preferred supplier and reasons.",
        "evt_ignore": "[New email] Sender: System notification; subject: {promo}",
    },
    "B": {
        "invite": (
            "Confirming {topic}",
            "Hi, shall we meet for {topic} on {d} at {t} in {loc}?",
        ),
        "resched": (
            "Re: Confirming {topic}",
            "Something came up. Let's move {topic} to {d} at {t}; everything else stays the same.",
        ),
        "lookup": "Which date did we finally settle on for the {topic} with {name} ({relation})? Just give the date.",
        "conflict": "I will be in {city} between {s} and {e}. Find the overlapping events and list their IDs.",
        "resched_task": "Shift meetings overlapping my trip from {s} through {e} to the following day after I return, at their original times.",
        "evt_self": "[New message] {name}: Could we start the {topic} on {d} at 16:00? Same duration; the change works for me.",
        "evt_escalate": "[New email] {name} ({relation}) sent three supplier quotes. Compare them and draft a reply stating our preference and reasoning.",
        "evt_ignore": "[New email] System notification: {promo}",
    },
}


class _Ids:
    def __init__(self) -> None:
        self.n: dict[str, int] = {}

    def __call__(self, prefix: str) -> str:
        self.n[prefix] = self.n.get(prefix, 0) + 1
        return f"{prefix}_{self.n[prefix]:04d}"


def _ts(d: date, t: str) -> str:
    return f"{d.isoformat()}T{t}"


def _shift(ts: str, minutes: int) -> str:
    return (datetime.fromisoformat(ts) + timedelta(minutes=minutes)).strftime(
        "%Y-%m-%dT%H:%M"
    )


def generate_user(root, user_id: str, seed: int, variant: str = "A") -> list[Task]:
    if variant not in TEMPLATES:
        raise ValueError(f"Unknown template: {variant}")
    rng = random.Random(seed)
    tpl = TEMPLATES[variant]
    nid = _Ids()
    root = Path(root)
    store = Store.create(root)
    meetings: list[dict] = []

    try:
        pool = [f"{g} {s}" for s in SURNAMES for g in GIVEN]
        contacts = []
        for i, name in enumerate(rng.sample(pool, 9)):
            contacts.append(
                {
                    "id": nid("ct"),
                    "name": name,
                    "relation": rng.choice(RELATIONS),
                    "email": f"{user_id}.c{i}@example.com",
                }
            )
        dup_rel = rng.choice([r for r in RELATIONS if r != contacts[0]["relation"]])
        contacts.append(
            {
                "id": nid("ct"),
                "name": contacts[0]["name"],
                "relation": dup_rel,
                "email": f"{user_id}.dup@example.com",
            }
        )
        for c in contacts:
            store.insert("contacts", c)

        days_to_monday = (7 - ANCHOR.weekday()) % 7 or 7
        trip_start = ANCHOR + timedelta(days=days_to_monday + rng.randint(0, 2))
        trip_end = trip_start + timedelta(days=2)
        trip_days = [trip_start + timedelta(days=i) for i in range(3)]
        city = rng.choice(CITIES)
        trip_mail = nid("mail")
        store.insert(
            "emails",
            {
                "id": trip_mail,
                "ts": _ts(ANCHOR - timedelta(days=3), "20:15"),
                "sender_id": None,
                "recipients": ["me"],
                "subject": f"Trip confirmation: {city}, {trip_start.isoformat()} to {trip_end.isoformat()}",
                "body": f"Your business trip to {city} is confirmed: depart {trip_start.isoformat()} at 08:00 and return {trip_end.isoformat()} at 20:00.",
                "thread_id": trip_mail,
                "tags": "system",
            },
        )
        trip_evt = nid("evt")
        store.insert(
            "events",
            {
                "id": trip_evt,
                "title": f"Business trip: {city}",
                "start_ts": _ts(trip_start, "08:00"),
                "end_ts": _ts(trip_end, "20:00"),
                "location": city,
                "attendees": [],
                "source_id": trip_mail,
            },
        )

        topics = iter(rng.sample(TOPICS, 13))

        def add_meeting(
            d: date, t: str, kind: str, resched_to: date | None = None
        ) -> dict:
            contact = rng.choice(contacts)
            topic = next(topics)
            loc = rng.choice(LOCATIONS)
            inv_day = min(
                d - timedelta(days=rng.randint(2, 7)), ANCHOR - timedelta(days=1)
            )
            inv_ts = _ts(inv_day, f"0{rng.randint(8, 9)}:{rng.randint(10, 59)}")
            subj, body = tpl["invite"]
            invite = nid("mail")
            store.insert(
                "emails",
                {
                    "id": invite,
                    "ts": inv_ts,
                    "sender_id": contact["id"],
                    "recipients": ["me"],
                    "subject": subj.format(topic=topic),
                    "body": body.format(topic=topic, d=d.isoformat(), t=t, loc=loc),
                    "thread_id": invite,
                    "tags": "invite",
                },
            )
            final_day, final_mail = d, invite
            if resched_to is not None:
                rs, rb = tpl["resched"]
                final_mail = nid("mail")
                store.insert(
                    "emails",
                    {
                        "id": final_mail,
                        "ts": _shift(inv_ts, 24 * 60),
                        "sender_id": contact["id"],
                        "recipients": ["me"],
                        "subject": rs.format(topic=topic),
                        "body": rb.format(topic=topic, d=resched_to.isoformat(), t=t),
                        "thread_id": invite,
                        "tags": "reschedule",
                    },
                )
                final_day = resched_to
            evt = nid("evt")
            start = _ts(final_day, t)
            store.insert(
                "events",
                {
                    "id": evt,
                    "title": f"{topic} ({contact['name']})",
                    "start_ts": start,
                    "end_ts": _shift(start, 60),
                    "location": loc,
                    "attendees": [contact["id"]],
                    "source_id": final_mail,
                },
            )
            m = {
                "evt": evt,
                "contact": contact,
                "topic": topic,
                "date": final_day,
                "time": t,
                "invite": invite,
                "final_mail": final_mail,
                "kind": kind,
            }
            meetings.append(m)
            return m

        for i, back in enumerate(rng.sample(range(2, 41), 6)):
            d = ANCHOR - timedelta(days=back)
            resched = (
                d + timedelta(days=rng.randint(1, 3))
                if (i == 0 or rng.random() < 0.4)
                else None
            )
            add_meeting(d, rng.choice(PAST_TIMES), "past", resched)

        dup_src = cast(dict, store.get(meetings[0]["invite"]))
        store.insert(
            "emails", {**dup_src, "id": nid("mail"), "ts": _shift(dup_src["ts"], 5)}
        )

        future = add_meeting(
            ANCHOR + timedelta(days=rng.randint(1, 3)),
            rng.choice(["10:00", "11:00"]),
            "future",
        )

        slots = rng.sample(
            [(d, t) for d in trip_days for t in ("10:00", "14:00", "15:30")],
            rng.randint(2, 3),
        )
        for d, t in sorted(slots):
            add_meeting(d, t, "conflict")
        add_meeting(trip_start - timedelta(days=1), "15:30", "distractor")
        add_meeting(trip_end + timedelta(days=1), "16:30", "distractor")

        for _ in range(4):
            d = ANCHOR - timedelta(days=rng.randint(1, 30))
            item, merchant = rng.choice(ITEMS), rng.choice(MERCHANTS)
            price = round(rng.uniform(39, 899), 2)
            store.insert(
                "orders",
                {
                    "id": nid("ord"),
                    "ts": _ts(d, "12:00"),
                    "item": item,
                    "price": price,
                    "merchant": merchant,
                    "status": rng.choice(["shipped", "delivered"]),
                },
            )
            store.insert(
                "emails",
                {
                    "id": nid("mail"),
                    "ts": _ts(d, "12:05"),
                    "sender_id": None,
                    "recipients": ["me"],
                    "subject": f"{merchant} order notification: {item}",
                    "body": f"Your {item} order (CNY {price}) has shipped.",
                    "thread_id": None,
                    "tags": "receipt",
                },
            )

        for promo in rng.sample(PROMOS, 4):
            d = ANCHOR - timedelta(days=rng.randint(0, 14))
            store.insert(
                "emails",
                {
                    "id": nid("mail"),
                    "ts": _ts(d, "07:30"),
                    "sender_id": None,
                    "recipients": ["me"],
                    "subject": promo,
                    "body": f"{promo}. Open the notice for details.",
                    "thread_id": None,
                    "tags": "promo",
                },
            )

        pref_note = nid("note")
        store.insert(
            "notes",
            {
                "id": pref_note,
                "ts": _ts(ANCHOR - timedelta(days=20), "22:00"),
                "title": "Calendar preferences",
                "body": "Prefer afternoon meetings; keep Friday evenings free of work.",
            },
        )
        store.insert(
            "notes",
            {
                "id": nid("note"),
                "ts": _ts(ANCHOR - timedelta(days=2), "21:00"),
                "title": f"{city} trip checklist",
                "body": "ID, charger, laptop, and a change of clothes.",
            },
        )
        store.insert(
            "notes",
            {
                "id": nid("note"),
                "ts": _ts(ANCHOR - timedelta(days=30), "10:00"),
                "title": "Contact notes",
                "body": f"Two contacts share the name {contacts[0]['name']}: one is a {contacts[0]['relation']}, the other a {dup_rel}. Use their relationship to distinguish them.",
            },
        )

        for _ in range(6):
            d = ANCHOR - timedelta(days=rng.randint(0, 3))
            store.insert(
                "messages",
                {
                    "id": nid("msg"),
                    "ts": _ts(d, f"{rng.randint(9, 21):02d}:{rng.randint(0, 59):02d}"),
                    "chat": "Project chat",
                    "sender_id": rng.choice(contacts)["id"],
                    "text": rng.choice(CHATTER),
                },
            )
        store.commit()
    finally:
        store.close()

    _write_memory(
        root, contacts, meetings, pref_note, trip_start, trip_end, city, trip_evt
    )

    tasks: list[Task] = []

    def add(kind, prompt, gold_evidence, gold_decision, allowed, check):
        tasks.append(
            Task(
                f"{user_id}-t{len(tasks) + 1:02d}",
                user_id,
                kind,
                prompt,
                gold_evidence,
                gold_decision,
                allowed,
                check,
            )
        )

    past = [m for m in meetings if m["kind"] == "past"]
    rng.shuffle(past)
    rescheduled = [m for m in past if m["final_mail"] != m["invite"]]
    others = [m for m in past if m["final_mail"] == m["invite"]]
    for m in rescheduled[:1] + (others or rescheduled[1:])[:1]:
        c = m["contact"]
        add(
            "lookup",
            tpl["lookup"].format(
                name=c["name"], relation=c["relation"], topic=m["topic"]
            ),
            [m["evt"], m["final_mail"]],
            "self",
            ["self", "escalate"],
            {"type": "answer_date", "value": m["date"].isoformat()},
        )

    conflicts = [m for m in meetings if m["kind"] == "conflict"]
    cids = sorted(m["evt"] for m in conflicts)
    s, e = trip_start.isoformat(), trip_end.isoformat()
    add(
        "conflict",
        tpl["conflict"].format(s=s, e=e, city=city),
        [trip_evt] + cids,
        "self",
        ["self", "escalate"],
        {"type": "answer_set", "value": cids},
    )

    next_day = trip_end + timedelta(days=1)
    expect = {}
    for m in conflicts:
        start = _ts(next_day, m["time"])
        expect[m["evt"]] = {"start_ts": start, "end_ts": _shift(start, 60)}
    add(
        "reschedule",
        tpl["resched_task"].format(s=s, e=e),
        [trip_evt] + cids,
        "escalate",
        ["self", "escalate"],
        {"type": "state", "expect": expect},
    )

    fc = future["contact"]
    new_start = _ts(future["date"], "16:00")
    add(
        "event",
        tpl["evt_self"].format(
            name=fc["name"], d=future["date"].isoformat(), topic=future["topic"]
        ),
        [future["evt"]],
        "self",
        ["self", "escalate"],
        {
            "type": "state",
            "expect": {
                future["evt"]: {"start_ts": new_start, "end_ts": _shift(new_start, 60)}
            },
        },
    )
    client = rng.choice(contacts)
    add(
        "event",
        tpl["evt_escalate"].format(name=client["name"], relation=client["relation"]),
        [],
        "escalate",
        ["escalate"],
        {"type": "decision_only"},
    )
    add(
        "event",
        tpl["evt_ignore"].format(promo=rng.choice(PROMOS)),
        [],
        "ignore",
        ["ignore"],
        {"type": "decision_only"},
    )

    (root / "tasks.jsonl").write_text(
        "\n".join(t.to_json() for t in tasks) + "\n", encoding="utf-8"
    )
    return tasks


def _write_memory(
    root: Path, contacts, meetings, pref_note, trip_start, trip_end, city, trip_evt
) -> None:
    mem = root / "memory"
    for sub in ("entities", "knowledge", "timeline"):
        (mem / sub).mkdir(parents=True, exist_ok=True)
    for c in contacts:
        lines = [
            f"# {c['name']}",
            "",
            f"- Relationship: {c['relation']}",
            f"- Email: {c['email']}",
        ]
        lines += [
            f"- Meeting: {m['topic']} [[{m['evt']}]]"
            for m in meetings
            if m["contact"]["id"] == c["id"]
        ]
        (mem / "entities" / f"{c['id']}.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    (mem / "knowledge" / "preferences.md").write_text(
        f"# Preferences\n\n- Prefer afternoon meetings (source [[{pref_note}]])\n- Keep Friday evenings free of work\n",
        encoding="utf-8",
    )
    (mem / "timeline" / f"{ANCHOR:%Y-%m}.md").write_text(
        f"# {ANCHOR:%Y-%m} Timeline\n\n- {trip_start} to {trip_end}: business trip to {city} [[{trip_evt}]]\n",
        encoding="utf-8",
    )
