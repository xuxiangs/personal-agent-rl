CREATE TABLE contacts (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    relation TEXT,
    email TEXT
);

CREATE TABLE emails (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    sender_id TEXT,
    recipients TEXT,
    subject TEXT,
    body TEXT,
    thread_id TEXT,
    tags TEXT
);

CREATE TABLE events (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    start_ts TEXT NOT NULL,
    end_ts TEXT NOT NULL,
    location TEXT,
    attendees TEXT,
    source_id TEXT
);

CREATE TABLE notes (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    title TEXT,
    body TEXT
);

CREATE TABLE orders (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    item TEXT,
    price REAL,
    merchant TEXT,
    status TEXT
);

CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    chat TEXT,
    sender_id TEXT,
    text TEXT
);
