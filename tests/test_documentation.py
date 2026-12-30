from hashlib import sha256
from pathlib import Path

import pytest

from verify_docs import verify_coverage, verify_documentation, verify_pair


def reviewed_pair(tmp_path, english, chinese):
    (tmp_path / "guide.md").write_text(english, encoding="utf-8")
    (tmp_path / "guide.zh-CN.md").write_text(chinese, encoding="utf-8")
    return {
        "english": "guide.md",
        "chinese": "guide.zh-CN.md",
        "english_sha256": sha256(english.encode()).hexdigest(),
        "chinese_sha256": sha256(chinese.encode()).hexdigest(),
    }


def test_repository_documentation_and_source_contracts():
    root = Path(__file__).resolve().parents[1]
    assert (
        verify_documentation(root, root / "docs/bilingual-manifest.json")["errors"]
        == []
    )


def test_single_language_prose_change_requires_review(tmp_path):
    pair = reviewed_pair(
        tmp_path,
        "# Guide\n\nTraining is complete.\n",
        "# Translation\n\nApproved text.\n",
    )
    assert verify_pair(tmp_path, pair) == []
    (tmp_path / "guide.md").write_text(
        "# Guide\n\nTraining is pending.\n", encoding="utf-8"
    )
    assert any(
        "changed since bilingual review" in error
        for error in verify_pair(tmp_path, pair)
    )


@pytest.mark.parametrize(
    ("english", "chinese", "field"),
    [
        ("Batch: 16\n", "Batch: 32\n", "numbers"),
        (
            "~~~bash\npython train.py\n~~~\n",
            "~~~bash\npython eval.py\n~~~\n",
            "code_blocks",
        ),
        ("[source](source.md)\n", "[source](different.md)\n", "links"),
    ],
)
def test_review_hashes_also_require_matching_technical_content(
    tmp_path, english, chinese, field
):
    pair = reviewed_pair(tmp_path, english, chinese)
    assert any(f"{field} differ" in error for error in verify_pair(tmp_path, pair))


def test_mermaid_labels_may_be_translated_while_structure_must_match(tmp_path):
    english = '```mermaid\nflowchart LR\n    A["Task"] -->|"verify"| B["Result"]\n```\n'
    chinese = '```mermaid\nflowchart LR\n    A["\u4efb\u52a1"] -->|"\u6821\u9a8c"| B["\u7ed3\u679c"]\n```\n'
    assert verify_pair(tmp_path, reviewed_pair(tmp_path, english, chinese)) == []
    rewired = chinese.replace("-->", "-.->")
    assert any(
        "code_blocks differ" in error
        for error in verify_pair(tmp_path, reviewed_pair(tmp_path, english, rewired))
    )
    unquoted = chinese.replace('A["\u4efb\u52a1"]', "A[\u4efb\u52a1]")
    assert any(
        "code_blocks differ" in error
        for error in verify_pair(tmp_path, reviewed_pair(tmp_path, english, unquoted))
    )


@pytest.mark.parametrize(
    ("original", "changed"),
    [
        ("training/export.py", "training/exporter.py"),
        ("false", "true"),
        ("loop_detected", "max_steps"),
        ("8 GPUs", "4 GPUs"),
    ],
)
def test_mermaid_labels_keep_technical_tokens_comparable(tmp_path, original, changed):
    english = (
        '```mermaid\nflowchart LR\n    A["Run ' + original + '"] --> B["Done"]\n```\n'
    )
    chinese = (
        '```mermaid\nflowchart LR\n    A["\u8fd0\u884c '
        + original
        + '"] --> B["\u5b8c\u6210"]\n```\n'
    )
    assert verify_pair(tmp_path, reviewed_pair(tmp_path, english, chinese)) == []
    edited = chinese.replace(original, changed)
    assert any(
        "code_blocks differ" in error
        for error in verify_pair(tmp_path, reviewed_pair(tmp_path, english, edited))
    )


def test_every_markdown_file_is_paired_or_declared_english_only():
    manifest = {
        "pairs": [{"english": "guide.md", "chinese": "guide.zh-CN.md"}],
        "english_only": ["AGENTS.md"],
    }
    files = ["AGENTS.md", "guide.md", "guide.zh-CN.md"]
    assert verify_coverage(files, manifest) == []
    assert any(
        "new.md: add a reviewed Chinese pair" in error
        for error in verify_coverage([*files, "new.md"], manifest)
    )
    assert any(
        "guide.zh-CN.md: listed in the bilingual manifest but absent" in error
        for error in verify_coverage(files[:2], manifest)
    )
    manifest["english_only"].append("guide.md")
    assert any(
        "guide.md: an english_only file cannot belong to a pair" in error
        for error in verify_coverage(files, manifest)
    )
