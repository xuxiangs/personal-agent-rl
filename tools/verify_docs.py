from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import tokenize
from collections import Counter
from hashlib import sha256
from pathlib import Path

FENCES = re.compile(r"(?ms)^(~~~|```)[^\n]*\n.*?^\1[ \t]*$")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
MERMAID_LABEL = re.compile(r'"[^"\n]*"')
LABEL_TOKEN = re.compile(r"[A-Za-z0-9_]+(?:[./][A-Za-z0-9_]+)*")
TECHNICAL_TOKEN = re.compile(r"[0-9_./]")
LANGUAGES = ("english", "chinese")


def text_hash(text):
    return sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def label_contract(match):
    tokens = sorted(
        token
        for token in LABEL_TOKEN.findall(match.group(0))
        if TECHNICAL_TOKEN.search(token) or token in ("true", "false", "null")
    )
    return json.dumps(tokens)


def comparable_block(block):
    if block.split("\n", 1)[0].lstrip("`~").strip() == "mermaid":
        return MERMAID_LABEL.sub(label_contract, block)
    return block


def technical_contract(text):
    blocks = [
        comparable_block(match.group(0).rstrip()) for match in FENCES.finditer(text)
    ]
    prose = FENCES.sub("", text)
    links = [
        target.replace(".zh-CN.md", ".md")
        for target in re.findall(r"\]\(([^)]+)\)", prose)
    ]
    tables, current = [], []
    for line in prose.splitlines() + [""]:
        if line.startswith("|"):
            current.append(len(re.split(r"(?<!\\)\|", line)) - 2)
        elif current:
            tables.append(current)
            current = []
    return {
        "headings": [
            len(match.group(1)) for match in re.finditer(r"(?m)^(#+) ", prose)
        ],
        "code_blocks": blocks,
        "inline_code": Counter(re.findall(r"(?<!`)`([^`\n]+)`(?!`)", prose)),
        "numbers": Counter(re.findall(r"[0-9]+(?:[.,][0-9]+)*", prose)),
        "links": Counter(links),
        "tables": tables,
    }


def verify_pair(root, pair):
    english = (root / pair["english"]).read_text(encoding="utf-8-sig")
    chinese = (root / pair["chinese"]).read_text(encoding="utf-8-sig")
    errors = []
    for language, text in zip(LANGUAGES, (english, chinese), strict=True):
        if text_hash(text) != pair[f"{language}_sha256"]:
            errors.append(
                f"{pair[language]}: changed since bilingual review; review both versions and update their hashes"
            )
    left, right = technical_contract(english), technical_contract(chinese)
    for field in left:
        if left[field] != right[field]:
            errors.append(f"{pair['english']} and {pair['chinese']}: {field} differ")
    if HAN.search(english):
        errors.append(f"{pair['english']}: English document contains untranslated text")
    return errors


def markdown_files(root):
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return sorted(
        name
        for name in listing.split("\0")
        if name.endswith(".md") and (root / name).is_file()
    )


def verify_coverage(files, manifest):
    paired = {pair[language] for pair in manifest["pairs"] for language in LANGUAGES}
    english_only = set(manifest["english_only"])
    errors = [
        f"{name}: add a reviewed Chinese pair or list the file under english_only"
        for name in files
        if name not in paired | english_only
    ]
    errors += [
        f"{name}: listed in the bilingual manifest but absent from the repository"
        for name in sorted((paired | english_only) - set(files))
    ]
    errors += [
        f"{name}: an english_only file cannot belong to a pair or be a translation"
        for name in sorted(english_only)
        if name in paired or name.endswith(".zh-CN.md")
    ]
    return errors


def verify_source_text(root):
    paths = sorted(
        path
        for directory in ("src", "scripts", "tests", "tools")
        for path in (root / directory).rglob("*.py")
    )
    errors = []
    for path in paths:
        raw = path.read_bytes()
        name = path.relative_to(root).as_posix()
        if HAN.search(raw.decode("utf-8-sig")):
            errors.append(f"{name}: source and test text must be English")
        for token in tokenize.tokenize(io.BytesIO(raw).readline):
            if token.type == tokenize.COMMENT:
                errors.append(
                    f"{name}:{token.start[0]}: move source comments to FILE_GUIDE.md"
                )
        for node in ast.walk(ast.parse(raw, filename=name)):
            if isinstance(
                node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ) and ast.get_docstring(node):
                errors.append(f"{name}: move docstrings to FILE_GUIDE.md")
    return len(paths), errors


def verify_documentation(root: Path, manifest: Path):
    reviewed = json.loads(manifest.read_text(encoding="utf-8"))
    pairs = reviewed["pairs"]
    documents = markdown_files(root)
    errors = verify_coverage(documents, reviewed)
    if not errors:
        errors = [error for pair in pairs for error in verify_pair(root, pair)]
    files, source_errors = verify_source_text(root)
    return {
        "pairs_verified": len(pairs),
        "markdown_files_checked": len(documents),
        "python_files_checked": files,
        "errors": errors + source_errors,
        "semantic_review": "Reviewed file hashes track translation approval; structural checks compare technical content.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify reviewed bilingual documents and English source/test text."
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("docs/bilingual-manifest.json")
    )
    args = parser.parse_args(argv)
    report = verify_documentation(Path.cwd(), args.manifest)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
