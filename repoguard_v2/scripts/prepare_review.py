"""Prepare blinded review forms and reference keys for three additional package snapshots."""

import ast
import csv
import hashlib
from importlib import metadata
from pathlib import Path

from repoguard_v2.config import PROJECT_ROOT

# Each question is authored independently of the original benchmark's templates.
CASES = [
    (
        "packaging",
        "26.3",
        "version.py",
        "parse",
        "I'm reading the version string parser. Where does packaging.version.parse start?",
    ),
    (
        "packaging",
        "26.3",
        "version.py",
        "InvalidVersion",
        "Point me to the declaration of the exception for invalid versions.",
    ),
    (
        "packaging",
        "26.3",
        "version.py",
        "parse_tag",
        "Can you show me the definition of parse_tag in version.py?",
    ),
    (
        "packaging",
        "26.3",
        "tags.py",
        "parse_tag",
        "Which definition handles parsing a tag string in tags.py?",
    ),
    (
        "click",
        "8.5.0",
        "decorators.py",
        "confirmation_option",
        "Where should I look for the confirmation option decorator?",
    ),
    (
        "click",
        "8.5.0",
        "utils.py",
        "open_file",
        "Which source lines declare Click's open_file helper?",
    ),
    (
        "click",
        "8.5.0",
        "utils.py",
        "confirmation_option",
        "Can you point out the confirmation_option definition inside utils.py?",
    ),
    (
        "click",
        "8.5.0",
        "decorators.py",
        "pass_context",
        "Where is the decorator that passes the current context defined?",
    ),
    (
        "filelock",
        "4.2.4",
        "_api.py",
        "BaseFileLock",
        "Find the base lock class declaration in the package.",
    ),
    (
        "filelock",
        "4.2.4",
        "_api.py",
        "LockOptions",
        "Where does the implementation declare LockOptions?",
    ),
    (
        "filelock",
        "4.2.4",
        "__init__.py",
        "BaseFileLock",
        "Can you show me the class definition of BaseFileLock in __init__.py?",
    ),
    ("filelock", "4.2.4", "_api.py", "FileLockMeta", "Where is the lock metaclass declared?"),
]


def main():
    out = PROJECT_ROOT / "docs" / "review"
    out.mkdir(exist_ok=True)
    with (
        (out / "questions.csv").open("w", newline="", encoding="utf8") as fh,
        (out / "reference.csv").open("w", newline="", encoding="utf8") as key,
    ):
        form, truth = csv.writer(fh), csv.writer(key)
        form.writerow(
            [
                "id",
                "package",
                "version",
                "question",
                "reviewer_answerable",
                "reviewer_file",
                "reviewer_lines",
                "reason",
            ]
        )
        truth.writerow(
            [
                "id",
                "source_path",
                "source_sha256",
                "target",
                "definition_in_named_file",
                "start",
                "end",
            ]
        )
        for i, (pkg, version, file, symbol, prompt) in enumerate(CASES, 1):
            dist = metadata.distribution(pkg)
            if dist.version != version:
                raise RuntimeError(f"Install {pkg}=={version} to regenerate this review set.")
            path = Path(dist.locate_file(f"{pkg}/{file}"))
            data = path.read_bytes()
            node = next(
                (n for n in ast.parse(data).body if getattr(n, "name", None) == symbol), None
            )
            form.writerow([i, pkg, version, prompt, "", "", "", ""])
            truth.writerow(
                [
                    i,
                    f"{pkg}/{file}",
                    hashlib.sha256(data).hexdigest(),
                    symbol,
                    bool(node),
                    node.lineno if node else "",
                    node.end_lineno if node else "",
                ]
            )


if __name__ == "__main__":
    main()
