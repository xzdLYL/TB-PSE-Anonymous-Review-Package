"""Basic guardrail check for the anonymous review package."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_EXT = {".cae", ".odb", ".inp", ".vtk", ".stl", ".step", ".iges", ".docx", ".pdf"}
FORBIDDEN_TOKENS = ["CZ61", "HENGJIA", "ZHOUCHENG", "PART-", "nodeLabel", "elementLabel"]


def main() -> None:
    problems = []
    for path in ROOT.rglob("*"):
        if path.name == "check_release_contents.py":
            continue
        if path.is_file() and path.suffix.lower() in FORBIDDEN_EXT:
            problems.append(f"Forbidden extension: {path.relative_to(ROOT)}")
        if path.is_file() and path.suffix.lower() in {".md", ".py", ".json", ".csv", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for token in FORBIDDEN_TOKENS:
                if token in text:
                    problems.append(f"Forbidden token {token!r}: {path.relative_to(ROOT)}")
    if problems:
        raise SystemExit("\n".join(problems))
    print("Release-content check passed.")


if __name__ == "__main__":
    main()
