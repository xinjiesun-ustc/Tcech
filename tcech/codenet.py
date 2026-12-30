"""Convert one AIZU language from extracted IBM Project CodeNet to JSONL."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import LANGUAGES

# A system outage or pending judgment provides no binary learner outcome.
_FAILURES = {
    "Compile Error",
    "Wrong Answer",
    "Time Limit Exceeded",
    "Memory Limit Exceeded",
    "Output Limit Exceeded",
    "Runtime Error",
    "WA: Presentation Error",
}
_UNJUDGED = {
    "Judge Not Available",
    "Waiting for Judging",
    "Waiting for Re-judging",
    "Internal Error",
    "Judge System Error",
}


def _file(root: Path, *parts: str) -> Path:
    candidate = root.joinpath(*parts).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError(f"missing or unsafe CodeNet file: {root.joinpath(*parts)}")
    return candidate


def _rows(file: Path, required: set[str]):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{file}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"{file}:{line}: malformed CSV row")
            yield row


def _metadata(root: Path, language: str, skipped: Counter):
    catalog = _file(root, "metadata", "problem_list.csv")
    for problem in _rows(catalog, {"id", "dataset"}):
        if problem["dataset"] != "AIZU":
            continue
        pid = problem["id"]
        if not pid:
            skipped["missing_id"] += 1
            continue
        if not re.fullmatch(r"p[0-9]{5}", pid):
            raise ValueError(f"invalid problem ID {pid!r}")
        csv_path = _file(root, "metadata", pid + ".csv")
        columns = {
            "submission_id",
            "problem_id",
            "user_id",
            "date",
            "language",
            "filename_ext",
            "status",
        }
        for row in _rows(csv_path, columns):
            if row["language"] != language:
                continue
            sid, uid = row["submission_id"], row["user_id"]
            if not row["problem_id"] or not sid or not uid:
                skipped["missing_id"] += 1
                continue
            if (
                row["problem_id"] != pid
                or not re.fullmatch(r"s[0-9]{9}", sid)
                or not re.fullmatch(r"u[0-9]{9}", uid)
                or not re.fullmatch(r"[A-Za-z0-9]+", row["filename_ext"])
            ):
                raise ValueError(f"invalid IDs or extension in {csv_path}, submission {sid!r}")
            status = row["status"]
            if status in _UNJUDGED:
                skipped["unjudged"] += 1
                continue
            if status != "Accepted" and status not in _FAILURES:
                raise ValueError(f"{sid}: unknown status {status!r}")
            if not re.fullmatch(r"[0-9]+", row["date"]):
                raise ValueError(f"{sid}: expected Unix time in seconds")
            yield row, problem.get("name", "")


def convert(root: str | Path, language: str, output: str | Path) -> dict:
    """Two passes avoid loading excluded learners' source files into memory."""
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language {language!r}")
    root, output = Path(root).resolve(), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output file: {output}")
    threshold = 20 if language == "JavaScript" else 100
    skipped = Counter()
    counts = Counter(r["user_id"] for r, _ in _metadata(root, language, skipped))
    users = {uid for uid, count in counts.items() if count > threshold}
    if not users:
        raise ValueError(f"no {language} learners with more than {threshold} submissions")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen, problems = set(), set()
    passes = 0
    with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as tmp:
        try:
            for row, title in _metadata(root, language, Counter()):
                uid = row["user_id"]
                if uid not in users:
                    continue
                sid, pid = row["submission_id"], row["problem_id"]
                if sid in seen:
                    raise ValueError(f"duplicate submission_id {sid!r}")
                seen.add(sid)
                problems.add(pid)
                source = _file(root, "data", pid, language, sid + "." + row["filename_ext"])
                passed = int(row["status"] == "Accepted")
                passes += passed
                feedback = row["status"]
                if row.get("accuracy"):
                    feedback += f" ({row['accuracy']})"
                record = {
                    "learner_id": uid,
                    "submission_id": sid,
                    "problem_id": pid,
                    "timestamp": int(row["date"]),
                    "language": language,
                    "code": source.read_text(encoding="utf-8", errors="replace"),
                    "passed": passed,
                    "feedback": feedback,
                    "description": title,
                }
                tmp.write(json.dumps(record, ensure_ascii=False) + "\n")
            tmp.close()
            # Publish only complete output and never replace an existing file.
            output.hardlink_to(tmp.name)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return {
        "language": language,
        "learners": len(users),
        "problems": len(problems),
        "submissions": len(seen),
        "passes": passes,
        "failures": len(seen) - passes,
        "skipped": dict(skipped),
        "excluded_short_histories": len(counts) - len(users),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--language", choices=LANGUAGES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.root, args.language, args.output), indent=2))


if __name__ == "__main__":
    main()
