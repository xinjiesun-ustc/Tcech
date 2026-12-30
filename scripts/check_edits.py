"""Check the two three-submission windows against the supplied ZIP manifest.

Reads submissions.csv and the six listed sources without executing them.
Hashes establish consistency with the archive's manifest only.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcech.features import events  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_member(archive, name):
    require(archive.namelist().count(name) == 1, f"missing or duplicate {name}")
    with archive.open(name) as stream:
        content = stream.read(1_048_577)
    require(len(content) <= 1_048_576, "unexpectedly large case file")
    return content


def window(archive, rows, language):
    group = [row for row in rows if row["language"] == language]
    require(len(group) == 3, f"expected three {language} records")
    for key, pattern in (("user_id", r"u[0-9]{9}"), ("problem_id", r"p[0-9]{5}")):
        require(
            len({r[key] for r in group}) == 1 and re.fullmatch(pattern, group[0][key]),
            f"invalid or inconsistent {key}",
        )
    positions = [int(row["position_1based"]) for row in group]
    require(
        positions[0] >= 1 and positions == list(range(positions[0], positions[0] + 3)),
        "submissions must be consecutive in manifest order",
    )
    require(
        [row["status"] for row in group] == ["Wrong Answer", "Wrong Answer", "Accepted"],
        "expected two unsuccessful attempts and one accepted solution",
    )
    trajectory = []
    for row in group:
        sid, pid = row["submission_id"], row["problem_id"]
        require(re.fullmatch(r"s[0-9]{9}", sid), "invalid submission ID")
        name = f"data/{pid}/{language}/{sid}.{language.lower()}"
        require(row["dataset_path"] == name, "unexpected source path")
        source = read_member(archive, name)
        require(len(source) == int(row["code_size"]), "size mismatch")
        require(hashlib.sha256(source).hexdigest() == row["sha256"].lower(), "SHA-256 mismatch")
        instant = datetime.fromisoformat(row["utc"].replace("Z", "+00:00"))
        require(instant.utcoffset() is not None, "missing timezone")
        timestamp = int(instant.timestamp())
        require(
            not trajectory or timestamp > trajectory[-1]["timestamp"],
            "expected strictly increasing timestamps",
        )
        passed = int(row["status"] == "Accepted")
        hits, total = map(int, row["accuracy"].split("/"))
        require(
            0 <= hits <= total and total > 0 and (hits == total) == passed,
            "test count disagrees with verdict",
        )
        trajectory.append(
            dict(
                learner_id=row["user_id"],
                submission_id=sid,
                problem_id=pid,
                timestamp=timestamp,
                language=language,
                code=source.decode("utf-8"),
                passed=passed,
                feedback=f"{row['status']} ({row['accuracy']})",
                description=row.get("problem_title", ""),
            )
        )
    return trajectory


def check_changes(trajectory, parser):
    first, second, last = events(trajectory, parser=parser)
    if parser == "tree_sitter":
        require(
            all("parse:ok" in event["changes"] for event in (first, second, last)),
            "syntax error in case file",
        )
    if first["language"] == "C":
        # The first edit changes both the starting index and the displayed label.
        prefix, loop, suffix = first["code"].rpartition("i = 0; i < n")
        require(loop and "printf(" in suffix, "missing output loop")
        expected = prefix + "i = 1; i < n" + suffix
        expected = expected.replace("i+1,", "i,", 1)
        require(expected == second["code"], "unexpected first C edit")
        before, after = "i = 1; i < n", "i = 1; i <= n"
        required = ["token-:<", "token+:<="]
        if parser == "tree_sitter":
            required.extend(
                ["ast-:binary_expression/operator/<", "ast+:binary_expression/operator/<="]
            )
    else:
        # Ignore the blank line removed alongside the comparison change.
        previous = [s for s in first["code"].splitlines() if s.strip()]
        current = [s.replace(".toString()", "") for s in second["code"].splitlines() if s.strip()]
        require(
            previous == current
            and "token+:toString*2" in second["changes"]
            and ".toString().equals(" in second["code"],
            "unexpected first Java edit",
        )
        before, after = '"stable"', '"Stable"'
        required = ["token-:stable", "token+:Stable"]
    require(
        second["code"].count(before) == 1 and second["code"].replace(before, after) == last["code"],
        "unexpected final edit",
    )
    require(set(required).issubset(last["changes"].split()), "edit missing from event features")
    return {
        "feedback": [e["feedback"] for e in (first, second, last)],
        "first_edit": second["changes"],
        "final_edit": last["changes"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--parser", choices=("lexical", "tree_sitter"), default="lexical")
    cli.add_argument("--output-dir", type=Path, help="write private C.jsonl and Java.jsonl files")
    args = cli.parse_args()
    try:
        with ZipFile(args.archive) as archive:
            manifest = read_member(archive, "submissions.csv").decode("utf-8-sig")
            rows = list(csv.DictReader(io.StringIO(manifest)))
            require(
                len(rows) == len({r["submission_id"] for r in rows}) == 6,
                "expected six unique submissions",
            )
            require(len({r["user_id"] for r in rows}) == 2, "expected two learners")
            windows = {lang: window(archive, rows, lang) for lang in ("C", "Java")}
        report = {lang: check_changes(history, args.parser) for lang, history in windows.items()}
        if args.output_dir:
            args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            paths = {lang: args.output_dir / f"{lang}.jsonl" for lang in windows}
            require(
                all(not p.exists() and not p.is_symlink() for p in paths.values()),
                "choose a directory without existing case files",
            )
            for lang, path in paths.items():
                with path.open("x", encoding="utf-8") as stream:
                    for row in windows[lang]:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2))
    except (BadZipFile, csv.Error, ImportError, KeyError, OSError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
