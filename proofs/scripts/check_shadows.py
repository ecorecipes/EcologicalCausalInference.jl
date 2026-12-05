#!/usr/bin/env python3
"""Fail-closed ShadowBench SA-PASS verifier (arXiv:2608.29270v1).

For every claim registered in `shadows.json`, verifies:
1. 1-to-1 bijection between `shadows.json` entries and `<Library>/Shadows/*.lean` files.
2. Lexical escape-hatch scan (rejects sorry, admit, axiom, unsafe, native_decide, aesop,
   implemented_by, extern, run_tac, #eval, and bare `import Mathlib`).
3. Compilation + exact SA-PASS type signatures via Lean 4:
   - Forward checks:  `forward1 : Candidate -> Shadow1`, ..., `forwardK : Candidate -> ShadowK`
   - Backward check:  `backward : Shadow1 -> ... -> ShadowK -> Candidate`
   - Library anchor:  `anchor : Candidate`
4. Standard axiom allowlist (`propext`, `Classical.choice`, `Quot.sound`) on every
   forward, backward, and anchor theorem.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
AXIOM_RE = re.compile(
    r"'([^']+)' (?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])",
    re.MULTILINE,
)


def strip_lean_comments_and_strings(source: str) -> str:
    out: list[str] = []
    i = depth = 0
    n = len(source)
    while i < n:
        if source.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and source.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            i += 1
        elif source.startswith("--", i):
            end = source.find("\n", i)
            i = n if end == -1 else end
        elif source[i] == '"':
            i += 1
            while i < n and source[i] != '"':
                i += 2 if source[i] == "\\" else 1
            if i >= n:
                raise ValueError("unterminated string literal in shadow scan")
            i += 1
            out.append(" ")
        else:
            out.append(source[i])
            i += 1
    if depth:
        raise ValueError("unterminated block comment in shadow scan")
    return "".join(out)


def scan_shadow_file(path: Path) -> None:
    code = strip_lean_comments_and_strings(path.read_text())
    forbidden = re.search(
        r"\b(?:sorry|admit|axiom|unsafe|native_decide|aesop|implemented_by|extern|run_tac)\b"
        r"|#eval|\bdecide\s+\+native\b|^\s*import\s+Mathlib\s*$",
        code,
        re.MULTILINE,
    )
    if forbidden:
        raise ValueError(f"forbidden construct in {path}: {forbidden.group()}")


def main() -> int:
    root = Path(".")
    manifest_path = root / "shadows.json"
    if not manifest_path.is_file():
        print("SA-PASS FAILED: missing shadows.json", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text())
    library: str = manifest["library"]
    claims: list[dict] = manifest["claims"]
    if not claims:
        print("SA-PASS FAILED: empty claims list in shadows.json", file=sys.stderr)
        return 1

    shadows_dir = root / library / "Shadows"
    if not shadows_dir.is_dir():
        print(f"SA-PASS FAILED: missing {shadows_dir}", file=sys.stderr)
        return 1

    disk_modules = {p.stem for p in shadows_dir.glob("*.lean")}
    manifest_modules = {c["module"] for c in claims}
    if disk_modules != manifest_modules:
        missing = sorted(manifest_modules - disk_modules)
        extra = sorted(disk_modules - manifest_modules)
        print(
            f"SA-PASS FAILED: shadows.json mismatch (missing={missing}, unlisted={extra})",
            file=sys.stderr,
        )
        return 1

    # Lexical scan of every shadow module
    for c in claims:
        scan_shadow_file(shadows_dir / f"{c['module']}.lean")

    # Generate Lean verification driver checking all Forward, Backward, Anchor types + axioms
    lines: list[str] = []
    for c in claims:
        lines.append(f"import {library}.Shadows.{c['module']}")
    lines.append("")
    lines.append("set_option autoImplicit false")
    lines.append("")

    expected_axioms: list[str] = []
    for c in claims:
        ns = f"{library}.Shadows.{c['module']}"
        k = int(c["shadows"])
        if k < 1:
            raise ValueError(f"claim {c['id']} must define at least 1 shadow")
        # Type-check exact SA-PASS Forward implications: Candidate -> Shadow_i
        for i in range(1, k + 1):
            lines.append(
                f"example : {ns}.Candidate → {ns}.Shadow{i} := {ns}.forward{i}"
            )
            expected_axioms.append(f"{ns}.forward{i}")
        # Type-check exact SA-PASS Backward implication: Shadow1 -> ... -> ShadowK -> Candidate
        shadow_chain = " → ".join(f"{ns}.Shadow{i}" for i in range(1, k + 1))
        lines.append(
            f"example : {shadow_chain} → {ns}.Candidate := {ns}.backward"
        )
        expected_axioms.append(f"{ns}.backward")
        # Type-check exact SA-PASS Anchor: Candidate
        lines.append(f"example : {ns}.Candidate := {ns}.anchor")
        expected_axioms.append(f"{ns}.anchor")

    lines.append("")
    for decl in expected_axioms:
        lines.append(f"#print axioms {decl}")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=str(root / ".lake"), delete=False
    ) as tmp:
        tmp.write("\n".join(lines) + "\n")
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(tmp_path)],
            capture_output=True,
            text=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    if proc.returncode != 0 or proc.stderr.strip():
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        print("SA-PASS FAILED: Lean shadow verification errored", file=sys.stderr)
        return 1

    results = list(AXIOM_RE.finditer(proc.stdout))
    if len(results) != len(expected_axioms):
        print(
            f"SA-PASS FAILED: expected {len(expected_axioms)} axiom entries, got {len(results)}",
            file=sys.stderr,
        )
        return 1

    if AXIOM_RE.sub("", proc.stdout).strip():
        print("SA-PASS FAILED: unexpected Lean output/warnings:", file=sys.stderr)
        print(AXIOM_RE.sub("", proc.stdout), file=sys.stderr)
        return 1

    for expected, match in zip(expected_axioms, results):
        name, raw = match.groups()
        if name != expected:
            print(f"SA-PASS FAILED: expected {expected}, got {name}", file=sys.stderr)
            return 1
        axioms = set() if raw is None or not raw.strip() else {a.strip() for a in raw.split(",")}
        disallowed = axioms - ALLOWED
        if disallowed:
            print(f"SA-PASS FAILED: {name} uses disallowed axioms {sorted(disallowed)}", file=sys.stderr)
            return 1

    total_shadows = sum(int(c["shadows"]) for c in claims)
    print(
        f"SA-PASS PASS: {len(claims)}/{len(claims)} claims (100.0%), "
        f"{total_shadows} atomic shadows, {len(expected_axioms)} verified declarations "
        f"(Forward + Backward + Anchor); only propext, Classical.choice, Quot.sound."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
