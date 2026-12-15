"""Reject publishing from branches, version-mismatched tags or commits outside main."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError as exc:
        raise SystemExit("check_release.py requires Python 3.11+ or the 'tomli' package") from exc


def check(ref: str) -> None:
    if not isinstance(ref, str) or not re.fullmatch(r"refs/tags/v\d+\.\d+\.\d+", ref):
        raise ValueError("publishing requires a vX.Y.Z tag matching pyproject.toml")
    with Path("pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    if ref != f"refs/tags/v{version}":
        raise ValueError("publishing requires a vX.Y.Z tag matching pyproject.toml")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tag = subprocess.check_output(["git", "rev-parse", f"{ref}^{{commit}}"], text=True).strip()
    if head != tag:
        raise ValueError("checkout does not match the release tag")
    subprocess.run(["git", "merge-base", "--is-ancestor", head, "origin/main"], check=True)
    print(f"Validated release {version} at {head}")


if __name__ == "__main__":
    check(os.environ.get("GITHUB_REF", ""))
