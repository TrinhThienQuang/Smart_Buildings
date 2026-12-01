"""Build a Kaggle source input from an immutable, committed Git snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


RUNTIME_PATHS = (
    "smart_buildings", "configs/local_cv_splits.yaml", "pyproject.toml",
    "README.md", "LICENSE", "NOTICE",
)
DEFAULT_REVISION = "56de23fcbaa20c066c1687a8954694f1ddead1b7"


def build_bundle(repo: Path, revision: str, output: Path) -> dict:
    """Archive committed runtime files, then add a source/file-hash manifest."""
    repo, output = Path(repo).resolve(), Path(output).resolve()
    commit = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()
    if output.exists():
        raise FileExistsError(f"Choose a new bundle path; already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "archive", "--format=zip", "--prefix=smart-buildings-source/",
         "--output=" + str(output), commit, "--", *RUNTIME_PATHS],
        cwd=repo, check=True,
    )
    with zipfile.ZipFile(output, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        files = {
            info.filename.removeprefix("smart-buildings-source/"):
            hashlib.sha256(archive.read(info)).hexdigest()
            for info in archive.infolist() if not info.is_dir()
        }
        required = {"smart_buildings/evaluate.py", "pyproject.toml", "README.md",
                    "LICENSE", "NOTICE", "configs/local_cv_splits.yaml"}
        if not required.issubset(files):
            raise ValueError(f"Missing runtime files: {sorted(required - files.keys())}")
        manifest = {
            "bundle_type": "smart-buildings-source", "schema_version": 1,
            "source_commit": commit, "files": files,
        }
        archive.writestr(
            "smart-buildings-source/source_manifest.json",
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{digest}  {output.name}\n", encoding="utf-8"
    )
    return {"path": str(output), "source_commit": commit,
            "file_count": len(files), "bytes": output.stat().st_size, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = args.output or repo / "artifacts/kaggle" / (
        "smart-buildings-source-" + args.revision[:7] + ".zip"
    )
    print(json.dumps(build_bundle(repo, args.revision, output), indent=2))


if __name__ == "__main__":
    main()
