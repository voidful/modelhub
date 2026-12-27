#!/usr/bin/env python3
"""Identify and verify checkpoint files locally without importing PyTorch."""

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_models(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    revision = document["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not document["models"]:
        raise ValueError("Expected a Git revision and at least one model")
    models = []
    keys = set()
    for item in document["models"]:
        model_id = item["id"]
        relative = f"albert_chinese_small/{model_id}/model.pt"
        if not re.fullmatch(r"[a-z0-9_]+", model_id) or item["path"] != relative:
            raise ValueError(f"Unexpected path for {model_id}")
        if type(item["bytes"]) is not int or item["bytes"] < 1:
            raise ValueError(f"Invalid file length for {model_id}")
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError(f"Invalid SHA-256 for {model_id}")
        for key in (model_id, item["alias"], item["sha256"]):
            if key in keys:
                raise ValueError(f"Duplicate model identifier or checksum: {key}")
            keys.add(key)
        url = f"https://raw.githubusercontent.com/voidful/modelhub/{revision}/{relative}"
        models.append(dict(item, url=url))
    return models


def fingerprint(path):
    """Hash raw bytes in chunks. No deserialization or network access."""
    if not path.is_file():
        raise ValueError(f"{path}: missing file. Run 'list' for download URLs.")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if size == 0 and chunk.startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"{path}: Git LFS pointer. Fetch the actual checkpoint.")
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def identify(path, models, *, expected=None):
    size, sha = fingerprint(path)
    for item in models:
        if item["sha256"] == sha and item["bytes"] == size:
            return item
    if expected is not None:
        label = f"{path}: {expected['id']}"
        if size != expected["bytes"]:
            raise ValueError(f"{label} size mismatch: expected {expected['bytes']} bytes, got {size}")
        raise ValueError(
            f"{label} SHA-256 mismatch ({size} bytes).\n"
            f"Expected {expected['sha256']}\n"
            f"Actual   {sha}"
        )
    raise ValueError(f"{path}: unknown file ({size} bytes, SHA-256 {sha})")


def verify(path, expected, models):
    found = identify(path, models, expected=expected)
    if found["id"] != expected["id"]:
        raise ValueError(f"{path}: expected {expected['id']}, found {found['id']}")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    listing = commands.add_parser("list", help="Show task, language and pinned download links")
    listing.add_argument("--task", choices=["qa", "gen", "clas", "tag"])
    listing.add_argument("--language", choices=["zh", "en"])
    identify_cmd = commands.add_parser("identify", help="Recognize a renamed checkpoint by content")
    identify_cmd.add_argument("file", type=Path)
    check = commands.add_parser("verify", help="Verify one ID or alias [FILE], or all checked-out models")
    check.add_argument("model", nargs="?", help="Directory ID or TFkit alias")
    check.add_argument("file", type=Path, nargs="?", help="Optional downloaded file")
    check.add_argument("--all", action="store_true", help="Verify every catalog entry in the checkout")
    for p in commands.choices.values():
        p.add_argument("--json", action="store_true", help="Print matching catalog entries as a JSON array")
    args = parser.parse_args()
    try:
        models = load_models(ROOT / "models.json")
        if args.action == "list":
            matches = [m for m in models if (not args.task or m["task"] == args.task)
                       and (not args.language or m["language"] == args.language)]
            if not matches:
                parser.error("No matching models. Run 'list' without filters.")
        elif args.action == "identify":
            matches = [identify(args.file, models)]
        else:
            if args.all == bool(args.model):
                parser.error("Provide a model ID or --all")
            matches = [m for m in models if args.all or args.model in (m["id"], m["alias"])]
            if not matches:
                parser.error(f"Unknown model {args.model!r}. Run 'list' to see model IDs.")
            errors = []
            for item in matches:
                try:
                    verify(args.file or ROOT / item["path"], item, models)
                except (OSError, ValueError) as exc:
                    errors.append(str(exc))
            if errors:
                parser.error("\n".join(errors))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(matches, indent=2))
    else:
        for m in matches:
            if args.action == "list":
                print(f"{m['id']}  {m['language']}  {m['task']}  {m['alias']}  {m['bytes']:,} bytes")
                print(f"  {m['path']}\n  SHA-256 {m['sha256']}\n  {m['url']}")
            else:
                print(f"OK  {m['id']}  {m['bytes']:,} bytes  {m['sha256']}")


if __name__ == "__main__":
    main()
