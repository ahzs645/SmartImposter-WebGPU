#!/usr/bin/env python3
"""Compose maintained SmartImposter sources from a pinned upstream and owned inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ["harness", "export", "sitepack", "tools", "pgmaps"]
METADATA_PATHS = {".gitignore", ".gitmodules", "README.md"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_text(value):
    return json.dumps(value, indent=2) + "\n"


def object_id(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value),
            f"Expected a full Git SHA-1 object ID: {value!r}")


def relative_path(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_./-]+", value),
            f"Unsupported path: {value!r}")
    path = PurePosixPath(value)
    require(not path.is_absolute() and ".." not in path.parts and ".git" not in path.parts
            and str(path) == value, f"Unsafe path: {value}")
    return value


def input_file(name):
    path = ROOT / relative_path(name)
    require(path.is_file() and not path.is_symlink(), f"Missing/nonregular input: {name}")
    require(path.resolve().is_relative_to(ROOT), f"Input escaped integration directory: {name}")
    return path


def run(argv, cwd=None, extra_env=None, stdin=None, allow_lazy_fetch=False):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1",
                "GIT_NO_LAZY_FETCH": "0" if allow_lazy_fetch else "1", "LC_ALL": "C"})
    env.update(extra_env or {})
    result = subprocess.run(argv, cwd=cwd, env=env, input=stdin, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {argv!r}\n"
                           f"{result.stdout}{result.stderr}")
    return result.stdout


def git(repo, *args, **kwargs):
    return run(["git", "-c", "core.hooksPath=/dev/null", "-c", "submodule.recurse=false",
                "-C", str(repo), *args], **kwargs)


def read_lock():
    lock = json.loads(input_file("upstream.lock.json").read_text())
    require(lock["schemaVersion"] == 2, "Unsupported lock schema")
    for field in ("revision", "tree"):
        object_id(lock["upstream"][field])
    object_id(lock["composition"]["expectedTree"])
    require(re.fullmatch(r"[0-9a-f]{64}", lock["composition"]["inputsSha256"]),
            "Expected a SHA-256 input fingerprint")
    require(lock["materialization"]["directories"] == SOURCE_DIRS,
            "Unexpected materialization scope")
    for item in lock["submodules"]:
        relative_path(item["path"])
        object_id(item["revision"])
    require(len({item["path"] for item in lock["submodules"]}) == len(lock["submodules"]),
            "Duplicate submodule path")
    identity = lock["composition"]["commitIdentity"]
    require(all(isinstance(identity[key], str) and identity[key] for key in ("name", "email", "timestamp")),
            "A deterministic composition identity is required")
    return lock


def patch_paths(path):
    # Parse only: no patch is applied until an isolated checkout has been created.
    records = run(["git", "apply", "--numstat", "-z", str(path)], cwd=ROOT).split("\0")
    paths = []
    for record in filter(None, records):
        fields = record.split("\t", 2)
        require(len(fields) == 3 and fields[2], "Unsupported rename/copy patch record")
        target = relative_path(fields[2])
        require(target.startswith("harness/") or target in METADATA_PATHS,
                f"Patch exceeds the renderer/metadata allowlist: {target}")
        paths.append(target)
    require(paths and len(set(paths)) == len(paths), "Empty or duplicate paths within one patch")
    return paths


def current_inputs(lock):
    """Read current owned inputs; preserve historical provenance without treating it as a pin."""
    current = json.loads(json.dumps(lock))
    patch_names = []
    for patch in current["patches"]:
        name = relative_path(patch["file"])
        require(name.startswith("patches/") and name.endswith(".patch"), "Patch must live in patches/")
        require(patch.get("purpose") and patch.get("removeWhen"),
                f"Patch needs purpose and removal criteria: {name}")
        path = input_file(name)
        patch["sha256"] = digest(path)
        patch["paths"] = patch_paths(path)
        patch_names.append(name)
    require(len(set(patch_names)) == len(patch_names), "Duplicate patch in ordered series")
    present_patches = {p.relative_to(ROOT).as_posix() for p in (ROOT / "patches").rglob("*.patch")}
    require(set(patch_names) == present_patches, "Unlisted or missing patch file")
    old_overlay = {item["target"]: item for item in lock["overlay"]}
    require(len(old_overlay) == len(lock["overlay"]), "Duplicate overlay target")
    overlay = []
    for path in sorted((ROOT / "overlay").rglob("*")):
        require(not path.is_symlink(), f"Overlay symlink is not allowed: {path}")
        if not path.is_file():
            continue
        target = relative_path(path.relative_to(ROOT / "overlay").as_posix())
        require(target.startswith("pgmaps/") or target in ("package.json", "package-lock.json"),
                f"Overlay exceeds the integration allowlist: {target}")
        source = input_file("overlay/" + target)
        data = source.read_bytes()
        item = {"file": "overlay/" + target, "target": target,
                "mode": "100755" if source.stat().st_mode & 0o111 else "100644",
                "sha256": hashlib.sha256(data).hexdigest(),
                "blob": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()}
        if old_overlay.get(target, {}).get("bootstrapSourceUrl"):
            item["bootstrapSourceUrl"] = old_overlay[target]["bootstrapSourceUrl"]
        overlay.append(item)
    require(overlay, "The integration overlay is empty")
    current["overlay"] = overlay
    modified = {path for patch in current["patches"] for path in patch["paths"]}
    require(not modified.intersection(item["target"] for item in overlay),
            "A path cannot be owned by both an overlay and a patch")
    for notice in current["licenses"]:
        notice["sha256"] = digest(input_file(notice["file"]))
    return current


def fingerprint(lock):
    """Hash operational inputs, excluding result IDs and historical documentation."""
    payload = {
        "fingerprintVersion": 1, "upstream": lock["upstream"], "submodules": lock["submodules"],
        "patches": [{key: patch[key] for key in ("file", "sha256", "paths")} for patch in lock["patches"]],
        "overlay": [{key: item[key] for key in ("file", "target", "mode", "sha256", "blob")}
                    for item in lock["overlay"]],
        "licenses": [{key: item[key] for key in ("file", "sha256")} for item in lock["licenses"]],
        "materialization": lock["materialization"],
        "commitIdentity": lock["composition"]["commitIdentity"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_inputs(lock):
    current = current_inputs(lock)
    for section, description in (("patches", "Patch"), ("overlay", "Overlay"), ("licenses", "License")):
        require(current[section] == lock[section],
                f"{description} inputs differ from upstream.lock.json; run refresh --write after reviewing the edits")
    actual = fingerprint(current)
    require(actual == lock["composition"]["inputsSha256"],
            "Input fingerprint is stale; run refresh --write after reviewing the edits")
    return actual


def check_gitlinks(repo, revision, lock):
    found = {}
    for entry in filter(None, git(repo, "ls-tree", "-r", "-z", revision).split("\0")):
        meta, path = entry.split("\t", 1)
        mode, kind, sha = meta.split()
        if mode == "160000":
            found[path] = sha
    expected = {item["path"]: item["revision"] for item in lock["submodules"]}
    require(found == expected, f"Submodule pin mismatch: {found!r}")


def check_materialized_tree(repo, revision, lock):
    checked, omitted = [], []
    for entry in filter(None, git(repo, "ls-tree", "-r", "-z", revision).split("\0")):
        meta, path = entry.split("\t", 1)
        mode, kind, object_sha = meta.split()
        if kind != "blob":
            continue
        selected = "/" not in path or any(path.startswith(p + "/") for p in SOURCE_DIRS)
        if not selected:
            omitted.append(path)
            continue
        local = repo / path
        require(local.is_file() and not local.is_symlink(), f"Required source file is missing: {path}")
        data = local.read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        require(actual == object_sha, f"Materialized source bytes differ: {path}")
        require(bool(local.stat().st_mode & 0o111) == (mode == "100755"),
                f"Materialized executable mode differs: {path}")
        checked.append({"path": path, "blob": object_sha, "sha256": hashlib.sha256(data).hexdigest()})
    return {"mode": "sparse", "directories": SOURCE_DIRS, "rootFilesIncluded": True,
            "verifiedFileCount": len(checked), "omittedFileCount": len(omitted),
            "omittedPaths": omitted}, checked


def prepare_output(out_value, source_value):
    argument = Path(out_value).expanduser()
    require(not argument.exists() and not argument.is_symlink(),
            f"Output already exists; left unchanged: {argument}")
    out = argument.resolve()
    source = Path(source_value).expanduser().resolve() if source_value else None
    if source:
        require(source.is_dir(), f"Source clone not found: {source}")
        require(not out.is_relative_to(source) and not source.is_relative_to(out),
                "Output must be outside the source clone")
    require(shutil.which("git"), "Git is required")
    return out, source


def assemble(lock, out, source):
    upstream = lock["upstream"]
    if source:
        require(git(source, "rev-parse", upstream["revision"] + "^{tree}").strip() == upstream["tree"],
                "Source clone lacks the pinned upstream tree")
    out.parent.mkdir(parents=True, exist_ok=True)
    command = ["git", "-c", "core.hooksPath=/dev/null", "clone", "--quiet", "--no-checkout",
               "--no-recurse-submodules", "--no-hardlinks"]
    if not source:
        command.append("--filter=blob:none")
    run(command + [str(source) if source else upstream["repository"], str(out)])
    git(out, "sparse-checkout", "init", "--cone", "--sparse-index", allow_lazy_fetch=not source)
    git(out, "sparse-checkout", "set", *SOURCE_DIRS, allow_lazy_fetch=not source)
    git(out, "checkout", "--quiet", "--detach", upstream["revision"], allow_lazy_fetch=not source)
    require(git(out, "rev-parse", "HEAD^{tree}").strip() == upstream["tree"], "Upstream tree mismatch")
    check_gitlinks(out, "HEAD", lock)
    check_materialized_tree(out, "HEAD", lock)
    for patch in lock["patches"]:
        path = str(input_file(patch["file"]))
        git(out, "apply", "--check", "--index", path)
        git(out, "apply", "--index", path)
    for item in lock["overlay"]:
        target = out / item["target"]
        require(not target.exists() and not target.is_symlink(), f"Overlay target already exists: {target}")
        require(target.resolve().is_relative_to(out), "Overlay destination escaped output")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(input_file(item["file"]), target)
        target.chmod(0o755 if item["mode"] == "100755" else 0o644)
        require(digest(target) == item["sha256"], f"Copied overlay hash mismatch: {target}")
    git(out, "add", "--", *[item["target"] for item in lock["overlay"]])
    allowlist = sorted({p for patch in lock["patches"] for p in patch["paths"]}
                       | {item["target"] for item in lock["overlay"]})
    changed = sorted(filter(None, git(out, "diff", "--cached", "--name-only", "HEAD").splitlines()))
    require(changed == allowlist, "Composed changes do not match the complete path allowlist")
    # Missing objects are allowed only in unchanged excluded subtrees. All selected bytes are checked.
    tree = git(out, "write-tree", "--missing-ok").strip()
    check_gitlinks(out, tree, lock)
    materialization, checked = check_materialized_tree(out, tree, lock)
    checked_changed = [item for item in checked if item["path"] in allowlist]
    deleted = set(git(out, "diff", "--cached", "--name-only", "--diff-filter=D", "HEAD").splitlines())
    require({item["path"] for item in checked_changed} | deleted == set(allowlist),
            "Some changed source paths were not byte-checked")
    return tree, materialization, checked_changed


def composition_commit(repo, lock, tree):
    identity = lock["composition"]["commitIdentity"]
    env = {f"GIT_{role}_{field}": identity[key]
           for role in ("AUTHOR", "COMMITTER")
           for field, key in (("NAME", "name"), ("EMAIL", "email"), ("DATE", "timestamp"))}
    message = ("Compose pinned SmartImposter PGMaps sources\n\n"
               f"Upstream: {lock['upstream']['revision']}\n"
               f"Inputs-SHA256: {lock['composition']['inputsSha256']}\nSource-tree: {tree}\n")
    commit = git(repo, "-c", "commit.gpgSign=false", "commit-tree", tree,
                 "-p", lock["upstream"]["revision"], extra_env=env, stdin=message).strip()
    git(repo, "checkout", "--quiet", "--detach", commit)
    require(not git(repo, "status", "--porcelain"), "Composed checkout is not clean")
    return commit


def provenance(lock):
    return {
        "schemaVersion": 2,
        "purpose": "Current source provenance. Bootstrap URLs describe historical origins; current input hashes define maintained content.",
        "upstream": lock["upstream"], "bootstrapProvenance": lock.get("bootstrapProvenance"),
        "consumerReference": lock.get("consumerReference"), "submodules": lock["submodules"],
        "composition": lock["composition"], "patches": lock["patches"], "overlay": lock["overlay"],
        "licenses": lock["licenses"], "materialization": lock["materialization"],
    }


def atomic_write(path, content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix="." + path.name + ".",
                                         encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def refresh(args):
    old = read_lock()
    current = current_inputs(old)
    current["composition"]["inputsSha256"] = fingerprint(current)
    # This command owns and removes only its newly created temporary directory.
    with tempfile.TemporaryDirectory(prefix="smartimposter-refresh-") as temporary:
        out, source = prepare_output(Path(temporary) / "source", args.source)
        tree, scope, checked = assemble(current, out, source)
    current["composition"]["expectedTree"] = tree
    document = provenance(current)
    if args.write:
        atomic_write(ROOT / "source-provenance.json", json_text(document))
        atomic_write(ROOT / "upstream.lock.json", json_text(current))
    else:
        require(current == old, "Source lock is stale; review edits and run refresh --write")
        require((ROOT / "source-provenance.json").is_file()
                and json.loads((ROOT / "source-provenance.json").read_text()) == document,
                "Source provenance is stale; run refresh --write")
    print(json_text({"status": "refreshed" if args.write else "current",
                     "inputsSha256": current["composition"]["inputsSha256"], "expectedTree": tree,
                     "verifiedSourceFiles": scope["verifiedFileCount"], "verifiedChangedFiles": len(checked)}), end="")


def compose(args):
    lock = read_lock()
    inputs_sha = verify_inputs(lock)  # Fail stale inputs before creating an output directory.
    out, source = prepare_output(args.out, args.source)
    receipt = out.with_name(out.name + ".receipt.json")
    require(not receipt.exists() and not receipt.is_symlink(), f"Receipt already exists: {receipt}")
    if args.test:
        require(shutil.which("node") and shutil.which("npm"), "--test requires Node and npm")
    tree, scope, changed = assemble(lock, out, source)
    require(tree == lock["composition"]["expectedTree"], f"Current source-tree check failed: {tree}")
    commit = composition_commit(out, lock, tree)
    scene_tests = {"executed": False}
    if args.test:
        command = ["npm", "run", "test:pgmaps"]
        output = run(command, cwd=out, extra_env={"npm_config_cache": str(out / ".git" / "npm-cache")})
        scene_tests = {"executed": True, "command": command, "exitCode": 0, "output": output}
        require(not git(out, "status", "--porcelain"), "Scene tests modified tracked source")
    result = {
        "status": "verified-source-composition", "output": str(out), "inputsSha256": inputs_sha,
        "compositionCommit": commit, "compositionTree": tree,
        "upstream": lock["upstream"], "submodules": lock["submodules"],
        "bootstrapProvenance": lock.get("bootstrapProvenance"),
        "lockSha256": digest(input_file("upstream.lock.json")),
        "composeScriptSha256": digest(Path(__file__)), "materialization": scope,
        "sourceVerification": {"materializedFilesChecked": scope["verifiedFileCount"],
                               "changedFilesChecked": len(changed), "omittedFiles": scope["omittedFileCount"],
                               "unchangedSubtrees": "Preserved by pinned upstream Git tree identity"},
        "verifiedChangedFiles": changed, "sceneTests": scene_tests,
        "rustWasmBuildExecuted": False, "gpuValidationExecuted": False, "receipt": str(receipt),
    }
    with receipt.open("x") as stream:
        stream.write(json_text(result))
    print(json_text({key: result[key] for key in ("status", "inputsSha256", "compositionCommit", "compositionTree", "receipt")}), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    composer = commands.add_parser("compose", help="Assemble the checked-in source manifest")
    composer.add_argument("--source", help="Read-only local source clone for offline composition")
    composer.add_argument("--out", required=True, help="New output directory; existing paths are refused")
    composer.add_argument("--test", action="store_true", help="Run existing Node scene tests after composition")
    refresher = commands.add_parser("refresh", help="Reconstruct and update or verify the current source manifest")
    refresher.add_argument("--source", help="Read-only local source clone for offline reconstruction")
    mode = refresher.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    commands.add_parser("verify-inputs", help="Check current input hashes locally without checkout or network")
    args = parser.parse_args()
    try:
        if args.command == "compose":
            compose(args)
        elif args.command == "refresh":
            refresh(args)
        else:
            lock = read_lock()
            actual = verify_inputs(lock)
            print(json_text({"status": "verified-inputs", "inputsSha256": actual,
                             "expectedTree": lock["composition"]["expectedTree"], "upstream": lock["upstream"]}), end="")
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        print(f"Composition failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
