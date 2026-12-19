# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Preview old Holocron build caches. Only --apply removes files."""

import argparse
import os
import plistlib
import shutil
import stat
import subprocess  # noqa: S404
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
TOOLS = (".pytest_cache", ".ruff_cache", ".mypy_cache", "docs/.cache", "docs/site")
XCODE = ("Build", "ModuleCache.noindex", "CompilationCache.noindex", "SDKStatCaches.noindex", "Index.noindex")
ENV_FILES = {".gitignore", ".lock", "CACHEDIR.TAG", "bin", "include", "lib", "share", "pyvenv.cfg"}
CARGO_FILES = {
    ".cargo-lock",
    ".fingerprint",
    "build",
    "deps",
    "examples",
    "incremental",
    "libholocron_print.d",
    "libholocron_print.so",
    "libholocron_print.dylib",
}


def candidates(scratch):
    for name in TOOLS:
        yield ROOT / name, "tools"
    targets = [ROOT / "synthetic/renderers/rust/target"]
    for folder in dict.fromkeys(path.absolute() for path in scratch):
        if folder.is_relative_to(ROOT) or not folder.is_dir() or folder.resolve() != folder:
            continue
        if folder.name == "target":
            targets.append(folder)
        elif (folder / "info.plist").is_file():
            for name in XCODE:
                yield folder / name, "xcode"
        elif not folder.name.startswith("."):
            yield folder, "env"
    for target in targets:
        for mode in ("debug", "release"):
            yield target / mode, "rust"


def command(program, *args, check=True):
    # Use system tools even when the working directory is on PATH.
    executable = shutil.which(program, path="/usr/bin:/usr/sbin:/bin:/sbin")
    if not executable:
        raise RuntimeError(f"Cannot verify caches without {program}")
    return subprocess.run([executable, *args], capture_output=True, check=check, timeout=30)  # noqa: S603


def open_paths():
    # NUL-delimited names preserve whitespace. Never assume a failed scan means idle.
    result = command("lsof", "-nP", "-F0n", "-u", str(os.getuid()))
    paths = {os.fsdecode(v[1:]) for v in result.stdout.split(b"\0") if v.startswith(b"n/")}
    if not paths or result.stderr:
        raise RuntimeError("Cannot verify open files with lsof")
    for value in (sys.prefix, os.getenv("VIRTUAL_ENV"), os.getenv("CONDA_PREFIX"), Path.cwd()):
        if value:
            paths.add(os.path.realpath(value))
    return paths


def ignored(path):
    git = ("git", "-C", ROOT)
    rel = str(path.relative_to(ROOT))
    return (
        command(*git, "rev-parse", "--show-toplevel").stdout.rstrip() == os.fsencode(ROOT)
        and not command(*git, "ls-files", "--", rel).stdout
        and command(*git, "check-ignore", "-q", "--", rel + "/", check=False).returncode == 0
    )


def renderer_build(path):
    # A shared Cargo target can contain our crate alongside unrelated projects.
    fingerprints = path / ".fingerprint"
    if fingerprints.is_symlink() or not fingerprints.is_dir() or any(p.name not in CARGO_FILES for p in path.iterdir()):
        return False
    lock = ROOT / "synthetic/renderers/rust/Cargo.lock"
    packages = set(lock.read_text(encoding="utf-8").splitlines())
    built = {p.name.rpartition("-")[0] for p in fingerprints.iterdir()}
    return "holocron-print" in built and all(f'name = "{name}"' in packages for name in built)


def generated(path, kind):
    if kind == "env":
        config, tag = path / "pyvenv.cfg", path / "CACHEDIR.TAG"
        return (
            config.is_file()
            and not config.is_symlink()
            and tag.is_file()
            and not tag.is_symlink()
            and "\nuv = " in config.read_text()
            and tag.read_bytes().startswith(b"Signature: 8a477f597d28d172789f06886806bc55")
            and {p.name for p in path.iterdir()} <= ENV_FILES
        )
    if kind == "rust":
        return renderer_build(path)
    if kind == "xcode":
        info = path.parent / "info.plist"
        if info.is_symlink() or not info.is_file():
            return False
        try:
            project = Path(plistlib.loads(info.read_bytes())["WorkspacePath"])
        except (KeyError, TypeError, ValueError, plistlib.InvalidFileException):
            return False
        return (
            project.is_absolute()
            and project.resolve() == project
            and project.name in {"Holocron.xcodeproj", "OCRBench.xcodeproj"}
            and (project.is_relative_to(path.parent.parent) or project == ROOT / "apps/ios/Holocron.xcodeproj")
        )
    return kind == "tools"


def protected(path):
    if path.resolve(strict=True) != path or not path.is_dir():
        return True
    for parent in (path, *path.parents):
        if os.path.lexists(parent / ".keep"):
            return True
        if parent == ROOT:
            break
        if parent.name in {".git", ".venv", "checkpoints", "Models"} or os.path.lexists(parent / ".git"):
            return True
    return False


def inspect_cache(path, kind, cutoff, opened):
    scope = path.parent if kind in {"xcode", "rust"} else path
    if protected(path) or (path.is_relative_to(ROOT) and not ignored(path)) or not generated(path, kind):
        return "protected or unverified"
    if any(p == str(scope) or p.startswith(str(scope) + os.sep) for p in opened):
        return "in use"
    device = path.parent.stat().st_dev
    size = 0
    stack = [path]
    while stack:
        item = stack.pop()
        meta = item.lstat()
        if item.name in {".git", ".keep"} or meta.st_dev != device or meta.st_uid != os.getuid():
            return "protected"
        if meta.st_mtime > cutoff:
            return "recent"
        if stat.S_ISDIR(meta.st_mode):
            stack.extend(item.iterdir())
        size += meta.st_blocks * 512
    return size


def clean(args):
    if not hasattr(os, "getuid") or (args.apply and not shutil.rmtree.avoids_symlink_attacks):
        raise RuntimeError("Cache cleanup requires a POSIX system with safe directory removal")
    print("APPLY" if args.apply else "PREVIEW   No changes. Use --apply to remove eligible caches.")
    cutoff = time.time() - args.hours * 3600
    opened = open_paths()
    total = count = 0
    for path, kind in candidates(args.scratch):
        if not os.path.lexists(path):
            continue
        label = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        identity = path.lstat()
        size = inspect_cache(path, kind, cutoff, opened)
        if args.apply and isinstance(size, int):
            size = inspect_cache(path, kind, cutoff, open_paths())
            if not os.path.samestat(identity, path.lstat()):
                size = "changed"
        if isinstance(size, str):
            print(f"Skip {size:<16} {label}")
            continue
        if args.apply:
            shutil.rmtree(path)
        print(f"{size / 2**20:10.1f} MiB   {label}")
        total += size
        count += 1
    print(f"{'Removed' if args.apply else 'Eligible'} {count} paths, {total / GIB:.2f} GiB before shared blocks")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="show eligible paths only (default)")
    mode.add_argument("--apply", action="store_true", help="delete eligible build caches after rechecking")
    mode.add_argument("--check", action="store_true", help="only check free space, exit 1 below the reserve")
    parser.add_argument("--reserve-gib", type=int, default=25, help="checkout free space threshold (default 25 GiB)")
    parser.add_argument("--hours", type=int, default=24, help="minimum cache age in hours (default 24)")
    parser.add_argument(
        "--scratch",
        type=Path,
        action="append",
        default=[],
        help="include one external uv environment, Cargo target or Xcode DerivedData directory (repeatable)",
    )
    args = parser.parse_args(argv)
    if args.hours < 0 or args.reserve_gib < 1:
        parser.error("hours must be nonnegative and reserve must be positive")
    before = shutil.disk_usage(ROOT).free
    print(f"Free {before / GIB:.2f} GiB   Reserve {args.reserve_gib} GiB")
    if not args.check:
        clean(args)
    free = shutil.disk_usage(ROOT).free if args.apply else before
    if args.apply:
        print(f"Free {free / GIB:.2f} GiB   Observed change {(free - before) / GIB:+.2f} GiB")
    if free < args.reserve_gib * GIB:
        print("Low disk space. Pause large jobs until there is enough room.")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"Cleanup stopped ({error})", file=sys.stderr)
        sys.exit(2)
