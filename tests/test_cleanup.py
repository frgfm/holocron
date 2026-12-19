import plistlib
import shutil
from types import SimpleNamespace

import pytest

from scripts import cleanup

pytestmark = pytest.mark.skipif(not shutil.rmtree.avoids_symlink_attacks, reason="requires safe directory removal")


def write(path, data="test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    return path


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    monkeypatch.setattr(cleanup, "ROOT", root)
    monkeypatch.setattr(cleanup, "open_paths", set)
    cleanup.command("git", "init", "-q", root)
    write(root / ".gitignore", ".pytest_cache/\n.ruff_cache/\ndocs/site/\ntarget/\n")
    write(root / "synthetic/renderers/rust/Cargo.lock", '[[package]]\nname = "holocron-print"\n')
    return root


def test_preview_age_and_apply(checkout, tmp_path, capsys):
    cache = write(checkout / ".pytest_cache/cache")
    rust = write(checkout / "synthetic/renderers/rust/target/debug/.fingerprint/holocron-print-test/cache")
    tracked = write(checkout / ".ruff_cache/tracked")
    cleanup.command("git", "-C", checkout, "add", "-f", ".ruff_cache/tracked")
    protected = [
        tracked,
        write(checkout / "docs/site/sub/.keep"),
        write(checkout / "docs/.cache/unignored"),
        write(checkout / ".venv/pyvenv.cfg"),
        write(checkout / "checkpoints/ocr/net.pth"),
        write(checkout / "apps/shared/Models/ocr.json"),
        write(tmp_path / "other/data"),
    ]
    (cache.parent / "link").symlink_to(protected[-1])
    (checkout / ".mypy_cache").symlink_to(protected[-1].parent)
    args = ["--hours", "0", "--reserve-gib", "1"]
    cleanup.main([])
    assert "Eligible 0 paths" in capsys.readouterr().out
    cleanup.main(args)
    assert "Eligible 2 paths" in capsys.readouterr().out
    assert cache.exists()
    assert rust.exists()
    cleanup.main([*args, "--apply"])
    assert not cache.parent.exists()
    assert not rust.exists()
    assert all(p.is_file() for p in protected)
    cleanup.main([*args, "--apply"])
    assert "Removed 0 paths" in capsys.readouterr().out


def test_shared_rust_target_is_preserved(checkout):
    target = checkout.parent / "target"
    ours = write(target / "release/.fingerprint/holocron-print-abc/lib")
    other = write(target / "release/.fingerprint/unrelated-abc/lib")
    binary = write(target / "debug/other-program")
    write(target / "debug/.fingerprint/holocron-print-def/lib")
    cleanup.main(["--apply", "--hours", "0", "--scratch", str(target)])
    assert all(path.exists() for path in (ours, other, binary))


def test_unverified_or_nested_cache_is_preserved(checkout, monkeypatch):
    nested = write(checkout / ".pytest_cache/repo/.git/config")
    cache = write(checkout / ".ruff_cache/data")
    monkeypatch.setattr(cleanup, "open_paths", lambda: {str(cache)})
    cleanup.main(["--apply", "--hours", "0"])
    assert nested.is_file()
    assert cache.is_file()


def test_external_caches_are_opt_in(checkout, tmp_path, monkeypatch):
    env = tmp_path / "test env"
    write(env / "pyvenv.cfg", "home = /usr/bin\nuv = 1\n")
    (env / "include").mkdir()
    write(env / "CACHEDIR.TAG", "Signature: 8a477f597d28d172789f06886806bc55")
    build = tmp_path / "derived"
    cache = write(build / "Build/cache")
    logs = write(build / "Logs/results")
    (build / "info.plist").write_bytes(plistlib.dumps({"WorkspacePath": str(checkout / "apps/ios/Holocron.xcodeproj")}))
    args = ["--hours", "0", "--apply"]
    cleanup.main(args)
    assert env.exists()
    assert cache.exists()
    args.extend(["--scratch", str(env), "--scratch", str(build)])
    # A file opens after the preview. Neither cache may be deleted.
    busy = {str(env), str(logs)}
    states = iter([set(), busy, busy])
    monkeypatch.setattr(cleanup, "open_paths", lambda: next(states))
    cleanup.main(args)
    assert env.exists()
    assert cache.exists()
    monkeypatch.setattr(cleanup, "open_paths", set)
    note = write(env / "notes")
    cleanup.main(args)
    assert note.is_file()
    assert logs.is_file()
    assert not cache.exists()
    note.unlink()
    cleanup.main(args)
    assert not env.exists()


def test_reserve_never_cleans(checkout, monkeypatch):
    cache = write(checkout / ".pytest_cache/data")
    monkeypatch.setattr(cleanup.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * cleanup.GIB))
    assert cleanup.main(["--check"]) == 1
    assert cleanup.main(["--check", "--reserve-gib", "24"]) == 0
    with pytest.raises(SystemExit):
        cleanup.main(["--check", "--apply"])
    with pytest.raises(SystemExit):
        cleanup.main(["--app"])
    assert cache.exists()
