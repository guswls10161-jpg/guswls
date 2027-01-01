"""Build a Windows x64, offline ZIP64 release from deployment assets only.

Run using python -m operations.build_release from the Studio directory.
The staging file is written beside the destination, never in the project.
"""

from pathlib import Path
import argparse, json, os, shutil, stat, zipfile
from config.settings import ROOT

ASSETS = ("runtime/python", "runtime/packages", "runtime/gpu_packages")
SOURCES = (
    "api",
    "config",
    "desktop",
    "diagnostics",
    "docs",
    "examples",
    "extensions",
    "intelligence",
    "licenses",
    "operations",
    "precision",
    "routing",
    "samples",
    "storage",
    "tests",
    "web",
    "workflows",
)
IGNORE = {
    "__pycache__",
    ".next",
    ".npm-cache",
    "node_modules",
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".cache",
    "local.toml",
    "direct_url.json",
    "uv_cache.json",
    "next-env.d.ts",
    "tsconfig.tsbuildinfo",
    "team_invite.txt",
    "supabase.env",
    "invite.key",
    ".env",
    "Thumbs.db",
    "desktop.ini",
    "state",
}


def ok(name):
    return (
        name not in IGNORE
        and not name.startswith(".env.")
        and not name.endswith(
            (
                ".pyc",
                ".pyo",
                ".log",
                ".tmp",
                ".sqlite",
                ".db",
                ".rdlkey",
                ".bak",
                ".partial",
            )
        )
    )


def linked(path):
    return (
        path.is_symlink()
        or getattr(path.lstat(), "st_file_attributes", 0)
        & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def files(base):
    directory = ROOT / base
    if linked(directory):
        raise ValueError(f"Unexpected link: {directory}")
    for root, dirs, names in os.walk(directory):
        folder = Path(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if ok(d)
            and not linked(folder / d)
            and not (folder == ROOT / "runtime/packages" and d == "bin")
        )
        for n in sorted(names):
            if ok(n):
                yield folder / n


def put(z, path):
    if linked(path):
        raise ValueError(f"Link not allowed: {path}")
    arc = "rdl_studio/" + path.relative_to(ROOT).as_posix()
    info = zipfile.ZipInfo.from_file(path, arc, strict_timestamps=False)
    if arc in z.NameToInfo:
        raise ValueError("Duplicate path " + arc)
    with (
        path.open("rb") as src,
        z.open(info, "w", force_zip64=info.file_size >= 2**31 - 1) as out,
    ):
        shutil.copyfileobj(src, out, 4 << 20)


def build_assets(dest):
    with zipfile.ZipFile(dest, "x", allowZip64=True) as z:
        for name in json.loads(
            (ROOT / "operations/qwen_files.json").read_text("utf-8")
        ):
            put(z, ROOT / "models/Qwen3-8B" / name)
        put(z, ROOT / "runtime/cloudflared.exe")
        for base in ASSETS:
            print(base, flush=True)
            for path in files(base):
                put(z, path)
        print("Assets", len(z.filelist), flush=True)


def finish(stage, dest):
    with zipfile.ZipFile(stage, "a", allowZip64=True) as z:
        for base in SOURCES:
            for path in files(base):
                put(z, path)
        for name in (
            "README.md",
            "requirements.txt",
            "run_all.py",
            "routing_worker.py",
            ".gitignore",
        ):
            put(z, ROOT / name)
        for name in (
            "start",
            "share",
            "stop",
            "stop_sharing",
            "check_status",
            "verify_install",
            "reload",
            "enable_autostart",
            "disable_autostart",
            "run_tests",
        ):
            put(z, ROOT / (name + ".cmd"))
    with zipfile.ZipFile(stage) as z:
        required = (
            "start.cmd",
            "share.cmd",
            "web/out/index.html",
            "runtime/python/python.exe",
            "runtime/cloudflared.exe",
            "config/studio.toml",
            "routing/native/router.dll",
            "precision/gateway.py",
            "precision/primary/search.py",
            "precision/primary/intervene.py",
            "precision/kernel/narrow.py",
            "precision/kernel/motif.py",
            "precision/kernel/recovery_worker.py",
            "intelligence/recovery.py",
            "precision/kernel/worker.py",
            "precision/kernel/cut_rules.json",
            "precision/kernel/bounds/routing/exchange.dll",
            "precision/kernel/bounds/arcs/arc14_dbbf1557972c.dll",
        )
        for path in required:
            z.getinfo("rdl_studio/" + path)
        if any(any(not ok(s) for s in f.split("/")) for f in z.namelist()):
            raise ValueError("Release includes unexpected private files")
        forbidden = {"routing_result.json", "public_assignments.json", "public_proofs.json",
                     "baseline_results.json", "plan_0.json", "target.json"}
        if any(Path(n).name in forbidden for n in z.namelist()):
            raise ValueError("Unexpected historical solver inputs in portable release")
        print("Checking CRC", len(z.filelist), flush=True)
        bad = z.testzip()
        if bad:
            raise ValueError("CRC error " + bad)
    if dest.exists():
        raise FileExistsError(dest)
    stage.rename(dest)
    print("Checked", dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=ROOT.parent / "rdl_studio.zip")
    parser.add_argument("--phase", choices=["assets", "finish", "both"], default="both")
    args = parser.parse_args()
    stage = args.dest.with_suffix(".partial")
    if args.dest.exists():
        raise FileExistsError(args.dest)
    if args.phase != "finish":
        build_assets(stage)
    if args.phase != "assets":
        finish(stage, args.dest)
