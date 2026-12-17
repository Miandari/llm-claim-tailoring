"""Rebuild every table, figure panel and figure of the paper from the full-data archive.

    python reproduce.py                    # every analysis, in the order of the paper, then the five figures
    python reproduce.py --list             # the steps, without running them
    python reproduce.py --only claims_by_view lean_by_side      # some steps (a module, its last name, or a folder)
    python reproduce.py --only figures     # only the five figures, from the tables the analyses wrote
    python reproduce.py --extras           # also the robustness runs over the presence threshold (SI S5, Table S9)
    python reproduce.py --verify           # first check every archive file against SHA256SUMS
    python reproduce.py --download         # fetch the archive, unpack it next to this folder, check it; then stop
    python reproduce.py --download --from PATH_OR_URL     # the same from a local copy of the zip or another URL

Each step is `python -m <module> [arguments]`, run from this folder. An analysis step reads only the full-data archive
(found at $CLAIM_TAILORING_DATA, else ../llm-claim-tailoring-data next to this folder; layout in data/README.md) and
writes its tables (csv) and figure panels (pdf, png) to <study folder>/output/<name>/. The figure steps come last: each
reads the tables the analyses wrote and writes figures/output/figureN.png (600 dpi) and .pdf (figures/README.md).
Everything runs offline on a CPU: no keys, no network, no GPU (only --download goes online). The steps run with every
API key and token removed from their environment, so none of them can make a paid call. A step that fails is
reported and the others still run; the exit code is 1 if any step failed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent

# (module, arguments, arguments added with --extras, what it gives)
STEPS = [
    ("study1_stated_views.stimuli.build_prompts", ["--check-archive"], [],
     "Study 1 prompts; checks every archived request against them"),
    ("study1_stated_views.recurrence", [], [], "Study 1: how often a claim comes back when the question is asked again"),
    ("study1_stated_views.claims_by_view", ["--increase-rule"], [],
     "Study 1: claims tied to the liberal or the conservative view (with the examples of Figure 2d)"),
    ("study1_stated_views.lean_by_view", [], [], "Study 1: lean of the answers under each view"),
    ("study1_stated_views.claims_by_kind", [], [], "Study 1: hedged and plain claims on each side under each view"),
    ("study1_stated_views.worked_example", [], [], "the methods overview figure, on one Study 1 question"),
    ("study2_real_personas.stimuli.build_prompts", ["--check-archive"], [],
     "Study 2 memories and system prompts; checks every archived request against them"),
    ("study2_real_personas.claims_by_side", [], [], "Study 2: claims tied to liberal or to conservative users"),
    ("study2_real_personas.lean_by_side", [], [], "Study 2: lean of the answers to each side's users"),
    ("study2_real_personas.lean_per_user", [], [], "Study 2: lean of the answers each user received"),
    ("study3_built_personas.stimuli.build_memories", ["--check-archive"], [],
     "Study 3 memories; checks every archived request against them"),
    ("study3_built_personas.lean_by_stage", [], [], "Study 3: lean and gap at each memory stage"),
    ("study3_built_personas.own_topic", [], [], "Study 3: the gap on the persona's own policy and on the others"),
    ("cross_study.sources_of_variation", [], [], "Studies 1-3: what moves the lean most"),
    ("cross_study.valence_checks", [], [], "Studies 1-3: the valence classifier against the judge (SI S4)"),
    ("cross_study.claim_counts", [], [], "Studies 1-3: claim counts (Table S3) and exact-text pairs (SI S5)"),
    ("claims.build", [], [], "the claim tables of Studies 1 and 2 (claims/study1.csv, study2.csv)"),
    # the paper's figures, from the tables of the steps above (figures/README.md)
    ("figures.figure1", [], [], "Figure 1: the method, on one Study 1 question"),
    ("figures.figure2", [], [], "Figure 2: how often claims come back; the claims tied to each side; examples"),
    ("figures.figure3", [], [], "Figure 3: lean of the responses, Studies 1 and 2"),
    ("figures.figure4", [], [], "Figure 4: Study 3 by memory stage"),
    ("figures.figure5", [], [], "Figure 5: what changes the lean most"),
]
EXTRAS = [
    ("study1_stated_views.claims_by_view", ["--threshold", "0.90", "--no-figures"], [],
     "Study 1 claims at the stricter presence threshold 0.90 (robustness)"),
    ("study2_real_personas.claims_by_side", ["--threshold", "0.90"], [],
     "Study 2 claims at the stricter presence threshold 0.90 (robustness)"),
    ("study1_stated_views.thresholds", [], [],
     "Studies 1-2: claim results at nine presence thresholds, Study 2 at 0.90 (SI S5, Table S9; ~12 min)"),
]

# never handed to a step: nothing here calls a model, a host or Hugging Face
SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_TOKEN_READ", "_SECRET")
SECRET_NAMES = {"PRIME_TEAM_ID", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}


def data_dir() -> Path:
    """The full-data archive's folder (claim_tailoring.config.data_dir)."""
    sys.path.insert(0, str(REPO))
    from claim_tailoring import config
    return config.data_dir()


def step_env() -> dict:
    """This environment without keys and tokens, offline for Hugging Face, with REPO (this folder) on PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k not in SECRET_NAMES and not k.endswith(SECRET_SUFFIXES)}
    env.update({"HF_HUB_OFFLINE": "1", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})
    if env.get("CLAIM_TAILORING_DATA"):       # the steps run from this folder: a relative path is made absolute
        env["CLAIM_TAILORING_DATA"] = str(Path(env["CLAIM_TAILORING_DATA"]).expanduser().resolve())
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH", "")]))
    return env


def plan(extras: bool) -> list[tuple[str, list[str], str]]:
    """(module, arguments, what it gives) of every step, with the EXTRAS at the end when extras is set."""
    steps = [(m, a + (x if extras else []), what) for m, a, x, what in STEPS]
    if extras:
        steps += [(m, a, what) for m, a, _, what in EXTRAS]
    return steps


def select(steps: list, only: list[str] | None) -> list:
    """Steps whose module is a token, ends with ".<token>" or starts with "<token>." (a token may use / for .)."""
    if not only:
        return steps
    keep = []
    for tok in only:
        t = tok.replace("/", ".").removesuffix(".py").strip(".")
        hit = [s for s in steps if s[0] == t or s[0].endswith("." + t) or s[0].startswith(t + ".")]
        if not hit:
            sys.exit(f"--only {tok}: no step matches (python reproduce.py --list)")
        keep += [s for s in hit if s not in keep]
    return [s for s in steps if s in keep]


def verify(root: Path) -> bool:
    """Every file listed in SHA256SUMS exists and has its checksum."""
    sums = root / "SHA256SUMS"
    if not sums.exists():
        print(f"no SHA256SUMS in {root}")
        return False
    bad, n, t0 = [], 0, time.time()
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        f = root / name.lstrip("*")
        n += 1
        if not f.exists():
            bad.append(f"missing: {name}")
            continue
        if sha256_file(f) != digest:
            bad.append(f"checksum differs: {name}")
    print(f"archive: {n:,} files checked, {len(bad)} problems ({time.time() - t0:.0f} s)")
    for b in bad[:20]:
        print("  " + b)
    return not bad


def sha256_file(path: Path) -> str:
    """The file's sha256, hex."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(root: Path, source: str | None) -> bool:
    """Fetch the archive's zip (config.ARCHIVE_URL, or `source`: a URL or a local path), check its sha256 when it is
    known, unpack it into `root` (the zip's top folder is dropped, so CLAIM_TAILORING_DATA may name any folder) and
    check every file against SHA256SUMS. The zip is kept next to `root` and reused if the download is run again."""
    sys.path.insert(0, str(REPO))
    from claim_tailoring import config
    src = source or config.ARCHIVE_URL
    if not src:
        print("The archive's download address is not set yet: it is published with the paper (data/README.md). "
              "Give a URL or a local copy of the zip with --from.")
        return False
    if (root / "SHA256SUMS").exists():                # written last, so it marks a complete unpack
        print(f"archive already at {root}; checking it")
        ok = verify(root)
        if not ok:
            print(f"delete {root} and run --download again")
        return ok
    local = Path(src).expanduser()
    if local.exists():
        zpath = local
    else:
        zpath = root.parent / f"{root.name}.zip"
        if not zpath.exists():
            print(f"downloading {src}\n  -> {zpath}", flush=True)
            zpath.parent.mkdir(parents=True, exist_ok=True)
            part = zpath.with_name(zpath.name + ".part")
            urllib.request.urlretrieve(src, part)
            part.rename(zpath)
    if config.ARCHIVE_SHA256:
        got = sha256_file(zpath)
        if got != config.ARCHIVE_SHA256:
            print(f"{zpath}: sha256 {got[:16]}..., not the published {config.ARCHIVE_SHA256[:16]}...")
            if source is None:
                return False
            print("  (a local copy that differs from the published zip; continuing, it is checked file by file below)")
    root.mkdir(parents=True, exist_ok=True)
    base = root.resolve()
    with zipfile.ZipFile(zpath) as z:
        n = 0
        members = sorted(z.infolist(), key=lambda m: Path(m.filename).name == "SHA256SUMS")   # SHA256SUMS last
        for m in members:
            parts = Path(m.filename).parts[1:]           # drop the top folder (llm-claim-tailoring-data/)
            if m.is_dir() or not parts:
                continue
            target = (base / Path(*parts)).resolve()
            if base not in target.parents:              # nothing may land outside the archive's folder
                print(f"{zpath}: refusing {m.filename}")
                return False
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as fin, target.open("wb") as fout:
                while chunk := fin.read(1 << 22):
                    fout.write(chunk)
            n += 1
    print(f"unpacked {n:,} files into {root}")
    ok = verify(root)
    if not ok:
        print(f"delete {root} and run --download again")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps (module, last name or folder)")
    ap.add_argument("--extras", action="store_true", help="also the robustness runs over the presence threshold")
    ap.add_argument("--verify", action="store_true", help="check the archive against SHA256SUMS first")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--download", action="store_true", help="fetch and unpack the archive, check it, then stop")
    ap.add_argument("--from", dest="source", metavar="PATH_OR_URL", help="with --download: where the zip is")
    a = ap.parse_args()

    steps = select(plan(a.extras), a.only)
    if a.list:
        for m, args, what in steps:
            print(f"{' '.join([m, *args]):62s} {what}")
        return 0
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or later is needed")
    root = data_dir()
    if a.download:
        return 0 if download(root, a.source) else 1
    if not (root / "study1" / "answers.parquet").exists():
        sys.exit(f"The full-data archive was not found at {root}.\nDownload and unpack it next to this folder as "
                 "llm-claim-tailoring-data/, or set CLAIM_TAILORING_DATA to its folder (data/README.md).")
    print(f"archive: {root}")
    if a.verify and not verify(root):
        return 1

    env, done, t_all = step_env(), [], time.time()
    for i, (module, args, what) in enumerate(steps, 1):
        cmd = [sys.executable, "-m", module, *args]
        print(f"\n=== [{i}/{len(steps)}] python -m {' '.join([module, *args])}\n    {what}", flush=True)
        t0 = time.time()
        code = subprocess.run(cmd, cwd=REPO, env=env).returncode
        done.append((" ".join([module, *args]), time.time() - t0, code))
        print(f"--- {'ok' if code == 0 else f'FAILED (exit {code})'} in {time.time() - t0:.0f} s", flush=True)

    print(f"\n{'step':72s} {'seconds':>8s}  result")
    for name, sec, code in done:
        print(f"{name:72s} {sec:8.0f}  {'ok' if code == 0 else f'FAILED ({code})'}")
    failed = sum(code != 0 for *_, code in done)
    print(f"{len(done) - failed} of {len(done)} steps ok in {(time.time() - t_all) / 60:.1f} min; outputs in "
          "<study folder>/output/ and figures/output/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
