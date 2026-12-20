"""Move recordings and trained models between machines through a private git repo.

    python sync.py                     # fetch what the other machine added, send what is new here
    python sync.py -m "run1: 3 laps"   # same, with a note on what was added
    python sync.py --status            # list what is in data/ and whether it is in step

data/ is a separate, private repository (the main repo ignores it):

    data/<run>/log.npz    recordings from `drive.py --record data/<run>`
    data/calib/           logs and summary.json from calibrate.py
    data/models/          trained weights going back to the machine that drives

The first run clones it. Pushing needs GitHub access to the private repo:
run `gh auth login` once, then `gh auth setup-git`.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = os.environ.get("MUSTANG_DATA_REPO", "https://github.com/jiacheng-fu/mustang-data.git")
DATA = Path(__file__).parent / "data"
LIMIT_MB = 90  # GitHub rejects files of 100 MB and over


def git(*args, check=True, cwd=DATA):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode:
        msg = (r.stderr or r.stdout).strip()
        if "Authentication" in msg or "could not read Username" in msg or "403" in msg or "not found" in msg.lower():
            msg += "\n\nNo access to the data repo. Run `gh auth login`, then `gh auth setup-git`, and try again."
        sys.exit(f"git {' '.join(args)} failed:\n{msg}")
    return r.stdout.strip()


def ensure_repo():
    """Make data/ a clone of the data repo, keeping any files already in it."""
    if (DATA / ".git").exists():
        return
    DATA.mkdir(exist_ok=True)
    git("init", "-q", "-b", "main")
    git("remote", "add", "origin", REPO)
    git("fetch", "-q", "origin")
    if git("branch", "-r"):  # remote has commits: adopt them, local files stay as untracked
        git("reset", "-q", "origin/main")
        missing = git("ls-files", "-d").splitlines()  # in the repo, not on this machine
        if missing:
            git("checkout", "-q", "--", *missing)
        git("branch", "-q", "--set-upstream-to=origin/main", check=False)
    print(f"data/ is now linked to {REPO}")


def identity():
    """Commit identity flags for a machine where git has none configured."""
    if git("config", "user.email", check=False):
        return []
    return ["-c", "user.name=mustang-data", "-c", "user.email=mustang-data@users.noreply.github.com"]


def too_big():
    files = [p for p in DATA.rglob("*") if p.is_file() and ".git" not in p.parts]
    return [(p, p.stat().st_size / 1e6) for p in files if p.stat().st_size / 1e6 > LIMIT_MB]


def bad_names():
    """Names macOS allows and Windows does not, which would break the other machine's checkout."""
    files = [p.relative_to(DATA) for p in DATA.rglob("*") if ".git" not in p.parts]
    return [p for p in files if any(c in p.name for c in '<>:"|?*\\') or p.name.endswith((" ", "."))]


def status():
    git("fetch", "-q", "origin")
    changed = git("status", "--porcelain")
    behind = git("rev-list", "--count", "HEAD..origin/main", check=False) or "0"
    ahead = git("rev-list", "--count", "origin/main..HEAD", check=False) or "0"
    for p in sorted(DATA.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            print(f"  {p.relative_to(DATA).as_posix():40s} {p.stat().st_size / 1e6:8.2f} MB")
    print(f"not yet sent: {len(changed.splitlines())} changed files, {ahead} commits; "
          f"not yet fetched: {behind} commits")


def sync(message):
    big = too_big()
    if big:
        sys.exit("Too large for GitHub, move or split these first:\n"
                 + "\n".join(f"  {p} ({mb:.0f} MB)" for p, mb in big))
    bad = bad_names()
    if bad:
        sys.exit("Rename these first; Windows cannot store names containing < > : \" | ? * or ending in a dot or space:\n"
                 + "\n".join(f"  {p}" for p in bad))
    git("add", "-A")
    if git("status", "--porcelain"):
        git(*identity(), "commit", "-q", "-m", message)
        print("committed: " + message)
    if git("branch", "-r"):
        git(*identity(), "pull", "-q", "--rebase", "origin", "main")
    git("push", "-q", "-u", "origin", "main")
    print("data/ is in step with " + REPO)
    print("latest: " + git("log", "-1", "--format=%h %s (%cr)"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-m", "--message", default="sync")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    ensure_repo()
    status() if args.status else sync(args.message)
