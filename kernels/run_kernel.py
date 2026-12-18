#!/usr/bin/env python
"""push -> poll -> pull for a Kaggle kernel directory. Copied from ../induction_head_under_precision/kernels/run_kernel.py (itself from Grokking_research); only KAGGLE changed.

Poll with backoff; on failure pull the log and print the traceback rather than
re-pushing blindly (§10.3). Usage: run_kernel.py kernels/k00_smoke [results/k00]
"""
import json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

SLOT_POLL = 600           # s between retries when both GPU sessions are busy
SLOT_WAIT_MAX = 9 * 3600  # give up waiting for a slot after this long
UNKNOWN_MAX = 20          # consecutive unrecognised statuses before bailing
PULL_LIMIT = "3h"         # s21: per `kernels output` attempt, so a hang becomes a retry (slowest pull seen ≈ 1.5 h)

REPO = Path(__file__).resolve().parents[1]
# ONN_paper (DECISIONS #13, #32): token names that may push live in untracked kernels/accounts.json
# ({"allowed": [...], "cpu_only": [...]}); absent file -> every push is refused.
_ACC = Path(__file__).with_name("accounts.json")
_acc = json.loads(_ACC.read_text()) if _ACC.exists() else {}
ALLOWED = set(_acc.get("allowed", []))
CPU_ONLY = set(_acc.get("cpu_only", []))
KAGGLE = shutil.which("kaggle") or str(Path.home() / ".local/bin/kaggle")  # ONN_paper: CLI is not in .venv


def git_sha():
    """Exact commit the pushed code came from, '-dirty' if the tree is not clean.

    Kaggle has no git and no access to our env, so the SHA has to be BAKED INTO the
    script at push time -- `os.environ.get("KERNEL_GIT_SHA")` is always unset there and
    silently stamps "unknown". Reproducibility decree: a result whose code version is
    unknown is not usable.
    """
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    sha = r.stdout.strip() or "unknown"
    # Paper 1 change: only tracked code counts (untracked results/ would otherwise always mark it dirty)
    d = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no", "--", "*.py"],
                       capture_output=True, text=True).stdout.strip()
    return sha + ("-dirty" if d else "")


def kernel_id(meta, owner=None):
    """`<owner>/<slug>`, with the owner overridable by $KAGGLE_OWNER.

    A Kaggle kernel id is owner-scoped, so running the same kernel from a second account
    means rewriting the owner half of the id in five metadata files by hand -- which is
    how a push lands on the wrong account or gets rejected mid-launch. The SLUG never
    changes, which matters: a kernel's title must slugify to its slug or Kaggle answers
    409 Conflict.
    """
    slug = meta["id"].split("/", 1)[1]
    return f"{owner or meta['id'].split('/', 1)[0]}/{slug}"


def authenticated_user():
    """Whoever the CLI would push as right now, or None if that cannot be determined. Asks the CLI's
    own interpreter: the kaggle package is not installed in .venv or the system Python."""
    code = ("from kaggle.api.kaggle_api_extended import KaggleApi; a = KaggleApi(); a.authenticate(); "
            "print(a.config_values.get('username') or '')")
    try:
        py = Path(KAGGLE).read_text().splitlines()[0].lstrip("#!").strip()
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=120)
        lines = r.stdout.strip().splitlines()
        return lines[-1] if r.returncode == 0 and lines and lines[-1] else None
    except (OSError, UnicodeDecodeError, IndexError, subprocess.SubprocessError) as e:
        print(f"  WARNING: could not determine the authenticated Kaggle user ({e})")
        return None


def check_account(token_path, owner, user, meta):
    """Refuse a push unless the token is an allowed account, its user is known and owns the id,
    and a CPU-only account is not asked for a GPU."""
    name = Path(token_path or "").name.removesuffix("_token")
    if name not in ALLOWED:
        sys.exit(f"refusing to push: token '{name}' is not an allowed ONN_paper account ({sorted(ALLOWED)})")
    if not user:
        sys.exit("refusing to push: the authenticated Kaggle user could not be determined")
    if user != owner:
        sys.exit(f"refusing to push: kernel owner '{owner}' but the token authenticates as '{user}'.\n"
                 f"  run as that account:  KAGGLE_OWNER={user} {' '.join(sys.argv)}")
    if name in CPU_ONLY and meta.get("enable_gpu"):
        sys.exit(f"refusing to push: '{name}' has no GPU but the kernel asks for one")


def bad_outputs(outdir):
    """Truncated or empty .json / .pt files anywhere under outdir (the client skips existing files,
    so they must be deleted to be fetched again)."""
    bad = []
    for f in Path(outdir).rglob("*"):
        if f.suffix not in (".json", ".pt") or not f.is_file():
            continue
        try:
            if f.stat().st_size == 0:
                raise ValueError("empty")
            if f.suffix == ".json":
                json.loads(f.read_text())
            else:
                import torch
                torch.load(f, map_location="cpu")
        except Exception:
            bad.append(f)
    return bad


def stale_code(kdir):
    """True if the code embedded at build time differs from the code in the tree now."""
    b = Path(kdir) / "build.json"
    if not b.exists():
        return False
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_kernel import collect, code_hash
    build = json.loads(b.read_text())
    return code_hash(collect(build["exp"])[0]) != build["code_sha256"]


def staged_copy(kdir, sha, owner=None):
    """Copy the kernel dir to a temp dir with the placeholders and the id substituted.

    Pushing a temp copy keeps the tracked source clean -- the placeholder stays in git,
    the real SHA only ever exists in what Kaggle receives and in what it saves.
    """
    tmp = Path(tempfile.mkdtemp(prefix="kernel_push_"))
    dst = tmp / kdir.name
    shutil.copytree(kdir, dst)
    mpath = dst / "kernel-metadata.json"
    meta = json.loads(mpath.read_text())
    if owner:
        meta["id"] = kernel_id(meta, owner)
        mpath.write_text(json.dumps(meta, indent=2) + "\n")
    code = dst / meta["code_file"]
    src = code.read_text()
    if "__GIT_SHA__" not in src:
        print(f"  WARNING: {code.name} has no __GIT_SHA__ placeholder -- "
              f"results will not carry a code version")
    # __KAGGLE_OWNER__ is optional: a kernel that stamps it records WHICH ACCOUNT ran it,
    # which the reproducibility decree needs once results come from more than one.
    for ph, val in (("__GIT_SHA__", sha), ("__KAGGLE_OWNER__", meta["id"].split("/")[0])):
        src = src.replace(ph, val)
    code.write_text(src)
    return dst


def sh(*args, limit=None):
    # limit: coreutils `timeout` duration (rc 124 when hit). s21: a download hung 19 h on a dead socket holding the pull lock.
    r = subprocess.run((["timeout", limit] if limit else []) + [KAGGLE, *args], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def main(kdir, outdir=None, attach=False):
    kdir = Path(kdir)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    owner = os.environ.get("KAGGLE_OWNER") or None
    slug = kernel_id(meta, owner)
    outdir = Path(outdir or f"results/{kdir.name}")
    outdir.mkdir(parents=True, exist_ok=True)

    if attach:
        print(f"attach {slug} (no push)")
    else:
        sha = git_sha()
        if stale_code(kdir):
            sys.exit(f"refusing to push: {kdir} embeds code that differs from the tree; rebuild it with make_kernel.py")
        # Pushing as the wrong account is the failure this guard exists for: the id is
        # owner-scoped, so a mismatch is either a rejected push or a kernel written to an
        # account whose quota and results nobody is tracking.
        me = authenticated_user()
        check_account(os.environ.get("KAGGLE_API_TOKEN"), slug.split("/")[0], me, meta)
        print(f"push {slug}  @ {sha}  as {me}")
        if sha.endswith("-dirty"):
            print("  WARNING: tree is dirty; the stamped SHA does not fully identify "
                  "the code that ran. Commit before launching a real run.")
        # Kaggle allows only 2 concurrent batch GPU sessions. A push that hits the cap
        # returns rc 0 with the refusal in the BODY -- it silently does not start. Wait
        # for a slot instead of pretending we launched.
        waited_slot = 0
        while True:
            rc, o = sh("kernels", "push", "-p", str(staged_copy(kdir, sha, owner)))
            print(o)
            if rc != 0:
                sys.exit(f"push failed: {o}")
            if "session count" not in o.lower() and "maximum batch" not in o.lower():
                break
            if waited_slot >= SLOT_WAIT_MAX:
                sys.exit(f"no GPU slot after {waited_slot//3600}h -- giving up")
            print(f"  GPU slots full; retrying in {SLOT_POLL//60} min "
                  f"(waited {waited_slot//60} min). Not touching the running kernels.")
            time.sleep(SLOT_POLL)
            waited_slot += SLOT_POLL

    delay, waited, unknown = 15, 0, 0
    while True:
        time.sleep(delay)
        waited += delay
        rc, o = sh("kernels", "status", slug, limit="10m")  # s28: one status call hung 5.5 h on a dead socket
        # Only the status token counts: a CLI traceback (e.g. "...ConnectionError") contains "error"
        # and killed 6 launchers of RUNNING kernels in one day (session 7). No token -> unrecognised, retry.
        m = re.search(r"KernelWorkerStatus\.(\w+)", o)
        status = m.group(1).lower() if m else ""
        print(f"[{waited//60}m{waited%60:02d}s] {o.splitlines()[0] if o else '?'}")
        if "complete" in status:
            break
        # A status the poller does not recognise -- "cannot access", 404, a transient
        # SSL failure -- used to spin here forever at a 120 s cap. Tolerate a run of
        # them (Kaggle takes a moment to register a new kernel) then bail loudly.
        if not any(w in status for w in ("running", "queued", "complete",
                                         "error", "cancel")):
            unknown += 1
            if unknown > UNKNOWN_MAX:
                sys.exit(f"status unrecognised {unknown}x, last: {o}")
            continue
        unknown = 0
        if "error" in status or "cancel" in status:
            print("--- run failed; pulling log ---")
            sh("kernels", "output", slug, "-p", str(outdir), limit=PULL_LIMIT)
            for log in outdir.glob("*.log"):
                print(log.read_text()[-4000:])
            sys.exit(1)
        delay = int(min(delay * 1.5, 120))

    pull(slug, outdir)


def pull(slug, outdir, tries=6):
    """Download kernel output, and refuse to report success on a broken download.

    The Kaggle CLI can print `Connection broken: IncompleteRead(...)`, return rc 0 and
    leave a 0-byte .npz on disk. This treats rc != 0, a connection error in the output, or
    any zero-byte artifact as a truncated pull, deletes the zero-byte files (the client
    skips files that already exist, so they would otherwise never be re-fetched) and
    retries. Kaggle's client does not resume, so each retry is whole-file.
    s21: large outputs (FRESH ≈ 100+ files) break once per attempt but gain files each time
    (the client skips files on disk), so give up only after `tries` attempts in a row with no
    new file; truncated .pt files are repull.sh's job (it torch.loads every one).
    """
    outdir = Path(outdir)
    import fcntl  # s14: one download at a time across all launchers (parallel pulls preceded the rtw89 Wi-Fi crashes)
    (REPO / "results").mkdir(exist_ok=True)
    lock = open(REPO / "results/.kaggle_pull.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    nfiles = lambda: sum(1 for f in outdir.rglob("*") if f.is_file())
    attempt = stale = 0
    while stale < tries:
        attempt += 1
        n0 = nfiles()
        rc, o = sh("kernels", "output", slug, "-p", str(outdir), limit=PULL_LIMIT)
        print(o)
        # ONN_paper: results are .json/.pt (possibly under results/); an empty or truncated one is a broken pull.
        empty = bad_outputs(outdir)
        for f in empty:
            f.unlink()
        broken = ("connection broken" in o.lower() or "incompleteread" in o.lower()
                  or rc != 0 or bool(empty))
        good = [f for f in outdir.rglob("*") if f.suffix in (".json", ".pt")]
        if not broken:
            print(f"pulled -> {outdir}  ({len(good)} valid .json/.pt)")
            return good
        stale = 0 if nfiles() > n0 else stale + 1
        print(f"  TRUNCATED PULL (attempt {attempt}, {stale}/{tries} without a new file): rc={rc}, "
              f"{len(empty)} broken file(s) removed, {len(good)} complete so far. "
              f"Retrying.")
        time.sleep(min(15 * (stale + 1), 90))
    sys.exit(f"pull failed after {attempt} attempts ({tries} without a new file): {slug} -> {outdir}. "
             f"{len(list(outdir.rglob('*.json')))} .json on disk; DO NOT treat this as a "
             f"complete result set. The kernel itself is COMPLETE -- re-pull, do not "
             f"re-push.")


if __name__ == "__main__":
    a = sys.argv[1:]
    attach = "--attach" in a
    a = [x for x in a if x != "--attach"]
    main(*a, attach=attach)
