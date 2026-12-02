"""Try the build variants on this machine and keep the fastest correct one.

Run from the project root, on the machine that will judge (the Orin):

    uv run --offline python submissions/pan-jia-cheng/tune_orin.py [--forward] [--write]

Each variant (compiler, extra flags, optional NEON tricks, sample
interleaving, thread pinning, thread count) is compiled into a temporary
folder, checked against check.npz with judge.py's comparison and scored with
judge.py's free inference; variants that fail, crash or hang are dropped.
Pinning and the thread count are switched per run (PCSNN_NOPIN,
PCSNN_THREADS) and go into build.conf as the matching compile-time defaults.
Runs are timed the way judge.py sees them: right before each run the
reference free inference scores the previous result, as the judge does
between its runs (on the Orin NumPy's BLAS threads can still be busy then).
A quick round with 3 runs per variant picks the 6 best, which then get 11
runs each. The winner goes to build.conf, which build.sh reads; delete
build.conf to go back to the defaults. build.conf is only written on
aarch64, because the knobs select different code elsewhere; --write writes
it anyway. Only the default backward-pass gradient is tuned; --forward also
tries the step-by-step eligibility (PCSNN_BACKWARD=0). judge.py never runs
this file.
"""
import itertools
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import judge  # noqa: E402

INPUTS = ROOT / "artifacts" / "contest" / "inputs.npz"
CHECK = ROOT / "artifacts" / "contest" / "check.npz"
BASE_FLAGS = ["-O3", "-std=gnu11", "-pthread", "-ffinite-math-only", "-fno-signed-zeros"]
LIMIT = 120  # seconds for one check or run; a variant that takes longer has hung


def build(cc, extra, out):
    arch = "-mcpu=native" if platform.machine() in ("aarch64", "arm64") else "-march=native"
    cmd = [cc, *BASE_FLAGS, *extra.split(), arch, "-o", str(out), str(HERE / "main.c"), "-lm"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


def timed_runs(binary, env, runs, inputs, scratch):
    """Wall times like judge.py: score the previous result, then time one run.

    Returns (times, (correct, total, problems)), or None after printing why
    if a run crashed, hung or left an unreadable result."""
    result = scratch / "result.npz"
    times = []
    try:
        for _ in range(runs):
            if result.exists():
                judge.score_result(inputs, judge.load(result))
            start = time.perf_counter()
            subprocess.run([str(binary), "run", str(INPUTS), str(result)], env=env, check=True, timeout=LIMIT)
            times.append(time.perf_counter() - start)
        return times, judge.score_result(inputs, judge.load(result))
    except Exception as error:  # the variant is dropped; the next one starts clean
        result.unlink(missing_ok=True)
        print(f"      RUN FAILED: {error}", flush=True)
        return None


def main():
    forward = "--forward" in sys.argv[1:]
    write_anyway = "--write" in sys.argv[1:]
    arm = platform.machine() in ("aarch64", "arm64")
    compilers = [cc for cc in ("gcc", "clang") if shutil.which(cc)]
    flag_sets = ["", "-funroll-loops"]
    tricks = ["", "-DPCSNN_RECIP=1"] + (["-DPCSNN_NEON_BITS=1", "-DPCSNN_RECIP=1 -DPCSNN_NEON_BITS=1"] if arm else [])
    interleave = [2, 1]
    modes = [1, 0] if forward else [1]
    ncpu = len(os.sched_getaffinity(0))
    threads = sorted({t for t in (ncpu, ncpu - 1) if t >= 1}, reverse=True)
    pinning = [1, 0]
    expected_check = judge.load(CHECK)
    inputs = judge.load(INPUTS)
    total = len(inputs["y_val"])
    print(f"compilers {compilers}, threads {threads}, pinning {pinning}, backward {modes}")
    candidates = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n, (cc, flags, trick, il, bw) in enumerate(itertools.product(compilers, flag_sets, tricks, interleave, modes)):
            extra = " ".join(x for x in (flags, trick, f"-DPCSNN_INTERLEAVE={il}", f"-DPCSNN_BACKWARD={bw}") if x)
            binary = tmp / f"pcsnn{n}"
            # built with pinning on, so that PCSNN_NOPIN=1 turns it off for a run
            if not build(cc, extra + " -DPCSNN_PIN=1", binary):
                print(f"{cc:5s} {extra:60s} build failed")
                continue
            out = tmp / "check_out.npz"
            out.unlink(missing_ok=True)
            try:
                ok = subprocess.run([str(binary), "check", str(CHECK), str(out)], timeout=LIMIT).returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
            problems = judge.check_answers(expected_check, judge.load(out)) if ok else ["check crashed or hung"]
            if problems:
                print(f"{cc:5s} {extra:60s} CHECK FAILED: {problems[0]}")
                continue
            for nt, pin in itertools.product(threads, pinning):
                env = {**os.environ, "PCSNN_THREADS": str(nt), "PCSNN_NOPIN": str(1 - pin)}
                label = f"{extra} -DPCSNN_PIN={pin} -DPCSNN_MAX_THREADS={nt}"
                print(f"{cc:5s} {label:85s}", end="", flush=True)
                measured = timed_runs(binary, env, 3, inputs, tmp)
                if measured is None:
                    continue
                times, (correct, _, problems) = measured
                status = "ok" if not problems else "FAIL " + problems[0]
                print(f" median {statistics.median(times) * 1e3:7.1f} ms  val {correct}/{total}  {status}", flush=True)
                if not problems:
                    candidates.append((statistics.median(times), cc, label, binary, env))
        if not candidates:
            sys.exit("no variant passed; build.conf left unchanged")
        candidates.sort(key=lambda c: c[0])
        print("\nfinal round, 11 runs each:")
        final = []
        for _, cc, label, binary, env in candidates[:6]:
            print(f"{cc:5s} {label:85s}", end="", flush=True)
            measured = timed_runs(binary, env, 11, inputs, tmp)
            if measured is None:
                continue
            times, (correct, _, problems) = measured
            print(f" median {statistics.median(times) * 1e3:7.1f} ms  val {correct}/{total}"
                  + ("" if not problems else "  FAIL " + problems[0]), flush=True)
            if not problems:
                final.append((statistics.median(times), cc, label, correct))
    if not final:
        sys.exit("no variant passed the final round; build.conf left unchanged")
    final.sort()
    median, cc, label, correct = final[0]
    print(f"\nfastest: {cc} {label}: {median * 1e3:.1f} ms, val {correct}/{total}")
    if not arm and not write_anyway:
        print("not on aarch64, so build.conf was not written (the knobs select different code on the Orin); "
              "--write writes it anyway")
        return
    (HERE / "build.conf").write_text(
        "# written by tune_orin.py on " + platform.node() + "; read by build.sh\n"
        f'CC="{cc}"\nEXTRA="{label}"\n')
    print(f"wrote {HERE / 'build.conf'}; now run: uv run --offline python judge.py submissions/{HERE.name} --runs 3")


if __name__ == "__main__":
    main()
