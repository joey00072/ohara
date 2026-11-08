#!/usr/bin/env python3
"""S4a -> evals + S5a -> S5b orchestration with stop rules (runs locally; cluster via kubectl, shell only)."""
import json, statistics, subprocess, sys, time

O = "/data/users/shubham/ohara-ar"
ABF = "--set model.overrides.long_rope_theta=1e6"
DECODER = range(14, 28)


def L(cmd, timeout=600):
    r = subprocess.run(["kubectl", "--kubeconfig", f"{__import__('os').environ['HOME']}/.kube/voltagepark-ord1-gb300.yaml",
                        "exec", "-n", "slurm", "login-1", "-c", "sshd", "--", "su", "-", "shubham", "-c", cmd],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    return r.stdout


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def wait_done(run, final):
    while True:
        out = L(f"test -f {O}/runs/{run}/DONE && test -f {O}/runs/{run}/ckpt/{final}/.metadata && "
                f"grep -q '\"kind\": \"full\"' {O}/runs/{run}/ckpt/{final}/trainer.json && echo READY; "
                f"pgrep -f 'supervise.py --run-dir {O}/runs/{run} ' >/dev/null && echo SUP; test -f {O}/runs/{run}/STOP && echo STOPPED")
        if "READY" in out:
            return True
        if "STOPPED" in out or "SUP" not in out:
            log(f"{run}: supervisor gone or STOP without DONE: {out.strip()}")
            return False
        time.sleep(60)


def free_nodes(run):
    L(f"J=$(squeue -h -u shubham -n {run} -o %i); [ -n \"$J\" ] && scancel $J; for i in $(seq 1 60); do squeue -h -u shubham -n {run} | grep -q . || break; sleep 5; done")


def start(run):
    log(f"start {run}: " + L(f"cd {O}/runs/{run}; echo \"[$(date -u '+%F %T')] coord: auto-start {run} (S5 orchestrator)\" >> supervise.log; "
                             f"export ABF='{ABF}'; bash start.sh 2>&1 | tail -3"))


def stop(run, why):
    log(f"STOP {run}: {why}")
    L(f"R={O}/runs/{run}; echo \"[$(date -u '+%F %T')] coord: STOP rule: {why}\" >> $R/supervise.log; touch $R/STOP; "
      f"kill $(cat $R/supervise.pid) 2>/dev/null; for j in $(squeue -h -u shubham -n {run} -o %i) $(squeue -h -u shubham -n {run}-hfpush -o %i); do scancel $j; done; "
      f"sleep 20; squeue -h -u shubham -n {run} -o '%i %T'")


def watch(run, total):
    """Stop rules: decoder moe_max_load > 3 for 20+ steps; loss > 2.0; grad norm > 10x median."""
    reported, bad_since = set(), None
    while True:
        out = L(f"tail -n 400 {O}/runs/{run}/metrics.jsonl 2>/dev/null; test -f {O}/runs/{run}/DONE && echo DONE_MARK")
        rows = []
        for line in out.splitlines():
            if line.startswith("{") and '"loss"' in line and '"grad_norm"' in line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        rows = sorted({r["step"]: r for r in rows}.values(), key=lambda r: r["step"])
        for r in rows:
            s = r["step"]
            dec = max(r.get(f"moe_max_load/L{i}", 0) for i in DECODER)
            enc = max(r.get(f"moe_max_load/L{i}", 0) for i in range(14))
            if s <= 30 and s not in reported:
                reported.add(s)
                log(f"{run} step {s}: loss {r['loss']:.4f} gnorm {r['grad_norm']:.3f} lr x{r['lr']:.4f} "
                    f"tok/s/gpu {r.get('perf/tokens_per_s_per_gpu', 0):.0f} moe enc {enc:.2f} dec {dec:.2f}")
            if s < 10:
                continue
            if r["loss"] > 2.0:
                stop(run, f"loss {r['loss']:.3f} > 2.0 at step {s}")
                return False
            norms = [x["grad_norm"] for x in rows if x["step"] < s]
            if len(norms) >= 4 and r["grad_norm"] > 10 * statistics.median(norms):
                stop(run, f"grad norm {r['grad_norm']:.3f} > 10x median {statistics.median(norms):.3f} at step {s}")
                return False
            if dec > 3:
                bad_since = s if bad_since is None else bad_since
                if s - bad_since >= 20:
                    stop(run, f"decoder moe_max_load {dec:.2f} > 3 since step {bad_since} (step {s})")
                    return False
            else:
                bad_since = None
        if "DONE_MARK" in out:
            log(f"{run} DONE; last: " + (json.dumps({k: rows[-1][k] for k in ("step", "loss", "grad_norm", "lr")}) if rows else "?"))
            return True
        time.sleep(60)



GO = f"{O}/runs/sft/GO"
S4A_BENCH = None


def go(target, why):
    log(f"GO -> {target}: {why}")
    log(L(f"echo {target} > {GO}; cat {GO}; ls -la {GO}"))


def bench_of(path):
    out = L(f"grep -o '\"macro/preferred\": [0-9.]*' {path}/tasks/bench__base.json 2>/dev/null | head -1")
    try:
        return float(out.split(":")[1])
    except (IndexError, ValueError):
        return None


log("S5 orchestrator v5: S5b running; GO=s5b at DONE, gate as a report on worker-17")
if not watch("s5b", 238):
    go("s4a", "S5b hit a stop rule")
    sys.exit(5)
if not wait_done("s5b", "step_00000238"):
    go("s4a", "S5b ended without DONE")
    sys.exit(6)
go("s5b", "S5b DONE with a complete final full checkpoint (coordinator: GO not gated on the eval)")
free_nodes("s5b")
log("pause S4a suite on worker-17: " + L("for j in $(squeue -h -u shubham -n base-s4a-full -o %i); do scancel $j; done; sleep 40; squeue -h -w worker-17"))
gate_job = L(f"sbatch --parsable -w worker-17 {O}/plan_v2/s5/gate.sbatch {O}/runs/s5b/ckpt/step_00000238").strip()
log(f"gate eval job {gate_job}")
while L(f"squeue -h -j {gate_job}").strip():
    time.sleep(60)
def niah(path):
    """{length: (exact-match accuracy, mean token accuracy, n)} of niah_single from samples.jsonl."""
    rows = {}
    for line in L(f"cat {path}/long_context/samples.jsonl 2>/dev/null", timeout=900).splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("task") == "niah_single" and "correct" in r:
            rows.setdefault(int(r["length"]), []).append(r)
    return {n: (sum(bool(r["correct"]) for r in rs) / len(rs), sum(float(r.get("token_accuracy", 0)) for r in rs) / len(rs),
                len(rs)) for n, rs in rows.items()}


E5, E4 = f"{O}/evals/s5b/step_00000238", f"{O}/evals/s4a/step_00001589"
n5, n4 = niah(E5), niah(E4)
b5, b4 = bench_of(E5), bench_of(E4)
log(f"gate NIAH single (EM, token acc, n) s5b: {n5}")
log(f"gate NIAH single (EM, token acc, n) s4a: {n4}")
log(f"gate 7-task bench s5b {b5} s4a {b4}")
reasons, ok = [], True
try:
    em = lambda d, n: d[n][0]  # noqa: E731
    ta = lambda d, n: d[n][1]  # noqa: E731
    c1a = em(n5, 65536) >= em(n4, 65536) and em(n5, 131072) >= em(n4, 131072)
    m5 = sum(em(n5, n) for n in (32768, 65536, 131072)) / 3
    m4 = sum(em(n4, n) for n in (32768, 65536, 131072)) / 3
    c1b = m5 > m4
    t5 = (ta(n5, 65536) + ta(n5, 131072)) / 2
    t4 = (ta(n4, 65536) + ta(n4, 131072)) / 2
    c1c = t5 > t4
    c2 = em(n5, 4096) >= em(n4, 4096) - 0.05
    c3 = b5 is not None and b4 is not None and (b4 - b5) * 100 <= 1.0
    reasons = [f"EM64k/128k s5b {em(n5, 65536):.3f}/{em(n5, 131072):.3f} vs s4a {em(n4, 65536):.3f}/{em(n4, 131072):.3f}: {c1a}",
               f"mean EM 32-128k {m5:.3f} vs {m4:.3f}: {c1b}", f"mean token acc 64k/128k {t5:.3f} vs {t4:.3f}: {c1c}",
               f"EM4k {em(n5, 4096):.3f} >= {em(n4, 4096):.3f} - 0.05: {c2}",
               f"7-task {b5} vs {b4} (drop {(b4 - b5) * 100 if b5 is not None and b4 is not None else 'n/a'} <= 1): {c3}"]
    ok = c1a and c1b and c1c and c2 and c3
except (KeyError, TypeError, ZeroDivisionError) as e:
    ok, reasons = False, [f"gate data incomplete: {e!r}"]
log("gate: " + "; ".join(reasons))
log(f"relative gate (report only): {'PASS' if ok else 'FAIL'}")
try:
    drop = (b4 - b5) * 100
    niah4 = (n4[4096][0] - n5[4096][0]) * 100
    regressed = drop > 2 or niah4 > 10
    log(f"REGRESSION CHECK: 7-task drop {drop:.2f} (>2?) 4k NIAH drop {niah4:.1f} pts (>10?) -> {'REGRESSED' if regressed else 'ok'}")
except Exception as e:
    log(f"REGRESSION CHECK incomplete: {e!r}")
log("requeue S4a full eval: " + L(f"TIER=full LC=1 LENGTHS=4096,32768,65536,131072 sbatch --parsable --export=ALL -w worker-17 "
                                  f"--time=10:00:00 -J base-s4a-full {O}/evals/code/scripts/eval/base_suite.sbatch {O}/runs/s4a/ckpt/step_00001589"))
log("all done")
