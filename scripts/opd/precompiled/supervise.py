#!/usr/bin/env python3
"""Stream vLLM output, flag compilation, and propagate signals to all descendants."""
import os
import re
import signal
import subprocess
import sys

# Do not count AOT loads, graph capture, or "torch.compile took" timings as builds.
COMPILE = re.compile(
    r'Building JIT module|Starting torch\.compile|(?i:compiling (?:triton|cuda|kernel|graph|function))'
    r'|(?i:(?:triton|inductor|cutedsl|cute.d[s]?l|flashinfer).*\b(?:recompil\w*|cache miss|JIT compil\w*)\b)'
    r'|(?i:autotun(?:ing|e).*\b(?:gemm|kernel|config))'
    r'|(?:^|[ /])nvcc(?:\s|$)|\bptxas\s+-|jit_monitor.*(?:WARNING|WARN)'
    r'|(?:WARNING|WARN).*jit_monitor|ERROR PRECOMPILED'
    r'|\bninja\b(?!.*(?:found|available|version))|\bCompiling\b|build_and_load'
)
# Informational lines that look like compilation but are not (cache hits, warnings about optional AOT packages). The
# sitecustomize compiler guard stays the source of truth for real builds (coordinator, 1108d1 strict validation):
# - vLLM's "FlashInfer's precompiled kernels are missing or do not match ..." prints whenever flashinfer-cubin /
#   flashinfer-jit-cache are absent, even when every module loads from the cache;
# - flashinfer's managed autotuner loads cached results ("Autotuning process starts/ends", "Managed autotune cache
#   attached") and builds nothing;
# - flashinfer's "FLASHINFER_CUBIN_DIR=<staged>/cubins overrides the installed flashinfer-cubin package" notes the
#   staged AOT cubins (the staged path contains "precompiled"; the word-bounded COMPILE no longer matches it anyway).
INFORMATIONAL = re.compile(
    r"FlashInfer's precompiled kernels are missing or do not match"
    r'|overrides the installed flashinfer-cubin package'
    r'|\[Autotuner\]: (?:Autotuning process (?:starts|ends)|Managed autotune cache attached)'
)


# Fatal in strict mode: ONLY the sitecustomize guard (compiler APIs and the compiler-subprocess audit), which prints
# "ERROR PRECOMPILED ..." and writes $OPD_PRECOMPILED_EVENTS itself. The COMPILE regex is advisory (coordinator, after
# 1108d1 strict validation 5077): log lines are a weak proxy (vLLM's jit_monitor fires on Triton's post-compile hook
# for disk-cache loads too), so matches are counted and reported, never fatal.
FATAL = re.compile(r'ERROR PRECOMPILED')
HEALTHY = re.compile(r'Application startup complete')
# Non-strict guard output (one line per new kernel key / label, plus a periodic summary): counted, never advisory.
MISS = re.compile(r'WARN PRECOMPILED miss kernel=')
GUARD_INFO = re.compile(r'WARN PRECOMPILED miss|PRECOMPILED miss summary')


def is_compile_event(line):
    return bool(COMPILE.search(line)) and not INFORMATIONAL.search(line)


def classify(line):
    """'fatal' (guard event), 'advisory' (possible compile from the log regex) or None."""
    if FATAL.search(line):
        return 'fatal'
    if GUARD_INFO.search(line):
        return 'miss' if MISS.search(line) else None
    return 'advisory' if is_compile_event(line) else None


def main():
    command = sys.argv[1:]
    if command[:1] == ['--']:
        command = command[1:]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, start_new_session=True)

    def stop(signum, _frame=None):
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    strict = os.environ.get('OPD_PRECOMPILED_ACTIVE') == '1' and os.environ.get('STRICT_PRECOMPILED') == '1'
    events = os.environ.get('OPD_PRECOMPILED_EVENTS')
    flagged, advisory, misses, reported = False, 0, 0, False
    for line in child.stdout:
        print(line, end='', flush=True)
        kind = classify(line)
        if kind == 'fatal':
            flagged = True
            if strict:
                stop(signal.SIGTERM)
        elif kind == 'miss':
            misses += 1
        elif kind == 'advisory':
            advisory += 1
            # The matched compiler log line only (no subprocess arguments or environment: secrets).
            print(f'WARN supervise: possible-compile {line.strip()[:300]}', flush=True)
            if events:
                with open(events + '.advisory', 'a') as f:
                    f.write(line.strip()[:300] + '\n')
        if not reported and HEALTHY.search(line):
            reported = True
            print(f'PRECOMPILED supervise summary at health: fatal={int(flagged)} possible_compile={advisory} '
                  f'misses={misses}', flush=True)
    rc = child.wait()
    print(f'PRECOMPILED supervise summary at exit: fatal={int(flagged)} possible_compile={advisory} misses={misses}',
          flush=True)
    return 86 if flagged and strict else (128 - rc if rc < 0 else rc)


if __name__ == '__main__':
    sys.exit(main())
