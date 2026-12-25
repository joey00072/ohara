#!/usr/bin/env python3
"""Shape warmup for an ISOLATED allocated build server, never a live OPD URL.

This synthetic sweep supplements (does not replace) real-request replay.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import urllib.request

LENGTHS = [1, 2, 15, 16, 17, 127, 128, 129, 511, 512, 513, 2047, 2048, 2049,
           4095, 4096, 4097, 8191, 8192, 8193, 16383, 16384, 16385]


def request(url, role, length, decode):
    # Valid Qwen vocabulary IDs; varying rows avoids identical-prefix coalescing.
    ids = [100 + (i % 101) for i in range(length)]
    sampling = dict(max_tokens=decode, temperature=1.0, top_p=0.95, top_k=50, detokenize=False)
    if role == 'teacher':
        start = max(1, length // 2)
        if length < 2:
            ids.append(101)
        sampling = dict(max_tokens=1, temperature=0.0, detokenize=False,
                        prompt_logprob_start=start - 1,
                        prompt_logprob_token_ids=[[t] for t in ids[start:]])
    body = json.dumps(dict(model=role, token_ids=ids, sampling_params=sampling)).encode()
    req = urllib.request.Request(url.rstrip('/') + '/inference/v1/generate', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as response:
        data = json.load(response)
    if role == 'teacher' and not data.get('prompt_token_id_logprobs'):
        raise ValueError('teacher response omitted candidate logprob matrix')
    return len(ids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', required=True)
    p.add_argument('--role', choices=('student', 'teacher'), required=True)
    p.add_argument('--seqs', type=int, required=True)
    p.add_argument('--max-len', type=int, default=32768)
    p.add_argument('--decode-tokens', type=int, default=32)
    p.add_argument('--capture-sizes', default='', help='EXACT production sizes, comma separated')
    args = p.parse_args()
    lengths = LENGTHS + [args.max_len - args.decode_tokens - 1]
    sizes = sorted({n for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, args.seqs,
                               *[int(x) for x in args.capture_sizes.split(',') if x]] if 0 < n <= args.seqs})
    start = time.monotonic()
    for length in lengths:
        request(args.url, args.role, length, args.decode_tokens)
        print(f'warmup role={args.role} prompt_tokens={length}', flush=True)
    with ThreadPoolExecutor(max_workers=args.seqs) as pool:
        for size in sizes:
            # Mixed prefill/decode scheduling, including chunk-boundary lengths.
            futures = [pool.submit(request, args.url, args.role,
                                   lengths[i % len(lengths)], args.decode_tokens) for i in range(size)]
            for f in futures:
                f.result()
            print(f'warmup role={args.role} concurrency={size}', flush=True)
    print(f'warmup completed elapsed_s={time.monotonic() - start:.2f}; real OPD replay still required')


if __name__ == '__main__':
    main()
