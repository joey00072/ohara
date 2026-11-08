"""Terminal chat with the Ohara SFT model via the OpenAI-compatible server (port-forwarded to localhost:8000).

    python3 chat.py                  # reasoning off
    python3 chat.py --think medium   # thinking mode (off|low|medium|high)

Commands inside the chat: /reset (clear history), /think <level>, /quit
Stdlib only.
"""
import argparse
import json
import urllib.request

SAMPLING = {"off": (0.7, 0.8)}  # (temperature, top_p); thinking modes use (0.6, 0.95)


def stream(url, model, messages, effort, max_tokens):
    temperature, top_p = SAMPLING.get(effort, (0.6, 0.95))
    body = {"model": model, "messages": messages, "temperature": temperature, "top_p": top_p,
            "max_tokens": max_tokens, "stream": True, "presence_penalty": 1.0, "reasoning": effort}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    text, thinking = "", False
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            choices = json.loads(data).get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            reasoning = delta.get("reasoning_content")
            if reasoning:
                if not thinking:
                    print("\033[2m[thinking] ", end="", flush=True)
                    thinking = True
                print(reasoning, end="", flush=True)
            content = delta.get("content")
            if content:
                if thinking:
                    print("\033[0m\n", end="", flush=True)
                    thinking = False
                print(content, end="", flush=True)
                text += content
    if thinking:
        print("\033[0m", end="")
    print()
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="ohara-d28-a1b-sft")
    ap.add_argument("--think", default="medium", choices=["off", "low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=16384)
    args = ap.parse_args()
    effort, history = args.think, []
    print(f"Ohara chat (reasoning: {effort}). /reset /think <level> /quit")
    while True:
        try:
            user = input("\n\033[1myou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            history = []
            print("(history cleared)")
            continue
        if user.startswith("/think"):
            parts = user.split()
            if len(parts) == 2 and parts[1] in ("off", "low", "medium", "high"):
                effort = parts[1]
            print(f"(reasoning: {effort})")
            continue
        history.append({"role": "user", "content": user})
        messages = list(history)
        print("\033[1mohara>\033[0m ", end="", flush=True)
        try:
            reply = stream(args.url, args.model, messages, effort, args.max_tokens)
        except Exception as exc:  # server down / port-forward gone
            print(f"\n[error: {exc}]")
            history.pop()
            continue
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
