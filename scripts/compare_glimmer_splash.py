"""Compare Metal 3/4 with and without Splash, one cold server at a time."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request


def run(args, metal, splash, cache):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [str(args.server.resolve()), "--model-dir", str(args.model),
           "--dflash-dir", str(args.draft), "--port", str(port),
           "--ssd-cache-dir", str(cache)]
    if splash:
        cmd.append("--splash-m1")
    env = dict(os.environ, OXIL_NO_METAL4="1" if metal == 3 else "0")
    server = subprocess.Popen(cmd, env=env, stdout=2)
    try:
        deadline = time.monotonic() + 180
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url + "/health", timeout=3) as r:
                    health = json.load(r)
                break
            except urllib.error.URLError:
                time.sleep(0.25)
        else:
            raise RuntimeError("Server startup failed or timed out")
        if health["decode_backend"] != f"direct-metal{metal}" or not health["dflash_loaded"]:
            raise RuntimeError("Unexpected backend or missing DFlash2")
        initial = health["splash_m1"]
        if (initial["status"] != "off") != splash or initial["hybrid_layers"]:
            raise RuntimeError(f"Unexpected initial Splash status: {initial}")
        # No random nonce and no prior request: identical input and empty KV.
        prompt = "Read these records:\n" + "alpha beta gamma delta\n" * args.rows
        prompt += "Write a Python function counting the words in any string."
        body = dict(model=health["loaded_model"], temperature=0, max_tokens=48,
                    reasoning_effort="off", messages=[dict(role="user", content=prompt)])
        req = urllib.request.Request(url + "/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            response = json.load(r)
            output = response["choices"][0]["message"]
        with urllib.request.urlopen(url + "/health", timeout=10) as r:
            final = json.load(r)["splash_m1"]
        row, usage = response["x_oxil"], response["usage"]
        if usage["prompt_tokens_details"]["cached_tokens"] or row["ttft_ms"] <= 0:
            raise RuntimeError("Expected cold prefill timing")
        if initial["status"] == "active" and not final["hybrid_layers"]:
            raise RuntimeError("No hybrid layers executed; check the prompt length and server log")
        return dict(metal=metal, requested=splash, initial=initial, final=final,
                    tokens=usage["prompt_tokens"], ttft_ms=round(row["ttft_ms"], 1),
                    prompt_tok_s=round(usage["prompt_tokens"] * 1000 / row["ttft_ms"], 2),
                    decode_tok_s=round(row["decode_tok_s"], 2)), output
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--server", type=Path, default=Path("target/release/oxil-server"))
    parser.add_argument("--rows", type=int, default=384)
    args = parser.parse_args()
    if subprocess.run(["pgrep", "-x", "oxil-server"], stdout=subprocess.DEVNULL).returncode != 1:
        parser.error("Stop oxil-server and other large models before comparing.")
    reference = None
    for metal, splash in [(4, False), (4, True), (3, False), (3, True)]:
        with tempfile.TemporaryDirectory() as cache:
            row, output = run(args, metal, splash, Path(cache))
        if reference is None:
            reference = (row["tokens"], output)
        if row["tokens"] != reference[0]:
            raise RuntimeError("Prompt token counts differ")
        row["matches_metal4_text"] = output == reference[1]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
