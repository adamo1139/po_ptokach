"""Run Fabryka's pinned LFM3 recipes in isolated directories under eval/results."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import tempfile
from urllib.request import Request, urlopen

REV = "3e27f7a089c3738dbaca8ead7bc234436f6c861b"
TASKS = ("ifbench", "ifstruct", "multi-if")
ALIAS = "pica77kq3"
LABEL = "loopy-pica-ftpo-full"


SAMPLING = json.loads(Path(__file__).with_name("sampling.json").read_text())
MAX_TOKENS = 40_000


def configure_recipe(script):
    # Override only the selected branch. vLLM supplies options missing from the CLIs.
    before, body = script.split("  lfm3-1.7b)\n")
    body, after = body.split(";;", 1)
    generation, metadata = body.split("SETTINGS='")
    settings, tail = metadata.split("'", 1)
    for old, new in [
        ("--temperature 0.6", f"--temperature {SAMPLING['temperature']}"),
        (" 32768", f" {MAX_TOKENS}"),
    ]:
        if generation.count(old) != 1:
            raise ValueError(f"Unexpected Fabryka generation options for {old}")
        generation = generation.replace(old, new)
    generation = generation.replace("--top_p 0.95", f"--top_p {SAMPLING['top_p']}")
    generation = "".join(line for line in generation.splitlines(True) if not line.lstrip().startswith("#"))
    settings = dict(json.loads(settings), **SAMPLING, max_tokens_per_turn=MAX_TOKENS)
    return (before + f"  {LABEL})\n" + generation.replace("lfm3", ALIAS)
            + f"SETTINGS='{json.dumps(settings)}'" + tail.replace("lfm3", ALIAS) + ";;" + after)


def stage(suite, dest, task):
    dest.mkdir()
    files = ["run.sh", "summarize.py", "README.md"]
    if task == "multi-if":
        files.extend(["requirements.txt", "patch_api_client.py"])
    else:
        files.append("convert_hf.py")
        if task == "ifstruct":
            files.append("eval_timeout.py")
    for name in files:
        src = f"{REV}:research/benchmarks/{task}/{name}"
        text = subprocess.check_output(["git", "-C", suite, "show", src], text=True)
        if name == "run.sh":
            # Use the reasoning preset, with distinct model and output names.
            text = configure_recipe(text)
            text = text.replace("nltk.downloader -q punkt", 'nltk.downloader -q -d "$NLTK_DATA" punkt')
            if task == "ifbench":
                # Slow cards can exceed the client's 300s timeout on long generations.
                text = text.replace('cd "$REPO"\n', '''cd "$REPO"
sed -Ei 's/(timeout[[:space:]]*=[[:space:]]*)300([^0-9]|$)/\\13600\\2/g' generate_responses.py
''')
        elif name == "patch_api_client.py":
            text = text.replace("'lfm3'", repr(ALIAS))
        (dest / name).write_text(text)
    subprocess.run(["bash", "-n", dest / "run.sh"], check=True)


def probe(url):
    body = dict(model=ALIAS, messages=[dict(role="user", content="What is 17 times 23?")],
                **SAMPLING, max_tokens=2048)
    req = Request(url + "/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        choice = json.load(response)["choices"][0]
    message = choice["message"]
    answer = (message.get("content") or "").strip()
    if choice.get("finish_reason") != "stop" or not answer or any(
        tag in answer for tag in ("<think>", "</think>")
    ):
        raise SystemExit("Probe did not produce a clean, complete final answer. Check serve-if.")
    if not (message.get("reasoning") or message.get("reasoning_content") or "").strip():
        raise SystemExit("No separate reasoning returned. Check the serve-if server.")


def run_recipe(cmd, dest, env):
    # The recipe starts bash -> uv -> Python workers. Keep the entire tree
    # separate from the terminal, the vLLM server and other GPU jobs.
    proc = subprocess.Popen(cmd, cwd=dest, env=env, start_new_session=True)
    try:
        status = proc.wait()
        if status:
            raise subprocess.CalledProcessError(status, cmd)
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            for _ in range(30):
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.1)
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        raise


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=(*TASKS, "if-suite"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    url = f"http://127.0.0.1:{args.port}/v1"
    print(f"Qwen3 | {SAMPLING} | {MAX_TOKENS} max tokens per turn")
    probe(url)
    suite = Path.cwd() / "benchmarks-fabryka-ai"
    root = Path(tempfile.mkdtemp(prefix="fabryka-ftpo-full-", dir=Path.cwd() / "results")).resolve()
    print(root)
    (root / "run.json").write_text(json.dumps(dict(vars(args), revision=REV, alias=ALIAS,
        parser="qwen3", sampling=SAMPLING, max_tokens_per_turn=MAX_TOKENS, ifbench_timeout_seconds=3600), indent=2))
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    if not runtime.is_dir() or runtime.stat().st_uid != os.getuid():
        runtime = Path.home()
    nltk = runtime / "loopy-pica-nltk"
    nltk.mkdir(mode=0o700, exist_ok=True)
    tasks = TASKS if args.task == "if-suite" else [args.task]
    for task in tasks:
        dest = root / task
        stage(suite, dest, task)
        env = dict(os.environ, BASE_URL=url, WORKERS=str(args.workers), THREADS=str(args.workers),
                   OUT_DIR=str(dest / "out"), VENV=str(Path.cwd() / ".multi-if"),
                   NLTK_DATA=str(nltk), OPENAI_API_KEY="EMPTY", OPENAI_BASE_URL=url)
        cmd = ["bash", "run.sh", LABEL]
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        print(f"Running {task} with {args.workers} workers")
        run_recipe(cmd, dest, env)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
