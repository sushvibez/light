"""What the runner, the transformers reference and the report share: the model
list, the Light server, GPU memory sampling and the append-only result files."""
import functools, hashlib, json, os, re, socket, subprocess, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, "scratch", "examples", "llm-compare")  # scratch/ is gitignored


class Model:
    """One entry of models.json. fetch() brings its files; the tokenizer loads on first use."""

    def __init__(self, entry):
        self.name, self.repo = entry["name"], entry["repo"]
        self.revision = entry.get("revision")
        self.attention, self.params = entry.get("attention", ""), entry.get("params", "")
        self.template = entry.get("template", {})
        self._trained = entry.get("trained_context")

    @functools.cached_property
    def dir(self):
        if os.path.isdir(self.repo):
            return os.path.abspath(self.repo)
        from huggingface_hub import snapshot_download
        return snapshot_download(self.repo, revision=self.revision, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
                                 ignore_patterns=["original/*", "onnx/*", "consolidated*"])

    @functools.cached_property
    def cfg(self):
        with open(os.path.join(self.dir, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        return c.get("text_config") or c

    @property
    def trained(self):
        return self._trained or self.cfg["max_position_embeddings"]

    @property
    def head_dim(self):
        return self.cfg.get("head_dim") or self.cfg["hidden_size"] // self.cfg["num_attention_heads"]

    @property
    def full_layers(self):
        types = self.cfg.get("layer_types")
        return sum(t == "full_attention" for t in types) if types else self.cfg["num_hidden_layers"]

    @property
    def weights_gb(self):
        return sum(os.path.getsize(os.path.join(self.dir, f)) for f in os.listdir(self.dir) if f.endswith(".safetensors")) / 2**30

    def state_gb(self, tokens):
        """BF16 key / value cache of `tokens` positions (a linear layer's state does not grow)."""
        return self.full_layers * 2 * self.cfg["num_key_value_heads"] * self.head_dim * 2 * tokens / 2**30

    @property
    def flash(self):
        """Whether Light's flash prefill applies (models/prefill.go, wholePrefill; Qwen3.5's needs LIGHT_FLASH_PREFILL=1)."""
        kind = self.cfg["model_type"]
        if kind in ("qwen3_5", "qwen3_5_text"):
            return self.head_dim in (64, 128, 256)
        return kind in ("llama", "qwen2", "qwen3") and self.head_dim in (64, 128) and not self.cfg.get("use_sliding_window")

    @functools.cached_property
    def tok(self):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(self.dir)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count(self, texts):
        return [len(x) for x in self.tok(texts, add_special_tokens=False)["input_ids"]]

    def render(self, user):
        """Token ids of one user message in the model's own chat template, ready for the reply."""
        return self.encode(self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, **self.template))

    @functools.cached_property
    def overhead(self):
        return len(self.render("x")) + 4


def load_models(path=None, names=None):
    with open(path or os.path.join(HERE, "models.json"), encoding="utf-8") as f:
        ms = [Model(e) for e in json.load(f)["models"]]
    if names:
        have = {m.name: m for m in ms}
        missing = [n for n in names if n not in have]
        if missing:
            raise SystemExit(f"unknown model(s) {missing}; the list has {list(have)}")
        ms = [have[n] for n in names]
    return ms


# ---- Result files ----------------------------------------------------------

def read_jsonl(path):
    """Records of a file; a last line cut off by an interruption is removed from it."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.rfind(b"\n") + 1
    if end < len(raw):
        with open(path, "r+b") as f:
            f.truncate(end)
    return [json.loads(x) for x in raw[:end].decode("utf-8").split("\n") if x]


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path, v):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, ensure_ascii=False, indent=1)
    os.replace(path + ".part", path)


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def raw_path(out, model, name):
    return os.path.join(out, "raw", model, name)


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else json.dumps(b).encode()).hexdigest()[:16]


# ---- GPU -------------------------------------------------------------------

def _smi(*args):
    gpu = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    return ["nvidia-smi", "-i", gpu, *args]


def gpu_info():
    """(name, total GB), or None without nvidia-smi."""
    try:
        out = subprocess.run(_smi("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"), capture_output=True, text=True, check=True).stdout
        name, total, driver = [x.strip() for x in out.strip().split("\n")[0].split(",")]
        return f"{name}, driver {driver}", float(total) / 1024
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


class MemSampler:
    """Peak memory in MB above what was in use when it started, sampled ten
    times a second: the whole GPU by nvidia-smi, or on the CPU the resident
    memory of process pid. Works for any program, allocator caches included."""

    def __init__(self, gpu):
        self.gpu, self.pid, self.peak, self.now, self._stop = gpu, None, 0, 0, False
        self.base = 0
        if gpu:
            self.proc = subprocess.Popen(_smi("--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"), stdout=subprocess.PIPE, text=True)
            self.base = float(self.proc.stdout.readline())
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        if self.gpu:
            for line in self.proc.stdout:
                if line.strip():
                    self._add(float(line) - self.base)
            return
        import psutil
        while not self._stop:
            if self.pid:
                try:
                    self._add(psutil.Process(self.pid).memory_info().rss / 2**20)
                except psutil.Error:
                    pass
            time.sleep(0.1)

    def _add(self, mb):
        self.now = mb
        self.peak = max(self.peak, mb)

    def reset(self):
        time.sleep(0.3)
        self.peak = self.now

    def stop(self):
        self._stop = True
        if self.gpu:
            self.proc.terminate()
            self.proc.wait()


# ---- The Light server ------------------------------------------------------

class ServerError(Exception):
    """kind: "memory" (the request does not fit), "dead" (the server went away) or "error"."""

    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind


MEMORY = re.compile(r"out of memory|memory.?allocation|not enough memory|cannot allocate|bad_alloc", re.I)
# "default" is the chunked prefill, Light's default until flash became it.
MODES = {"default": {"LIGHT_FLASH_PREFILL": "0"}, "flash": {"LIGHT_FLASH_PREFILL": "1"}}


class Server:
    def __init__(self, light, model, device, dtype, mode, log_dir, sampler=None):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if k not in ("LIGHT_FLASH_PREFILL", "LIGHT_PREFILL_CHUNK")}
        env.update(MODES[mode], HF_HUB_OFFLINE="1")
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"{model.name}-{mode}.log")
        self.log = open(self.log_path, "ab")
        self.url = f"http://127.0.0.1:{port}"
        self.mode = mode
        self.proc = subprocess.Popen([light, "serve", "-addr", f"127.0.0.1:{port}", "-model", model.dir, "-device", device, "-dtype", dtype],
                                     stdout=self.log, stderr=self.log, env=env)
        if sampler:
            sampler.pid = self.proc.pid
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen(self.url + "/health", timeout=5).read()
                return
            except OSError:
                pass
            if self.proc.poll() is not None or time.time() - t0 > 900:
                self.stop()
                raise ServerError("memory" if MEMORY.search(self.tail()) else "dead", f"light serve did not start:\n{self.tail()}")
            time.sleep(0.2)

    def tail(self):
        with open(self.log_path, "rb") as f:
            return f.read()[-2000:].decode("utf-8", "replace")

    def complete(self, ids, max_tokens, ignore_eos=False, timeout=3600):
        """Greedy continuation: {text, ids, finish, n_prompt, prefill_ms, first_token_ms, total_ms}."""
        body = json.dumps({"prompt": ids, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": ignore_eos}).encode()
        req = urllib.request.Request(self.url + "/v1/completions", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            raise ServerError("memory" if MEMORY.search(msg) else "error", msg[:1000]) from None
        except (OSError, ValueError) as e:
            raise ServerError("memory" if MEMORY.search(self.tail()) else "dead", f"{e!r}\n{self.tail()}") from None
        c = d["choices"][0]
        if d["usage"]["prompt_tokens"] != len(ids):
            raise ServerError("error", f"sent {len(ids)} tokens, the server counted {d['usage']['prompt_tokens']}")
        return {"text": c["text"], "ids": c["token_ids"], "finish": c["finish_reason"], "n_prompt": len(ids), **d["timings"]}

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def dur(s):
    s = int(s)
    return f"{s // 3600} h {s % 3600 // 60:02d} min" if s >= 3600 else f"{s // 60} min {s % 60:02d} s"
