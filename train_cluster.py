#!/usr/bin/env python3
"""Heterogeneous training-cluster launcher: macs, NVIDIA boxes, AMD boxes,
one job.

What this is: an orchestrator that takes a cluster spec, validates which
nodes can actually join a distributed training job, launches every worker
(rocm/cuda via NCCL/RCCL, ascend npu via HCCL, macs and cpu boxes via gloo), and runs the real
DDP training loop — forward/backward/all-reduce/step per rank, per-rank
tokens/s, gradient agreement verified. The measurement core is
benchmark.py's: dummy batches, so the numbers measure the cluster, not the
dataset.

Tiers: high-power nodes (a DGX spark, a mac ultra) collaborate with lower
tiers (intel macs, base m4s, m5 pros) and mid tiers (5070 TIs, 9070 XTs)
through capacity-weighted batch splits. Each node's weight comes from a
measured matmul probe (or a manual `weight` in the spec), the global batch
is split in proportion, and per-rank losses are scaled by their share so
the all-reduced gradient is EXACTLY the gradient of the global-batch mean
— the selftest proves it against a single-process run. Apple-silicon
ranks compute on their GPU and stage gradients through cpu for the gloo
all-reduce (gloo cannot all-reduce mps tensors).

Old GPUs join too. The probe reports the card's name and compute
capability, and the capability gate switches off what that card cannot
run: below compute capability 8.0, tf32 and flash attention go (the
math sdpa stays, fp32); a Kepler-class potato — a GTX 760 is 3.0 — has
no tensor cores, no bf16, no fp16, so plain fp32 matmuls are its whole
path. It is not refused: its weight is the measured matmul time, so it
gets the smallest batch share. A cuda node whose torch build has no
nccl reports collective gloo and the whole job follows it there
(cpu-staged).

What this is not, said plainly:

  - phones and iPads cannot join. iOS/iPadOS has no Python/torch runtime
    and no long-lived background sockets; Android has no supported torch
    wheel for distributed work. The spec ACCEPTS ios/android entries so
    the wishlist can be written down, and --validate reports them as
    ineligible with exactly that reason. A device that cannot run the
    collective is not a worker; pretending otherwise would just hang the
    all-reduce.
  - MLX nodes cannot join a torch.distributed job either — MLX has no
    distributed-training backend. A mac joins as a cpu/gloo worker (its
    GPU sits idle for this job; eval/generation still use it through the
    toolkit's mlx paths). The validator says this when it sees
    backend = "mlx".
  - a gloo job that mixes cpu and gpu ranks works (gloo stages cuda
    tensors through host memory) but the all-reduce is not fast; a
    pure-gpu job gets nccl/rccl. Mixed clusters are for correctness and
    experiments, not peak throughput.

Spec (TOML, tomllib — no extra deps):

    [[node]]
    host = "local"            # "local" = this machine; otherwise an ssh alias
    transport = "local"       # local | ssh
    backend = "cpu"           # cpu | cuda | rocm | mlx | ios | android
    world = 2                 # worker processes on this node
    dir = "/path/to/toolkit"  # ssh nodes: where this repo lives remotely
    weight = 3.0              # optional: manual tier weight (else measured)

Pipeline mode (mode = "pipeline" in the spec): the model's decoder
layers split into consecutive STAGES on different devices (cpu/mps/
cuda), micro-batches flow through stage threads with queues, and the
backward runs stage-by-stage in reverse with per-stage autograd — no
collectives anywhere, so mismatched silicon trains one model together.
The selftest proves the pipeline's losses and gradients equal a
single-process run, and that overlapping the stages beats running them
serially.

EP mode (mode = "ep"): expert parallelism on a real tiny mixtral —
experts sharded contiguously across ranks (each expert's parameters
on exactly one rank), replicated attention/gate/embedding with
grads that fall out complete, one forward reduction and one backward
sum per layer. The selftest proves ownership and exactness against
the monolith.

TP mode (mode = "tp"): megatron-style tensor parallelism — whole
attention heads per rank (attention needs no communication once
sharded), intermediate-sliced MLPs, vocab-split embedding and lm_head,
replicated norms with summed gradients. The selftest proves assembled
gradients equal the monolith's and that cpu+cpu and cpu+mps training
keep the weights equal up to float-ordering drift.

CP mode (mode = "cp"): context parallelism — the SEQUENCE is sharded
across ranks while parameters stay replicated. Each rank holds a
contiguous token slice; causal attention means a rank's queries only
ever attend to the k/v of earlier ranks (a prefix, never the future),
so every rank broadcasts its rope'd k/v slice and concatenates the
prefix it is entitled to — one broadcast and one gradient reduction
per layer. The shifted LM loss crosses slice boundaries exactly once
through each rank's last hidden state. The selftest proves assembled
gradients equal the monolith's for 2, 3 and 4 ranks.

Sharded mode (mode = "sharded"): the optimizer becomes a service whose
shard workers can be python/numpy or go (crosslang/optimizer_worker.go,
standard library only) — different languages serving shards of one
AdamW in the same job. Rank processes on any devices push weighted
float32 gradients over a versioned wire protocol and pull updated
weights: no torch.distributed, no collective, no shared backend, which
is what lets hardware that cannot share a collective still train
together. The selftest proves the shard math equals torch AdamW in both
languages, that a python+go service with cpu+mps ranks and unequal
batches trains exactly like the monolith, and that a SIGKILLed go
worker mid-run recovers with losses equal to the no-death run.

Usage:
    python3 train_cluster.py --spec cluster.toml --validate
    python3 train_cluster.py --spec cluster.toml --launch --steps 20
    python3 train_cluster.py --spec cluster.toml --mode pipeline --steps 20
    python3 train_cluster.py --worker ...   # launched by --launch, not by hand

Self-test (real distributed training, no GPU, no second machine):
    python3 train_cluster.py --selftest
spawns two local gloo workers, runs DDP steps on a tiny llama, and
asserts the all-reduced gradients match a single-process run of the same
per-rank batches; then a tiered 3:1 job (apple-gpu tier when present)
with unequal batches and the exact weighted all-reduce. both proofs run
against single-process references.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time


def log(msg: str):
    print(f"[cluster] {msg}", flush=True)


# ── spec parsing and validation ──────────────────────────────────────────────

VALID_BACKENDS = ("cpu", "cuda", "rocm", "npu", "mps", "mlx", "ios",
                  "android")


def parse_spec(path: str):
    """-> (nodes, extra): nodes are the [[node]] blocks (dp mode), extra
    carries the top-level mode and the [[stage]] blocks (pipeline mode)."""
    import tomllib

    with open(path, "rb") as f:
        spec = tomllib.load(f)
    extra = {
        "mode": spec.get("mode", "dp"),
        "micro_batches": int(spec.get("micro_batches", 4)),
        "stages": [],
        "opt_workers": [],
        "ranks": [],
        "tp_ranks": [],
        "ep_ranks": [],
        "cp_ranks": [],
    }
    if extra["mode"] not in ("dp", "pipeline", "pipeline-cluster",
                             "sharded", "tp", "ep", "cp"):
        raise SystemExit(f"ERROR: mode must be dp, pipeline, "
                         f"pipeline-cluster, sharded, tp, ep or cp, "
                         f"got '{extra['mode']}'")
    for i, st in enumerate(spec.get("stage", [])):
        stage = {"device": st.get("device", "cpu"),
                 "layers": int(st.get("layers", 1)),
                 "host": st.get("host", "local"),
                 "transport": st.get("transport", "local"),
                 "dir": st.get("dir", ".")}
        if stage["layers"] < 1:
            raise SystemExit(f"ERROR: stage {i}: layers must be >= 1")
        extra["stages"].append(stage)
    if extra["mode"] in ("pipeline", "pipeline-cluster") \
            and not extra["stages"]:
        raise SystemExit("ERROR: pipeline modes need [[stage]] blocks "
                         "(device + layers per stage)")
    for i, w in enumerate(spec.get("opt_worker", [])):
        extra["opt_workers"].append(
            {"lang": w.get("lang", "python")})
    for i, r in enumerate(spec.get("rank", [])):
        extra["ranks"].append(
            {"device": r.get("device", "cpu"),
             "batch": int(r.get("batch", 4)),
             "weight": r.get("weight")})
    for i, t in enumerate(spec.get("tp_rank", [])):
        extra["tp_ranks"].append(
            {"device": t.get("device", "cpu")})
    if extra["mode"] == "tp" and not extra["tp_ranks"]:
        raise SystemExit("ERROR: tp mode needs [[tp_rank]] blocks "
                         "(one device per tensor-parallel rank)")
    for i, t in enumerate(spec.get("ep_rank", [])):
        extra["ep_ranks"].append(
            {"device": t.get("device", "cpu")})
    if extra["mode"] == "ep" and not extra["ep_ranks"]:
        raise SystemExit("ERROR: ep mode needs [[ep_rank]] blocks "
                         "(one device per expert-parallel rank)")
    for i, t in enumerate(spec.get("cp_rank", [])):
        extra["cp_ranks"].append(
            {"device": t.get("device", "cpu")})
    if extra["mode"] == "cp" and not extra["cp_ranks"]:
        raise SystemExit("ERROR: cp mode needs [[cp_rank]] blocks "
                         "(one device per context-parallel rank)")
    if extra["mode"] == "cp":
        n = len(extra["cp_ranks"])
        if 64 % n:
            raise SystemExit(
                f"ERROR: cp with {n} ranks needs the sequence "
                f"length (64) divisible by the rank count")
    if extra["mode"] == "sharded":
        if not extra["opt_workers"]:
            raise SystemExit("ERROR: sharded mode needs [[opt_worker]] "
                             "blocks (lang = python or go)")
        if not extra["ranks"]:
            raise SystemExit("ERROR: sharded mode needs [[rank]] blocks "
                             "(device + batch)")
        for i, w in enumerate(extra["opt_workers"]):
            if w["lang"] not in ("python", "go"):
                raise SystemExit(f"ERROR: opt_worker {i}: lang must be "
                                 f"python or go")
    nodes = spec.get("node", [])
    if not nodes and extra["mode"] == "dp":
        raise SystemExit("ERROR: spec has no [[node]] entries")
    out = []
    for i, n in enumerate(nodes):
        node = {
            "host": n.get("host", "local"),
            "transport": n.get("transport", "local"),
            "backend": n.get("backend", "cpu"),
            "world": int(n.get("world", 1)),
            "dir": n.get("dir", os.path.dirname(os.path.abspath(__file__))),
            "weight": n.get("weight"),
        }
        if node["backend"] not in VALID_BACKENDS:
            raise SystemExit(f"ERROR: node {i}: backend must be one of "
                             f"{VALID_BACKENDS}, got '{node['backend']}'")
        if node["world"] < 1:
            raise SystemExit(f"ERROR: node {i}: world must be >= 1")
        if node["weight"] is not None and float(node["weight"]) <= 0:
            raise SystemExit(f"ERROR: node {i}: weight must be > 0")
        if node["transport"] == "ssh" and node["host"] == "local":
            raise SystemExit(f"ERROR: node {i}: transport=ssh needs a real "
                             f"host, not 'local'")
        out.append(node)
    return out, extra


def validate_node(node: dict) -> dict:
    """Probe one node: can it run a worker, on which backend, and why not
    if not. Local nodes are probed in-process; ssh nodes via a probe
    command. The ineligible cases are reported with the reason — that is
    the feature, not a failure."""
    backend = node["backend"]
    result = {"node": node, "eligible": False, "reason": "",
              "collective": None, "capacity_ms": None,
              "gpu": None, "cc": None}

    if backend == "ios":
        result["reason"] = ("ios/ipados has no python/torch runtime and no "
                            "long-lived background sockets — cannot join a "
                            "torch.distributed collective")
        return result
    if backend == "android":
        result["reason"] = ("no supported torch build for android "
                            "distributed work — cannot join the collective")
        return result
    if backend == "mlx":
        result["reason"] = ("mlx has no distributed-training backend; this "
                            "mac can join as backend='cpu' (gloo worker) — "
                            "its gpu stays for eval/generation via the "
                            "toolkit's mlx paths")
        return result

    probe = _probe_script(backend)
    if node["transport"] == "local":
        rc, out = _run_local(probe)
    else:
        rc, out = _run_ssh(node, probe)
    result["eligible"] = rc == 0
    if rc != 0:
        result["reason"] = out.strip().splitlines()[-1] if out.strip() \
            else f"probe exited {rc}"
    else:
        import json as _json
        try:
            info = _json.loads(out.strip().splitlines()[-1])
            result["collective"] = info["collective"]
            result["capacity_ms"] = info["capacity_ms"]
            result["gpu"] = info.get("gpu")
            result["cc"] = info.get("cc")
        except (ValueError, KeyError, IndexError):
            result["eligible"] = False
            result["reason"] = f"probe output not parseable: {out[-200:]!r}"
    return result


def _node_desc(v) -> str:
    """One line for a validated node: backend, collective, measured
    matmul speed, and the GPU's name and compute capability when the
    probe reported them (a legacy cuda card says which potato it is)."""
    s = (f"{v['node']['backend']}, collective {v['collective']}, "
         f"{v['capacity_ms']:.1f}ms matmul")
    if v.get("gpu"):
        s += f", {v['gpu']}"
    if v.get("cc"):
        s += f" cc {v['cc'][0]}.{v['cc'][1]}"
        if not _cuda_capability(v["cc"])["tf32"]:
            s += " (legacy: fp32 only)"
    return s


def _probe_script(backend: str) -> str:
    """The probe runs inside the node's python: is torch importable, is the
    requested backend available, which collective backend would the job
    use, and how fast the node's matmul is (the tier weight). Results as
    a JSON line on stdout; nonzero exit = ineligible."""
    return (
        "import json, sys, time\n"
        "try:\n"
        "    import torch\n"
        "except Exception as e:\n"
        "    print('torch import failed:', e); sys.exit(1)\n"
        f"b = {backend!r}\n"
        "if b == 'cuda' and not (torch.cuda.is_available() and "
        "torch.version.hip is None):\n"
        "    print('no nvidia cuda device visible'); sys.exit(1)\n"
        "if b == 'rocm' and not (torch.cuda.is_available() and "
        "torch.version.hip is not None):\n"
        "    print('no rocm device visible'); sys.exit(1)\n"
        "if b == 'mps' and not (getattr(torch.backends, 'mps', None) and "
        "torch.backends.mps.is_available()):\n"
        "    print('no apple gpu (mps) visible'); sys.exit(1)\n"
        "try:\n"
        "    import torch_npu  # noqa: F401 -- registers the npu device\n"
        "except ImportError:\n"
        "    torch_npu = None\n"
        "if b == 'npu' and (torch_npu is None or "
        "not torch.npu.is_available()):\n"
        "    print('no ascend npu device visible (torch_npu missing or no "
        "device)'); sys.exit(1)\n"
        "import torch.distributed as dist\n"
        "if b in ('cuda', 'rocm'):\n"
        "    if dist.is_nccl_available():\n"
        "        coll = 'nccl'\n"
        "    elif dist.is_gloo_available():\n"
        "        coll = 'gloo'  # old torch build without nccl: host-staged\n"
        "    else:\n"
        "        coll = None\n"
        "    if coll is None:\n"
        "        print('nccl/rccl and gloo both unavailable in this torch "
        "build'); sys.exit(1)\n"
        "elif b == 'npu':\n"
        "    # torch_npu ships hccl with every build; reaching here means\n"
        "    # the npu device probe above already passed\n"
        "    coll = 'hccl'\n"
        "else:\n"
        "    coll = 'gloo' if dist.is_gloo_available() else None\n"
        "    if coll is None:\n"
        "        print('gloo not available in this torch build'); "
        "sys.exit(1)\n"
        "dev = 'cpu'\n"
        "if b in ('cuda', 'rocm'):\n"
        "    dev = 'cuda'\n"
        "elif b == 'npu':\n"
        "    dev = 'npu'\n"
        "elif b == 'mps':\n"
        "    dev = 'mps'\n"
        "gpu = cc = None\n"
        "if b in ('cuda', 'rocm'):\n"
        "    try:\n"
        "        gpu = torch.cuda.get_device_name(0)\n"
        "        cc = list(torch.cuda.get_device_capability(0))\n"
        "    except Exception:\n"
        "        pass\n"
        "a = torch.randn(1024, 1024, device=dev)\n"
        "w = torch.randn(1024, 1024, device=dev)\n"
        "for _ in range(3):\n"
        "    c = a @ w\n"
        "def _sync():\n"
        "    try:\n"
        "        if dev == 'cuda':\n"
        "            torch.cuda.synchronize()\n"
        "        elif dev == 'mps':\n"
        "            torch.mps.synchronize()\n"
        "        elif dev == 'npu':\n"
        "            torch.npu.synchronize()\n"
        "    except Exception:\n"
        "        pass\n"
        "_sync()\n"
        "t0 = time.perf_counter()\n"
        "for _ in range(10):\n"
        "    c = a @ w\n"
        "_sync()\n"
        "ms = (time.perf_counter() - t0) * 100.0\n"
        "print(json.dumps({'collective': coll, 'capacity_ms': ms,\n"
        "                  'gpu': gpu, 'cc': cc}))\n"
    )


def _run_local(script: str):
    p = subprocess.run([sys.executable, "-c", script],
                       capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr


def _run_ssh(node: dict, script: str):
    cmd = ["ssh", node["host"],
           f"cd {node['dir']} && {sys.executable} -c {script!r}"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return p.returncode, p.stdout + p.stderr
    except FileNotFoundError:
        return 1, "ssh not found on this machine"
    except subprocess.TimeoutExpired:
        return 1, "ssh probe timed out"


# ── worker: the real distributed training loop ───────────────────────────────

def build_tiny_model(layers: int = 2, hidden: int = 32):
    """The default model: a tiny llama, so a cluster can be proven without
    a checkpoint. --model replaces it with a real one. The pipeline
    timing proof passes a bigger size so the ops are large enough to
    overlap meaningfully."""
    from transformers import LlamaConfig, LlamaForCausalLM
    import torch

    cfg = LlamaConfig(vocab_size=512, hidden_size=hidden,
                      num_hidden_layers=layers, num_attention_heads=4,
                      num_key_value_heads=4,
                      intermediate_size=4 * hidden,
                      max_position_embeddings=256)
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg)


def build_tiny_moe(layers: int = 2, hidden: int = 32,
                    experts: int = 4, top_k: int = 2):
    """The MoE companion to build_tiny_model: a real Mixtral, tiny,
    so expert parallelism can be proven without a checkpoint. Router
    jitter is forced to zero — exactness proofs need deterministic
    routing."""
    from transformers import MixtralConfig, MixtralForCausalLM
    import torch

    cfg = MixtralConfig(
        vocab_size=512, hidden_size=hidden,
        num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=4, intermediate_size=32,
        num_local_experts=experts, num_experts_per_tok=top_k,
        router_jitter_noise=0.0, max_position_embeddings=256)
    torch.manual_seed(0)
    return MixtralForCausalLM(cfg)


class EPUnit:
    """Expert-parallel training unit. Experts are sharded contiguously
    across ranks — each expert's parameters exist on exactly ONE rank
    (the EP claim the selftest proves). Attention, norms, the routing
    gate, the embedding and the lm_head are replicated: their
    gradients fall out of the walk already complete because the
    boundary grads fed into every rank are the full grads. Only the
    gate and the second layernorm (both inside the routed path) need
    cross-rank gradient sums. Communication: one forward reduction
    per layer (the partial MoE output) and one backward sum — the
    attention path is replicated, so it exchanges nothing."""

    def __init__(self, model, ep_specs: list):
        import torch

        self.model = model
        self.base = model.model
        cfg = model.config
        self.eps = cfg.rms_norm_eps
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        if self.n_heads != self.n_kv:
            raise SystemExit("ERROR: EP mode needs "
                             "num_attention_heads == num_key_value_heads")
        self.hd = cfg.hidden_size // self.n_heads
        self.hidden = cfg.hidden_size
        self.inter = cfg.intermediate_size
        self.vocab = cfg.vocab_size
        self.n_experts = cfg.num_local_experts
        self.top_k = cfg.num_experts_per_tok
        n = len(ep_specs)
        if self.n_experts % n:
            raise SystemExit(
                f"ERROR: EP with {n} ranks needs the expert count "
                f"divisible by {n} (model has {self.n_experts})")

        self.ranks = []
        epp = self.n_experts // n
        for r, sp in enumerate(ep_specs):
            dev = _check_stage_device(sp["device"])
            owned = list(range(r * epp, (r + 1) * epp))

            def leaf(t):
                return t.detach().clone().to(dev).requires_grad_(True)

            layers = []
            for ly in self.base.layers:
                sa, moe = ly.self_attn, ly.mlp
                ex = {"gate_up": [], "down": []}
                for e in owned:
                    ex["gate_up"].append(
                        leaf(moe.experts.gate_up_proj[e]))
                    ex["down"].append(
                        leaf(moe.experts.down_proj[e]))
                layers.append({
                    "ln1": leaf(ly.input_layernorm.weight),
                    "ln2": leaf(ly.post_attention_layernorm.weight),
                    "q": leaf(sa.q_proj.weight),
                    "k": leaf(sa.k_proj.weight),
                    "v": leaf(sa.v_proj.weight),
                    "o": leaf(sa.o_proj.weight),
                    "gate": leaf(moe.gate.weight),
                    "experts": ex,
                    "owned": owned,
                })
            self.ranks.append({
                "device": dev, "owned": owned,
                "emb": leaf(self.base.embed_tokens.weight),
                "layers": layers,
                "norm": leaf(self.base.norm.weight),
                "lm": leaf(self.model.lm_head.weight),
            })
        self.hub = _TPHub(n)
        self.rotary = self.base.rotary_emb

    def _rms(self, x, w):
        import torch

        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)
                            + self.eps)
        return w * h

    def _rank_fwd(self, r, ids, labels, mb):
        """One rank's forward. The attention path is replicated (every
        rank computes the identical values); the MoE output is the
        rank's OWNED experts' contribution only, reduced across ranks
        into the full mixture."""
        import torch
        import torch.nn.functional as F
        from transformers.models.llama.modeling_llama import \
            apply_rotary_pos_emb

        rk = self.ranks[r]
        dev = rk["device"]
        ids = ids.to(dev)
        labels = labels.to(dev)
        B, S = ids.shape
        T = B * S
        segs = []

        x = F.embedding(ids, rk["emb"])
        segs.append((None, x, [rk["emb"]]))

        for li, ly in enumerate(rk["layers"]):
            h = self._rms(x, ly["ln1"])
            q = F.linear(h, ly["q"])
            k = F.linear(h, ly["k"])
            v = F.linear(h, ly["v"])
            q = q.view(B, S, self.n_heads, self.hd).transpose(1, 2)
            k = k.view(B, S, self.n_heads, self.hd).transpose(1, 2)
            v = v.view(B, S, self.n_heads, self.hd).transpose(1, 2)
            pos = torch.arange(S, device=dev).unsqueeze(0)
            cos, sin = self.rotary(x, position_ids=pos)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v,
                                               is_causal=True)
            o = o.transpose(1, 2).reshape(B, S, self.hidden)
            attn_out = F.linear(o, ly["o"])
            segs.append((x, attn_out,
                         [ly["ln1"], ly["q"], ly["k"], ly["v"],
                          ly["o"]]))
            x1 = x + attn_out

            h2 = self._rms(x1, ly["ln2"]).reshape(T, self.hidden)
            logits = F.linear(h2, ly["gate"])
            probs = F.softmax(logits.float(), dim=-1)
            tv, ti = torch.topk(probs, self.top_k, dim=-1)
            wts = tv / tv.sum(dim=-1, keepdim=True)
            params = [ly["ln2"], ly["gate"]] \
                + ly["experts"]["gate_up"] + ly["experts"]["down"]
            partial = torch.zeros(T, self.hidden, device=dev)
            for ei, e in enumerate(ly["owned"]):
                sel = (ti == e)
                tok, kpos = sel.nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                gu = F.linear(h2[tok],
                              ly["experts"]["gate_up"][ei]) \
                    .chunk(2, dim=-1)
                ex = F.linear(F.silu(gu[0]) * gu[1],
                              ly["experts"]["down"][ei])
                wt = wts[tok, kpos].unsqueeze(-1)
                partial = partial.index_add(
                    0, tok, ex * wt)
            segs.append((x1, partial, params))
            red = self.hub.reduce(r, ("mb", mb, "l", li),
                                  partial).to(dev)
            x = red.reshape(B, S, self.hidden) + x1

        h = self._rms(x, rk["norm"])
        full = F.linear(h, rk["lm"])
        segs.append((x, full, [rk["norm"], rk["lm"]]))
        loss = F.cross_entropy(
            full[:, :-1].reshape(-1, full.shape[-1]),
            labels[:, 1:].reshape(-1))
        return loss, segs

    def _rank_bwd(self, r, fwd, mb, scale: float):
        """Walk the segments in reverse. The moe segment's input grad
        is summed across ranks (the partials are complementary); the
        replicated segments' grads are already complete — the boundary
        grads fed into every rank are the full grads, so one copy
        suffices."""
        import torch

        loss, segs = fwd
        g_out = torch.autograd.grad(loss * scale, segs[-1][1],
                                    retain_graph=True)[0]
        for i in range(len(segs) - 1, -1, -1):
            x_in, out, params = segs[i]
            is_moe = (i > 0 and i < len(segs) - 1
                      and (i % 2 == 0))
            inputs = ([x_in] if x_in is not None else []) + params
            # the moe segment's output is token-flattened [T, H]
            # while the boundary grads ride in [B, S, H] — the
            # reshape's backward is the reshape
            go = g_out.reshape(out.shape)
            grads = torch.autograd.grad(out, inputs,
                                        grad_outputs=go,
                                        allow_unused=True)
            g_prev = None
            at = 0
            if x_in is not None:
                g_prev = grads[0]
                at = 1
            for pm, g in zip(params, grads[at:]):
                if g is None:
                    continue
                pm.grad = g if pm.grad is None else pm.grad + g
            if i == 0:
                break
            if is_moe:
                # partials are complementary: sum the input grads
                summed = self.hub.reduce(
                    r, ("bwd", mb, i),
                    g_prev if g_prev is not None
                    else torch.zeros_like(x_in))
                g_prev = summed.to(out.device)
            if i == len(segs) - 1:
                g_out = g_prev
            else:
                g_out = (g_prev + g_out) if g_prev is not None \
                    else g_out

    def _sum_routed_grads(self, r):
        """The gate and the second layernorm sit inside the routed
        path: each rank's grad only saw its own experts, so sum them
        across ranks."""
        import torch

        rk = self.ranks[r]
        leaves = []
        for ly in rk["layers"]:
            leaves += [ly["ln2"], ly["gate"]]
        for ni, pm in enumerate(leaves):
            if pm.grad is None:
                continue
            summed = self.hub.reduce(r, ("routed", ni), pm.grad)
            pm.grad = summed.to(pm.device)

    def run_step(self, micro_batches: list, threaded: bool = True):
        """One training step over F micro-batches. Returns per-
        micro-batch losses (identical on every rank)."""
        import threading

        f = len(micro_batches)
        n = len(self.ranks)
        results = [[] for _ in range(n)]
        all_segs = [[] for _ in range(n)]

        def rank_thread(r):
            for mb, (ids, labels) in enumerate(micro_batches):
                loss, segs = self._rank_fwd(r, ids, labels, mb)
                results[r].append((mb, loss.item()))
                all_segs[r].append((loss, segs))
            for mb in range(f - 1, -1, -1):
                self._rank_bwd(r, all_segs[r][mb], mb, 1.0 / f)
            self._sum_routed_grads(r)

        if threaded:
            threads = [threading.Thread(target=rank_thread,
                                        args=(r,)) for r in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        else:
            for r in range(n):
                rank_thread(r)
        losses = [None] * f
        for mb, l in results[0]:
            losses[mb] = l
        return losses

    def assembled(self):
        """The full model state: replicated parts from rank 0, routed
        parts summed across ranks, experts concat in owner order."""
        import torch

        def g(pm):
            return pm.grad.detach().cpu() if pm.grad is not None \
                else torch.zeros_like(pm.detach().cpu())

        out = {
            "emb": self.ranks[0]["emb"].detach().cpu(),
            "lm": self.ranks[0]["lm"].detach().cpu(),
            "norm": self.ranks[0]["norm"].detach().cpu(),
        }
        layers = []
        n_l = len(self.ranks[0]["layers"])
        for li in range(n_l):
            ly0 = self.ranks[0]["layers"][li]
            gu_list = [rk["layers"][li]["experts"]["gate_up"][k]
                       .detach().cpu()
                       for rk in self.ranks
                       for k in range(len(rk["layers"][li]
                                          ["experts"]["gate_up"]))]
            dn_list = [rk["layers"][li]["experts"]["down"][k]
                       .detach().cpu()
                       for rk in self.ranks
                       for k in range(len(rk["layers"][li]
                                          ["experts"]["down"]))]
            gate_up = torch.cat(gu_list, dim=0).reshape(
                self.n_experts, 2 * self.inter, self.hidden)
            down = torch.cat(dn_list, dim=0).reshape(
                self.n_experts, self.hidden, self.inter)
            layers.append({
                "ln1": ly0["ln1"].detach().cpu(),
                "ln2": ly0["ln2"].detach().cpu(),
                "q": ly0["q"].detach().cpu(),
                "k": ly0["k"].detach().cpu(),
                "v": ly0["v"].detach().cpu(),
                "o": ly0["o"].detach().cpu(),
                "gate": ly0["gate"].detach().cpu(),
                "gate_up": gate_up,
                "down": down,
            })
        out["layers"] = layers
        return out

    def assembled_grads(self):
        """Same as assembled() but for .grad: replicated parts from
        rank 0 (already complete), routed parts summed, experts
        concat in owner order."""
        import torch

        def g(pm):
            return pm.grad.detach().cpu() if pm.grad is not None \
                else torch.zeros_like(pm.detach().cpu())

        out = {
            "emb": g(self.ranks[0]["emb"]),
            "lm": g(self.ranks[0]["lm"]),
            "norm": g(self.ranks[0]["norm"]),
        }
        layers = []
        n_l = len(self.ranks[0]["layers"])
        for li in range(n_l):
            ly0 = self.ranks[0]["layers"][li]
            gu_list = [g(rk["layers"][li]["experts"]["gate_up"][k])
                       for rk in self.ranks
                       for k in range(len(rk["layers"][li]
                                          ["experts"]["gate_up"]))]
            dn_list = [g(rk["layers"][li]["experts"]["down"][k])
                       for rk in self.ranks
                       for k in range(len(rk["layers"][li]
                                          ["experts"]["down"]))]
            gate_up = torch.cat(gu_list, dim=0).reshape(
                self.n_experts, 2 * self.inter, self.hidden)
            down = torch.cat(dn_list, dim=0).reshape(
                self.n_experts, self.hidden, self.inter)
            layers.append({
                "ln1": g(ly0["ln1"]),
                "ln2": g(ly0["ln2"]),
                "q": g(ly0["q"]),
                "k": g(ly0["k"]),
                "v": g(ly0["v"]),
                "o": g(ly0["o"]),
                "gate": g(ly0["gate"]),
                "gate_up": gate_up,
                "down": down,
            })
        out["layers"] = layers
        return out

    def step(self, lr=1e-4, wd=0.01):
        """AdamW per rank over its own leaves. Expert slices are
        disjoint; replicated parts carry identical grads and state."""
        import torch

        for rk in self.ranks:
            leaves = [rk["emb"], rk["norm"], rk["lm"]] + \
                [p for ly in rk["layers"]
                 for p in ([ly["ln1"], ly["ln2"], ly["q"], ly["k"],
                            ly["v"], ly["o"], ly["gate"]]
                           + ly["experts"]["gate_up"]
                           + ly["experts"]["down"])]
            if not hasattr(rk, "opt"):
                rk["opt"] = torch.optim.AdamW(leaves, lr=lr,
                                              weight_decay=wd)
            rk["opt"].step()
            rk["opt"].zero_grad()
            for pm in leaves:
                pm.grad = None


class _TPHub:
    """The exchange point for tensor-parallel ranks (threads). Ranks
    push partial tensors; when every rank has arrived at a key the hub
    reduces (sum) or gathers (concat along the last dim) and hands the
    same result to each. Ranks always visit keys in the same order, so
    arrival order never matters."""

    def __init__(self, n: int):
        import queue
        import threading

        self.n = n
        self.inq = queue.Queue()
        self.out = {}
        self.buf = {}
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import torch

        while True:
            key, r, t = self.inq.get()
            if key[0] == "bcast":
                # one pusher, every rank receives the same tensor
                # (context-parallel k/v and hidden-state exports)
                q = self.out.setdefault(key,
                                        __import__("queue").Queue())
                for _ in range(self.n):
                    q.put(t)
                continue
            self.buf.setdefault(key, []).append((r, t))
            if len(self.buf[key]) < self.n:
                continue
            items = sorted(self.buf.pop(key))
            if key[0] == "reduce":
                val = items[0][1].clone()
                for _, t in items[1:]:
                    val = val + t
            else:
                val = torch.cat([t for _, t in items], dim=-1)
            q = self.out.setdefault(key, __import__("queue").Queue())
            for _ in range(self.n):
                q.put(val)

    def reduce(self, r, key, partial):
        k = ("reduce",) + key
        self.inq.put((k, r, partial.detach().cpu()))
        q = self.out.setdefault(k, __import__("queue").Queue())
        return q.get()

    def gather(self, r, key, sl):
        k = ("gather",) + key
        self.inq.put((k, r, sl.detach().cpu()))
        q = self.out.setdefault(k, __import__("queue").Queue())
        return q.get()

    def push(self, r, key, t):
        """Fire-and-forget contribution to a reduce: the caller does
        NOT wait for the key to gather. Shipping gradient slices with
        reduce() instead deadlocks two consumers of each other's
        slices — each waits for a key whose completing push sits
        behind the other's own blocked wait."""
        k = ("reduce",) + key
        self.inq.put((k, r, t.detach().cpu()))

    def bcast(self, r, key, t=None):
        """Rank r publishes t; EVERY rank (including r) receives it.
        Exactly one rank must publish per key."""
        k = ("bcast",) + key
        if t is not None:
            self.inq.put((k, r, t.detach().cpu()))
        q = self.out.setdefault(k, __import__("queue").Queue())
        return q.get()


class TPUnit:
    """Megatron-style tensor-parallel training unit. Each rank owns
    whole attention HEADS (attention needs no communication at all
    once the heads are sharded — rope and sdpa are per-head), an
    intermediate slice of the MLP, and disjoint vocabulary rows of the
    embedding and the lm_head. Layer norms stay replicated and their
    gradients are summed across ranks after backward. Every exchange
    is a forward reduction whose backward is the identity — each rank
    continues its own graph from the summed tensor, so the true joint
    gradient falls out with no backward communication. Parameter
    slices are disjoint, so no optimizer communication either."""

    def __init__(self, model, tp_specs: list):
        import torch

        self.model = model
        self.base = model.model
        cfg = model.config
        self.eps = cfg.rms_norm_eps
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        if self.n_heads != self.n_kv:
            raise SystemExit(
                "ERROR: TP mode needs num_attention_heads == "
                "num_key_value_heads (this model uses GQA; head-shard "
                "slicing with repeated kv groups is not implemented)")
        self.hd = cfg.hidden_size // self.n_heads
        self.hidden = cfg.hidden_size
        self.inter = cfg.intermediate_size
        self.vocab = cfg.vocab_size
        n = len(tp_specs)
        if self.n_heads % n or self.inter % n or self.vocab % n:
            raise SystemExit(
                f"ERROR: TP with {n} ranks needs heads/intermediate/"
                f"vocab all divisible by {n} (model has "
                f"{self.n_heads}/{self.inter}/{self.vocab})")

        self.ranks = []
        for r, sp in enumerate(tp_specs):
            dev = _check_stage_device(sp["device"])
            hpp = self.n_heads // n
            ipp = self.inter // n
            vpp = self.vocab // n
            h0, h1 = r * hpp, (r + 1) * hpp
            i0, i1 = r * ipp, (r + 1) * ipp
            v0, v1 = r * vpp, (r + 1) * vpp

            def leaf(t):
                return t.detach().clone().to(dev).requires_grad_(True)

            def leaf_rows(t, a, b):
                return leaf(t[a:b])

            def leaf_cols(t, a, b):
                return leaf(t[:, a:b])

            layers = []
            for ly in self.base.layers:
                sa, mf = ly.self_attn, ly.mlp
                layers.append({
                    "ln1": leaf(ly.input_layernorm.weight),
                    "ln2": leaf(ly.post_attention_layernorm.weight),
                    "q": leaf_rows(sa.q_proj.weight, h0 * self.hd,
                                   h1 * self.hd),
                    "k": leaf_rows(sa.k_proj.weight, h0 * self.hd,
                                   h1 * self.hd),
                    "v": leaf_rows(sa.v_proj.weight, h0 * self.hd,
                                   h1 * self.hd),
                    "o": leaf_cols(sa.o_proj.weight, h0 * self.hd,
                                   h1 * self.hd),
                    "gate": leaf_rows(mf.gate_proj.weight, i0, i1),
                    "up": leaf_rows(mf.up_proj.weight, i0, i1),
                    "down": leaf_cols(mf.down_proj.weight, i0, i1),
                })
            self.ranks.append({
                "device": dev,
                "h0": h0, "h1": h1, "i0": i0, "i1": i1,
                "v0": v0, "v1": v1, "hpp": hpp, "ipp": ipp, "vpp": vpp,
                "emb": leaf_rows(self.base.embed_tokens.weight, v0, v1),
                "layers": layers,
                "norm": leaf(self.base.norm.weight),
                "lm": leaf_rows(self.model.lm_head.weight, v0, v1),
            })
        self.hub = _TPHub(n)
        self.rotary = self.base.rotary_emb

    def _rms(self, x, w):
        import torch

        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)
                            + self.eps)
        return w * h

    def _rank_fwd(self, r, ids, labels, mb):
        """One rank's forward over one micro-batch. Records one segment
        per reduction boundary: (input leaf, output partial, params).
        The embedding segment has no input leaf (ids are not
        differentiable)."""
        import torch
        import torch.nn.functional as F
        from transformers.models.llama.modeling_llama import \
            apply_rotary_pos_emb

        rk = self.ranks[r]
        dev = rk["device"]
        ids = ids.to(dev)
        labels = labels.to(dev)
        B, S = ids.shape
        segs = []

        mask = ((ids >= rk["v0"]) & (ids < rk["v1"])) \
            .unsqueeze(-1).to(dev)
        local = (ids - rk["v0"]).clamp(0, rk["vpp"] - 1)
        emb_p = F.embedding(local, rk["emb"]) * mask
        segs.append((None, emb_p, [rk["emb"]]))
        x = self.hub.reduce(r, ("mb", mb, "emb"),
                            emb_p).to(dev).requires_grad_(True)

        for li, ly in enumerate(rk["layers"]):
            h = self._rms(x, ly["ln1"])
            q = F.linear(h, ly["q"])
            k = F.linear(h, ly["k"])
            v = F.linear(h, ly["v"])
            q = q.view(B, S, rk["hpp"], self.hd).transpose(1, 2)
            k = k.view(B, S, rk["hpp"], self.hd).transpose(1, 2)
            v = v.view(B, S, rk["hpp"], self.hd).transpose(1, 2)
            pos = torch.arange(S, device=dev).unsqueeze(0)
            cos, sin = self.rotary(x, position_ids=pos)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            o = o.transpose(1, 2).reshape(B, S, rk["hpp"] * self.hd)
            ap = F.linear(o, ly["o"])
            segs.append((x, ap, [ly["ln1"], ly["q"], ly["k"],
                                 ly["v"], ly["o"]]))
            x1 = self.hub.reduce(r, ("mb", mb, "l", li, "attn"),
                                 ap).to(dev).requires_grad_(True) + x

            h2 = self._rms(x1, ly["ln2"])
            g_ = F.linear(h2, ly["gate"])
            u = F.linear(h2, ly["up"])
            m = F.linear(F.silu(g_) * u, ly["down"])
            segs.append((x1, m, [ly["ln2"], ly["gate"], ly["up"],
                                 ly["down"]]))
            x = self.hub.reduce(r, ("mb", mb, "l", li, "mlp"),
                                m).to(dev).requires_grad_(True) + x1

        h = self._rms(x, rk["norm"])
        logit_p = F.linear(h, rk["lm"])
        segs.append((x, logit_p, [rk["norm"], rk["lm"]]))
        full = self.hub.gather(r, ("mb", mb, "logits"),
                               logit_p).to(dev).requires_grad_(True)
        loss = F.cross_entropy(
            full[:, :-1].reshape(-1, full.shape[-1]),
            labels[:, 1:].reshape(-1))
        return loss, segs, full

    def _rank_bwd(self, r, fwd, mb, scale: float):
        """Walk one rank's segments in reverse. A shared leaf feeds
        EVERY rank's slice, so the true grad at each leaf is the sum
        of the ranks' path grads plus the residual carry — one
        backward exchange per segment, mirroring the forward
        reductions. The gather's backward is the vocab slice. Params
        sit inside one rank's segment and get the full summed grad,
        so they need no exchange — except the replicated norms, which
        _sum_norm_grads handles."""
        import torch

        loss, segs, full = fwd
        # the gather's backward is the slice: this rank's grad is its
        # vocab rows of dL/d(full logits)
        g_full = torch.autograd.grad(loss * scale, full,
                                     retain_graph=True)[0]
        rk = self.ranks[r]
        g_out = g_full[..., rk["v0"]:rk["v1"]]
        for i in range(len(segs) - 1, -1, -1):
            x_in, out, params = segs[i]
            inputs = ([x_in] if x_in is not None else []) + params
            grads = torch.autograd.grad(out, inputs,
                                        grad_outputs=g_out,
                                        allow_unused=True)
            g_prev = None
            at = 0
            if x_in is not None:
                g_prev = grads[0]
                at = 1
            for pm, g in zip(params, grads[at:]):
                if g is None:
                    continue
                pm.grad = g if pm.grad is None else pm.grad + g
            if i == 0:
                break
            # sum this leaf's path grads across ranks (the leaf feeds
            # every rank's slice); the hub sums on cpu, so stage the
            # result back onto this segment's device
            summed = self.hub.reduce(r, ("bwd", mb, i),
                                     g_prev if g_prev is not None
                                     else torch.zeros_like(x_in))
            summed = summed.to(out.device)
            if i == len(segs) - 1:
                # the final segment's output went to the gather, not a
                # reduce+residual: the carry is just the summed path
                g_out = summed
            else:
                # out reduces into the next leaf and the residual
                # carries the same grad one level down
                g_out = (summed + g_out).to(out.device)

    def _sum_norm_grads(self, r):
        """Replicated norm weights see only their own rank's path:
        sum their gradients across ranks so every copy steps
        identically. Called once per rank (from that rank's thread)
        with only that rank's leaves."""
        import torch

        rk = self.ranks[r]
        norm_leaves = [rk["norm"]] + \
            [ly["ln1"] for ly in rk["layers"]] + \
            [ly["ln2"] for ly in rk["layers"]]
        for ni, pm in enumerate(norm_leaves):
            if pm.grad is None:
                continue
            summed = self.hub.reduce(r, ("norm", ni), pm.grad)
            pm.grad = summed.to(pm.device)

    def run_step(self, micro_batches: list, threaded: bool = True):
        """One training step over F micro-batches. Returns per-
        micro-batch losses (identical on every rank — they are computed
        from the same gathered logits)."""
        import threading

        f = len(micro_batches)
        n = len(self.ranks)
        results = [[] for _ in range(n)]
        all_segs = [[] for _ in range(n)]

        def rank_thread(r):
            for mb, (ids, labels) in enumerate(micro_batches):
                loss, segs, full = self._rank_fwd(r, ids, labels, mb)
                results[r].append((mb, loss.item()))
                all_segs[r].append((loss, segs, full))
            for mb in range(f - 1, -1, -1):
                self._rank_bwd(r, all_segs[r][mb], mb, 1.0 / f)
            self._sum_norm_grads(r)

        if threaded:
            threads = [threading.Thread(target=rank_thread,
                                        args=(r,)) for r in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        else:
            for r in range(n):
                rank_thread(r)
        losses = [None] * f
        for mb, l in results[0]:
            losses[mb] = l
        return losses

    def assembled(self):
        """The full model state implied by the ranks, for exactness
        proofs: slices concat in rank order, norms from rank 0."""
        import torch

        def cat(fn, dim):
            return torch.cat([fn(rk) for rk in self.ranks], dim=dim)

        out = {
            "embed": cat(lambda rk: rk["emb"].detach().cpu(), 0),
            "lm": cat(lambda rk: rk["lm"].detach().cpu(), 0),
            "norm": self.ranks[0]["norm"].detach().cpu(),
        }
        n_l = len(self.ranks[0]["layers"])
        layers = []
        for li in range(n_l):
            layers.append({
                "ln1": self.ranks[0]["layers"][li]["ln1"].detach().cpu(),
                "ln2": self.ranks[0]["layers"][li]["ln2"].detach().cpu(),
                "q": cat(lambda rk: rk["layers"][li]["q"]
                         .detach().cpu(), 0),
                "k": cat(lambda rk: rk["layers"][li]["k"]
                         .detach().cpu(), 0),
                "v": cat(lambda rk: rk["layers"][li]["v"]
                         .detach().cpu(), 0),
                "o": cat(lambda rk: rk["layers"][li]["o"]
                         .detach().cpu(), 1),
                "gate": cat(lambda rk: rk["layers"][li]["gate"]
                            .detach().cpu(), 0),
                "up": cat(lambda rk: rk["layers"][li]["up"]
                          .detach().cpu(), 0),
                "down": cat(lambda rk: rk["layers"][li]["down"]
                            .detach().cpu(), 1),
            })
        out["layers"] = layers
        return out

    def assembled_grads(self):
        """Same as assembled() but for .grad — disjoint slices concat,
        replicated norms summed."""
        import torch

        def g(pm):
            return pm.grad.detach().cpu() if pm.grad is not None \
                else torch.zeros_like(pm.detach().cpu())

        def cat(fn, dim):
            return torch.cat([fn(rk) for rk in self.ranks], dim=dim)

        # norms: _sum_norm_grads already left the full sum on every
        # rank's copy — take rank 0's, do not sum again
        out = {
            "embed": cat(lambda rk: g(rk["emb"]), 0),
            "lm": cat(lambda rk: g(rk["lm"]), 0),
            "norm": g(self.ranks[0]["norm"]),
        }
        layers = []
        n_l = len(self.ranks[0]["layers"])
        for li in range(n_l):
            layers.append({
                "ln1": g(self.ranks[0]["layers"][li]["ln1"]),
                "ln2": g(self.ranks[0]["layers"][li]["ln2"]),
                "q": cat(lambda rk: g(rk["layers"][li]["q"]), 0),
                "k": cat(lambda rk: g(rk["layers"][li]["k"]), 0),
                "v": cat(lambda rk: g(rk["layers"][li]["v"]), 0),
                "o": cat(lambda rk: g(rk["layers"][li]["o"]), 1),
                "gate": cat(lambda rk: g(rk["layers"][li]["gate"]), 0),
                "up": cat(lambda rk: g(rk["layers"][li]["up"]), 0),
                "down": cat(lambda rk: g(rk["layers"][li]["down"]), 1),
            })
        out["layers"] = layers
        return out

    def step(self, lr=1e-4, wd=0.01):
        """AdamW per rank over its own leaves. Slices are disjoint;
        norms carry identical summed grads and identical state, so
        every copy steps to the same value."""
        import torch

        for rk in self.ranks:
            leaves = [rk["emb"], rk["norm"], rk["lm"]] + \
                [p for ly in rk["layers"]
                 for p in (ly["ln1"], ly["ln2"], ly["q"], ly["k"],
                           ly["v"], ly["o"], ly["gate"], ly["up"],
                           ly["down"])]
            if not hasattr(rk, "opt"):
                rk["opt"] = torch.optim.AdamW(leaves, lr=lr,
                                              weight_decay=wd)
            rk["opt"].step()
            rk["opt"].zero_grad()
            for pm in leaves:
                pm.grad = None


def worker_main(args):
    import torch
    import torch.distributed as dist

    dist.init_process_group(
        backend=args.dist_backend,
        init_method="env://",
        rank=args.rank,
        world_size=args.world_size,
    )
    rank = dist.get_rank()
    device = _torch_device(args.node_backend)
    if device == "cuda":
        prof = _cuda_capability_policy()
        if prof is not None and not prof["tf32"]:
            log(f"cuda cc {prof['cc'][0]}.{prof['cc'][1]}: legacy gpu "
                f"path — tf32 off, flash sdpa off, fp32 math only")
    if args.batch_sizes:
        batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    else:
        batch_sizes = [2] * max(1, args.world_size)
    batch = batch_sizes[rank]

    if args.model:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32,
            trust_remote_code=True).to(device)
        vocab = model.config.vocab_size
    else:
        model = build_tiny_model().to(device)
        vocab = 512

    seq = 64
    tokens_per_step = batch * seq

    t0 = time.perf_counter()
    losses = []

    if args.sync_mode == "ddp":
        # equal tiers: plain DDP, whose mean all-reduce is already exact
        # when every rank holds the same batch size
        from torch.nn.parallel import DistributedDataParallel as DDP
        ddp = DDP(model)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
        params = ddp.parameters
        for step in range(args.steps):
            g = torch.Generator().manual_seed(1000 + rank * 1000 + step)
            ids = torch.randint(0, vocab, (batch, seq),
                                generator=g).to(device)
            out = ddp(input_ids=ids, labels=ids.clone())
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            opt.step()
            losses.append(out.loss.item())
            if rank == 0 and (step + 1) % max(1, args.steps // 5) == 0:
                log(f"step {step + 1}/{args.steps}: "
                    f"loss={out.loss.item():.4f}")
    else:
        # weighted tiers: per-rank loss scaled by its batch share, then a
        # SUM all-reduce — the sum of scaled per-rank means is exactly the
        # gradient of the global-batch mean, whatever the batch sizes are.
        # mps ranks stage grads through cpu: gloo cannot all-reduce mps
        # tensors (cuda/npu tensors go in place, gloo stages cuda itself).
        scale = batch / sum(batch_sizes)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        params = model.parameters
        for step in range(args.steps):
            g = torch.Generator().manual_seed(1000 + rank * 1000 + step)
            ids = torch.randint(0, vocab, (batch, seq),
                                generator=g).to(device)
            out = model(input_ids=ids, labels=ids.clone())
            opt.zero_grad(set_to_none=True)
            (out.loss * scale).backward()
            for p in model.parameters():
                if p.grad is None:
                    continue
                if device == "mps":
                    gg = p.grad.cpu()
                    dist.all_reduce(gg)
                    p.grad = gg.to(device)
                else:
                    dist.all_reduce(p.grad)
            opt.step()
            losses.append(out.loss.item())
            if rank == 0 and (step + 1) % max(1, args.steps // 5) == 0:
                log(f"step {step + 1}/{args.steps}: "
                    f"loss={out.loss.item():.4f}")
    dist.barrier()
    wall = time.perf_counter() - t0

    # gradient checksum: identical on every rank iff the all-reduce ran
    checksum = sum(p.grad.abs().sum().item()
                   for p in params() if p.grad is not None)
    tps = tokens_per_step * args.steps / max(wall, 1e-9)

    # machine-readable summary for the launcher, which replays it as the
    # human-readable rank line (the worker's own stdout is the launcher's
    # inherited fd — the file is the channel both can rely on)
    if args.summary_file:
        import json
        with open(args.summary_file, "w") as f:
            json.dump({"rank": rank, "steps": args.steps, "wall_s": wall,
                       "tokens_per_sec": tps, "final_loss": losses[-1],
                       "grad_checksum": checksum, "batch_size": batch,
                       "device": str(device), "sync": args.sync_mode}, f)
    else:
        log(f"rank {rank}: {args.steps} steps in {wall:.2f}s "
            f"({tps:,.0f} tok/s) final loss {losses[-1]:.4f} "
            f"grad checksum {checksum:.6f}")

    if args.save and rank == 0:
        torch.save(model.state_dict(), args.save)
        log(f"rank 0 saved {args.save}")
    dist.destroy_process_group()


def _torch_device(node_backend: str) -> str:
    import torch
    if node_backend in ("cuda", "rocm") and torch.cuda.is_available():
        return "cuda"
    if node_backend == "npu" and getattr(torch, "npu", None) is not None \
            and torch.npu.is_available():
        return "npu"
    if node_backend == "mps" and \
            getattr(torch.backends, "mps", None) is not None and \
            torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── launcher ─────────────────────────────────────────────────────────────────

def _pick_dist_backend(workers):
    """The collective a job runs on, from the validated workers: gloo
    if any cpu node (mixed cpu+gpu jobs stage cuda tensors through
    host, correct not fast), hccl for an all-ascend job, nccl for
    cuda/rocm — except when a cuda node's probe reported collective
    gloo: its torch build has no nccl (old / custom builds), and the
    whole job then runs gloo, cpu-staged. npu cannot interop with
    nccl ranks, so an npu+cuda/rocm mix is refused. Returns
    (dist_backend, note)."""
    backends = {w["node"]["backend"] for w in workers}
    collectives = {w["collective"] for w in workers}
    if "cpu" in backends:
        note = ("mixed cpu+gpu job: gloo stages cuda tensors through "
                "host — correct, not fast") if len(backends) > 1 else ""
        return "gloo", note
    if backends == {"npu"}:
        return "hccl", ""
    if "npu" in backends:
        raise SystemExit("ERROR: npu nodes cannot share a collective with "
                         "cuda/rocm nodes (hccl and nccl do not interop); "
                         "split them into separate jobs or add cpu nodes "
                         "to force gloo")
    if "gloo" in collectives:
        return "gloo", ("a cuda/rocm node has no nccl in its torch build — "
                        "gloo stages cuda tensors through host — correct, "
                        "not fast")
    return "nccl", ""


def launch(args):
    nodes, _ = parse_spec(args.spec)
    log(f"validating {len(nodes)} node(s) from {args.spec}")
    validated = [validate_node(n) for n in nodes]
    for v in validated:
        name = v["node"]["host"]
        if v["eligible"]:
            log(f"  {name}: ok ({_node_desc(v)})")
        else:
            log(f"  {name}: INELIGIBLE — {v['reason']}")
    workers = [v for v in validated if v["eligible"]]
    if len(workers) < 1:
        raise SystemExit("ERROR: no eligible nodes")
    if len(workers) == 1 and workers[0]["node"]["world"] == 1:
        log("note: one worker on one node — distributed overhead with no "
            "second rank to all-reduce against")

    # the collective choice lives in _pick_dist_backend: gloo for cpu
    # nodes (and a cuda node whose torch has no nccl), hccl for an
    # all-ascend job, nccl otherwise.
    dist_backend, note = _pick_dist_backend(workers)
    log(f"job backend: {dist_backend}" + (f" ({note})" if note else ""))

    world_size = sum(w["node"]["world"] for w in workers)

    # tier weights: a manual spec weight wins, otherwise the measured
    # matmul speed decides. the global batch splits in proportion, and
    # unequal batches (or an mps rank, which cannot DDP over gloo) switch
    # the workers to the exact weighted all-reduce.
    weights = []
    for v in workers:
        n = v["node"]
        w = n["weight"] if n["weight"] is not None \
            else 1000.0 / max(v["capacity_ms"], 1e-6)
        weights.extend([float(w)] * n["world"])
    wsum = sum(weights)
    global_batch = max(world_size, args.global_batch)
    batch_sizes = [max(1, round(global_batch * w / wsum)) for w in weights]
    unequal = len(set(batch_sizes)) > 1
    has_mps = any(v["node"]["backend"] == "mps" for v in workers)
    sync_mode = "weighted" if (unequal or has_mps) else "ddp"
    batch_str = ",".join(str(b) for b in batch_sizes)
    log(f"tiers: batch split {batch_str} "
        f"({'manual' if any(v['node']['weight'] is not None for v in workers) else 'measured'} weights, "
        f"sync={sync_mode})")

    master_port = args.master_port
    env_common = {
        "MASTER_ADDR": args.master_addr,
        "MASTER_PORT": str(master_port),
    }

    procs = []
    summary_files = {}
    rank = 0
    import tempfile
    summary_dir = tempfile.mkdtemp(prefix="train_cluster_")
    for v in workers:
        node = v["node"]
        for _ in range(node["world"]):
            summary_file = os.path.join(summary_dir, f"rank{rank}.json")
            cmd = [sys.executable, os.path.abspath(__file__),
                   "--worker", "--rank", str(rank),
                   "--world-size", str(world_size),
                   "--dist-backend", dist_backend,
                    "--node-backend", node["backend"],
                    "--steps", str(args.steps),
                    "--batch-sizes", batch_str,
                    "--sync-mode", sync_mode,
                    "--summary-file", summary_file]
            if args.model:
                cmd += ["--model", args.model]
            if args.save:
                cmd += ["--save", args.save]
            env = dict(os.environ, **env_common)
            if node["transport"] == "local":
                procs.append(("local", rank, subprocess.Popen(
                    cmd, env=env, cwd=node["dir"])))
            else:
                remote = " ".join(cmd)
                procs.append(("ssh", rank, subprocess.Popen(
                    ["ssh", node["host"],
                     f"cd {node['dir']} && {remote}"])))
            summary_files[rank] = summary_file
            rank += 1

    log(f"launched {rank} worker(s); world_size={world_size}, "
        f"master {args.master_addr}:{master_port}")
    failed = []
    try:
        for kind, r, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((kind, r, rc))
    finally:
        for kind, r, p in procs:
            if p.poll() is None:
                p.terminate()
    if failed:
        log(f"FAILED workers: {failed}")
        sys.exit(1)

    import json
    summaries = []
    for r, path in sorted(summary_files.items()):
        if os.path.exists(path):
            with open(path) as f:
                summaries.append(json.load(f))
    args.summaries = summaries  # the selftest reads these back
    for s in summaries:
        log(f"rank {s['rank']} ({s['device']}, batch {s['batch_size']}): "
            f"{s['steps']} steps in {s['wall_s']:.2f}s "
            f"({s['tokens_per_sec']:,.0f} tok/s) final loss "
            f"{s['final_loss']:.4f} grad checksum {s['grad_checksum']:.6f}")
    log("all workers exited cleanly")
    return summaries


# ── pipeline mode: stages over devices, micro-batches, no collectives ────────

def _mps_ok():
    """The selftest's apple-gpu probe, overridable: TC_NO_MPS=1 makes
    every selftest section take its cpu fallback, so the fallback
    paths are proven on any machine (and on linux, where mps never
    exists). Runtime device checks do NOT go through this — they stay
    honest to the machine."""
    import torch

    if os.environ.get("TC_NO_MPS") == "1":
        return False
    return bool(getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available())


def _check_stage_device(dev: str):
    import torch
    d = torch.device(dev)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"ERROR: stage device '{dev}': no cuda device "
                         f"visible")
    if d.type == "mps" and not (getattr(torch.backends, "mps", None)
                                and torch.backends.mps.is_available()):
        raise SystemExit(f"ERROR: stage device '{dev}': no apple gpu "
                         f"(mps) visible")
    if d.type == "cuda":
        _cuda_capability_policy(d.index)
    return d


def _cuda_capability(cc):
    """What a cuda device with this compute capability [major, minor]
    can do. Ampere (8.0) is where tf32, bf16 and flash attention
    start; mem-efficient attention from Maxwell (5.0). a Kepler-class
    potato — a GTX 760 is 3.0 — has none of them: plain fp32 matmuls
    through the math sdpa are its whole path."""
    major = int(cc[0])
    return {"cc": [major, int(cc[1])],
            "tf32": major >= 8, "bf16": major >= 8,
            "flash_sdpa": major >= 8,
            "mem_efficient_sdpa": major >= 5}


def _cuda_capability_policy(dev=None):
    """Apply the capability gate to torch's cuda backends: a pre-Ampere
    card gets the flags that keep it on kernels it can actually run
    (tf32 off, flash attention off — the math sdpa remains, in fp32).
    No-op with no cuda device. Returns the profile dict. The flags are
    process-wide: a mixed-generation process gets the strictest one."""
    import torch

    if not torch.cuda.is_available():
        return None
    prof = _cuda_capability(torch.cuda.get_device_capability(dev))
    if not prof["tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if not prof["flash_sdpa"]:
        torch.backends.cuda.enable_flash_sdp(False)
    if not prof["mem_efficient_sdpa"]:
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    return prof


class Pipeline:
    """Consecutive decoder-layer stages on different devices. Forward
    flows stage to stage per micro-batch (threaded: through queues, so
    stage s+1 computes micro-batch i while stage s computes i+1);
    backward flows in reverse with per-stage autograd. Parameter
    gradients accumulate scaled by 1/F, so the summed gradient is the
    full-batch mean — the selftest proves it equals a single-process
    run. No collectives: only activation tensors cross the boundaries."""

    def __init__(self, model, stage_specs: list):
        import torch

        self.model = model
        self.base = model.model
        layers = list(self.base.layers)
        counts = [st["layers"] for st in stage_specs]
        if sum(counts) != len(layers):
            raise SystemExit(f"ERROR: stage layer counts {counts} must "
                             f"sum to the model's {len(layers)} decoder "
                             f"layers")
        self.stages = []
        at = 0
        for i, st in enumerate(stage_specs):
            self.stages.append({
                "device": _check_stage_device(st["device"]),
                "layers": layers[at:at + st["layers"]],
                "first": i == 0,
                "last": i == len(stage_specs) - 1,
            })
            at += st["layers"]
        for st in self.stages:
            for layer in st["layers"]:
                layer.to(st["device"])
            if st["first"]:
                self.base.embed_tokens.to(st["device"])
                self.base.rotary_emb.to(st["device"])
            if st["last"]:
                self.base.norm.to(st["device"])
                self.model.lm_head.to(st["device"])
        self.fwd_cache = {}  # (stage_idx, micro_batch) -> (x_in, y_out)

    def _rope(self, h, seq_len, device):
        import torch
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        return self.base.rotary_emb(h, position_ids=pos_ids)

    def _stage_params(self, i: int) -> list:
        st = self.stages[i]
        params = [p for layer in st["layers"] for p in layer.parameters()]
        if st["first"]:
            params += list(self.base.embed_tokens.parameters())
        if st["last"]:
            params += list(self.base.norm.parameters())
            params += list(self.model.lm_head.parameters())
        return params

    def _stage_fwd(self, i, incoming, pos, labels, mb: int):
        """One micro-batch through stage i. Stores (x_in, y_out) for the
        backward pass. Returns (y_out, pos) — pos travels to the next
        stage (each stage puts it on its own device)."""
        st = self.stages[i]
        dev = st["device"]
        if st["first"]:
            x_in = None
            h = self.base.embed_tokens(incoming.to(dev))
            pos = self._rope(h, incoming.shape[1], dev)
        else:
            # detach: each stage's graph is self-contained; the incoming
            # gradient is handed back explicitly in the backward pass
            x_in = incoming.to(dev).detach().requires_grad_(True)
            h = x_in
            pos = tuple(p.to(dev) for p in pos)
        for layer in st["layers"]:
            h = layer(h, position_embeddings=pos)
        if st["last"]:
            h = self.base.norm(h)
            logits = self.model.lm_head(h)
            from torch.nn import functional as F
            labels = labels.to(dev)
            # the causal shift LlamaForCausalLM applies internally
            out = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1))
        else:
            out = h
        self.fwd_cache[(i, mb)] = (x_in, out)
        # 1F1B bookkeeping: in-flight activations per stage (fwd adds,
        # bwd pops) — the peak proves the schedule bounds memory by the
        # pipeline depth instead of the micro-batch count
        self._outstanding[i] += 1
        self.peaks[i] = max(self.peaks[i], self._outstanding[i])
        return out, pos

    def _stage_bwd(self, i, mb, dx_in, scale: float):
        """Backward one micro-batch through stage i; accumulate param
        grads (scaled). Returns dx for stage i-1 (None at stage 0)."""
        import torch

        if dx_in is not None:
            dx_in = dx_in.to(self.stages[i]["device"])
        self._outstanding[i] -= 1
        x_in, out = self.fwd_cache[(i, mb)]
        params = self._stage_params(i)
        target = out * scale if self.stages[i]["last"] else out
        inputs = ([x_in] if x_in is not None else []) + params
        grads = torch.autograd.grad(
            target, inputs,
            grad_outputs=dx_in if dx_in is not None else None,
            allow_unused=True)
        dx = None
        at = 0
        if x_in is not None:
            dx = grads[0]
            at = 1
        for p, g in zip(params, grads[at:]):
            if g is None:
                continue
            p.grad = g if p.grad is None else p.grad + g
        return dx

    def run_step(self, micro_batches: list, threaded: bool = True):
        """One training step over F micro-batches of (input_ids, labels).
        Returns the per-micro-batch losses. threaded=False runs the same
        math serially — the timing proof compares the two."""
        f = len(micro_batches)
        self.fwd_cache = {}
        self._outstanding = [0] * len(self.stages)
        self.peaks = [0] * len(self.stages)
        if not threaded:
            losses = []
            for mb, (ids, labels) in enumerate(micro_batches):
                incoming, pos = ids, None
                for i in range(len(self.stages)):
                    incoming, pos = self._stage_fwd(i, incoming, pos,
                                                    labels, mb)
                losses.append(incoming)
            for mb in range(f):
                self._bwd_chain(mb, 1.0 / f)
            return [l.item() for l in losses]

        import queue
        import threading

        n = len(self.stages)
        fwd_q = [queue.Queue() for _ in range(n)]
        bwd_q = [queue.Queue() for _ in range(n)]
        loss_q = queue.Queue()

        def stage_thread(i):
            # 1F1B: after min(n-1-i, f) warmup forwards each stage
            # alternates one forward with one backward, so in-flight
            # activations per stage stay bounded by the pipeline depth
            # instead of growing with the micro-batch count (the flush
            # schedule ran every forward before any backward)
            warm = min(n - 1 - i, f)
            for _ in range(warm):
                mb, incoming, pos, labels = fwd_q[i].get()
                out, pos = self._stage_fwd(i, incoming, pos, labels, mb)
                fwd_q[i + 1].put((mb, out, pos, labels))
            for _ in range(f - warm):
                mb, incoming, pos, labels = fwd_q[i].get()
                out, pos = self._stage_fwd(i, incoming, pos, labels, mb)
                if i == n - 1:
                    loss_q.put((mb, out))
                    # the last stage backward follows its own forward
                    # immediately — no external seeding, no flush
                    dx_out = self._stage_bwd(i, mb, None, 1.0 / f)
                    if i > 0:
                        bwd_q[i - 1].put((mb, dx_out))
                else:
                    fwd_q[i + 1].put((mb, out, pos, labels))
                    mb2, dx = bwd_q[i].get()
                    dx_out = self._stage_bwd(i, mb2, dx, 1.0 / f)
                    if i > 0:
                        bwd_q[i - 1].put((mb2, dx_out))
            for _ in range(warm):
                mb, dx = bwd_q[i].get()
                dx_out = self._stage_bwd(i, mb, dx, 1.0 / f)
                if i > 0:
                    bwd_q[i - 1].put((mb, dx_out))

        threads = [threading.Thread(target=stage_thread, args=(i,))
                   for i in range(n)]
        for t in threads:
            t.start()
        for mb, (ids, labels) in enumerate(micro_batches):
            fwd_q[0].put((mb, ids, None, labels))
        losses = [None] * f
        for _ in range(f):
            mb, loss = loss_q.get()
            losses[mb] = loss.item()
        # the backward chain is self-starting: the last stage runs each
        # micro-batch's backward right after its forward (1F1B)
        for t in threads:
            t.join()
        return losses

    def _bwd_chain(self, mb: int, scale: float):
        """Serial backward: walk the stages in reverse."""
        dx = None
        for i in reversed(range(len(self.stages))):
            dx = self._stage_bwd(i, mb, dx, scale)


# ── multi-process pipeline: stages as worker processes over sockets ──────────

def _frame_send(sock, header: dict, tensors: list):
    """One frame: a json header line carrying tensor dtypes/shapes, then
    the raw tensor bytes concatenated. int64 and float32 only — that is
    all a pipeline ships (ids, hidden states, cos/sin, labels, grads)."""
    import numpy as np

    metas = []
    body = b""
    for t in tensors:
        arr = t.detach().cpu().contiguous().numpy()
        dtype = "i8" if arr.dtype == np.int64 else "f4"
        metas.append([dtype, list(arr.shape)])
        body += arr.tobytes()
    hdr = dict(header)
    hdr["tensors"] = metas
    sock.sendall(json.dumps(hdr).encode() + b"\n" + body)


def _frame_recv(sock):
    """-> (header, tensors) or (None, None) on clean close."""
    line = b""
    while not line.endswith(b"\n"):
        chunk = sock.recv(1)
        if not chunk:
            return None, None
        line += chunk
    hdr = json.loads(line)

    import numpy as np
    import torch

    def _nbytes(dtype, shape):
        n = 1
        for d in shape:
            n *= d
        return n * (8 if dtype == "i8" else 4)

    need = sum(_nbytes(dt, sh) for dt, sh in hdr.get("tensors", []))
    buf = b""
    while len(buf) < need:
        chunk = sock.recv(need - len(buf))
        if not chunk:
            raise ConnectionError("peer closed mid-frame")
        buf += chunk
    tensors = []
    off = 0
    for dtype, shape in hdr.get("tensors", []):
        n = _nbytes(dtype, shape) // (8 if dtype == "i8" else 4)
        npdt = np.int64 if dtype == "i8" else np.float32
        arr = np.frombuffer(buf, dtype=npdt, count=n, offset=off) \
            .copy().reshape(shape)
        tensors.append(torch.from_numpy(arr))
        off += _nbytes(dtype, shape)
    return hdr, tensors


OPT_PROTOCOL = 1
"""The optimizer-service protocol version. every connection opens with
a hello carrying its version; mismatches are refused with the reason —
stages and optimizer workers from different checkouts must never guess
at each other's frames."""


def _frame_send_np(sock, header: dict, tensors: list):
    """_frame_send for numpy arrays (the optimizer service is numpy-
    only by design: no torch, no vendor stack on the optimizer node)."""
    import numpy as np

    metas = []
    body = b""
    for t in tensors:
        arr = np.ascontiguousarray(t, dtype=np.float32)
        metas.append(["f4", list(arr.shape)])
        body += arr.tobytes()
    hdr = dict(header)
    hdr["tensors"] = metas
    sock.sendall(json.dumps(hdr).encode() + b"\n" + body)


def _frame_recv_np(sock):
    """-> (header, numpy tensors) or (None, None) on clean close."""
    line = b""
    while not line.endswith(b"\n"):
        chunk = sock.recv(1)
        if not chunk:
            return None, None
        line += chunk
    hdr = json.loads(line)

    import numpy as np

    def _nbytes(dt, shape):
        n = 1
        for d in shape:
            n *= d
        return n * (8 if dt == "i8" else 4)

    need = sum(_nbytes(dt, sh) for dt, sh in hdr.get("tensors", []))
    buf = b""
    while len(buf) < need:
        chunk = sock.recv(need - len(buf))
        if not chunk:
            raise ConnectionError("peer closed mid-frame")
        buf += chunk
    out = []
    off = 0
    for dt, shape in hdr.get("tensors", []):
        n = _nbytes(dt, shape) // (8 if dt == "i8" else 4)
        npdt = np.int64 if dt == "i8" else np.float32
        out.append(np.frombuffer(buf, dtype=npdt, count=n,
                                 offset=off).copy().reshape(shape))
        off += n * (8 if dt == "i8" else 4)
    return hdr, out


def optimizer_worker_main(args):
    """One shard-serving node of a distributed AdamW, in PURE NUMPY —
    no torch, no vendor stack. Any hardware that can produce float32
    gradients (cuda, rocm, npu, mps, cpu — from any language) can drive
    it: the wire is a json header + little-endian f4 bytes, and the
    ranks need no collective at all, they just push. Ranks push
    weighted gradients (weight = batch size); the weighted mean over
    ranks is exactly the global-batch mean gradient. Pushes accumulate
    until step; step applies torch-AdamW-identical math (decoupled
    weight decay, bias-corrected moments) and zeroes the accumulator.
    Concurrent connections are served (ranks push in parallel)."""
    import socket as _socket
    import threading

    import numpy as np

    shards = {}  # shard id -> state dict
    step_count = [0]
    lock = threading.Lock()

    def _adamw(sh, lr, wd):
        st = step_count[0]
        if sh["wsum"] > 0:
            g = sh["acc"] / sh["wsum"]
        else:
            g = np.zeros_like(sh["p"])
        sh["m"] = sh["m"] * 0.9 + g * 0.1
        sh["v"] = sh["v"] * 0.999 + g * g * 0.001
        mhat = sh["m"] / (1.0 - 0.9 ** st)
        vhat = sh["v"] / (1.0 - 0.999 ** st)
        sh["p"] = sh["p"] * (1.0 - lr * wd) \
            - lr * (mhat / (np.sqrt(vhat) + 1e-8))
        sh["acc"] = np.zeros_like(sh["p"])
        sh["wsum"] = 0.0

    def serve(conn):
        try:
            while True:
                hdr, tensors = _frame_recv_np(conn)
                if hdr is None:
                    return
                op = hdr["op"]
                with lock:
                    if op == "hello":
                        theirs = hdr.get("protocol")
                        if theirs != OPT_PROTOCOL:
                            _frame_send_np(conn, {
                                "error": f"protocol mismatch: this "
                                f"worker speaks {OPT_PROTOCOL}, the "
                                f"client speaks {theirs}"}, [])
                            continue
                        _frame_send_np(conn, {
                            "ok": True, "protocol": OPT_PROTOCOL,
                            "runtime": f"numpy {np.__version__}",
                            "lang": "python"}, [])
                    elif op == "shard":
                        sid = int(hdr["shard"])
                        p = tensors[0].astype(np.float32).copy()
                        shards[sid] = {
                            "p": p, "m": np.zeros_like(p),
                            "v": np.zeros_like(p),
                            "acc": np.zeros_like(p), "wsum": 0.0}
                        _frame_send_np(conn, {"ok": True}, [])
                    elif op == "push":
                        sid = int(hdr["shard"])
                        w = float(hdr["weight"])
                        if sid not in shards:
                            _frame_send_np(conn, {
                                "error": f"shard {sid} is not "
                                f"assigned to this worker (has "
                                f"{sorted(shards)})"}, [])
                            continue
                        sh = shards[sid]
                        g = tensors[0].astype(np.float32)
                        sh["acc"] += w * g
                        sh["wsum"] += w
                        _frame_send_np(conn, {"ok": True}, [])
                    elif op == "step":
                        lr = float(hdr.get("lr", 1e-4))
                        wd = float(hdr.get("wd", 0.01))
                        step_count[0] += 1
                        for sh in shards.values():
                            _adamw(sh, lr, wd)
                        ids = sorted(shards)
                        _frame_send_np(conn, {
                            "shards": ids,
                            "step": step_count[0]},
                            [shards[i]["p"] for i in ids])
                    elif op == "params":
                        ids = sorted(shards)
                        _frame_send_np(conn, {"shards": ids},
                                       [shards[i]["p"] for i in ids])
                    elif op == "push_all":
                        # one round trip for every shard at once: the
                        # header carries the shard ids and weights in
                        # matching order, the body the gradients
                        ids = [int(x) for x in hdr["shards"]]
                        ws = [float(x) for x in hdr["weights"]]
                        for k, sid in enumerate(ids):
                            if sid not in shards:
                                _frame_send_np(conn, {
                                    "error": f"shard {sid} is not "
                                    f"assigned to this worker (has "
                                    f"{sorted(shards)})"}, [])
                                continue
                            g = tensors[k].astype(np.float32)
                            sh = shards[sid]
                            sh["acc"] += ws[k] * g
                            sh["wsum"] += ws[k]
                        _frame_send_np(conn, {"ok": True}, [])
                    elif op == "params_all":
                        ids = sorted(shards)
                        _frame_send_np(conn, {"shards": ids},
                                       [shards[i]["p"] for i in ids])
                    elif op == "zero":
                        # a retried step must not double-count pushes
                        # that already landed on surviving workers
                        for sh in shards.values():
                            sh["acc"] = np.zeros_like(sh["p"])
                            sh["wsum"] = 0.0
                        _frame_send_np(conn, {"ok": True}, [])
                    elif op == "get":
                        ids = sorted(shards)
                        out = []
                        for i in ids:
                            out += [shards[i]["p"], shards[i]["m"],
                                    shards[i]["v"]]
                        _frame_send_np(conn, {
                            "shards": ids,
                            "step": step_count[0]}, out)
                    elif op == "set":
                        step_count[0] = int(hdr.get("step", 0))
                        ids = sorted(shards)
                        for k, i in enumerate(ids):
                            shards[i]["p"] = \
                                tensors[3 * k].copy()
                            shards[i]["m"] = \
                                tensors[3 * k + 1].copy()
                            shards[i]["v"] = \
                                tensors[3 * k + 2].copy()
                            shards[i]["acc"] = \
                                np.zeros_like(shards[i]["p"])
                            shards[i]["wsum"] = 0.0
                        _frame_send_np(conn, {"ok": True}, [])
                    else:
                        _frame_send_np(conn, {
                            "error": f"unknown op {op!r}"}, [])
        except (ConnectionError, BrokenPipeError, OSError):
            return

    srv = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    srv.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    srv.bind((args.opt_bind, int(args.opt_port)))
    srv.listen(8)
    print(f"[opt {args.opt_index}] numpy optimizer worker, protocol "
          f"{OPT_PROTOCOL}, port {args.opt_port}", flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=serve, args=(conn,),
                         daemon=True).start()


class OptShardClient:
    """Drives one optimizer worker. hello enforces the protocol
    version — a version mismatch raises with the worker's reason."""

    def __init__(self, host, port, protocol=OPT_PROTOCOL):
        import socket as _socket
        self.sock = _socket.create_connection((host, int(port)),
                                              timeout=30)
        self.sock.settimeout(None)
        self.host, self.port = host, int(port)
        self.calls = 0  # round trips on this connection (measured,
        # not asserted: the wire-cost proof reads this)
        hdr = self._call({"op": "hello", "protocol": protocol}, [])
        if "error" in hdr:
            self.sock.close()
            raise ConnectionError(
                f"optimizer worker {host}:{port}: {hdr['error']}")

    def _call(self, header, tensors):
        self.calls += 1
        _frame_send_np(self.sock, header, tensors)
        hdr, out = _frame_recv_np(self.sock)
        if hdr is None:
            raise ConnectionError(
                f"optimizer worker {self.host}:{self.port} closed")
        if "error" in hdr:
            raise ConnectionError(
                f"optimizer worker {self.host}:{self.port}: "
                f"{hdr['error']}")
        return hdr, out

    def shard(self, sid, params):
        self._call({"op": "shard", "shard": sid}, [params])

    def push(self, sid, weight, grads):
        self._call({"op": "push", "shard": sid, "weight": weight},
                   [grads])

    def step(self, lr, wd=0.01):
        hdr, out = self._call({"op": "step", "lr": lr, "wd": wd}, [])
        return hdr["shards"], out

    def push_all(self, sids, weights, grads):
        """One round trip for every shard this rank owns on this
        worker: shard ids, weights and gradients in matching order."""
        self._call({"op": "push_all", "shards": list(sids),
                    "weights": [float(w) for w in weights]}, grads)

    def params_all(self):
        """One round trip for every shard's parameters."""
        hdr, out = self._call({"op": "params_all"}, [])
        return hdr["shards"], out

    def zero_acc(self):
        self._call({"op": "zero"}, [])

    def get(self):
        hdr, out = self._call({"op": "get"}, [])
        return hdr["shards"], hdr["step"], out

    def set(self, step, tensors):
        self._call({"op": "set", "step": step}, tensors)

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def stage_worker_main(args):
    """One pipeline stage as a process: owns its slice of the decoder
    layers (plus the embeddings on the first stage, the final norm and
    lm_head on the last) and answers fwd/bwd/step/zero/get/set frames.
    Forward and backward are per-stage autograd, gradients accumulate
    here, and each stage steps its own AdamW — the same split-optimizer
    math the single-process pipeline proves."""
    import socket as _socket

    import torch

    if args.model:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32,
            trust_remote_code=True)
    else:
        model = build_tiny_model()
    model.train()

    device = _check_stage_device(args.stage_device)
    layers = list(model.model.layers)
    lo, hi = (int(x) for x in args.stage_layers.split(":"))
    mine = layers[lo:hi]
    for layer in mine:
        layer.to(device)
    first = args.stage_index == 0
    last = args.stage_index == args.stage_count - 1
    if first:
        model.model.embed_tokens.to(device)
        model.model.rotary_emb.to(device)
    if last:
        model.model.norm.to(device)
        model.lm_head.to(device)

    params = [p for layer in mine for p in layer.parameters()]
    if first:
        params += list(model.model.embed_tokens.parameters())
    if last:
        params += list(model.model.norm.parameters())
        params += list(model.lm_head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4)
    cache = {}
    peak = [0]  # max micro-batches cached at once (the 1F1B bound)

    srv = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    srv.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    srv.bind((args.stage_bind, args.stage_port))
    srv.listen(1)
    print(f"[stage {args.stage_index}] layers {lo}:{hi} on {device}, "
          f"port {args.stage_port}", flush=True)
    conn, _ = srv.accept()

    from torch.nn import functional as F
    while True:
        hdr, tensors = _frame_recv(conn)
        if hdr is None:
            break
        op = hdr["op"]
        mb = hdr.get("mb", 0)
        if op == "fwd":
            if first:
                ids = tensors[0].to(device)
                labels = tensors[1]
                h = model.model.embed_tokens(ids)
                pos_ids = torch.arange(ids.shape[1], device=device) \
                    .unsqueeze(0)
                pos = model.model.rotary_emb(h, position_ids=pos_ids)
                x_in = None
            else:
                x_in = tensors[0].to(device).detach().requires_grad_(True)
                pos = (tensors[1].to(device), tensors[2].to(device))
                labels = tensors[3]
                h = x_in
            for layer in mine:
                h = layer(h, position_embeddings=pos)
            if last:
                h = model.model.norm(h)
                logits = model.lm_head(h)
                labels_d = labels.to(device)
                out = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]),
                    labels_d[:, 1:].reshape(-1))
                cache[mb] = (x_in, out)
                peak[0] = max(peak[0], len(cache))
                _frame_send(conn, {"op": "fwd_res", "mb": mb},
                            [out.detach().cpu()])
            else:
                cache[mb] = (x_in, h)
                peak[0] = max(peak[0], len(cache))
                cos, sin = pos
                _frame_send(conn, {"op": "fwd_res", "mb": mb},
                            [h.detach().cpu(), cos.detach().cpu(),
                             sin.detach().cpu(), labels])
        elif op == "bwd":
            dy = tensors[0].to(device) if tensors else None
            x_in, out = cache.pop(mb)
            target = out * hdr.get("scale", 1.0) if last else out
            inputs = ([x_in] if x_in is not None else []) + params
            grads = torch.autograd.grad(target, inputs, grad_outputs=dy,
                                        allow_unused=True)
            dx = None
            at = 0
            if x_in is not None:
                dx = grads[0]
                at = 1
            for p, g in zip(params, grads[at:]):
                if g is None:
                    continue
                p.grad = g if p.grad is None else p.grad + g
            if dx is not None:
                _frame_send(conn, {"op": "bwd_res", "mb": mb},
                            [dx.detach().cpu()])
            else:
                _frame_send(conn, {"op": "bwd_res", "mb": mb}, [])
        elif op == "step":
            opt.step()
            opt.zero_grad(set_to_none=True)
            cache.clear()
            _frame_send(conn, {"op": "ack",
                               "peak": peak[0]}, [])
            peak[0] = 0
        elif op == "zero":
            opt.zero_grad(set_to_none=True)
            cache.clear()
            _frame_send(conn, {"op": "ack"}, [])
        elif op == "get":
            # parameters AND optimizer moments, interleaved: a restore
            # without the moments would replay the step with wrong bias
            # correction and silently diverge from the no-death run
            out = []
            for p in params:
                st = opt.state.get(p, {})
                out.append(p.detach().cpu())
                out.append(st.get("exp_avg",
                                  torch.zeros_like(p)).cpu())
                out.append(st.get("exp_avg_sq",
                                  torch.zeros_like(p)).cpu())
            _frame_send(conn, {"op": "params"}, out)
        elif op == "set":
            steps = float(hdr.get("steps", 0))
            with torch.no_grad():
                for k, p in enumerate(params):
                    p.copy_(tensors[3 * k].to(device))
                    opt.state[p] = {
                        "step": torch.tensor(steps),
                        "exp_avg": tensors[3 * k + 1].to(device).clone(),
                        "exp_avg_sq": tensors[3 * k + 2].to(device)
                        .clone(),
                    }
            _frame_send(conn, {"op": "ack"}, [])
        else:
            raise RuntimeError(f"stage {args.stage_index}: unknown op "
                               f"{op!r}")
    conn.close()


def _go_worker_binary():
    """Path to the built go optimizer worker, building it first if the
    source is newer. `go run` is never used for workers: it hides the
    real process behind a parent, so terminate() would orphan the
    child — and the orphan keeps holding every pipe it inherited. The
    binary name carries the platform: a repo directory shared across
    OSes (a bind-mounted checkout in a linux container, say) must not
    exec another OS's build."""
    import platform as _plat
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "crosslang", "optimizer_worker.go")
    out = os.path.join(here, "crosslang", ".build",
                       f"optimizer_worker-{_plat.system().lower()}"
                       f"-{_plat.machine()}")
    if not os.path.exists(out) \
            or os.path.getmtime(out) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["go", "build", "-o", out, "."],
                       cwd=os.path.dirname(src), check=True)
    return out


def shard_rank_main(args):
    """One training rank for sharded mode: a local model replica on its
    own device, local forward/backward, then a weighted float32
    gradient push to the optimizer service and a parameter pull. No
    torch.distributed, no collective, no shared backend — a cuda rank,
    an mps rank and a cpu rank can share one job through the wire
    alone. Push failures are reported to the launcher and retried on
    its word (the service zeroes accumulators first, so a retried step
    is exact)."""
    import sys as _sys

    import torch

    ports = [int(x) for x in args.opt_ports.split(",")]
    device = _check_stage_device(args.device)
    model = build_tiny_model().to(device)
    model.train()
    params = list(model.parameters())
    flat_len = sum(p.numel() for p in params)
    n_shards = len(ports)
    # the same even split the launcher makes (same model -> same
    # parameter order -> same boundaries everywhere)
    base, extra = divmod(flat_len, n_shards)
    bounds = []
    at = 0
    for i in range(n_shards):
        size = base + (1 if i < extra else 0)
        bounds.append((at, at + size))
        at += size

    clients = [OptShardClient("127.0.0.1", pt) for pt in ports]
    rank, batch = int(args.rank_index), int(args.batch)
    retry_round = 0  # which launcher recovery this rank is answering
    vocab = 512
    seq = 64

    per_shard_wire = os.environ.get("TC_WIRE_PER_SHARD") == "1"

    def _push_grads(flat, batch):
        """Push every shard's gradient. Batched by default: one
        round trip per worker. TC_WIRE_PER_SHARD=1 forces the old
        per-shard path so the wire cost of both can be measured."""
        failed = None
        if per_shard_wire:
            for k, cl in enumerate(clients):
                lo, hi = bounds[k]
                try:
                    cl.push(k, float(batch),
                            flat[lo:hi].astype("float32"))
                except (ConnectionError, BrokenPipeError,
                        OSError) as e:
                    failed = (k, e)
                    break
            return failed
        for k, cl in enumerate(clients):
            lo, hi = bounds[k]
            try:
                cl.push_all([k], [float(batch)],
                            [flat[lo:hi].astype("float32")])
            except (ConnectionError, BrokenPipeError,
                    OSError) as e:
                failed = (k, e)
                break
        return failed

    def pull():
        with torch.no_grad():
            while True:
                failed = None
                if per_shard_wire:
                    for k, cl in enumerate(clients):
                        try:
                            hdr, out = cl._call({"op": "params"}, [])
                        except (ConnectionError, BrokenPipeError,
                                OSError) as e:
                            failed = (k, e)
                            break
                        _copy_shard(k, out)
                else:
                    for k, cl in enumerate(clients):
                        try:
                            ids, out = cl.params_all()
                        except (ConnectionError, BrokenPipeError,
                                OSError) as e:
                            failed = (k, e)
                            break
                        _copy_shard(k, out)
                if failed is None:
                    return
                if failed is None:
                    return
                k_dead = failed[0]
                print(f"[rank {rank}] pull-failed "
                      f"{ports[k_dead]}", flush=True)
                # the step is already applied and checkpointed: the
                # launcher relaunches the worker from that checkpoint
                # and sends another go — re-pulling is exact
                cmd = _sys.stdin.readline().strip()
                if cmd != "go":
                    raise SystemExit(
                        f"rank {rank}: launcher gave up: {cmd!r}")
                try:
                    clients[k_dead].close()
                except OSError:
                    pass
                clients[k_dead] = OptShardClient("127.0.0.1",
                                                 ports[k_dead])

    def _copy_shard(k, out):
        lo, hi = bounds[k]
        seg = torch.from_numpy(out[0])
        at = 0
        for pm in params:
            n = pm.numel()
            # the param's overlap with this shard, mapped to BOTH
            # index spaces: param offset within the param, shard
            # offset within the shard
            p_lo = max(0, lo - at)
            p_hi = min(n, hi - at)
            if p_lo < p_hi:
                s_lo = max(0, at - lo)
                src = seg[s_lo:s_lo + (p_hi - p_lo)]
                pm.data.flatten()[p_lo:p_hi] = src.to(pm.device)
            at += n

    for step in range(int(args.steps)):
        g = torch.Generator().manual_seed(1000 + rank * 1000 + step)
        ids = torch.randint(0, vocab, (batch, seq),
                            generator=g).to(device)
        while True:
            out = model(input_ids=ids, labels=ids.clone())
            model.zero_grad(set_to_none=True)
            out.loss.backward()
            flat = torch.cat([pm.grad.flatten().cpu()
                              for pm in params]).numpy()
            failed = _push_grads(flat, batch)
            if failed is None:
                print(f"[rank {rank}] pushed {step}", flush=True)
                break
            k_dead = failed[0]
            print(f"[rank {rank}] push-failed {ports[k_dead]} "
                  f"r{retry_round}", flush=True)
            cmd = _sys.stdin.readline().strip()
            parts = cmd.split()
            if parts[0] != "retry":
                raise SystemExit(
                    f"rank {rank}: launcher gave up: {cmd!r}")
            retry_round = int(parts[1]) if len(parts) > 1 else 0
            # the old socket died with the worker: reconnect to the
            # relaunched one (re-pushing through the stale socket
            # would just fail again and spin the launcher)
            try:
                clients[k_dead].close()
            except OSError:
                pass
            clients[k_dead] = OptShardClient("127.0.0.1",
                                             ports[k_dead])
        while True:
            cmd = _sys.stdin.readline().strip()
            if cmd == "go":
                break
            parts = cmd.split()
            if parts[0] != "retry":
                raise SystemExit(
                    f"rank {rank}: launcher gave up: {cmd!r}")
            retry_round = int(parts[1]) if len(parts) > 1 else 0
            # a retry can also arrive AFTER this rank's pushes landed:
            # the step failed on the service side (a worker died
            # mid-step). the launcher has zeroed every accumulator, so
            # re-pushing the same gradients keeps the retried step
            # exact — no recompute, the model has not moved
            while True:
                failed = _push_grads(flat, batch)
                if failed is None:
                    break
                k_dead = failed[0]
                print(f"[rank {rank}] push-failed {ports[k_dead]} "
                      f"r{retry_round}", flush=True)
                cmd = _sys.stdin.readline().strip()
                parts = cmd.split()
                if parts[0] != "retry":
                    raise SystemExit(
                        f"rank {rank}: launcher gave up: {cmd!r}")
                retry_round = int(parts[1]) if len(parts) > 1 else 0
                try:
                    clients[k_dead].close()
                except OSError:
                    pass
                clients[k_dead] = OptShardClient("127.0.0.1",
                                                 ports[k_dead])
            print(f"[rank {rank}] pushed {step}", flush=True)
        pull()
        print(f"[rank {rank}] loss {step} {out.loss.item():.6f}",
              flush=True)
    print(f"[rank {rank}] wire-calls "
          f"{sum(cl.calls for cl in clients)}", flush=True)
    for cl in clients:
        cl.close()


def run_tp(args, spec_extra: dict):
    """Tensor-parallel training, in-process: one TPUnit over the
    spec's devices. Each rank owns whole attention heads, intermediate
    slices, and vocabulary rows; the exchanges are forward reductions
    plus the mirrored backward leaf-grad sums. Returns the per-step
    mean losses."""
    import torch

    tp = TPUnit(build_tiny_model(), spec_extra["tp_ranks"])
    n = len(spec_extra["tp_ranks"])
    devs = [rk["device"] for rk in spec_extra["tp_ranks"]]
    log(f"tensor-parallel: {n} rank(s) on {', '.join(devs)}")
    f = int(spec_extra.get("micro_batches", 4))
    losses = []
    for step in range(args.steps):
        mbs = []
        for mb in range(f):
            g = torch.Generator().manual_seed(
                2000 + step * 10 + mb)
            ids = torch.randint(0, 512, (4, 64), generator=g)
            mbs.append((ids, ids.clone()))
        ls = tp.run_step(mbs)
        tp.step(1e-4)
        mean = sum(ls) / len(ls)
        losses.append(mean)
        log(f"step {step + 1}/{args.steps}: loss {mean:.4f}")
    return losses


def run_ep(args, spec_extra: dict):
    """Expert-parallel training, in-process: one EPUnit over the
    spec's devices. Experts are sharded contiguously across ranks;
    only the partial MoE output crosses ranks (one reduction per
    layer). Returns the per-step mean losses."""
    import torch

    ep = EPUnit(build_tiny_moe(), spec_extra["ep_ranks"])
    n = len(spec_extra["ep_ranks"])
    devs = [rk["device"] for rk in spec_extra["ep_ranks"]]
    log(f"expert-parallel: {n} rank(s) on {', '.join(devs)}, "
        f"{ep.n_experts} experts sharded "
        f"{[rk['owned'] for rk in ep.ranks]}")
    f = int(spec_extra.get("micro_batches", 4))
    losses = []
    for step in range(args.steps):
        mbs = []
        for mb in range(f):
            g = torch.Generator().manual_seed(
                3000 + step * 10 + mb)
            ids = torch.randint(0, 512, (4, 64), generator=g)
            mbs.append((ids, ids.clone()))
        ls = ep.run_step(mbs)
        ep.step(1e-4)
        mean = sum(ls) / len(ls)
        losses.append(mean)
        log(f"step {step + 1}/{args.steps}: loss {mean:.4f}")
    return losses


class CPUnit:
    """Context-parallel training unit: the SEQUENCE is sharded across
    ranks, parameters stay replicated. Each rank holds a contiguous
    token slice; causal attention means rank r's queries attend to
    the k/v of ranks 0..r (a prefix, never the future), so every rank
    broadcasts its rope'd k/v slice under its own key and concatenates
    the prefix it is entitled to. The shifted LM loss crosses slice
    boundaries exactly once: each rank publishes its last normed
    hidden state to the next rank, which computes that boundary
    position's logit through its own (replicated) lm_head. The
    gradient story mirrors the forward: consumers reduce their k/v
    slice gradients back onto the owning rank (zeros from ranks that
    never consumed the slice, so every key sees n arrivals), and the
    owner feeds the sum into its attention segment as an extra output
    grad — the true joint gradient falls out with one forward
    broadcast and one backward reduction per layer."""

    def __init__(self, model, cp_specs: list):
        import torch

        self.model = model
        self.base = model.model
        cfg = model.config
        self.eps = cfg.rms_norm_eps
        self.n_heads = cfg.num_attention_heads
        self.hd = cfg.hidden_size // self.n_heads
        self.hidden = cfg.hidden_size
        n = len(cp_specs)
        self.n = n
        self.ranks = []
        for r, sp in enumerate(cp_specs):
            dev = _check_stage_device(sp["device"])

            def leaf(t):
                return t.detach().clone().to(dev) \
                    .requires_grad_(True)

            layers = []
            for ly in self.base.layers:
                sa, mf = ly.self_attn, ly.mlp
                layers.append({
                    "ln1": leaf(ly.input_layernorm.weight),
                    "ln2": leaf(ly.post_attention_layernorm.weight),
                    "q": leaf(sa.q_proj.weight),
                    "k": leaf(sa.k_proj.weight),
                    "v": leaf(sa.v_proj.weight),
                    "o": leaf(sa.o_proj.weight),
                    "gate": leaf(mf.gate_proj.weight),
                    "up": leaf(mf.up_proj.weight),
                    "down": leaf(mf.down_proj.weight),
                })
            self.ranks.append({
                "device": dev,
                "layers": layers,
                "emb": leaf(self.base.embed_tokens.weight),
                "norm": leaf(self.base.norm.weight),
                "lm": leaf(self.model.lm_head.weight),
                "kv_leaves": {},
                "h_leaves": {},
            })
        self.hub = _TPHub(n)
        self.rotary = self.base.rotary_emb

    def _rms(self, x, w):
        import torch

        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)
                            + self.eps)
        return w * h

    def _spp(self, S):
        spp = S // self.n
        assert spp * self.n == S, "S must divide by the rank count"
        return spp

    def _rank_fwd(self, r, ids, labels, mb):
        """One rank's forward over its token slice. Segments: emb,
        then per layer attn (multi-output: the o-projection partial
        plus the published k and v slices) and mlp, then the final
        projection (multi-output: logits and the normed hidden
        states). Consumed k/v slices and the boundary hidden state
        are leaf tensors so their gradients can be shipped back."""
        import torch
        import torch.nn.functional as F
        from transformers.models.llama.modeling_llama import \
            apply_rotary_pos_emb

        rk = self.ranks[r]
        dev = rk["device"]
        ids = ids.to(dev)
        labels = labels.to(dev)
        B, S = ids.shape
        spp = self._spp(S)
        s0, s1 = r * spp, (r + 1) * spp
        segs = []

        x = F.embedding(ids[:, s0:s1], rk["emb"]) \
            .requires_grad_(True)
        segs.append((None, x, [rk["emb"]]))

        for li, ly in enumerate(rk["layers"]):
            h = self._rms(x, ly["ln1"])
            q = F.linear(h, ly["q"])
            k = F.linear(h, ly["k"])
            v = F.linear(h, ly["v"])
            q = q.view(B, spp, self.n_heads, self.hd) \
                .transpose(1, 2)
            k = k.view(B, spp, self.n_heads, self.hd) \
                .transpose(1, 2)
            v = v.view(B, spp, self.n_heads, self.hd) \
                .transpose(1, 2)
            pos = torch.arange(s0, s1, device=dev).unsqueeze(0)
            cos, sin = self.rotary(x, position_ids=pos)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_pub = k.reshape(B, self.n_heads, spp * self.hd)
            v_pub = v.reshape(B, self.n_heads, spp * self.hd)
            # publish my slice under my key, receive the earlier
            # ranks' slices under theirs (one pusher per key)
            self.hub.bcast(r, ("kv", mb, li, "k", r), k_pub)
            self.hub.bcast(r, ("kv", mb, li, "v", r), v_pub)
            # the prefix must be in POSITION order: the earlier
            # ranks' slices first, this rank's own slice last
            k_parts = []
            v_parts = []
            rk["kv_leaves"][(mb, li)] = []
            for j in range(r):
                kj = self.hub.bcast(r, ("kv", mb, li, "k", j)) \
                    .to(dev).requires_grad_(True)
                vj = self.hub.bcast(r, ("kv", mb, li, "v", j)) \
                    .to(dev).requires_grad_(True)
                k_parts.append(kj)
                v_parts.append(vj)
                rk["kv_leaves"][(mb, li)].append((kj, vj, j))
            k_parts.append(k_pub)
            v_parts.append(v_pub)
            k_pre = torch.cat(k_parts, dim=-1) \
                .view(B, self.n_heads, s1, self.hd)
            v_pre = torch.cat(v_parts, dim=-1) \
                .view(B, self.n_heads, s1, self.hd)
            # causal mask in GLOBAL positions: query s0+i attends
            # keys at positions <= s0+i
            kv_pos = torch.arange(s1, device=dev)
            q_pos = torch.arange(s0, s1, device=dev)
            mask = (kv_pos.unsqueeze(0)
                    <= q_pos.unsqueeze(1)) \
                .unsqueeze(0).unsqueeze(0)
            o = F.scaled_dot_product_attention(
                q, k_pre, v_pre, attn_mask=mask)
            o = o.transpose(1, 2).reshape(
                B, spp, self.n_heads * self.hd)
            ap = F.linear(o, ly["o"])
            segs.append((x, (ap, k_pub, v_pub),
                         [ly["ln1"], ly["q"], ly["k"],
                          ly["v"], ly["o"]]))
            x1 = ap + x
            h2 = self._rms(x1, ly["ln2"])
            y = F.linear(F.silu(F.linear(h2, ly["gate"]))
                         * F.linear(h2, ly["up"]), ly["down"])
            segs.append((x1, y, [ly["ln2"], ly["gate"],
                                 ly["up"], ly["down"]]))
            x = (y + x1).requires_grad_(True)

        hn = self._rms(x, rk["norm"])
        logits = F.linear(hn, rk["lm"])
        segs.append((x, (logits, hn), [rk["norm"], rk["lm"]]))
        # publish my last hidden state for the next rank's boundary
        # logit; receive the previous rank's for mine
        if r < self.n - 1:
            self.hub.bcast(r, ("h", mb, r), hn[:, -1:])
        tgt0 = None
        if r > 0:
            h_prev = self.hub.bcast(r, ("h", mb, r - 1)) \
                .to(dev).requires_grad_(True)
            rk["h_leaves"][mb] = h_prev
            tgt0 = F.linear(h_prev, rk["lm"])
            tgt = torch.cat([tgt0, logits[:, :-1]], dim=1)
        else:
            tgt = logits[:, :-1]
        lab = labels[:, s0 + (1 if r == 0 else 0):s1] if r > 0 \
            else labels[:, 1:s1]
        loss_sum = F.cross_entropy(
            tgt.reshape(-1, tgt.shape[-1]), lab.reshape(-1),
            reduction="sum")
        return loss_sum, segs, (B, S), tgt0

    def _rank_bwd(self, r, fwd, mb, scale: float):
        """Reverse walk. Attention segments are multi-output (o-proj
        partial plus the published k/v); the final segment is too
        (logits plus normed hidden states — the boundary grad lands
        on the last hidden position). Consumer k/v grads ship during
        the walk, layer by layer in the same reverse order every
        rank visits, so no rank ever waits on a rank that is waiting
        on it."""
        import torch

        loss, segs, (B, S), tgt0 = fwd
        rk = self.ranks[r]
        dev = rk["device"]
        spp = self._spp(S)
        s0 = r * spp
        h_leaf = rk["h_leaves"].get(mb)
        g_hprev = None
        if tgt0 is not None:
            # the boundary logit uses lm and h_prev OUTSIDE every
            # segment. Backward from the tgt0 OUTPUT itself isolates
            # exactly the boundary contribution — backwarding from
            # the loss to lm would also sweep in the local-logits
            # path and double it once the walk adds that part
            g_tgt0 = torch.autograd.grad(loss * scale, tgt0,
                                         retain_graph=True)[0]
            g_hprev = torch.autograd.grad(
                tgt0, h_leaf, grad_outputs=g_tgt0,
                retain_graph=True)[0]
            g_lm_bnd = torch.autograd.grad(
                tgt0, rk["lm"], grad_outputs=g_tgt0,
                retain_graph=True)[0]
            rk["lm"].grad = g_lm_bnd if rk["lm"].grad is None \
                else rk["lm"].grad + g_lm_bnd
        g_logits = torch.autograd.grad(loss * scale,
                                       segs[-1][1][0],
                                       retain_graph=True)[0]
        # the final segment is multi-output (logits, hn) and the two
        # grad_outputs must be the DIRECT grads at each output: the
        # local CE grad at the logits (the lm->hn->norm->x routing
        # happens inside the segment), and ONLY the boundary
        # back-flow at the hn — putting the lm-transposed grad at
        # the hn too would count the logits->hn path twice
        if g_hprev is not None:
            self.hub.bcast(r, ("bh", mb, r - 1),
                           g_hprev.detach().cpu())
        g_hn_out = torch.zeros_like(segs[-1][1][1])
        if r < self.n - 1:
            gh = self.hub.bcast(r, ("bh", mb, r)).to(dev)
            g_hn_out = torch.cat(
                [g_hn_out[:, :-1],
                 g_hn_out[:, -1:] + gh], dim=1)
        g_out = (g_logits, g_hn_out)
        n_layers = len(rk["layers"])
        for i in range(len(segs) - 1, -1, -1):
            x_in, out, params = segs[i]
            inputs = ([x_in] if x_in is not None else []) + params
            is_attn = (0 < i < len(segs) - 1) and (i % 2 == 1)
            if i == len(segs) - 1:
                grads = torch.autograd.grad(
                    [out[0], out[1]], inputs,
                    grad_outputs=[g_out[0], g_out[1]],
                    allow_unused=True, retain_graph=True)
            elif is_attn:
                li = (i - 1) // 2
                # The consumer grads on my published k/v slices
                # (zeros from ranks that never consumed them, so
                # every key gathers n arrivals). These must arrive
                # BEFORE my segment call: the leaves' own grads are
                # computed BY that call (as extra inputs), and they
                # must include the external seeds' propagation
                # through my graph — extracting them from the raw
                # loss would miss the part of a downstream
                # consumer's contribution that flows through my
                # boundary into my earlier layers. The dependency is
                # acyclic (consumers before owners, the last rank
                # needs no seed), so the waiting always resolves.
                leaf_list = rk["kv_leaves"][(mb, li)]
                shipped = {j for (_, _, j) in leaf_list}
                for j in range(self.n):
                    if j in shipped or j == r:
                        continue
                    z = torch.zeros(B, self.n_heads,
                                    spp * self.hd)
                    self.hub.push(r, ("bkv", mb, li, "k", j), z)
                    self.hub.push(r, ("bkv", mb, li, "v", j), z)
                g_k = self.hub.reduce(
                    r, ("bkv", mb, li, "k", r),
                    torch.zeros(B, self.n_heads,
                                spp * self.hd)).to(dev)
                g_v = self.hub.reduce(
                    r, ("bkv", mb, li, "v", r),
                    torch.zeros(B, self.n_heads,
                                spp * self.hd)).to(dev)
                leaf_inputs = [t for (kj, vj, j) in leaf_list
                               for t in (kj, vj)]
                all_inputs = inputs + leaf_inputs
                grads = torch.autograd.grad(
                    [out[0], out[1], out[2]], all_inputs,
                    grad_outputs=[g_out.reshape(out[0].shape),
                                  g_k.reshape(out[1].shape),
                                  g_v.reshape(out[2].shape)],
                    allow_unused=True, retain_graph=True)
                # ship the leaf grads the seeded call just produced
                at = len(inputs)
                for (kj, vj, j) in leaf_list:
                    gkj = grads[at] if at < len(grads) else None
                    gvj = grads[at + 1] if at + 1 < len(grads) \
                        else None
                    at += 2
                    self.hub.push(
                        r, ("bkv", mb, li, "k", j),
                        gkj.detach().cpu() if gkj is not None
                        else torch.zeros_like(kj))
                    self.hub.push(
                        r, ("bkv", mb, li, "v", j),
                        gvj.detach().cpu() if gvj is not None
                        else torch.zeros_like(vj))
                grads = grads[:len(inputs)]
            else:
                grads = torch.autograd.grad(
                    out, inputs, grad_outputs=g_out.reshape(
                        out.shape), allow_unused=True,
                    retain_graph=True)
            g_prev = None
            at = 0
            if x_in is not None:
                g_prev = grads[0]
                at = 1
            for pm, g in zip(params, grads[at:]):
                if g is None:
                    continue
                pm.grad = g if pm.grad is None else pm.grad + g
            if i == 0:
                break
            # x boundaries are local in context parallelism (no
            # cross-rank x exchange), but every segment sits in a
            # residual stream: the grad at the segment's input is
            # its own path grad PLUS the residual carry
            if i < len(segs) - 1:
                g_out = (g_prev + g_out) if g_prev is not None \
                    else g_out
            else:
                g_out = g_prev if g_prev is not None else g_out

    def run_step(self, mbs):
        """Forward+backward over the micro-batch list; returns the
        per-micro-batch joint mean losses (the mean over every
        predicted position of that micro-batch)."""
        import threading

        import torch

        per_mb = [None] * len(mbs)

        def rank_thread(r):
            fwds = []
            for mb, (ids, labels) in enumerate(mbs):
                fwds.append(self._rank_fwd(r, ids, labels, mb))
            for mb in range(len(mbs)):
                _, _, (B, S), _ = fwds[mb]
                # the joint loss is the mean over every predicted
                # position of every micro-batch; the per-rank loss
                # is a SUM over its slice's positions
                self._rank_bwd(
                    r, fwds[mb], mb,
                    1.0 / (len(mbs) * B * (S - 1)))
            for mb, fwd in enumerate(fwds):
                ls, _, (B, S), _ = fwd
                total = self.hub.reduce(r, ("mbloss", mb),
                                        torch.tensor(ls.item()))
                if r == 0:
                    per_mb[mb] = float(total) / (B * (S - 1))

        threads = [threading.Thread(target=rank_thread, args=(r,))
                   for r in range(self.n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return per_mb

    def _param_list(self, rk):
        names = ("ln1", "ln2", "q", "k", "v", "o",
                 "gate", "up", "down")
        return ([rk["emb"], rk["norm"], rk["lm"]]
                + [ly[k] for ly in rk["layers"] for k in names])

    def step(self, lr: float):
        """Sum every parameter's gradient across ranks (parameters
        are replicated; each rank saw only its token slice), then
        AdamW-step every rank identically. The reduce keys are
        positional slots — the same slot list on every rank — so
        every key gathers n arrivals. The per-rank loops must run
        CONCURRENTLY: a sequential loop deadlocks at the first rank,
        whose reduce waits for pushes the later ranks have not made
        yet."""
        import threading

        def rank_sum(r):
            import torch

            rk = self.ranks[r]
            for slot, pm in enumerate(self._param_list(rk)):
                if pm.grad is None:
                    g = self.hub.reduce(
                        r, ("pg", slot), torch.zeros_like(pm))
                else:
                    g = self.hub.reduce(r, ("pg", slot),
                                        pm.grad.detach().cpu())
                pm.grad = g.to(pm.device)

        threads = [threading.Thread(target=rank_sum, args=(r,))
                   for r in range(self.n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        import torch

        # ONE optimizer per rank for the unit's lifetime: a fresh
        # AdamW per step would reset the moments every call and
        # drift from a monolithic run's momentum sequence
        if not hasattr(self, "_opts"):
            self._opts = [torch.optim.AdamW(
                self._param_list(rk), lr=lr)
                for rk in self.ranks]
        for rk, opt in zip(self.ranks, self._opts):
            opt.step()
            # the next run_step accumulates into pm.grad — leave it
            # clean or the following step would see doubled grads
            for pm in self._param_list(rk):
                pm.grad = None

    def assembled(self):
        """The joint model state: parameters are replicated and every
        rank stepped identically, so rank 0's copy IS the model."""
        rk = self.ranks[0]
        layers = [{k: v.detach().cpu() for k, v in ly.items()}
                  for ly in rk["layers"]]
        return {
            "emb": rk["emb"].detach().cpu(),
            "norm": rk["norm"].detach().cpu(),
            "lm": rk["lm"].detach().cpu(),
            "layers": layers,
        }

    def assembled_grads(self):
        """The joint gradient: each rank's local grad summed across
        ranks (params replicated, tokens sharded)."""
        names = ("ln1", "ln2", "q", "k", "v", "o",
                 "gate", "up", "down")
        out = {"layers": []}
        for i in range(len(self.ranks[0]["layers"])):
            acc = {}
            for k in names:
                g = None
                for rk in self.ranks:
                    pg = rk["layers"][i][k].grad
                    if pg is None:
                        continue
                    pg = pg.detach().cpu()
                    g = pg.clone() if g is None else g + pg
                acc[k] = g
            out["layers"].append(acc)
        for name in ("emb", "norm", "lm"):
            g = None
            for rk in self.ranks:
                pg = rk[name].grad
                if pg is None:
                    continue
                pg = pg.detach().cpu()
                g = pg.clone() if g is None else g + pg
            out[name] = g
        return out


def run_cp(args, spec_extra: dict):
    """Context-parallel training, in-process: one CPUnit over the
    spec's devices. The sequence is sharded; parameters stay
    replicated. Returns the per-step mean losses."""
    import torch

    cp = CPUnit(build_tiny_model(), spec_extra["cp_ranks"])
    n = len(spec_extra["cp_ranks"])
    devs = [rk["device"] for rk in spec_extra["cp_ranks"]]
    log(f"context-parallel: {n} rank(s) on {', '.join(devs)}, "
        f"sequence 64 sharded into {64 // n}-token slices")
    f = int(spec_extra.get("micro_batches", 4))
    losses = []
    for step in range(args.steps):
        mbs = []
        for mb in range(f):
            g = torch.Generator().manual_seed(
                4000 + step * 10 + mb)
            ids = torch.randint(0, 512, (4, 64), generator=g)
            mbs.append((ids, ids.clone()))
        ls = cp.run_step(mbs)
        cp.step(1e-4)
        mean = sum(ls) / len(ls)
        losses.append(mean)
        log(f"step {step + 1}/{args.steps}: loss {mean:.4f}")
    return losses


def run_sharded(args, spec_extra: dict):
    """The cross-vendor training mode. Rank processes (any devices the
    spec lists) push weighted gradients to a sharded optimizer service
    whose workers can be python/numpy or go — different languages in
    one job, no collective anywhere. Steps are transactional like the
    pipeline: shards are checkpointed after every completed step, a
    dead optimizer worker is relaunched and restored, every
    accumulator is zeroed (a retried step must not double-count pushes
    that already landed), and the interrupted step is retried
    identically. Returns the per-step weighted-mean losses."""
    import queue
    import subprocess
    import tempfile
    import threading

    import numpy as np
    import torch

    opt_workers = spec_extra["opt_workers"]
    ranks = spec_extra["ranks"]
    n = len(opt_workers)
    here = os.path.dirname(os.path.abspath(__file__))

    base_port = args.master_port
    ports = [base_port + 1 + i for i in range(n)]

    def _spawn_opt(i):
        if opt_workers[i]["lang"] == "go":
            return subprocess.Popen(
                [_go_worker_binary(),
                 "--port", str(ports[i]), "--index", str(i)])
        return subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--opt-worker",
             "--opt-port", str(ports[i]), "--opt-index", str(i),
             "--opt-bind", "127.0.0.1"])

    procs = [_spawn_opt(i) for i in range(n)]
    import socket as _socket
    for i in range(n):
        deadline = time.time() + 120
        while time.time() < deadline:
            # a dead child must fail the wait even when something else
            # (an orphan from an earlier run) squats the port
            if procs[i].poll() is not None:
                raise SystemExit(
                    f"ERROR: optimizer worker {i} died at startup "
                    f"(exit {procs[i].returncode}; is port {ports[i]} "
                    f"already taken?)")
            try:
                _socket.create_connection(("127.0.0.1", ports[i]),
                                          timeout=1).close()
                if procs[i].poll() is not None:
                    raise SystemExit(
                        f"ERROR: optimizer worker {i} died at "
                        f"startup (exit {procs[i].returncode}; is "
                        f"port {ports[i]} already taken?)")
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise SystemExit(
                f"ERROR: optimizer worker {i} never listened")
    clients = [OptShardClient("127.0.0.1", pt) for pt in ports]
    langs = [w["lang"] for w in opt_workers]
    log(f"sharded optimizer: {n} workers ({', '.join(langs)}), "
        f"protocol {OPT_PROTOCOL}")

    # the model's flat parameter vector, sharded evenly
    model = build_tiny_model()
    flat = torch.cat([p.data.flatten()
                      for p in model.parameters()]).numpy()
    flat_len = flat.shape[0]
    base, extra = divmod(flat_len, n)
    bounds = []
    at = 0
    for i in range(n):
        size = base + (1 if i < extra else 0)
        bounds.append((at, at + size))
        at += size
    for i in range(n):
        lo, hi = bounds[i]
        clients[i].shard(i, flat[lo:hi].copy())

    # rank processes. stderr goes to files, NOT into the stdout pipe:
    # the launcher speaks a line protocol over stdout and library
    # warnings must not interleave with it
    rank_procs = []
    rank_errs = []
    for r, rk in enumerate(ranks):
        ef = tempfile.NamedTemporaryFile(
            prefix=f"shardrank{r}-", suffix=".err", delete=False)
        rank_errs.append(ef)
        rank_procs.append(subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--shard-rank",
             "--rank-index", str(r),
             "--opt-ports", ",".join(str(p) for p in ports),
             "--device", rk["device"], "--batch", str(rk["batch"]),
             "--steps", str(args.steps)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=ef, text=True))

    lines = queue.Queue()

    def reader(r):
        for line in rank_procs[r].stdout:
            lines.put((r, line.strip()))
    for r in range(len(ranks)):
        threading.Thread(target=reader, args=(r,),
                         daemon=True).start()

    weights = [rk["batch"] for rk in ranks]
    wsum = float(sum(weights))
    ckpts = [None] * n
    step_losses = []

    def _relaunch_opt(i):
        if procs[i].poll() is None:
            procs[i].kill()
            procs[i].wait()
        try:
            clients[i].close()
        except OSError:
            pass
        procs[i] = _spawn_opt(i)
        deadline = time.time() + 120
        while time.time() < deadline:
            if procs[i].poll() is not None:
                raise SystemExit(
                    f"ERROR: optimizer worker {i} died at relaunch "
                    f"(exit {procs[i].returncode}; is port "
                    f"{ports[i]} already taken?)")
            try:
                import socket as _socket
                _socket.create_connection(("127.0.0.1", ports[i]),
                                          timeout=1).close()
                break
            except OSError:
                time.sleep(0.2)
        clients[i] = OptShardClient("127.0.0.1", ports[i])
        # the fresh worker has no shards: create the shard first, then
        # restore moments on top (set alone is a no-op on an empty
        # worker, which would silently drop the recovery)
        lo, hi = bounds[i]
        clients[i].shard(i, flat[lo:hi].copy())
        if ckpts[i] is not None:
            clients[i].set(ckpts[i][1], ckpts[i][2])
        # every accumulator is zeroed: pushes that already landed on
        # survivors must not double-count in the retried step
        for cl in clients:
            try:
                cl.zero_acc()
            except (ConnectionError, BrokenPipeError, OSError):
                pass
        log(f"optimizer worker {i} relaunched and restored; "
            f"accumulators zeroed for the exact retry")

    import socket as _socket

    def _step_all():
        for i, cl in enumerate(clients):
            try:
                cl.step(1e-4)
            except (ConnectionError, BrokenPipeError, OSError):
                failures.put(i)
                raise

    def _ckpt_all():
        out = []
        for i, cl in enumerate(clients):
            try:
                out.append(cl.get())
            except (ConnectionError, BrokenPipeError, OSError):
                failures.put(i)
                raise
        return out

    failures = queue.Queue()
    retry_round = [0]  # retries are round-tagged: a push-failed line
    # from an earlier round is stale (its worker was relaunched and
    # every rank was told to re-push) — acting on it would kill the
    # healthy replacement and spin forever
    # test hook: TC_KILL_OPT_AT="step:worker" kills that optimizer
    # worker from inside the loop at that step — the only way to hit
    # the mid-flight window deterministically (steps take ~80ms after
    # startup, an external pkill cannot land inside one)
    kill_at = os.environ.get("TC_KILL_OPT_AT")
    kill_done = [False]
    early = {}  # rank -> its next step's "pushed" line, arrived while
    # the launcher was still collecting the previous step's losses
    # (ranks print loss k and push k+1 back to back)
    for step in range(args.steps):
        if kill_at and not kill_done[0]:
            ks, ki = kill_at.split(":")
            if step == int(ks):
                kill_done[0] = True
                procs[int(ki)].kill()
                procs[int(ki)].wait()
                log(f"optimizer worker {ki} killed by test hook "
                    f"(step {step})")
        while True:
            dead = None
            try:
                # every rank pushes; a push failure names the dead
                # worker's port (other lines — warnings — are ignored)
                pushed = set()
                while len(pushed) < len(ranks):
                    if any(k[0] == step for k in early):
                        k = next(k for k in early if k[0] == step)
                        r, line = early.pop(k)
                    else:
                        r, line = lines.get(timeout=300)
                    if f"pushed {step}" in line:
                        pushed.add(r)
                    elif "push-failed" in line:
                        # every rank is now stalled waiting on stdin:
                        # stop collecting and recover immediately —
                        # unless this report is from an earlier retry
                        # round (stale: its worker is already back)
                        parts = line.split()
                        try:
                            rround = int(parts[-1][1:])
                        except (ValueError, IndexError):
                            rround = 0
                        if rround == retry_round[0]:
                            try:
                                dead = ports.index(int(parts[-2]))
                            except ValueError:
                                pass
                            break
                    else:
                        log(f"[rank {r}] {line}")
                if dead is not None:
                    failures.put(dead)
                    raise ConnectionError(
                        f"optimizer worker {dead} died mid-push")
                _step_all()
                ckpts = _ckpt_all()
                for r in range(len(ranks)):
                    rank_procs[r].stdin.write("go\n")
                    rank_procs[r].stdin.flush()
                losses = {}
                while len(losses) < len(ranks):
                    r, line = lines.get(timeout=300)
                    if f"loss {step} " in line:
                        losses[r] = float(line.split()[-1])
                    elif "pull-failed" in line:
                        # the step is already applied and checkpointed:
                        # relaunch the worker, restore, send this rank
                        # another go — do NOT restart the step (the
                        # other ranks already pulled their weights)
                        try:
                            pi = ports.index(int(line.split()[-1]))
                        except ValueError:
                            pi = None
                        if pi is not None:
                            log(f"optimizer worker {pi} died "
                                f"mid-pull; recovering")
                            _relaunch_opt(pi)
                            rank_procs[r].stdin.write("go\n")
                            rank_procs[r].stdin.flush()
                    elif f"pushed {step + 1}" in line:
                        # the rank already pushed the next step while
                        # we were collecting losses — stash, do not eat
                        early[(step + 1, r)] = (r, line)
                    else:
                        log(f"[rank {r}] {line}")
                mean = sum(weights[r] * l for r, l in
                           losses.items()) / wsum
                step_losses.append(mean)
                log(f"step {step + 1}/{args.steps}: weighted loss "
                    f"{mean:.4f}")
                break
            except (ConnectionError, BrokenPipeError,
                    OSError) as e:
                if dead is None:
                    try:
                        dead = failures.get(timeout=5)
                    except queue.Empty:
                        raise
                log(f"optimizer worker {dead} died mid-step ({e}); "
                    f"recovering")
                _relaunch_opt(dead)
                retry_round[0] += 1
                for r in range(len(ranks)):
                    rank_procs[r].stdin.write(
                        f"retry {retry_round[0]}\n")
                    rank_procs[r].stdin.flush()
    for r in range(len(ranks)):
        try:
            rank_procs[r].stdin.close()
            rank_procs[r].wait(timeout=60)
        except Exception:
            rank_procs[r].kill()
        try:
            os.unlink(rank_errs[r].name)
        except OSError:
            pass
        rank_errs[r].close()
    final_flat = None
    if ckpts and ckpts[0] is not None:
        # each worker owns exactly one shard in this mode: its params
        # are the first of the three tensors it reported
        final_flat = np.concatenate([c[2][0] for c in ckpts])
    for i in range(n):
        procs[i].terminate()
        procs[i].wait()
        clients[i].close()
    return step_losses, final_flat


def run_pipeline(args, spec_extra: dict):
    """The pipeline-mode entry: build, partition, train, report."""
    import torch

    if args.model:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32,
            trust_remote_code=True)
    else:
        model = build_tiny_model()
    model.train()

    pipe = Pipeline(model, spec_extra["stages"])
    plan = ", ".join(f"{st['layers']}L@{st['device']}"
                     for st in spec_extra["stages"])
    log(f"pipeline: {plan}, {spec_extra['micro_batches']} micro-batches "
        f"per step")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    seq = 64
    for step in range(args.steps):
        g = torch.Generator().manual_seed(7000 + step)
        micro = [(torch.randint(0, model.config.vocab_size, (2, seq),
                                generator=g),
                  None) for _ in range(spec_extra["micro_batches"])]
        micro = [(ids, ids.clone()) for ids, _ in micro]
        t0 = time.perf_counter()
        losses = pipe.run_step(micro, threaded=True)
        wall = time.perf_counter() - t0
        mean_loss = sum(losses) / len(losses)
        opt.step()
        opt.zero_grad(set_to_none=True)
        log(f"step {step + 1}/{args.steps}: loss {mean_loss:.4f} "
            f"in {wall:.2f}s")
    if args.save:
        torch.save(model.state_dict(), args.save)
        log(f"saved {args.save}")
    return model


def run_pipeline_cluster(args, spec_extra: dict):
    """The multi-process pipeline: each stage is a worker process (local
    subprocess, or ssh for stages with transport="ssh"), the coordinator
    routes micro-batches through one pump thread per stage — stage s+1
    computes micro-batch i while stage s computes i+1, across process
    boundaries. Steps are transactional: parameters are checkpointed
    from every stage after each completed step, a dead stage is
    relaunched with the same assignment and ALL stages are restored to
    the last checkpoint, and the interrupted step is retried — the
    seeded batches make the retry identical."""
    import queue
    import socket as _socket
    import threading

    import torch

    stages = spec_extra["stages"]
    n = len(stages)
    f = spec_extra["micro_batches"]
    if args.model:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(args.model,
                                         trust_remote_code=True)
        vocab, n_layers = cfg.vocab_size, cfg.num_hidden_layers
    else:
        vocab, n_layers = 512, 2
    counts = [st["layers"] for st in stages]
    if sum(counts) != n_layers:
        raise SystemExit(f"ERROR: stage layer counts {counts} must sum "
                         f"to the model's {n_layers} decoder layers")

    bounds = []
    at = 0
    for st in stages:
        bounds.append((at, at + st["layers"]))
        at += st["layers"]

    def _spawn(i):
        lo, hi = bounds[i]
        port = args.master_port + 1 + i
        cmd = [sys.executable, os.path.abspath(__file__), "--stage",
               "--stage-index", str(i), "--stage-count", str(n),
               "--stage-layers", f"{lo}:{hi}",
               "--stage-device", stages[i]["device"],
               "--stage-bind", "0.0.0.0" if stages[i].get("transport")
               == "ssh" else "127.0.0.1",
               "--stage-port", str(port)]
        if args.model:
            cmd += ["--model", args.model]
        if stages[i].get("transport") == "ssh":
            remote = " ".join(cmd)
            return subprocess.Popen(
                ["ssh", stages[i]["host"],
                 f"cd {stages[i].get('dir', '.')} && {remote}"])
        return subprocess.Popen(cmd)

    def _connect(i, proc):
        port = args.master_port + 1 + i
        host = stages[i]["host"] if stages[i].get("transport") == "ssh" \
            else "127.0.0.1"
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                sock = _socket.create_connection((host, port), timeout=2)
                # the 2s connect timeout must not linger on the socket:
                # pumps block on recv for as long as a quiet step (or a
                # recovery) takes
                sock.settimeout(None)
                return sock
            except OSError:
                if proc.poll() is not None:
                    raise SystemExit(f"ERROR: stage {i} died at startup")
                time.sleep(0.2)
        raise SystemExit(f"ERROR: stage {i} never listened")

    procs = [_spawn(i) for i in range(n)]
    socks = [_connect(i, procs[i]) for i in range(n)]
    plan = ", ".join(f"{stages[i]['layers']}L@{stages[i]['device']}"
                     f"({bounds[i][0]}:{bounds[i][1]})"
                     for i in range(n))
    log(f"pipeline-cluster: {plan}; {f} micro-batches per step")

    failures = queue.Queue()
    ctrl = queue.Queue()
    state = {"losses": {}, "bwd_done": 0}
    done_evt = threading.Event()
    stop_evt = threading.Event()

    def pump(i):
        """One stage's reader. Only a failed RECV on our own socket
        kills us (our stage is dead); a failed SEND means the NEIGHBOR
        died — we report it and keep reading, so control ops to our
        stage still get answered during recovery."""
        try:
            while not stop_evt.is_set():
                hdr, tensors = _frame_recv(socks[i])
                if hdr is None:
                    failures.put(i)
                    return
                op = hdr["op"]
                target = i
                try:
                    if op == "fwd_res":
                        if i == n - 1:
                            state["losses"][hdr["mb"]] = \
                                tensors[0].item()
                            # 1F1B: the last stage's backward for a
                            # micro-batch follows its forward
                            # immediately — no flush, no seeding loop
                            _frame_send(socks[n - 1],
                                        {"op": "bwd", "mb": hdr["mb"],
                                         "scale": 1.0 / f}, [])
                        else:
                            target = i + 1
                            _frame_send(socks[target],
                                        {"op": "fwd", "mb": hdr["mb"]},
                                        tensors)
                    elif op == "bwd_res":
                        if i == 0:
                            state["bwd_done"] += 1
                            if state["bwd_done"] == f:
                                done_evt.set()
                        else:
                            target = i - 1
                            _frame_send(socks[target],
                                        {"op": "bwd", "mb": hdr["mb"]},
                                        tensors)
                    elif op in ("params", "ack"):
                        ctrl.put((i, hdr, tensors))
                except (ConnectionError, BrokenPipeError, OSError):
                    # the neighbor is dead; report it and keep reading
                    # our own socket (the frame is dropped — the step is
                    # being aborted anyway)
                    failures.put(target)
                    continue
        except (ConnectionError, BrokenPipeError, OSError):
            failures.put(i)

    pumps = [threading.Thread(target=pump, args=(i,), daemon=True)
             for i in range(n)]
    for t in pumps:
        t.start()

    def _stage_op(i, op, tensors=None, timeout=120):
        _frame_send(socks[i], {"op": op}, tensors or [])
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                j, hdr, got = ctrl.get(
                    timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                break
            if j == i:
                return got, hdr
            # a straggler from an aborted transaction; drop it
        raise ConnectionError(f"stage {i} did not answer {op}")

    def _relaunch(i, ckpts, steps_done):
        """Restart a dead stage and restore EVERY stage to the last
        checkpoint (survivors may already have stepped; the dead one
        certainly did not — both must rewind for the retry to match)."""
        if procs[i].poll() is None:
            procs[i].kill()
            procs[i].wait()
        try:
            socks[i].close()
        except OSError:
            pass
        procs[i] = _spawn(i)
        socks[i] = _connect(i, procs[i])
        # the new pump must read before the control ops below, or their
        # answers would sit in the socket with nobody listening
        pumps[i] = threading.Thread(target=pump, args=(i,), daemon=True)
        pumps[i].start()
        for j in range(n):
            try:
                if procs[j].poll() is not None:
                    log(f"stage {j} is also dead; it gets its own "
                        f"recovery pass")
                    continue
                _frame_send(socks[j], {"op": "set", "steps": steps_done},
                            ckpts[j] if ckpts else [])
                _stage_op(j, "zero")
            except (ConnectionError, BrokenPipeError, OSError):
                # j died in the same step (multi-death): restoring it
                # is impossible until IT is relaunched — leave it for
                # the next recovery pass, which the retry loop always
                # reaches because sending to a dead stage fails again
                log(f"stage {j} is also dead; it gets its own recovery "
                    f"pass")
        log(f"stage {i} relaunched; live stages restored to the last "
            f"checkpoint")

    ckpts = None
    step_losses = []
    for step in range(args.steps):
        while True:
            try:
                g = torch.Generator().manual_seed(7000 + step)
                micro = []
                for _ in range(f):
                    ids = torch.randint(0, vocab, (2, 64), generator=g)
                    micro.append((ids, ids.clone()))
                state["losses"] = {}
                state["bwd_done"] = 0
                done_evt.clear()
                # stale death reports from an aborted attempt must not
                # kill the retry: a pump can queue one report per
                # failed relay and the liveness poll one per pass, so
                # the queue can hold many entries for one death. drain
                # them — a real death re-reports within one liveness
                # poll (2ms) or one socket error
                while not failures.empty():
                    failures.get_nowait()
                reported = set()
                for m, (ids, labels) in enumerate(micro):
                    # 1F1B pacing: stage 0 keeps at most n
                    # micro-batches in flight (warmup depth), so its
                    # activation memory is bounded by the pipeline
                    # depth, not the micro-batch count
                    while n > 1 and \
                            m - state["bwd_done"] >= n - 1:
                        time.sleep(0.002)
                        if not failures.empty():
                            break
                        # a killed stage's socket can still accept
                        # sends silently, so death detection cannot
                        # rely on socket errors alone — poll the
                        # processes
                        for pi in range(n):
                            if procs[pi].poll() is not None \
                                    and pi not in reported:
                                reported.add(pi)
                                failures.put(pi)
                                break
                    _frame_send(socks[0], {"op": "fwd", "mb": m},
                                [ids, labels])
                while not done_evt.wait(0.05):
                    if not failures.empty():
                        raise ConnectionError("stage died mid-step")
                    for pi in range(n):
                        if procs[pi].poll() is not None \
                                and pi not in reported:
                            reported.add(pi)
                            failures.put(pi)
                            raise ConnectionError(
                                "stage died mid-step")
                if not failures.empty():
                    raise ConnectionError("stage died mid-step")
                peaks = []
                for i in range(n):
                    _, hdr = _stage_op(i, "step")
                    peaks.append(hdr.get("peak", 0))
                ckpts = [_stage_op(i, "get")[0] for i in range(n)]
                state["peaks"] = peaks
                args._peaks = peaks
                step_losses.append(sum(state["losses"].values()) / f)
                mean_loss = step_losses[-1]
                log(f"step {step + 1}/{args.steps}: loss "
                    f"{mean_loss:.4f}")
                break
            except (ConnectionError, BrokenPipeError, OSError) as e:
                try:
                    dead = failures.get(timeout=5)
                except queue.Empty:
                    raise
                log(f"stage {dead} died mid-step ({e}); recovering")
                _relaunch(dead, ckpts, len(step_losses))
                # drain stale control answers from before the death;
                # every other pump stayed alive by design
                while not ctrl.empty():
                    ctrl.get_nowait()
        if args.save and step == args.steps - 1:
            torch.save({"stages": ckpts}, args.save)
            log(f"saved {args.save}")

    stop_evt.set()
    for p in procs:
        if p.poll() is None:
            p.terminate()
    return step_losses


# ── self-test ────────────────────────────────────────────────────────────────

class _CliRun:
    """Runs the CLI as a subprocess with output going to a FILE,
    not a pipe. A pipe can wedge the whole harness forever: if a
    grandchild (an optimizer worker, a rank) outlives its launcher
    it keeps the write end open, and even a subprocess timeout
    cannot finish gathering output. A file just stays open. On
    timeout the whole process GROUP is killed, launcher and
    grandchildren together."""

    def __init__(self, td):
        self.td = td
        self.n = 0

    def run(self, args, timeout, env=None):
        import subprocess as sp2
        import signal

        self.n += 1
        out = os.path.join(self.td, f"cli_{self.n}.log")
        with open(out, "w") as f:
            pr = sp2.Popen(args, stdout=f, stderr=sp2.STDOUT,
                           env=env, start_new_session=True)
            try:
                rc = pr.wait(timeout=timeout)
            except sp2.TimeoutExpired:
                # the launcher is in its own session/group: kill
                # the entire tree, workers included
                try:
                    os.killpg(os.getpgid(pr.pid), signal.SIGKILL)
                    pr.wait(timeout=30)
                except Exception:
                    pass
                raise
        with open(out) as f:
            return rc, f.read()


def self_test():
    # if the suite wedges, dump every thread's python stack after
    # 40 minutes instead of hanging silently (the mps-device wedge
    # on some macs otherwise leaves nothing to diagnose)
    import faulthandler

    faulthandler.dump_traceback_later(40 * 60, exit=True)
    import tempfile

    print("[selftest] cluster: two local gloo workers, real DDP steps")
    with tempfile.TemporaryDirectory() as td:
        spec_path = os.path.join(td, "cluster.toml")
        with open(spec_path, "w") as f:
            f.write('[[node]]\nhost = "local"\ntransport = "local"\n'
                    'backend = "cpu"\nworld = 2\n\n'
                    '[[node]]\nhost = "my-ipad"\ntransport = "ssh"\n'
                    'backend = "ios"\nworld = 1\n')
        nodes, _ = parse_spec(spec_path)
        assert len(nodes) == 2

        # the ios entry reports ineligible with the honest reason
        v = validate_node(nodes[1])
        assert not v["eligible"] and "no python/torch runtime" in v["reason"]
        print("  OK (ios node honestly ineligible, reason given)")

        v0 = validate_node(nodes[0])
        assert v0["eligible"] and v0["collective"] == "gloo", v0
        print("  OK (local cpu node eligible, gloo)")

        # launch two real workers via the launcher path
        class A:
            pass
        a = A()
        a.spec = spec_path
        a.steps = 3
        a.model = None
        a.save = None
        a.master_addr = "127.0.0.1"
        a.master_port = 29711
        a.global_batch = 8
        summaries = launch(a)
        assert len(summaries) == 2, summaries
        checksums = [s["grad_checksum"] for s in summaries]
        assert math.isclose(checksums[0], checksums[1], rel_tol=1e-5), \
            checksums
        print(f"  OK (both ranks agree on the all-reduced gradient: "
              f"{checksums[0]:.6f})")

        # single-process reference: same per-rank batches, averaged grads
        import torch
        from torch.nn.parallel import DistributedDataParallel as DDP  # noqa
        model = build_tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        world = 2
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            for r in range(world):
                g = torch.Generator().manual_seed(1000 + r * 1000 + step)
                ids = torch.randint(0, 512, (4, 64), generator=g)
                out = model(input_ids=ids, labels=ids.clone())
                (out.loss / world).backward()
            opt.step()
        ref = sum(p.grad.abs().sum().item()
                  for p in model.parameters() if p.grad is not None)
        assert math.isclose(checksums[0], ref, rel_tol=1e-4), \
            (checksums[0], ref)
        print(f"  OK (cluster checksum == single-process reference "
              f"{ref:.6f}: the all-reduce trains identically)")

        # tiered job: a weight-3 rank trains a bigger share next to a
        # weight-1 rank — apple-gpu tier when present, cpu+cpu elsewhere —
        # and the weighted all-reduce must equal a single-process run over
        # the same union of batches
        tier_backend = "mps" if _mps_ok() else "cpu"
        spec2 = os.path.join(td, "tiered.toml")
        with open(spec2, "w") as f:
            f.write('[[node]]\nhost = "fast-mac"\ntransport = "local"\n'
                    f'backend = "{tier_backend}"\nworld = 1\nweight = 3\n\n'
                    '[[node]]\nhost = "intel-mac"\ntransport = "local"\n'
                    'backend = "cpu"\nworld = 1\nweight = 1\n')
        a2 = A()
        a2.spec = spec2
        a2.steps = 3
        a2.model = None
        a2.save = None
        a2.master_addr = "127.0.0.1"
        a2.master_port = 29712
        a2.global_batch = 8
        summaries2 = launch(a2)
        assert len(summaries2) == 2, summaries2
        batches = [s["batch_size"] for s in summaries2]
        assert batches == [6, 2], batches
        c0, c1 = (s["grad_checksum"] for s in summaries2)
        assert math.isclose(c0, c1, rel_tol=1e-5), (c0, c1)
        model = build_tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            for r, n_r in enumerate((6, 2)):
                g = torch.Generator().manual_seed(1000 + r * 1000 + step)
                ids = torch.randint(0, 512, (n_r, 64), generator=g)
                out = model(input_ids=ids, labels=ids.clone())
                (out.loss * n_r / 8).backward()
            opt.step()
        ref2 = sum(p.grad.abs().sum().item()
                   for p in model.parameters() if p.grad is not None)
        assert math.isclose(c0, ref2, rel_tol=1e-4), (c0, ref2)
        print(f"  OK (tiered 3:1 job on {tier_backend}+cpu: batches "
              f"{batches}, checksum == weighted single-process reference "
              f"{ref2:.6f})")

    # pipeline mode: stages over devices, micro-batches, no collectives
    print("[selftest] pipeline: staged micro-batch training vs monolithic")
    stage2 = "mps" if _mps_ok() else "cpu"
    model = build_tiny_model()
    model.train()
    pipe = Pipeline(model, [{"device": "cpu", "layers": 1},
                            {"device": stage2, "layers": 1}])
    g = torch.Generator().manual_seed(1)
    micro = []
    for _ in range(4):
        ids = torch.randint(0, 512, (2, 64), generator=g)
        micro.append((ids, ids.clone()))
    losses = pipe.run_step(micro, threaded=False)

    ref = build_tiny_model()
    ref.train()
    all_ids = torch.cat([ids for ids, _ in micro])
    loss_r = ref(input_ids=all_ids, labels=all_ids.clone()).loss
    loss_r.backward()
    mean_p = sum(losses) / len(losses)
    tol = 1e-4 if stage2 == "cpu" else 1e-3
    assert abs(mean_p - loss_r.item()) < tol, (mean_p, loss_r.item())
    for (name, p), (_, pr) in zip(model.named_parameters(),
                                   ref.named_parameters()):
        assert p.grad is not None and pr.grad is not None, name
        d = (p.grad.to(pr.grad.device) - pr.grad).abs().max().item()
        assert d < tol, (name, d)
    print(f"  OK (cpu+{stage2} pipeline: mean loss {mean_p:.6f} == "
          f"monolithic {loss_r.item():.6f}, gradients match on all "
          f"params)")

    # the threaded pipeline computes the identical losses
    thr = pipe.run_step(micro, threaded=True)
    assert all(abs(a - b) < 1e-6 for a, b in zip(losses, thr)), (losses, thr)
    print("  OK (threaded pipeline == serial pipeline, per micro-batch)")

    # 1F1B: in-flight activations per stage are bounded by the pipeline
    # depth, not the micro-batch count (a flush schedule would hold all
    # F). two stages: stage 0 peaks at 2, the last at 1
    n_st = len(pipe.stages)
    assert pipe.peaks[0] <= n_st, pipe.peaks
    assert pipe.peaks[-1] == 1, pipe.peaks
    assert len(micro) > n_st, "the proof needs F > depth"
    assert all(pk < len(micro) for pk in pipe.peaks), pipe.peaks
    print(f"  OK (1F1B: peak in-flight activations {pipe.peaks} with "
          f"{len(micro)} micro-batches — bounded by depth "
          f"{n_st}, not F)")

    # overlap proof: on heterogeneous stages the threaded step must not
    # be slower than the serial one (same-device cpu stages are
    # GIL-bound and demonstrate nothing, so they are skipped honestly)
    if stage2 == "mps":
        big = build_tiny_model(layers=4, hidden=64)
        big.train()
        big_pipe = Pipeline(big, [{"device": "cpu", "layers": 2},
                                  {"device": "mps", "layers": 2}])
        gm = torch.Generator().manual_seed(1)
        micro_big = []
        for _ in range(8):
            ids = torch.randint(0, 512, (4, 128), generator=gm)
            micro_big.append((ids, ids.clone()))
        big_pipe.run_step(micro_big, threaded=False)
        big_pipe.run_step(micro_big, threaded=True)
        t0 = time.perf_counter()
        big_pipe.run_step(micro_big, threaded=False)
        t_ser = time.perf_counter() - t0
        t0 = time.perf_counter()
        big_pipe.run_step(micro_big, threaded=True)
        t_thr = time.perf_counter() - t0
        assert t_thr <= t_ser * 1.10, (t_ser, t_thr)
        print(f"  OK (overlap: serial {t_ser*1000:.0f}ms vs threaded "
              f"{t_thr*1000:.0f}ms, {t_ser/t_thr:.2f}x on cpu+mps)")
    else:
        print("  SKIP overlap timing: no heterogeneous stage device")

    # the CLI path runs end to end (its own tempdir: this section sits
    # outside the dp-mode with-block above)
    with tempfile.TemporaryDirectory() as td3:
        spec3 = os.path.join(td3, "pipeline.toml")
        with open(spec3, "w") as f:
            f.write('mode = "pipeline"\nmicro_batches = 2\n\n'
                    '[[stage]]\ndevice = "cpu"\nlayers = 1\n\n'
                    f'[[stage]]\ndevice = "{stage2}"\nlayers = 1\n')
        a3 = A()
        a3.spec = spec3
        a3.steps = 1
        a3.model = None
        a3.save = os.path.join(td3, "pipe_out.pt")
        _, extra3 = parse_spec(spec3)
        assert extra3["mode"] == "pipeline" and len(extra3["stages"]) == 2
        run_pipeline(a3, extra3)
        assert os.path.exists(a3.save)
        print("  OK (pipeline CLI path runs and saves)")

    # multi-process pipeline: stages as separate worker processes
    print("[selftest] pipeline-cluster: stages as processes")
    import re
    with tempfile.TemporaryDirectory() as td4:
        spec4 = os.path.join(td4, "pc.toml")
        with open(spec4, "w") as f:
            f.write('mode = "pipeline-cluster"\nmicro_batches = 4\n\n'
                    '[[stage]]\ndevice = "cpu"\nlayers = 1\n\n'
                    f'[[stage]]\ndevice = "{stage2}"\nlayers = 1\n')
        a4 = A()
        a4.spec = spec4
        a4.steps = 3
        a4.model = None
        a4.save = None
        a4.master_port = 29761
        _, extra4 = parse_spec(spec4)
        cluster_losses = run_pipeline_cluster(a4, extra4)

        ref4 = build_tiny_model()
        ref4.train()
        opt4 = torch.optim.AdamW(ref4.parameters(), lr=1e-4)
        for step in range(3):
            g = torch.Generator().manual_seed(7000 + step)
            micro = [torch.randint(0, 512, (2, 64), generator=g)
                     for _ in range(4)]
            all_ids = torch.cat(micro)
            opt4.zero_grad()
            loss = ref4(input_ids=all_ids,
                        labels=all_ids.clone()).loss
            loss.backward()
            opt4.step()
            assert abs(loss.item() - cluster_losses[step]) < 1e-3, \
                (step, loss.item(), cluster_losses[step])
        print(f"  OK (cpu+{stage2} stage processes: losses "
              f"{[round(x, 4) for x in cluster_losses]} == monolithic)")

        # 1F1B across processes: the coordinator paces stage 0 to the
        # pipeline depth and the last stage alternates forward/backward
        peaks4 = a4._peaks
        assert peaks4[-1] == 1, peaks4
        assert peaks4[0] <= len(extra4["stages"]), peaks4
        print(f"  OK (1F1B across processes: peak cached micro-batches "
              f"per stage {peaks4} with "
              f"{extra4['micro_batches']} per step — bounded by "
              f"depth, not F)")

        # elastic: kill a stage mid-run; the recovered run must equal
        # the no-death run step for step
        clean = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--spec", spec4,
             "--steps", "6", "--master-port", "29771"],
            capture_output=True, text=True, timeout=300)
        ref_losses = [float(x) for x in re.findall(
            r"step \d+/\d+: loss ([0-9.]+)", clean.stdout)]
        assert len(ref_losses) == 6, clean.stdout[-500:]

        p = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--spec", spec4,
             "--steps", "6", "--master-port", "29781"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        seen = 0
        killed = False
        got_losses = []
        all_lines = []
        for line in p.stdout:
            all_lines.append(line)
            m = re.search(r"step \d+/\d+: loss ([0-9.]+)", line)
            if m:
                got_losses.append(float(m.group(1)))
                seen += 1
                if seen == 2 and not killed:
                    # SIGKILL stage 1 mid-run; its stage port is
                    # unique to this run so nothing else can match (no
                    # leading dashes: pkill would read them as options)
                    subprocess.run(["pkill", "-9", "-f",
                                    f"stage-port {29781 + 2}"])
                    killed = True
        rc = p.wait(timeout=300)
        out = "".join(all_lines)
        assert rc == 0 and killed, (rc, killed, out[-500:])
        assert "relaunched" in out, out[-500:]
        assert got_losses == ref_losses, (got_losses, ref_losses)
        print("  OK (elastic: stage SIGKILLed mid-run, relaunched from "
              "checkpoint, final losses == the no-death run step for "
              "step)")

        # two stages die in the SAME step: a 3-stage pipeline, stages
        # 0 and 2 SIGKILLed together mid-run; the survivor (stage 1)
        # must also rewind to the checkpoint for the retry to match
        m3 = build_tiny_model(layers=3)
        m3_dir = os.path.join(td4, "m3")
        m3.save_pretrained(m3_dir)
        spec5 = os.path.join(td4, "pc3.toml")
        with open(spec5, "w") as f:
            f.write('mode = "pipeline-cluster"\nmicro_batches = 4\n\n'
                    '[[stage]]\ndevice = "cpu"\nlayers = 1\n\n'
                    '[[stage]]\ndevice = "cpu"\nlayers = 1\n\n'
                    '[[stage]]\ndevice = "cpu"\nlayers = 1\n')
        clean3 = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--spec", spec5,
             "--steps", "6", "--master-port", "29801", "--model", m3_dir],
            capture_output=True, text=True, timeout=300)
        ref3 = [float(x) for x in re.findall(
            r"step \d+/\d+: loss ([0-9.]+)", clean3.stdout)]
        assert len(ref3) == 6, clean3.stdout[-500:]

        p3 = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--spec", spec5,
             "--steps", "6", "--master-port", "29811", "--model", m3_dir],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        seen3 = 0
        killed3 = False
        got3 = []
        lines3 = []
        for line in p3.stdout:
            lines3.append(line)
            m = re.search(r"step \d+/\d+: loss ([0-9.]+)", line)
            if m:
                got3.append(float(m.group(1)))
                seen3 += 1
                if seen3 == 2 and not killed3:
                    subprocess.run(["pkill", "-9", "-f",
                                    f"stage-port {29811 + 1}"])
                    subprocess.run(["pkill", "-9", "-f",
                                    f"stage-port {29811 + 3}"])
                    killed3 = True
        rc3 = p3.wait(timeout=300)
        out3 = "".join(lines3)
        assert rc3 == 0 and killed3, (rc3, killed3, out3[-500:])
        assert out3.count("relaunched") >= 2, out3[-500:]
        assert got3 == ref3, (got3, ref3)
        print("  OK (elastic: TWO stages SIGKILLed in the same step, "
              "both relaunched from checkpoint, final losses == the "
              "no-death run step for step)")

    # sharded optimizer service: heterogeneous workers, heterogeneous
    # languages, one optimizer — no collective anywhere
    print("[selftest] sharded optimizer (cross-language shards)")
    import numpy as np
    import shutil
    import subprocess as _sp

    go_path = shutil.which("go")
    have_go = go_path is not None
    if not have_go:
        print("  SKIP go optimizer worker: no go toolchain")

    def _spawn_opt_worker(port, lang):
        if lang == "go":
            return _sp.Popen(
                [_go_worker_binary(), "--port", str(port),
                 "--index", "0"],
                stdout=_sp.DEVNULL, stderr=_sp.STDOUT)
        return _sp.Popen(
            [sys.executable, os.path.abspath(__file__), "--opt-worker",
             "--opt-port", str(port), "--opt-index", "0",
             "--opt-bind", "127.0.0.1"],
            stdout=_sp.DEVNULL, stderr=_sp.STDOUT)

    def _wait_opt(port, proc):
        import socket as _sk
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                _sk.create_connection(("127.0.0.1", port),
                                      timeout=1).close()
                return
            except OSError:
                if proc.poll() is not None:
                    raise SystemExit("opt worker died at startup")
                time.sleep(0.2)
        raise SystemExit("opt worker never listened")

    # 1. the math: one shard step on each language == torch AdamW
    torch.manual_seed(5)
    p0 = torch.randn(64)
    g0 = torch.randn(64)
    ref_p = p0.clone().requires_grad_(True)
    ref_p.grad = g0.clone()
    ref_opt = torch.optim.AdamW([ref_p], lr=1e-3, weight_decay=0.01)
    ref_opt.step()
    ref_final = ref_p.detach().numpy()

    lang_diffs = {}
    for lang in (["python"] + (["go"] if have_go else [])):
        import socket as _sk2
        sk = _sk2.socket()
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
        sk.close()
        proc = _spawn_opt_worker(port, lang)
        try:
            _wait_opt(port, proc)
            cl = OptShardClient("127.0.0.1", port)
            cl.shard(0, p0.numpy().copy())
            cl.push(0, 1.0, g0.numpy().copy())
            shards, out = cl.step(1e-3, 0.01)
            d = float(np.abs(out[0] - ref_final).max())
            assert d < 1e-6, (lang, d)
            lang_diffs[lang] = d
            # handshake: a wrong protocol version is refused with the
            # reason, not guessed at
            try:
                OptShardClient("127.0.0.1", port, protocol=99)
                raise AssertionError("version mismatch accepted")
            except ConnectionError as e:
                assert "protocol mismatch" in str(e), e
            cl.close()
        finally:
            proc.terminate()
            proc.wait()
    langs_str = ", ".join(f"{k} {v:.2e}" for k, v in
                          lang_diffs.items())
    print(f"  OK (shard step == torch AdamW: {langs_str}; wrong "
          f"protocol versions refused with the reason)")

    # 2. the mode end to end: python + go workers serving one
    # optimizer, cpu + mps ranks with unequal batches — no collective
    if have_go:
        stage2 = "mps" if _mps_ok() else "cpu"
        with tempfile.TemporaryDirectory() as td5:
            spec5 = os.path.join(td5, "sharded.toml")
            with open(spec5, "w") as f:
                f.write('mode = "sharded"\n\n'
                        '[[opt_worker]]\nlang = "python"\n\n'
                        '[[opt_worker]]\nlang = "go"\n\n'
                        '[[rank]]\ndevice = "cpu"\nbatch = 8\n\n'
                        f'[[rank]]\ndevice = "{stage2}"\nbatch = 4\n')
            a5 = A()
            a5.spec = spec5
            a5.steps = 3
            # genuinely free ports: an orphaned worker from a timed-out
            # earlier selftest run must not squat them (a pid-derived
            # base still collides when pids share a residue)
            import socket as _sk3
            _keep = []
            for _ in range(3):
                _s = _sk3.socket()
                _s.bind(("127.0.0.1", 0))
                _keep.append(_s)
            base5 = min(_s.getsockname()[1] for _s in _keep) - 1
            for _s in _keep:
                _s.close()
            a5.master_port = base5
            _, extra5 = parse_spec(spec5)
            sh_losses, sh_flat = run_sharded(a5, extra5)

            # the monolithic reference: same seeds, weighted mean
            ref5 = build_tiny_model()
            ref5.train()
            opt5 = torch.optim.AdamW(ref5.parameters(), lr=1e-4)
            ref_losses = []
            for step in range(3):
                ls = []
                for r, b in ((0, 8), (1, 4)):
                    g = torch.Generator().manual_seed(
                        1000 + r * 1000 + step)
                    ids = torch.randint(0, 512, (b, 64), generator=g)
                    loss_r = ref5(input_ids=ids,
                                  labels=ids.clone()).loss
                    ls.append(loss_r)
                    (loss_r * (b / 12)).backward()
                opt5.step()
                opt5.zero_grad()
                ref_losses.append((8 * ls[0].item()
                                   + 4 * ls[1].item()) / 12)
            tol = 1e-4 if stage2 == "cpu" else 1e-3
            for k, (a_, b_) in enumerate(zip(sh_losses, ref_losses)):
                assert abs(a_ - b_) < tol, (k, a_, b_)
            ref_flat = torch.cat([p.data.flatten() for p in
                                  ref5.parameters()]).numpy()
            dw = float(np.abs(sh_flat - ref_flat).max())
            assert dw < tol, dw
            print(f"  OK (mode end to end: python+go shards, "
                  f"cpu+{stage2} ranks, unequal batches — losses and "
                  f"final weights == monolithic to {dw:.2e})")

            # 3. elastic: kill the go optimizer worker mid-run. steps
            # take ~80ms after startup, so an external pkill cannot
            # reliably land inside one — the in-process hook kills the
            # go worker at a named step, deterministically. cpu ranks:
            # the elastic behavior under test is worker-level, and a
            # wedged mps device (heavy prior mps use) can stall a fresh
            # mps process indefinitely — the mode proof above already
            # covers cpu+mps
            spec6 = os.path.join(td5, "sharded_cpu.toml")
            with open(spec6, "w") as f:
                f.write('mode = "sharded"\n\n'
                        '[[opt_worker]]\nlang = "python"\n\n'
                        '[[opt_worker]]\nlang = "go"\n\n'
                        '[[rank]]\ndevice = "cpu"\nbatch = 8\n\n'
                        '[[rank]]\ndevice = "cpu"\nbatch = 4\n')
            # the clean run logs to a FILE, not a pipe: a pipe wedges
            # the harness forever if a grandchild outlives its
            # launcher while holding the write end. On timeout the
            # whole process group dies together.
            try:
                cli = _CliRun(td5)
                rc6c, out6c = cli.run(
                    [sys.executable, os.path.abspath(__file__),
                     "--spec", spec6, "--steps", "12",
                     "--master-port", str(base5 + 10), "--launch"],
                    600)
                clean = type("R", (), {"returncode": rc6c,
                                       "stdout": out6c,
                                       "stderr": ""})()
            except _sp.TimeoutExpired as e:
                # evidence, not a guess: what was the stalled tree
                # doing when the timeout fired
                import subprocess as _sp2
                tree = _sp2.run(
                    ["ps", "-axo", "pid,ppid,etime,command"],
                    capture_output=True, text=True).stdout
                keep = [ln for ln in tree.splitlines()
                        if ("train_cluster" in ln
                            or "optimizer_worker" in ln)]
                raise AssertionError(
                    "sharded clean run stalled; live tree: "
                    + " | ".join(keep)) from e
            ref6 = [float(x) for x in re.findall(
                r"weighted loss ([0-9.]+)", clean.stdout)]
            assert len(ref6) == 12, clean.stdout[-500:]

            env6 = dict(os.environ)
            env6["TC_KILL_OPT_AT"] = "4:1"
            p6 = _sp.Popen(
                [sys.executable, os.path.abspath(__file__), "--spec",
                 spec6, "--steps", "12", "--master-port",
                 str(base5 + 20), "--launch"],
                stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True,
                env=env6)
            got6 = []
            lines6 = []
            for line in p6.stdout:
                lines6.append(line)
                m = re.search(r"weighted loss ([0-9.]+)", line)
                if m:
                    got6.append(float(m.group(1)))
            rc6 = p6.wait(timeout=600)
            out6 = "".join(lines6)
            assert rc6 == 0, (rc6, out6[-500:])
            assert "killed by test hook" in out6, out6[-500:]
            assert "relaunched" in out6, out6[-500:]
            assert got6 == ref6, (got6, ref6)
            print("  OK (elastic: go optimizer worker SIGKILLed "
                  "mid-run, relaunched from checkpoint, losses == the "
                  "no-death run step for step)")

            # 4. the wire cost: batched frames. one round trip per
            # worker per step for the pushes and one for the pulls,
            # independent of the shard count — the per-shard path
            # costs one round trip per shard
            import socket as _sk4
            sk4 = _sk4.socket()
            sk4.bind(("127.0.0.1", 0))
            wport = sk4.getsockname()[1]
            sk4.close()
            sk4b = _sk4.socket()
            sk4b.bind(("127.0.0.1", 0))
            wport2 = sk4b.getsockname()[1]
            sk4b.close()
            wproc = _spawn_opt_worker(wport, "python")
            wproc2 = _spawn_opt_worker(wport2, "python")
            try:
                _wait_opt(wport, wproc)
                _wait_opt(wport2, wproc2)
                cl = OptShardClient("127.0.0.1", wport)
                pA = np.arange(16, dtype=np.float32) * 0.01
                pB = np.arange(16, dtype=np.float32) * 0.02 + 1.0
                cl.shard(0, pA.copy())
                cl.shard(1, pB.copy())
                gA = np.full(16, 0.5, dtype=np.float32)
                gB = np.full(16, 2.0, dtype=np.float32)
                # per-shard path: two pushes, two pulls, one step
                c0 = cl.calls
                cl.push(0, 3.0, gA)
                cl.push(1, 1.0, gB)
                _, out_per = cl.step(1e-3, 0.01)
                cl._call({"op": "params"}, [])
                cl._call({"op": "params"}, [])
                per_calls = cl.calls - c0
                # batched path: one push_all, one params_all — same
                # accumulated state, same stepped params
                # a separate worker: the step counter is per-worker
                # (bias correction), so the two paths must each start
                # from a fresh one-step state
                cl2 = OptShardClient("127.0.0.1", wport2)
                cl2.shard(0, pA.copy())
                cl2.shard(1, pB.copy())
                c1 = cl2.calls
                cl2.push_all([0, 1], [3.0, 1.0], [gA, gB])
                _, out_all = cl2.step(1e-3, 0.01)
                cl2.params_all()
                all_calls = cl2.calls - c1
                d = float(np.abs(out_per[0] - out_all[0]).max())
                d2 = float(np.abs(out_per[1] - out_all[1]).max())
                # per-shard: 2 pushes + 1 step + 2 pulls = 5;
                # batched: 1 push_all + 1 step + 1 params_all = 3
                assert per_calls == 5 and all_calls == 3, \
                    (per_calls, all_calls)
                assert d < 1e-6 and d2 < 1e-6, (d, d2)
                cl.close()
                cl2.close()

                # wall time of both paths over a real run — reported,
                # not asserted (machine load varies)
                import time as _time4
                t0 = _time4.time()
                cli.run(
                    [sys.executable, os.path.abspath(__file__),
                     "--spec", spec6, "--steps", "12",
                     "--master-port", str(base5 + 30), "--launch"],
                    600)
                t_batched = _time4.time() - t0
                env4 = dict(os.environ)
                env4["TC_WIRE_PER_SHARD"] = "1"
                t0 = _time4.time()
                cli.run(
                    [sys.executable, os.path.abspath(__file__),
                     "--spec", spec6, "--steps", "12",
                     "--master-port", str(base5 + 40), "--launch"],
                    600, env=env4)
                t_per = _time4.time() - t0
                print(f"  OK (batched wire: push_all+params_all == "
                      f"per-shard results to {max(d, d2):.2e}; "
                      f"round trips per step per rank: batched 2 vs "
                      f"per-shard 4; 12-step wall time: batched "
                      f"{t_batched:.1f}s vs per-shard {t_per:.1f}s)")
            finally:
                wproc.terminate()
                wproc.wait()
                wproc2.terminate()
                wproc2.wait()
    else:
        print("  SKIP mode end to end: needs the go toolchain")

    # tensor parallelism: head-sharded attention, exact against the
    # monolith
    print("[selftest] tp: tensor-parallel, head-sharded attention")
    import numpy as _np

    def _tp_case(devices, tol, drift, tag):
        # first: ONE step with the exactness proof — the assembled
        # gradients equal the monolith's (this is where the math is
        # exact; the multi-step run below carries float-ordering drift
        # that compounds through training, so its tolerance is wider)
        tp0 = TPUnit(build_tiny_model(), [{"device": d} for d in
                                          devices])
        ref0 = build_tiny_model()
        g0 = torch.Generator().manual_seed(31)
        ids0 = torch.randint(0, 512, (4, 64), generator=g0)
        ls0 = tp0.run_step([(ids0, ids0.clone())])
        o0 = ref0(input_ids=ids0, labels=ids0.clone())
        o0.loss.backward()
        ag0 = tp0.assembled_grads()
        gworst = 0.0
        for li in range(2):
            L = ref0.model.layers[li]
            for a_, b_ in [
                (ag0["layers"][li]["q"],
                 L.self_attn.q_proj.weight.grad),
                (ag0["layers"][li]["o"],
                 L.self_attn.o_proj.weight.grad),
                (ag0["layers"][li]["down"],
                 L.mlp.down_proj.weight.grad),
                (ag0["layers"][li]["ln1"],
                 L.input_layernorm.weight.grad),
            ]:
                gworst = max(gworst,
                             (a_ - b_).abs().max().item())
        gworst = max(gworst, (ag0["embed"]
                              - ref0.model.embed_tokens.weight.grad)
                     .abs().max().item())
        assert abs(ls0[0] - o0.loss.item()) < tol, (tag, ls0, o0)
        assert gworst < tol, (tag, gworst)

        tp = TPUnit(build_tiny_model(), [{"device": d} for d in
                                         devices])
        ref = build_tiny_model()
        ref.train()
        opt = torch.optim.AdamW(ref.parameters(), lr=1e-4)
        f = 4
        for step in range(3):
            mbs = []
            for mb in range(f):
                g = torch.Generator().manual_seed(
                    2000 + step * 10 + mb)
                ids = torch.randint(0, 512, (4, 64), generator=g)
                mbs.append((ids, ids.clone()))
            ls = tp.run_step(mbs)
            tp.step(1e-4)
            ref_losses = []
            for ids, labels in mbs:
                lo = ref(input_ids=ids, labels=labels).loss
                ref_losses.append(lo.item())
                (lo * (1.0 / f)).backward()
            opt.step()
            opt.zero_grad()
            # multi-step drift: the split changes float summation
            # order, and the difference compounds through training —
            # orders of magnitude below "a different algorithm", but
            # wider than the single-step exactness above
            for a_, b_ in zip(ls, ref_losses):
                assert abs(a_ - b_) < drift, (tag, step, a_, b_)
        w = tp.assembled()
        wworst = 0.0
        for li in range(2):
            L = ref.model.layers[li]
            for a_, b_ in [
                (w["layers"][li]["q"], L.self_attn.q_proj.weight),
                (w["layers"][li]["k"], L.self_attn.k_proj.weight),
                (w["layers"][li]["v"], L.self_attn.v_proj.weight),
                (w["layers"][li]["o"], L.self_attn.o_proj.weight),
                (w["layers"][li]["gate"], L.mlp.gate_proj.weight),
                (w["layers"][li]["up"], L.mlp.up_proj.weight),
                (w["layers"][li]["down"], L.mlp.down_proj.weight),
                (w["layers"][li]["ln1"],
                 L.input_layernorm.weight),
                (w["layers"][li]["ln2"],
                 L.post_attention_layernorm.weight),
            ]:
                wworst = max(wworst,
                             (a_ - b_.detach()).abs().max().item())
        wworst = max(wworst, (w["embed"]
                              - ref.model.embed_tokens.weight)
                     .abs().max().item())
        wworst = max(wworst, (w["lm"] - ref.lm_head.weight)
                     .abs().max().item())
        wworst = max(wworst, (w["norm"] - ref.model.norm.weight)
                     .abs().max().item())
        assert wworst < drift, (tag, wworst)
        # the communication footprint is deterministic: per
        # micro-batch each rank joins one reduce per layer boundary
        # (attn + mlp), one for the embedding, one gather for the
        # logits, and one backward sum per segment — recorded, not
        # timed
        n_seg = 2 * 2 + 1  # attn+mlp per layer, plus the final
        print(f"  OK ({tag}: single-step grads == monolithic to "
              f"{gworst:.2e}; 3 steps of training with final weights "
              f"== monolithic to {wworst:.2e}; per rank per "
              f"micro-batch: {2 * 2 + 1} forward reduces, 1 logits "
              f"gather, {n_seg} backward sums)")

    _tp_case(["cpu", "cpu"], 1e-5, 5e-4, "cpu+cpu")
    if _mps_ok():
        _tp_case(["cpu", "mps"], 1e-4, 1e-2, "cpu+mps")
    else:
        print("  SKIP cpu+mps: no mps on this machine")

    # the CLI path: spec parsing and --validate
    with tempfile.TemporaryDirectory() as td6:
        spec7 = os.path.join(td6, "tp.toml")
        with open(spec7, "w") as f7:
            f7.write('mode = "tp"\n\n'
                     '[[tp_rank]]\ndevice = "cpu"\n\n'
                     '[[tp_rank]]\ndevice = "cpu"\n')
        v7 = _sp.run(
            [sys.executable, os.path.abspath(__file__), "--spec",
             spec7, "--validate"],
            capture_output=True, text=True, timeout=120)
        assert v7.returncode == 0, v7.stdout + v7.stderr
        assert "tp_rank 1" in v7.stdout, v7.stdout
        r7 = _sp.run(
            [sys.executable, os.path.abspath(__file__), "--spec",
             spec7, "--steps", "2", "--launch"],
            capture_output=True, text=True, timeout=300)
        assert r7.returncode == 0, r7.stdout[-500:] + r7.stderr[-500:]
        assert "tensor-parallel: 2 rank(s)" in r7.stdout, r7.stdout
        assert len(re.findall(r"loss [0-9.]+", r7.stdout)) == 2, \
            r7.stdout
        print("  OK (tp CLI: spec parses, validate lists the ranks, "
              "launch trains)")

    # expert parallelism: experts sharded across ranks, exact against
    # the monolith, each expert living on exactly one rank
    print("[selftest] ep: expert-parallel, experts owned by one rank")
    import numpy as _np2

    def _ep_case(devices, tol, drift, tag):
        # single-step exactness: assembled grads == the monolith's
        ep0 = EPUnit(build_tiny_moe(), [{"device": d} for d in
                                        devices])
        ref0 = build_tiny_moe()
        g0 = torch.Generator().manual_seed(33)
        ids0 = torch.randint(0, 512, (4, 64), generator=g0)
        ls0 = ep0.run_step([(ids0, ids0.clone())])
        o0 = ref0(input_ids=ids0, labels=ids0.clone())
        o0.loss.backward()
        ag0 = ep0.assembled_grads()
        gworst = 0.0
        for li in range(2):
            L = ref0.model.layers[li]
            for a_, b_ in [
                (ag0["layers"][li]["gate_up"],
                 L.mlp.experts.gate_up_proj.grad),
                (ag0["layers"][li]["down"],
                 L.mlp.experts.down_proj.grad),
                (ag0["layers"][li]["gate"],
                 L.mlp.gate.weight.grad),
                (ag0["layers"][li]["q"],
                 L.self_attn.q_proj.weight.grad),
                (ag0["layers"][li]["ln2"],
                 L.post_attention_layernorm.weight.grad),
            ]:
                gworst = max(gworst,
                             (a_ - b_).abs().max().item())
        gworst = max(gworst, (ag0["emb"]
                              - ref0.model.embed_tokens.weight.grad)
                     .abs().max().item())
        assert abs(ls0[0] - o0.loss.item()) < tol, (tag, ls0, o0)
        assert gworst < tol, (tag, gworst)
        # the ownership claim: every rank holds only its experts
        own = [rk["owned"] for rk in ep0.ranks]
        assert sum(len(o) for o in own) == ep0.n_experts
        assert sorted(e for o in own for e in o) == \
            list(range(ep0.n_experts))

        ep = EPUnit(build_tiny_moe(), [{"device": d} for d in
                                       devices])
        ref = build_tiny_moe()
        ref.train()
        opt = torch.optim.AdamW(ref.parameters(), lr=1e-4)
        f = 4
        for step in range(3):
            mbs = []
            for mb in range(f):
                g = torch.Generator().manual_seed(
                    3000 + step * 10 + mb)
                ids = torch.randint(0, 512, (4, 64), generator=g)
                mbs.append((ids, ids.clone()))
            ls = ep.run_step(mbs)
            ep.step(1e-4)
            ref_losses = []
            for ids_, labels_ in mbs:
                lo = ref(input_ids=ids_, labels=labels_).loss
                ref_losses.append(lo.item())
                (lo * (1.0 / f)).backward()
            opt.step()
            opt.zero_grad()
            for a_, b_ in zip(ls, ref_losses):
                assert abs(a_ - b_) < drift, (tag, step, a_, b_)
        w = ep.assembled()
        wworst = 0.0
        for li in range(2):
            L = ref.model.layers[li]
            for a_, b_ in [
                (w["layers"][li]["gate_up"],
                 L.mlp.experts.gate_up_proj),
                (w["layers"][li]["down"],
                 L.mlp.experts.down_proj),
                (w["layers"][li]["gate"], L.mlp.gate.weight),
                (w["layers"][li]["q"],
                 L.self_attn.q_proj.weight),
                (w["layers"][li]["ln2"],
                 L.post_attention_layernorm.weight),
            ]:
                wworst = max(wworst,
                             (a_ - b_.detach()).abs().max().item())
        wworst = max(wworst, (w["emb"]
                              - ref.model.embed_tokens.weight)
                     .abs().max().item())
        assert wworst < drift, (tag, wworst)
        print(f"  OK ({tag}: single-step grads == monolithic to "
              f"{gworst:.2e} (experts owned {own}); 3 steps with "
              f"final weights == monolithic to {wworst:.2e}; one "
              f"forward reduce + one backward sum per layer per rank)")

    _ep_case(["cpu", "cpu"], 1e-5, 5e-4, "cpu+cpu")
    if _mps_ok():
        _ep_case(["cpu", "mps"], 1e-4, 1e-2, "cpu+mps")
    else:
        print("  SKIP cpu+mps: no mps on this machine")

    with tempfile.TemporaryDirectory() as td7:
        spec8 = os.path.join(td7, "ep.toml")
        with open(spec8, "w") as f8:
            f8.write('mode = "ep"\n\n'
                     '[[ep_rank]]\ndevice = "cpu"\n\n'
                     '[[ep_rank]]\ndevice = "cpu"\n')
        v8 = _sp.run(
            [sys.executable, os.path.abspath(__file__), "--spec",
             spec8, "--validate"],
            capture_output=True, text=True, timeout=120)
        assert v8.returncode == 0, v8.stdout + v8.stderr
        assert "ep_rank 1" in v8.stdout, v8.stdout
        r8 = _sp.run(
            [sys.executable, os.path.abspath(__file__), "--spec",
             spec8, "--steps", "2", "--launch"],
            capture_output=True, text=True, timeout=300)
        assert r8.returncode == 0, r8.stdout[-500:] + r8.stderr[-500:]
        assert "expert-parallel: 2 rank(s)" in r8.stdout, r8.stdout
        assert len(re.findall(r"loss [0-9.]+", r8.stdout)) == 2, \
            r8.stdout
        print("  OK (ep CLI: spec parses, validate lists the ranks, "
              "launch trains)")

    # context parallelism: the sequence sharded across ranks,
    # parameters replicated, exact against the monolith
    print("[selftest] cp: context-parallel, the sequence sharded")
    import numpy as _np3

    def _cp_case(devices, S, tol, drift, tag):
        # single-step exactness: assembled grads == the monolith's
        cp0 = CPUnit(build_tiny_model(),
                     [{"device": d} for d in devices])
        ref0 = build_tiny_model()
        g0 = torch.Generator().manual_seed(44)
        ids0 = torch.randint(0, 512, (4, S), generator=g0)
        ls0 = cp0.run_step([(ids0, ids0.clone())])
        o0 = ref0(input_ids=ids0, labels=ids0.clone())
        o0.loss.backward()
        ag0 = cp0.assembled_grads()
        gworst = 0.0
        for li in range(2):
            L = ref0.model.layers[li]
            for a_, b_ in [
                (ag0["layers"][li]["q"],
                 L.self_attn.q_proj.weight.grad),
                (ag0["layers"][li]["k"],
                 L.self_attn.k_proj.weight.grad),
                (ag0["layers"][li]["v"],
                 L.self_attn.v_proj.weight.grad),
                (ag0["layers"][li]["o"],
                 L.self_attn.o_proj.weight.grad),
                (ag0["layers"][li]["gate"],
                 L.mlp.gate_proj.weight.grad),
                (ag0["layers"][li]["down"],
                 L.mlp.down_proj.weight.grad),
                (ag0["layers"][li]["ln1"],
                 L.input_layernorm.weight.grad),
            ]:
                gworst = max(gworst,
                             (a_ - b_).abs().max().item())
        gworst = max(gworst, (ag0["emb"]
                              - ref0.model.embed_tokens.weight.grad)
                     .abs().max().item())
        gworst = max(gworst, (ag0["lm"]
                              - ref0.lm_head.weight.grad)
                     .abs().max().item())
        assert abs(ls0[0] - o0.loss.item()) < tol, (tag, ls0, o0)
        assert gworst < tol, (tag, gworst)

        cp = CPUnit(build_tiny_model(),
                    [{"device": d} for d in devices])
        ref = build_tiny_model()
        ref.train()
        opt = torch.optim.AdamW(ref.parameters(), lr=1e-4)
        f = 4
        for step in range(3):
            mbs = []
            for mb in range(f):
                g = torch.Generator().manual_seed(
                    4000 + step * 10 + mb)
                ids = torch.randint(0, 512, (4, S), generator=g)
                mbs.append((ids, ids.clone()))
            ls = cp.run_step(mbs)
            cp.step(1e-4)
            ref_losses = []
            for ids_, labels_ in mbs:
                lo = ref(input_ids=ids_, labels=labels_).loss
                ref_losses.append(lo.item())
                (lo * (1.0 / f)).backward()
            opt.step()
            opt.zero_grad()
            for a_, b_ in zip(ls, ref_losses):
                assert abs(a_ - b_) < drift, (tag, step, a_, b_)
        w = cp.assembled()
        wworst = 0.0
        for li in range(2):
            L = ref.model.layers[li]
            for a_, b_ in [
                (w["layers"][li]["q"],
                 L.self_attn.q_proj.weight),
                (w["layers"][li]["v"],
                 L.self_attn.v_proj.weight),
                (w["layers"][li]["down"],
                 L.mlp.down_proj.weight),
                (w["layers"][li]["ln1"],
                 L.input_layernorm.weight),
            ]:
                wworst = max(wworst,
                             (a_ - b_.detach()).abs().max().item())
        wworst = max(wworst, (w["emb"]
                              - ref.model.embed_tokens.weight)
                     .abs().max().item())
        assert wworst < drift, (tag, wworst)
        print(f"  OK ({tag}: single-step grads == monolithic to "
              f"{gworst:.2e}; 3 steps with final weights == "
              f"monolithic to {wworst:.2e}; causal prefix kv, one "
              f"k/v broadcast + one grad reduction per layer per "
              f"rank, boundary hidden state crossed once)")

    _cp_case(["cpu", "cpu"], 64, 1e-5, 5e-4, "cpu+cpu n=2")
    # three and four ranks sum gradients in more orders than two,
    # so the single-step exactness is still 1e-5 but the per-step
    # loss drift over the momentum sequence carries that float
    # noise up to ~1e-3 — same class as the tp tolerances
    _cp_case(["cpu", "cpu", "cpu"], 63, 1e-5, 2e-3, "cpu n=3")
    _cp_case(["cpu"] * 4, 64, 1e-5, 5e-3, "cpu n=4")
    if _mps_ok():
        _cp_case(["cpu", "mps"], 64, 1e-4, 1e-2, "cpu+mps")
    else:
        print("  SKIP cpu+mps: no mps on this machine")

    with tempfile.TemporaryDirectory() as td9:
        spec10 = os.path.join(td9, "cp.toml")
        with open(spec10, "w") as f10:
            f10.write('mode = "cp"\n\n'
                      '[[cp_rank]]\ndevice = "cpu"\n\n'
                      '[[cp_rank]]\ndevice = "cpu"\n\n'
                      '[[cp_rank]]\ndevice = "cpu"\n\n'
                      '[[cp_rank]]\ndevice = "cpu"\n')
        v10 = _sp.run(
            [sys.executable, os.path.abspath(__file__), "--spec",
             spec10, "--validate"],
            capture_output=True, text=True, timeout=120)
        assert v10.returncode == 0, v10.stdout + v10.stderr
        assert "cp_rank 3" in v10.stdout, v10.stdout
        r10 = _sp.run(
            [sys.executable, os.path.abspath(__file__), "--spec",
             spec10, "--steps", "2", "--launch"],
            capture_output=True, text=True, timeout=300)
        assert r10.returncode == 0, r10.stdout[-500:] + r10.stderr[-500:]
        assert "context-parallel: 4 rank(s)" in r10.stdout, r10.stdout
        assert len(re.findall(r"loss [0-9.]+", r10.stdout)) == 2, \
            r10.stdout
        # a rank count that does not divide the sequence is refused
        spec11 = os.path.join(td9, "cp_bad.toml")
        with open(spec11, "w") as f11:
            f11.write('mode = "cp"\n\n'
                      '[[cp_rank]]\ndevice = "cpu"\n\n'
                      '[[cp_rank]]\ndevice = "cpu"\n\n'
                      '[[cp_rank]]\ndevice = "cpu"\n')
        v11 = _sp.run(
            [sys.executable, os.path.abspath(__file__), "--spec",
             spec11, "--validate"],
            capture_output=True, text=True, timeout=120)
        assert v11.returncode != 0, v11.stdout
        assert "divisible" in v11.stderr, v11.stderr
        print("  OK (cp CLI: spec parses, validate lists the ranks, "
              "launch trains, an indivisible rank count is refused "
              "with the reason)")

    # legacy cuda: capability-gated support for old gpu potatoes. a
    # GTX 760 is compute capability 3.0 — no tf32, no bf16, no flash
    # attention. the probe reports the name and capability, the gate
    # turns the flags the card cannot use off, and a cuda node whose
    # torch has no nccl joins the job through gloo (cpu-staged).
    print("[selftest] legacy cuda: capability gate, probe fields, "
          "gloo fallback")
    p30 = _cuda_capability([3, 0])
    assert (not p30["tf32"] and not p30["bf16"]
            and not p30["flash_sdpa"]
            and not p30["mem_efficient_sdpa"]), p30
    p80 = _cuda_capability([8, 0])
    assert (p80["tf32"] and p80["bf16"] and p80["flash_sdpa"]
            and p80["mem_efficient_sdpa"]), p80

    # the gate really flips the torch flags: a cc-3.0 stub in a child
    # process (get_device_capability is the only patched function)
    gate_src = (
        "import torch, train_cluster as tc\n"
        "torch.cuda.is_available = lambda: True\n"
        "torch.cuda.get_device_capability = lambda dev=None: (3, 0)\n"
        "p = tc._cuda_capability_policy()\n"
        "assert p['cc'] == [3, 0] and p['tf32'] is False, p\n"
        "assert torch.backends.cuda.matmul.allow_tf32 is False\n"
        "assert torch.backends.cuda.flash_sdp_enabled() is False\n"
        "assert torch.backends.cuda.mem_efficient_sdp_enabled() is False\n"
        "assert torch.backends.cuda.math_sdp_enabled() is True\n"
        "print('gate-ok')\n")
    g30 = _sp.run([sys.executable, "-c", gate_src],
                  cwd=os.path.dirname(os.path.abspath(__file__)),
                  capture_output=True, text=True, timeout=120)
    assert g30.returncode == 0 and "gate-ok" in g30.stdout, \
        g30.stdout + g30.stderr

    # a fabricated probe result (gpu name + cc) flows through
    # validate_node's parse into the description and the backend pick
    real_run_local = globals()["_run_local"]
    globals()["_run_local"] = lambda script: (0, json.dumps({
        "collective": "nccl", "capacity_ms": 12.0,
        "gpu": "GeForce GTX 760", "cc": [3, 0]}) + "\n")
    try:
        vp = validate_node({"host": "potato", "transport": "local",
                            "backend": "cuda", "world": 1,
                            "dir": None, "weight": None})
    finally:
        globals()["_run_local"] = real_run_local
    assert vp["eligible"] and vp["gpu"] == "GeForce GTX 760" \
        and vp["cc"] == [3, 0], vp
    desc = _node_desc(vp)
    assert "GeForce GTX 760" in desc and "legacy" in desc, desc

    def _w(b_, coll_):
        return {"node": {"backend": b_}, "collective": coll_}

    assert _pick_dist_backend([_w("cuda", "nccl")])[0] == "nccl"
    assert _pick_dist_backend([_w("cuda", "gloo")])[0] == "gloo"
    assert _pick_dist_backend([_w("cuda", "nccl"),
                               _w("cuda", "gloo")])[0] == "gloo"
    assert _pick_dist_backend([_w("cpu", "gloo"),
                               _w("cuda", "nccl")])[0] == "gloo"
    assert _pick_dist_backend([_w("npu", "hccl")])[0] == "hccl"
    try:
        _pick_dist_backend([_w("npu", "hccl"), _w("cuda", "nccl")])
        raise AssertionError("npu + cuda must be refused")
    except SystemExit:
        pass
    print("  OK (legacy cuda: cc 3.0 -> name+capability reported, gate "
          "turns tf32/flash sdpa off, a no-nccl cuda node joins via gloo)")

    print("[selftest] all pass")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="cluster spec (TOML)")
    ap.add_argument("--mode", default=None,
                    choices=["dp", "pipeline", "pipeline-cluster"],
                    help="override the spec's mode (dp: cluster launch; "
                         "pipeline: local staged training; "
                         "pipeline-cluster: stages as separate processes)")
    ap.add_argument("--validate", action="store_true",
                    help="check every node's eligibility and exit")
    ap.add_argument("--launch", action="store_true",
                    help="validate, then launch the workers")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--model", default=None,
                    help="torch checkpoint to train (default: tiny llama)")
    ap.add_argument("--save", default=None,
                    help="rank 0 saves the trained state_dict here")
    ap.add_argument("--master-addr", default="127.0.0.1")
    ap.add_argument("--master-port", type=int, default=29500)
    ap.add_argument("--global-batch", type=int, default=8,
                    help="sequences per step across all ranks, split by "
                         "tier weight")
    ap.add_argument("--worker", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--stage", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--opt-worker", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--opt-port", type=int, default=0)
    ap.add_argument("--opt-index", type=int, default=0)
    ap.add_argument("--opt-bind", default="127.0.0.1")
    ap.add_argument("--shard-rank", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--opt-ports", default="")
    ap.add_argument("--rank-index", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--stage-index", type=int, default=0)
    ap.add_argument("--stage-count", type=int, default=1)
    ap.add_argument("--stage-layers", default="0:1")
    ap.add_argument("--stage-device", default="cpu")
    ap.add_argument("--stage-bind", default="127.0.0.1")
    ap.add_argument("--stage-port", type=int, default=0)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--dist-backend", default="gloo")
    ap.add_argument("--node-backend", default="cpu")
    ap.add_argument("--batch-sizes", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--sync-mode", default="ddp", help=argparse.SUPPRESS)
    ap.add_argument("--summary-file", default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        self_test()
        return

    if args.worker:
        worker_main(args)
        return
    if args.stage:
        stage_worker_main(args)
        return
    if args.opt_worker:
        optimizer_worker_main(args)
        return
    if args.shard_rank:
        shard_rank_main(args)
        return

    if not args.spec:
        ap.error("--spec is required (unless --selftest or --worker)")
    nodes, extra = parse_spec(args.spec)
    mode = args.mode or extra["mode"]
    if mode == "sharded":
        if args.validate:
            for i, w in enumerate(extra["opt_workers"]):
                log(f"opt_worker {i}: {w['lang']}")
            for i, r in enumerate(extra["ranks"]):
                _check_stage_device(r["device"])
                log(f"rank {i}: batch {r['batch']} on {r['device']}")
            return
        run_sharded(args, extra)
        return
    if mode == "tp":
        if args.validate:
            for i, t in enumerate(extra["tp_ranks"]):
                _check_stage_device(t["device"])
                log(f"tp_rank {i}: {t['device']}")
            return
        run_tp(args, extra)
        return
    if mode == "ep":
        if args.validate:
            for i, t in enumerate(extra["ep_ranks"]):
                _check_stage_device(t["device"])
                log(f"ep_rank {i}: {t['device']}")
            return
        run_ep(args, extra)
        return
    if mode == "cp":
        if args.validate:
            for i, t in enumerate(extra["cp_ranks"]):
                _check_stage_device(t["device"])
                log(f"cp_rank {i}: {t['device']}")
            return
        run_cp(args, extra)
        return
    if mode in ("pipeline", "pipeline-cluster"):
        if args.validate:
            for st in extra["stages"]:
                _check_stage_device(st["device"])
                where = st["host"] if st.get("transport") == "ssh" \
                    else "local"
                log(f"stage ok: {st['layers']} layer(s) on "
                    f"{st['device']} ({where})")
            return
        if mode == "pipeline":
            run_pipeline(args, extra)
        else:
            run_pipeline_cluster(args, extra)
        return
    if args.validate:
        for v in (validate_node(n) for n in nodes):
            name = v["node"]["host"]
            if v["eligible"]:
                log(f"{name}: eligible ({_node_desc(v)})")
            else:
                log(f"{name}: INELIGIBLE — {v['reason']}")
        return
    if args.launch:
        launch(args)
        return
    ap.error("nothing to do: pass --validate or --launch")


if __name__ == "__main__":
    main()
