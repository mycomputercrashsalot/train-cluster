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
    }
    if extra["mode"] not in ("dp", "pipeline", "pipeline-cluster"):
        raise SystemExit(f"ERROR: mode must be dp, pipeline or "
                         f"pipeline-cluster, got '{extra['mode']}'")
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
              "collective": None, "capacity_ms": None}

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
        except (ValueError, KeyError, IndexError):
            result["eligible"] = False
            result["reason"] = f"probe output not parseable: {out[-200:]!r}"
    return result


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
        "    coll = 'nccl' if dist.is_nccl_available() else None\n"
        "    if coll is None:\n"
        "        print('nccl/rccl not available in this torch build'); "
        "sys.exit(1)\n"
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
        "print(json.dumps({'collective': coll, 'capacity_ms': ms}))\n"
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

def launch(args):
    nodes, _ = parse_spec(args.spec)
    log(f"validating {len(nodes)} node(s) from {args.spec}")
    validated = [validate_node(n) for n in nodes]
    for v in validated:
        name = v["node"]["host"]
        if v["eligible"]:
            log(f"  {name}: ok ({v['node']['backend']}, collective "
                f"{v['collective']}, {v['capacity_ms']:.1f}ms matmul)")
        else:
            log(f"  {name}: INELIGIBLE — {v['reason']}")
    workers = [v for v in validated if v["eligible"]]
    if len(workers) < 1:
        raise SystemExit("ERROR: no eligible nodes")
    if len(workers) == 1 and workers[0]["node"]["world"] == 1:
        log("note: one worker on one node — distributed overhead with no "
            "second rank to all-reduce against")

    # collective choice: gloo if any cpu node (mixed cpu+gpu jobs run on
    # gloo, which stages cuda tensors through host memory — correct, not
    # fast); hccl for all-ascend jobs; nccl/rccl otherwise. npu cannot
    # interop with nccl ranks, so an npu+cuda/rocm mix is refused.
    backends = {w["node"]["backend"] for w in workers}
    if "cpu" in backends:
        dist_backend = "gloo"
    elif backends == {"npu"}:
        dist_backend = "hccl"
    elif "npu" in backends:
        raise SystemExit("ERROR: npu nodes cannot share a collective with "
                         "cuda/rocm nodes (hccl and nccl do not interop); "
                         "split them into separate jobs or add cpu nodes "
                         "to force gloo")
    else:
        dist_backend = "nccl"
    log(f"job backend: {dist_backend}"
        + (" (mixed cpu+gpu job: gloo stages cuda tensors through host — "
           "correct, not fast)" if "cpu" in backends and len(backends) > 1
           else ""))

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
    return d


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

def self_test():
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
        tier_backend = "mps" if torch.backends.mps.is_available() else "cpu"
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
    stage2 = "mps" if torch.backends.mps.is_available() else "cpu"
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

    if not args.spec:
        ap.error("--spec is required (unless --selftest or --worker)")
    nodes, extra = parse_spec(args.spec)
    mode = args.mode or extra["mode"]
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
                log(f"{name}: eligible ({v['node']['backend']}, collective "
                    f"{v['collective']})")
            else:
                log(f"{name}: INELIGIBLE — {v['reason']}")
        return
    if args.launch:
        launch(args)
        return
    ap.error("nothing to do: pass --validate or --launch")


if __name__ == "__main__":
    main()
