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
    }
    if extra["mode"] not in ("dp", "pipeline", "pipeline-cluster",
                             "sharded"):
        raise SystemExit(f"ERROR: mode must be dp, pipeline, "
                         f"pipeline-cluster or sharded, got "
                         f"'{extra['mode']}'")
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
        hdr = self._call({"op": "hello", "protocol": protocol}, [])
        if "error" in hdr:
            self.sock.close()
            raise ConnectionError(
                f"optimizer worker {host}:{port}: {hdr['error']}")

    def _call(self, header, tensors):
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
    child — and the orphan keeps holding every pipe it inherited."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "crosslang", "optimizer_worker.go")
    out = os.path.join(here, "crosslang", ".build",
                       "optimizer_worker")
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

    def pull():
        with torch.no_grad():
            while True:
                failed = None
                for k, cl in enumerate(clients):
                    try:
                        hdr, out = cl._call({"op": "params"}, [])
                    except (ConnectionError, BrokenPipeError,
                            OSError) as e:
                        failed = (k, e)
                        break
                    _copy_shard(k, out)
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
            failed = None
            flat = torch.cat([pm.grad.flatten().cpu()
                              for pm in params]).numpy()
            for k, cl in enumerate(clients):
                lo, hi = bounds[k]
                try:
                    cl.push(k, float(batch),
                            flat[lo:hi].astype("float32"))
                except (ConnectionError, BrokenPipeError, OSError) \
                        as e:
                    failed = (k, e)
                    break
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
                failed = None
                for k, cl in enumerate(clients):
                    lo, hi = bounds[k]
                    try:
                        cl.push(k, float(batch),
                                flat[lo:hi].astype("float32"))
                    except (ConnectionError, BrokenPipeError,
                            OSError) as e:
                        failed = (k, e)
                        break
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
    for cl in clients:
        cl.close()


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
    print(f"  OK (shard step == torch AdamW: "
          f"{', '.join(f'{k} {v:.2e}' for k, v in
                       lang_diffs.items())}; wrong protocol "
          f"versions refused with the reason)")

    # 2. the mode end to end: python + go workers serving one
    # optimizer, cpu + mps ranks with unequal batches — no collective
    if have_go:
        stage2 = "mps" if torch.backends.mps.is_available() else "cpu"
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
            clean = _sp.run(
                [sys.executable, os.path.abspath(__file__), "--spec",
                 spec6, "--steps", "12", "--master-port",
                 str(base5 + 10), "--launch"],
                capture_output=True, text=True, timeout=600)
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
    else:
        print("  SKIP mode end to end: needs the go toolchain")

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
