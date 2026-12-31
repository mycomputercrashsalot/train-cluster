train-cluster

heterogeneous training: macs, nvidia boxes, amd boxes, ascend npus, one
job. two modes.

dp mode (default): the tiered cluster. validates which nodes can join,
launches the workers (rccl / nccl / hccl / gloo), runs the real ddp
loop. each node's weight comes from a measured matmul probe or a manual
weight in the spec, the global batch splits in proportion, and per-rank
losses are scaled so the all-reduced gradient is exactly the
global-batch mean. apple-silicon ranks compute on their gpu and stage
gradients through cpu for the gloo all-reduce. dgx spark and mac ultra
are cuda/mps nodes, 5070 TI and 9070 XT are cuda/rocm, base m4 and m5
pro are mps, intel macs are cpu.

old gpus: the probe reports the card's name and compute capability, and
the capability gate switches off what that card cannot run. below
compute capability 8.0 tf32 and flash attention go (the math sdpa
stays, fp32); a kepler-class potato — a GTX 760 is 3.0 — has no tensor
cores, no bf16, no fp16, so plain fp32 matmuls are its whole path. it
is not refused: its weight is the measured matmul time, so it gets the
smallest batch share. a cuda node whose torch build has no nccl reports
collective gloo and the whole job follows it there (cpu-staged).

pipeline mode: stages, no collectives. the model's decoder layers split
into consecutive stages on different devices, micro-batches flow
through stage threads (stage s+1 computes micro-batch i while stage s
computes i+1), backward runs stage-by-stage in reverse with per-stage
autograd. only activation tensors cross the boundaries. 1f1b
schedule: after a warmup of one forward per upstream stage, each stage
alternates one forward with one backward, so the activations held per
stage are bounded by the pipeline depth instead of the micro-batch
count (the selftest measures the peak: depth-bounded, not F-bounded).

pipeline-cluster mode: the same pipeline with each stage as its own
worker process, local or over ssh (add host/transport/dir to a
[[stage]]). the coordinator routes micro-batches through one pump
thread per stage; every stage steps its own optimizer. steps are
transactional: parameters and optimizer moments are checkpointed from
every stage after each completed step, a dead stage (even SIGKILL
mid-step) is relaunched with the same assignment, all stages restore
from the last checkpoint, and the interrupted step is retried
identically. deaths are found both by socket errors and by polling the
stage processes (a killed stage's socket can still accept sends
silently). the selftest kills one stage mid-run, and kills two stages
of a three-stage pipeline in the same step, and asserts the recovered
losses equal the no-death run step for step.

sharded mode: the optimizer becomes a service that heterogeneous
hardware and languages serve together. rank processes (any devices,
unequal batches) push weighted float32 gradients to shard workers over
a versioned wire protocol — no torch.distributed, no collective, no
shared backend, which is what makes a cuda rank, an mps rank and a cpu
rank share one job. the shard workers can be python (numpy only, no
torch) or go (crosslang/optimizer_worker.go, standard library only) —
different languages serving shards of the SAME optimizer in one job.
the workers own the parameter shards and the adamw moments, apply the
weighted mean of pushed gradients (weight = batch size, exactly the
global-batch mean), and every connection opens with a protocol
version handshake — mismatched versions are refused with the reason,
not guessed at. worker death is transactional: shards are checkpointed
after every completed step, a dead worker is relaunched and restored,
all accumulators are zeroed so a retried step is exact. the selftest
proves the shard math equals torch adamw in both languages, the whole
mode equals monolithic training (losses and final weights), the
version refusal, and recovery from a SIGKILLed go worker mid-run.

sharded spec:

    mode = "sharded"

    [[opt_worker]]
    lang = "python"

    [[opt_worker]]
    lang = "go"

    [[rank]]
    device = "cpu"
    batch = 8

    [[rank]]
    device = "mps"
    batch = 4

tp mode (mode = "tp"): tensor parallelism, megatron-style. each rank
owns whole attention HEADS — rope and attention are per-head, so the
attention itself needs no communication once the heads are sharded —
an intermediate slice of the MLP, and disjoint vocabulary rows of the
embedding and lm_head. layer norms stay replicated and their
gradients are summed across ranks. every exchange is a forward
reduction; a shared boundary tensor feeds every rank's slice, so the
backward sums the boundary gradients across ranks too — one exchange
per boundary in each direction, and no optimizer communication at all
(the parameter slices are disjoint). the selftest proves the
assembled gradients equal the monolith's to 1e-8, and three steps of
training (cpu+cpu and cpu+mps) keep the final weights equal up to
float-ordering drift.

tp spec:

    mode = "tp"

    [[tp_rank]]
    device = "cpu"

    [[tp_rank]]
    device = "mps"

ep mode (mode = "ep"): expert parallelism on a real (tiny) mixtral.
experts are sharded contiguously across ranks — each expert's
parameters exist on exactly ONE rank, which is the claim the selftest
proves directly (ownership is asserted, and the assembled expert
gradients equal the monolith's). attention, norms, the routing gate,
the embedding and the lm_head are replicated: their gradients come
out of the backward walk already complete, because the boundary
grads fed into every rank are the full grads. only the gate and the
second layernorm sit inside the routed path and need cross-rank
gradient sums. communication is the minimum the topology allows: one
forward reduction per layer (the partial mixture output) and one
backward sum. the router is deterministic (jitter forced to zero) —
top-2, softmax renormalized exactly as transformers does it.

ep spec:

    mode = "ep"

    [[ep_rank]]
    device = "cpu"

    [[ep_rank]]
    device = "mps"

wire batching: the optimizer protocol gained push_all and params_all
— one round trip per worker per step for the gradients and one for
the updated parameters, independent of how many shards that worker
owns. the per-shard ops remain (TC_WIRE_PER_SHARD=1 forces them for
measurement). the selftest proves the batched results are identical
to the per-shard results and counts the round trips: two per step
per rank versus four. at localhost scale the wall time does not move
(round trips are microseconds there); the win is per-shard and grows
with real network latency, which is why the proof counts round trips
instead of asserting timings.

os portability: the suite is proven on macos (python 3.14, torch
2.15, apple mps) and on linux (debian container, python 3.11, torch
2.7.1+cpu, go 1.19) — the selftest passes on both, taking its
apple-gpu sections when mps exists and its cpu fallbacks otherwise.
TC_NO_MPS=1 forces the fallbacks on a mac, so the cpu paths are
provable anywhere. the go worker binary is built per platform
(optimizer_worker-darwin-arm64, optimizer_worker-linux-arm64), so a
checkout shared across OSes never execs the wrong build. python
3.11 is the floor: the code avoids 3.12+ f-string nesting. ssh
staging (host = alias, transport = "ssh") is implemented but not
proven here — this machine runs no sshd; treat it as untested until
run against a real second box.

cp mode (mode = "cp"): context parallelism. the sequence is sharded
across ranks — each rank owns a contiguous token slice — and the
parameters stay replicated. causal attention makes this cheap: a
rank's queries only ever attend to the keys and values of earlier
ranks (a prefix, never the future), so each rank broadcasts its
rope'd k/v slice once per layer and concatenates the prefix it is
entitled to, with an explicit causal mask in global positions. the
shifted lm loss crosses slice boundaries exactly once: each rank
publishes its last normed hidden state to the next rank, which
computes that boundary position's logit through its own lm_head.
gradients mirror the forward — consumers reduce their k/v slice
gradients back onto the owning rank, and those reductions must flow
through the owner's own graph before reaching earlier layers (the
selftest's three-rank case is what catches the naive version).

cp spec:

    mode = "cp"

    [[cp_rank]]
    device = "cpu"

    [[cp_rank]]
    device = "mps"

the rank count must divide the sequence length (64).

dp spec:

    [[node]]
    host = "mi300x-box"
    transport = "ssh"
    backend = "rocm"
    world = 8
    dir = "/opt/train-cluster"
    # weight = 3.0

pipeline spec:

    mode = "pipeline"
    micro_batches = 4

    [[stage]]
    device = "cpu"
    layers = 1

    [[stage]]
    device = "mps"
    layers = 1

usage:

    python3 train_cluster.py --spec cluster.toml --validate
    python3 train_cluster.py --spec cluster.toml --launch --steps 20 --save out.pt

--model trains a real checkpoint, default is a tiny llama so a cluster
can be proven with no checkpoint at all.

phones and ipads cannot join (no torch runtime, no background sockets),
the spec accepts the entries and --validate says why not. mlx cannot
join a torch.distributed job, a mac joins as cpu. npu runs hccl and
cannot share a collective with cuda/rocm ranks. mixed cpu+gpu jobs sync
on gloo. ascend is routing and probe, tpu and qualcomm adapters are not
built. ssh stages need the repo and (for --model) the checkpoint on the
remote machine.

needs torch + transformers.

selftest: python3 train_cluster.py --selftest
