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
