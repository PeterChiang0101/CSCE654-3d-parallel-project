"""Parameterised TorchTitan recipe for the 3D-parallelism study.

TorchTitan's CLI deliberately has no --section.option flags, so this one recipe reads a
JSON run spec from $BENCH_SPEC (written by driver/run_sweep.py). The spec is copied into
the run's output dir, so every run is reproducible from (module, config, spec).

    BENCH_SPEC=spec.json python -m torchtitan.train \
        --module titan_recipes.bench --config bench_llama3_1b
"""
import json
import os
from dataclasses import dataclass
from functools import partial

import torch.nn as nn

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import AdamW, Optim, OptimizersContainer
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler
from torchtitan.trainer import Trainer

from titan_recipes.synthetic import SyntheticDataLoader


@dataclass
class Spec:
    name: str = "run"
    seq_len: int = 2048
    mbs: int = 1                    # sequences per (PP-)microbatch per DP rank
    dp_replicate: int = 1           # >1 with dp_shard==1 -> DDP; both >1 -> HSDP
    dp_shard: int = 1               # -1 = infer (FSDP over leftover ranks)
    tp: int = 1
    pp: int = 1
    pp_schedule: str = "1F1B"
    pp_microbatches: int = 1
    sequence_parallel: bool = True  # only meaningful when tp > 1
    remat: str = "selective"        # none | selective | full
    attn_backend: str = "varlen"    # varlen | flex
    dtype: str = "float32"          # fp32 master params/grads/optimizer, bf16 compute copy
    reshard_after_forward: str = "default"
    global_tokens: int = -1         # strong scaling: fixed tokens/step (grad accumulation fills in)
    loss_chunks: int = 8
    steps: int = 30
    mem_fraction: float = 0.0       # >0: cap CUDA caching allocator (emulates a smaller GPU)
    profile: bool = False
    profile_freq: int = 20
    out_dir: str = "outputs/run"
    untie_embeddings: bool = True   # same parameter count for every strategy (PP cannot tie)


def load_spec() -> Spec:
    with open(os.environ["BENCH_SPEC"]) as f:
        d = json.load(f)
    return Spec(**{k: v for k, v in d.items() if k in Spec.__dataclass_fields__})


def _register_mem_dump(out_dir: str) -> None:
    """Per-rank peak memory (PP stages differ; torchtitan only logs one rank)."""
    import atexit

    def dump():
        try:
            import torch
            rank = int(os.environ.get("RANK", 0))
            os.makedirs(out_dir, exist_ok=True)
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            with open(os.path.join(out_dir, f"mem_rank{rank}.json"), "w") as f:
                json.dump({
                    "rank": rank,
                    "max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "device_name": props.name,
                    "total_memory_gib": props.total_memory / 2**30,
                }, f)
        except Exception:
            pass

    atexit.register(dump)


def bench_llama3_1b() -> Trainer.Config:
    s = load_spec()
    # Dump at the run root, where driver/run_sweep.py looks for them (RUN_DIR is
    # exported by the driver); fall back to out_dir for standalone runs.
    _register_mem_dump(os.environ.get("RUN_DIR", s.out_dir))

    if s.mem_fraction > 0:  # best effort: caps allocator only, not CUDA ctx / NCCL buffers
        import torch
        torch.cuda.set_per_process_memory_fraction(
            s.mem_fraction, device=int(os.environ.get("LOCAL_RANK", 0))
        )

    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=s.dp_replicate,
        data_parallel_shard_degree=s.dp_shard,
        tensor_parallel_degree=s.tp,
        enable_sequence_parallel=(s.sequence_parallel and s.tp > 1),
        pipeline_parallel_degree=s.pp,
        pipeline_parallel_schedule=s.pp_schedule,
        num_pp_microbatches=s.pp_microbatches,
        fsdp_reshard_after_forward=s.reshard_after_forward,
    )
    model = build_model_config(
        "1B", seq_len=s.seq_len, attn_backend=s.attn_backend, parallelism=parallelism
    )
    if s.pp > 1 or s.untie_embeddings:
        # TorchTitan raises NotImplementedError for weight tying + PP.  Untie for
        # every strategy so the parameter count is identical (+ separate
        # 128256x2048 lm_head, ~262M params).  FLOPs/token are unchanged.
        model.enable_weight_tying = False
        model.tok_embeddings.param_init = {"weight": partial(nn.init.normal_, std=1.0)}

    return Trainer.Config(
        model=model,
        hf_assets_path=os.environ.get(
            "HF_ASSETS",
            os.path.join(os.environ.get("TORCHTITAN_ROOT", "."), "tests/assets/tokenizer"),
        ),
        dump_folder=s.out_dir,
        loss=ChunkedLossWrapper.Config(
            num_chunks=s.loss_chunks,
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4)]
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=s.mbs * s.seq_len,
            num_tokens_per_train_step=s.global_tokens,
            max_context_length=s.seq_len,
            steps=s.steps,
            dtype=s.dtype,
            mixed_precision_param="bfloat16",
        ),
        dataloader=SyntheticDataLoader.Config(
            vocab_size=decoder_vocab_size(model),
            max_num_documents=(s.mbs if s.attn_backend == "varlen" else None),
        ),
        parallelism=parallelism,
        metrics=MetricsProcessor.Config(log_freq=1, disable_color_printing=True),
        profiler=Profiler.Config(
            enable_profiling=s.profile,
            profile_freq=s.profile_freq,
            profiler_warmup=3,
            profiler_active=2,
        ),
        activation_remat={
            "none": None,
            "selective": DefaultActivationRematConfig(),
            "full": FullActivationRematConfig(),
        }[s.remat],
        checkpointer=None,
        validator=None,
    )
