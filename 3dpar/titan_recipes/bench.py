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
    steps: int = 20                 # driver drops the first 5 (CUDA-graph capture / compile)
    lr_warmup_steps: int = 2        # short LR warmup so steady-state steps use full LR
    compile: bool = True            # torch.compile (explicit; TorchTitan default is True)
    cudagraph: bool = True          # CUDA graph capture of forward_backward (explicit)
    mem_fraction: float = 0.0       # >0: cap CUDA caching allocator (emulates a smaller GPU)
    profile: bool = False
    profile_freq: int = 20
    out_dir: str = "outputs/run"
    untie_embeddings: bool = True   # same parameter count for every strategy (PP cannot tie)


def load_spec() -> Spec:
    with open(os.environ["BENCH_SPEC"]) as f:
        d = json.load(f)
    return Spec(**{k: v for k, v in d.items() if k in Spec.__dataclass_fields__})


def _register_mem_dump(out_dir: str, spec: Spec) -> None:
    """Per-rank peak memory (PP stages differ; torchtitan only logs one rank)."""
    import atexit

    def dump():
        try:
            import torch
            rank = int(os.environ.get("RANK", 0))
            os.makedirs(out_dir, exist_ok=True)
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            try:
                nccl = torch.cuda.nccl.version()
                nccl = ".".join(map(str, nccl)) if isinstance(nccl, tuple) else str(nccl)
            except Exception:
                nccl = None
            with open(os.path.join(out_dir, f"mem_rank{rank}.json"), "w") as f:
                json.dump({
                    "rank": rank,
                    "max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "device_name": props.name,
                    "total_memory_gib": props.total_memory / 2**30,
                    # Software fingerprint: results from different stacks must not be merged.
                    "torch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "nccl_version": nccl,
                    "compile": spec.compile,
                    "cudagraph": spec.cudagraph,
                }, f)
        except Exception:
            pass

    atexit.register(dump)


def _set_feature_flag(objs: list[object], names: tuple[str, ...], enabled: bool) -> bool:
    """Explicitly set a boolean or sub-config toggle across candidate TorchTitan config objects."""
    changed = False
    for obj in objs:
        if obj is None:
            continue
        for attr in names:
            if not hasattr(obj, attr):
                continue
            val = getattr(obj, attr)
            if isinstance(val, bool):
                setattr(obj, attr, enabled)
                changed = True
            elif val is not None:
                for flag in ("enable", "enabled", "enable_compile", "enable_cuda_graph", "enable_cudagraph"):
                    if hasattr(val, flag) and isinstance(getattr(val, flag), bool):
                        setattr(val, flag, enabled)
                        changed = True
                if not enabled:
                    for seq_attr in ("components", "passes", "cudagraph_passes", "targets"):
                        if hasattr(val, seq_attr) and isinstance(getattr(val, seq_attr), (list, tuple, set)):
                            setattr(val, seq_attr, type(getattr(val, seq_attr))())
                            changed = True
                    if not changed:
                        try:
                            setattr(obj, attr, None)
                            changed = True
                        except Exception:
                            pass
    return changed


def bench_llama3_1b() -> Trainer.Config:
    s = load_spec()
    # Dump at the run root, where driver/run_sweep.py looks for them (RUN_DIR is
    # exported by the driver); fall back to out_dir for standalone runs.
    _register_mem_dump(os.environ.get("RUN_DIR", s.out_dir), s)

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

    optim_cfg = Optim.Config(
        optimizer=OptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=r".*", lr=3e-4)]
        ),
    )
    # TorchTitan's default lr_scheduler warmup_steps (200) exceeds benchmark step counts,
    # causing LR to ramp over the whole run and vary with `steps`.  Clamp to lr_warmup_steps.
    for holder in (optim_cfg, getattr(optim_cfg, "lr_scheduler", None)):
        if holder is not None and hasattr(holder, "warmup_steps"):
            setattr(holder, "warmup_steps", min(s.lr_warmup_steps, max(1, s.steps)))

    cfg = Trainer.Config(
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
        optim=optim_cfg,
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

    candidates = [cfg, cfg.training, cfg.parallelism, cfg.model, getattr(cfg, "compile", None)]
    _set_feature_flag(candidates, ("compile", "enable_compile", "compile_config"), s.compile)
    _set_feature_flag(
        candidates,
        ("cuda_graph", "cudagraph", "enable_cuda_graph", "enable_cudagraph", "cuda_graph_config"),
        s.cudagraph,
    )
    if not s.compile:
        try:
            import torch._dynamo
            torch._dynamo.config.disable = True
        except Exception:
            pass
    if not s.cudagraph:
        try:
            import torchtitan.distributed.cuda_graph as cg_mod
            for fn_name in ("maybe_record_cuda_graph", "apply_cuda_graph", "wrap_cuda_graph"):
                if hasattr(cg_mod, fn_name):
                    setattr(cg_mod, fn_name, lambda x, *a, **kw: x)
        except Exception:
            pass
    return cfg
