"""Synthetic random-token dataloader for TorchTitan (removes I/O as a confound).

Every microbatch is a set of documents of exactly `seq_len` tokens, with per-document
`positions` (0..seq_len-1) so varlen/flex attention sees independent causal docs.

Data is defined by *global sequence index*, not by DP rank: yield k on DP rank r holds
global sequences [k*S + r*ns, k*S + (r+1)*ns) with ns = sequences per yield and
S = dp_world_size*ns.  Within one optimizer step the yields cover a contiguous block of
global sequences, so every strategy with the same tokens/step trains on the *same*
tokens each step -> loss curves are comparable across DDP/FSDP/TP/PP (a free
correctness check).  Sequence i is generated from seed+i, so the content does not
depend on the parallel layout either.

Written against torchtitan commit c1522ec (Oct 2026): BaseDataLoader / TokenizedTrainingMicrobatch.
"""
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import TokenizedTrainingMicrobatch


class SyntheticDataLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        vocab_size: int = 128256
        seed: int = 0
        pool_tokens: int = 1 << 23
        """Global sequences cycle after ~pool_tokens tokens.  Batches for one cycle are
        pre-generated and pinned (<= pool_tokens*16/dp bytes per rank), so data cost is ~zero."""

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: Any,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        **kwargs: Any,
    ) -> None:
        del tokenizer, kwargs
        self.max_num_documents = config.max_num_documents
        seq = max_context_length
        n = num_tokens_per_microbatch
        if n % seq != 0:
            raise ValueError("num_tokens_per_microbatch must be a multiple of seq_len")
        ns = n // seq                                   # sequences per yield on this rank
        stride = dp_world_size * ns                     # global sequences per yield
        # Pool size is a multiple of the stride; for power-of-two layouts it is the
        # same for every strategy, so global sequence i is identical everywhere.
        pool = max(1, config.pool_tokens // (seq * stride)) * stride
        period = pool // stride
        positions = torch.arange(seq).repeat(ns)

        def pin(t: torch.Tensor) -> torch.Tensor:
            # Pinned host memory makes TorchTitan's `non_blocking` H2D copy truly
            # async.  Do not move the batches to GPU: that would inflate the
            # memory footprint this study is measuring.
            return t.pin_memory() if torch.cuda.is_available() else t

        def sequence(i: int) -> tuple[torch.Tensor, torch.Tensor]:
            g = torch.Generator().manual_seed(config.seed * 1_000_003 + i)
            return (torch.randint(0, config.vocab_size, (seq,), generator=g),
                    torch.randint(0, config.vocab_size, (seq,), generator=g))

        self._batches = []
        for k in range(period):
            first = k * stride + dp_rank * ns
            pairs = [sequence(i) for i in range(first, first + ns)]
            self._batches.append(
                TokenizedTrainingMicrobatch(
                    input=pin(torch.cat([p[0] for p in pairs])),
                    labels=pin(torch.cat([p[1] for p in pairs])),
                    positions=pin(positions.clone()),
                    padding_mask=pin(torch.zeros(n, dtype=torch.bool)),  # False = real token
                    loss_token_counts=torch.tensor(n, dtype=torch.int64),
                    routing_token_counts=torch.tensor([n], dtype=torch.int64),
                )
            )
        self._i = 0

    def __iter__(self) -> Iterator[TokenizedTrainingMicrobatch]:
        while True:
            yield self._batches[self._i % len(self._batches)]
            self._i += 1

    def state_dict(self) -> dict[str, Any]:
        return {"i": self._i}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._i = state_dict.get("i", 0)
