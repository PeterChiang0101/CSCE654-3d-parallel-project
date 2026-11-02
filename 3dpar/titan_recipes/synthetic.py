"""Synthetic random-token dataloader for TorchTitan (removes I/O as a confound).

Every microbatch is `mbs` documents of exactly `seq_len` tokens, with per-document
`positions` (0..seq_len-1) so varlen/flex attention sees `mbs` independent causal docs.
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
        num_distinct_batches: int = 4
        """Batches are pre-generated once and cycled, so data cost is ~zero."""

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
        del tokenizer, kwargs, dp_world_size
        self.max_num_documents = config.max_num_documents
        seq = max_context_length
        if num_tokens_per_microbatch % seq != 0:
            raise ValueError("num_tokens_per_microbatch must be a multiple of seq_len")
        n = num_tokens_per_microbatch
        g = torch.Generator().manual_seed(config.seed + 1000 * dp_rank)
        positions = torch.arange(seq).repeat(n // seq)

        def pin(t: torch.Tensor) -> torch.Tensor:
            # Pinned host memory makes TorchTitan's `non_blocking` H2D copy truly
            # async.  Do not move the batches to GPU: that would inflate the
            # memory footprint this study is measuring.
            return t.pin_memory() if torch.cuda.is_available() else t

        self._batches = []
        for _ in range(config.num_distinct_batches):
            self._batches.append(
                TokenizedTrainingMicrobatch(
                    input=pin(torch.randint(0, config.vocab_size, (n,), generator=g)),
                    labels=pin(torch.randint(0, config.vocab_size, (n,), generator=g)),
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
