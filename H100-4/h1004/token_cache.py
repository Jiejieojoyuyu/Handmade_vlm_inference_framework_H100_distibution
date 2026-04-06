from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class TokenCacheEntry:
    prompt: str
    formatted_prompt: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_tokens: int


class TokenCache:
    def __init__(self, tokenizer, max_entries: int = 2048):
        self.tokenizer = tokenizer
        self.max_entries = max_entries
        self._cache: OrderedDict[tuple[str, str | None, bool], TokenCacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def encode(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
    ) -> TokenCacheEntry:
        cache_key = (prompt, system_prompt, use_chat_template)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(cache_key)
            return cached

        self._misses += 1
        formatted = self._format(prompt, system_prompt=system_prompt, use_chat_template=use_chat_template)
        encoded = self.tokenizer(formatted, return_tensors="pt")
        entry = TokenCacheEntry(
            prompt=prompt,
            formatted_prompt=formatted,
            input_ids=encoded["input_ids"][0].cpu().clone(),
            attention_mask=encoded["attention_mask"][0].cpu().clone(),
            prompt_tokens=int(encoded["attention_mask"][0].sum().item()),
        )
        self._cache[cache_key] = entry
        self._cache.move_to_end(cache_key)
        self._evict_if_needed()
        return entry

    def build_batch(
        self,
        entries: Sequence[TokenCacheEntry],
        *,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], list[int]]:
        max_len = max(entry.prompt_tokens for entry in entries)
        batch = len(entries)
        pad_token_id = self.tokenizer.pad_token_id
        input_ids = torch.full((batch, max_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((batch, max_len), dtype=torch.long)
        prompt_lens: list[int] = []
        for row, entry in enumerate(entries):
            prompt_lens.append(entry.prompt_tokens)
            input_ids[row, : entry.prompt_tokens] = entry.input_ids[: entry.prompt_tokens]
            attn_mask[row, : entry.prompt_tokens] = entry.attention_mask[: entry.prompt_tokens]
        return {
            "input_ids": input_ids.to(device),
            "attention_mask": attn_mask.to(device),
        }, prompt_lens

    def stats(self) -> dict[str, float]:
        total = self._hits + self._misses
        hit_rate = self._hits / total if total else 0.0
        return {
            "token_cache_size": len(self._cache),
            "token_cache_hits": self._hits,
            "token_cache_misses": self._misses,
            "token_cache_evictions": self._evictions,
            "token_cache_hit_rate": round(hit_rate, 4),
        }

    def _format(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        use_chat_template: bool,
    ) -> str:
        if use_chat_template and self.tokenizer.chat_template is not None:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        if system_prompt:
            return f"{system_prompt}\n\n{prompt}"
        return prompt

    def _evict_if_needed(self) -> None:
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
            self._evictions += 1
