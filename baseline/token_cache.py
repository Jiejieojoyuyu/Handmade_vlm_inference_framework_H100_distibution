#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt / token 级缓存。"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Sequence

import torch


def _build_stats_dict(
    *,
    size: int,
    max_entries: int,
    hits: int,
    misses: int,
    evictions: int,
) -> dict:
    total = hits + misses
    hit_rate = hits / total if total > 0 else 0.0
    return {
        "token_cache_size": size,
        "token_cache_max_entries": max_entries,
        "token_cache_hits": hits,
        "token_cache_misses": misses,
        "token_cache_evictions": evictions,
        "token_cache_hit_rate": round(hit_rate, 4),
    }


@dataclass(frozen=True)
class HFTokenCacheEntry:
    prompt: str
    formatted_prompt: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_tokens: int


class HFTokenCache:
    def __init__(self, tokenizer, max_entries: int = 2048):
        self.tokenizer = tokenizer
        self.max_entries = max_entries
        self._cache: OrderedDict[tuple[str, bool], HFTokenCacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def encode_prompt(
        self,
        prompt: str,
        *,
        apply_chat_template: bool = True,
    ) -> HFTokenCacheEntry:
        cache_key = (prompt, apply_chat_template)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(cache_key)
            return cached

        self._misses += 1
        formatted_prompt = self._format_prompt(
            prompt,
            apply_chat_template=apply_chat_template,
        )
        encoded = self.tokenizer(formatted_prompt, return_tensors="pt")
        input_ids = encoded["input_ids"][0].cpu().clone()
        attention_mask = encoded["attention_mask"][0].cpu().clone()
        entry = HFTokenCacheEntry(
            prompt=prompt,
            formatted_prompt=formatted_prompt,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_tokens=int(attention_mask.sum().item()),
        )
        self._cache[cache_key] = entry
        self._cache.move_to_end(cache_key)
        self._evict_if_needed()
        return entry

    def build_batch(
        self,
        entries: Sequence[HFTokenCacheEntry],
        device,
    ) -> tuple[dict[str, torch.Tensor], list[int]]:
        if not entries:
            raise ValueError("entries 不能为空")

        prompt_lens = [entry.prompt_tokens for entry in entries]
        max_len = max(prompt_lens)
        batch_size = len(entries)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id 不能为空")

        input_ids = torch.full(
            (batch_size, max_len),
            fill_value=pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (batch_size, max_len),
            dtype=torch.long,
        )

        for row, entry in enumerate(entries):
            prompt_len = entry.prompt_tokens
            input_ids[row, -prompt_len:] = entry.input_ids[-prompt_len:]
            attention_mask[row, -prompt_len:] = entry.attention_mask[-prompt_len:]

        return {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
        }, prompt_lens

    def stats(self) -> dict:
        return _build_stats_dict(
            size=len(self._cache),
            max_entries=self.max_entries,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
        )

    def reset_stats(self) -> None:
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _format_prompt(
        self,
        prompt: str,
        *,
        apply_chat_template: bool,
    ) -> str:
        if apply_chat_template and self.tokenizer.chat_template is not None:
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def _evict_if_needed(self):
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
            self._evictions += 1


@dataclass(frozen=True)
class GGUFTokenCacheEntry:
    prompt: str
    formatted_prompt: str
    token_ids: tuple[int, ...]
    prompt_tokens: int


class GGUFTokenCache:
    def __init__(self, llm, max_entries: int = 2048):
        self.llm = llm
        self.max_entries = max_entries
        self._cache: OrderedDict[str, GGUFTokenCacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def tokenize_prompt(self, prompt: str) -> GGUFTokenCacheEntry:
        cached = self._cache.get(prompt)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(prompt)
            return cached

        self._misses += 1
        formatted_prompt = prompt
        token_ids = tuple(
            self.llm.tokenize(
                formatted_prompt.encode("utf-8"),
                add_bos=True,
                special=False,
            )
        )
        entry = GGUFTokenCacheEntry(
            prompt=prompt,
            formatted_prompt=formatted_prompt,
            token_ids=token_ids,
            prompt_tokens=len(token_ids),
        )
        self._cache[prompt] = entry
        self._cache.move_to_end(prompt)
        self._evict_if_needed()
        return entry

    def stats(self) -> dict:
        return _build_stats_dict(
            size=len(self._cache),
            max_entries=self.max_entries,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
        )

    def reset_stats(self) -> None:
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _evict_if_needed(self):
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
            self._evictions += 1
