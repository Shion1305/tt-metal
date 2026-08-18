# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Hardware-independent helpers for Whisper language selection."""

from dataclasses import dataclass
from typing import Any

import torch
from loguru import logger

NOTIMESTAMPS_TOKEN_ID = 50364
STARTOFPREV_TOKEN_ID = 50362
MAX_PROMPT_TOKENS = 224


@dataclass
class WhisperGenerationResult:
    output: tuple[Any, ...]
    languages: list[str]


def normalize_requested_languages(language, batch_size, processor, lang_to_id, task):
    """Return one canonical language code, or None, per batch row."""
    languages = [language] * batch_size if isinstance(language, str) or language is None else list(language)
    if len(languages) != batch_size:
        raise ValueError(f"Expected {batch_size} languages, got {len(languages)}")

    id_to_code = {token_id: token[2:-2].lower() for token, token_id in lang_to_id.items()}
    normalized = []
    for value in languages:
        if value is None:
            normalized.append(None)
            continue
        if not isinstance(value, str):
            raise TypeError("Each Whisper language must be a string or None")
        try:
            prompt_ids = processor.get_decoder_prompt_ids(language=value.strip().lower(), task=task)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Unsupported Whisper language: {value}") from exc
        language_ids = [token_id for _, token_id in prompt_ids if token_id in id_to_code]
        if len(language_ids) != 1:
            raise ValueError(f"Could not resolve Whisper language token for: {value}")
        normalized.append(id_to_code[language_ids[0]])
    return normalized


def select_languages(logits, requested_languages, lang_to_id):
    """Select omitted languages independently from language-token logits."""
    id_to_code = {token_id: token[2:-2].lower() for token, token_id in lang_to_id.items()}
    candidate_ids = sorted(id_to_code)
    if not candidate_ids:
        raise ValueError("Whisper generation config does not define language tokens")
    if not any(language is None for language in requested_languages):
        return requested_languages
    if logits is None or logits.ndim != 2 or logits.shape[0] != len(requested_languages):
        raise ValueError("Language logits must have shape [batch_size, vocabulary_size]")

    candidates = torch.tensor(candidate_ids, dtype=torch.long, device=logits.device)
    detected = logits.index_select(1, candidates).argmax(dim=1)
    return [
        id_to_code[candidate_ids[int(detected[row])]] if language is None else language
        for row, language in enumerate(requested_languages)
    ]


def build_decoder_prefixes(processor, decoder_start_token_id, languages, task, return_timestamps, prompt=None):
    """Build equal-length decoder prefixes with a language token per row."""
    prompt_tokens = None
    if prompt is not None:
        prompt_tokens = processor.tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_tokens) > MAX_PROMPT_TOKENS:
            logger.warning(f"Prompt has {len(prompt_tokens)} tokens, truncating to {MAX_PROMPT_TOKENS} tokens")
            prompt_tokens = prompt_tokens[:MAX_PROMPT_TOKENS]

    prefixes = []
    for language in languages:
        forced_ids = processor.get_decoder_prompt_ids(language=language, task=task)
        if return_timestamps:
            forced_ids = [(position, token) for position, token in forced_ids if token != NOTIMESTAMPS_TOKEN_ID]
        elif not any(token == NOTIMESTAMPS_TOKEN_ID for _, token in forced_ids):
            last_position = max((position for position, _ in forced_ids), default=0)
            forced_ids.append((last_position + 1, NOTIMESTAMPS_TOKEN_ID))

        prefix = [decoder_start_token_id, *[token for _, token in sorted(forced_ids)]]
        if prompt_tokens is not None:
            prefix = [STARTOFPREV_TOKEN_ID, *prompt_tokens, *prefix]
        prefixes.append(prefix)

    if len({len(prefix) for prefix in prefixes}) != 1:
        raise ValueError("Whisper decoder prefixes must have the same length for every batch row")
    return torch.tensor(prefixes, dtype=torch.long)
