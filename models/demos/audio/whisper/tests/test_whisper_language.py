# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import ClassVar

import torch

from models.demos.audio.whisper.tt.whisper_language import (
    WhisperGenerationResult,
    build_decoder_prefixes,
    normalize_requested_languages,
    select_languages,
)


class _Tokenizer:
    def encode(self, prompt, add_special_tokens=False):
        return [101, 102]


class _Processor:
    tokenizer = _Tokenizer()
    language_ids: ClassVar = {"en": 50259, "ja": 50266, "zh": 50260}

    def get_decoder_prompt_ids(self, language, task):
        language = {"english": "en"}.get(language, language)
        return [(1, self.language_ids[language]), (2, 50359), (3, 50364)]


LANG_TO_ID = {"<|en|>": 50259, "<|ja|>": 50266, "<|zh|>": 50260}


def test_explicit_language_prefix_and_legacy_name():
    languages = normalize_requested_languages("English", 1, _Processor(), LANG_TO_ID, "transcribe")
    prefixes = build_decoder_prefixes(_Processor(), 50258, languages, "transcribe", False)

    assert languages == ["en"]
    assert torch.equal(prefixes, torch.tensor([[50258, 50259, 50359, 50364]]))


def test_language_detection_is_per_row_and_ignores_non_language_logits():
    logits = torch.zeros((3, 60000))
    logits[0, 50259] = 9
    logits[1, 59999] = 100
    logits[1, 50266] = 8
    logits[2, 50260] = 7

    assert select_languages(logits, [None, "ja", None], LANG_TO_ID) == ["en", "ja", "zh"]


def test_prompt_and_timestamp_prefix_ordering():
    processor = _Processor()
    prompted = build_decoder_prefixes(processor, 50258, ["en", "ja"], "transcribe", False, "prompt")
    timestamped = build_decoder_prefixes(processor, 50258, ["zh"], "transcribe", True)

    assert torch.equal(
        prompted,
        torch.tensor(
            [
                [50362, 101, 102, 50258, 50259, 50359, 50364],
                [50362, 101, 102, 50258, 50266, 50359, 50364],
            ]
        ),
    )
    assert torch.equal(timestamped, torch.tensor([[50258, 50260, 50359]]))


def test_invalid_language_is_rejected():
    try:
        normalize_requested_languages("xx", 1, _Processor(), LANG_TO_ID, "transcribe")
    except ValueError as error:
        assert "Unsupported Whisper language" in str(error)
    else:
        raise AssertionError("invalid language was accepted")


def test_typed_result_wraps_legacy_output():
    output = (["transcript"], torch.tensor([-0.2]), torch.tensor([0.01]))
    result = WhisperGenerationResult(output, ["ja"])

    assert result.output is output
    assert result.languages == ["ja"]
