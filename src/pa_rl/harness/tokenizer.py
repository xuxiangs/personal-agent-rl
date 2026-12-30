from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class InferenceTokenizer(Protocol):
    @property
    def eos_token_id(self) -> int | None: ...

    @property
    def eos_token(self) -> str | None: ...

    def apply_chat_template(self, conversation: list[dict], **kwargs) -> object: ...

    def encode(self, text: str, /, *, add_special_tokens: bool) -> list[int]: ...

    def decode(
        self, token_ids: list[int], /, *, skip_special_tokens: bool
    ) -> str | list[str]: ...


def load_tokenizer(name: str | Path, **kwargs) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer, PreTrainedTokenizerBase

    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError("Tokenizer factory must return a PreTrainedTokenizerBase")
    return tokenizer
