"""Pure-Python BERT WordPiece tokenizer — the serving reference implementation.

Replicates transformers' BertTokenizer(uncased) tokenization exactly:
BasicTokenizer (clean, CJK split, lowercase + accent-strip, punctuation
split) + greedy longest-match-first WordPiece over the vocab.  stdlib only
(this module's class is embedded verbatim in solution_pipeline.py for the
zip; keep the two byte-identical — a parity check pins them together).

Contract (matches the T2 export): max_length 96, [CLS] ... [SEP], pad with
[PAD], token_type_ids all 0, truncation keeps tokens[:94].
"""

from __future__ import annotations

import unicodedata

MAX_LEN = 96
CLS = "[CLS]"
SEP = "[SEP]"
PAD = "[PAD]"
UNK = "[UNK]"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch).startswith("C")


def _is_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F
    )


def basic_tokenize(text: str) -> list[str]:
    """HF BasicTokenizer with do_lower_case=True, strip_accents=None(→True)."""
    cleaned = []
    for ch in text:
        if ch in ("\t", "\n", "\r") or _is_whitespace(ch):
            cleaned.append(" ")
        elif _is_control(ch):
            continue
        else:
            cleaned.append(ch)
    text = "".join(cleaned)
    text = unicodedata.normalize("NFD", text)
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if _is_cjk(cp):
            out.extend([" ", ch, " "])
        elif ch == "\t" or ch == "\n" or ch == "\r":
            out.append(" ")
        elif _is_control(ch):
            continue
        elif _is_whitespace(ch):
            out.append(" ")
        else:
            out.append(ch)
    text = "".join(out).lower()
    text = "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )
    tokens: list[str] = []
    for split in text.split(" "):
        if not split:
            continue
        buf: list[str] = []
        for ch in split:
            if _is_punctuation(ch):
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
    return tokens


def wordpiece(word: str, vocab: dict[str, int]) -> list[str]:
    """HF WordPieceTokenizer: greedy longest-match-first, ## continuations."""
    if len(word) > 100:
        return [UNK]
    pieces: list[str] = []
    start = 0
    while start < len(word):
        end = len(word)
        piece = None
        while start < end:
            sub = word[start:end]
            if start > 0:
                sub = "##" + sub
            if sub in vocab:
                piece = sub
                break
            end -= 1
        if piece is None:
            return [UNK]
        pieces.append(piece)
        start = end
    return pieces


class PyWordPieceTokenizer:
    """encode(texts) -> (input_ids, attention_mask, token_type_ids) with the
    export contract: lists of ints, length MAX_LEN, [CLS] t... [SEP] padded
    with [PAD].  Matches BertTokenizer(padding='max_length', truncation=True,
    max_length=96) for the uncased bert-tiny vocab."""

    def __init__(self, vocab_lines: list[str]):
        self.vocab = {tok: i for i, tok in enumerate(vocab_lines)}

    def encode(self, text: str) -> list[int]:
        ids = [self.vocab[CLS]]
        for word in basic_tokenize(text):
            ids.extend(self.vocab[p] for p in wordpiece(word, self.vocab))
        ids = ids[: MAX_LEN - 1]
        ids.append(self.vocab[SEP])
        ids += [self.vocab[PAD]] * (MAX_LEN - len(ids))
        return ids

    def encode_batch(self, texts: list[str]):
        rows = [self.encode(t) for t in texts]
        xids = rows
        mask = [[1 if i != self.vocab[PAD] else 0 for i in r] for r in xids]
        tt = [[0] * MAX_LEN for _ in xids]
        return xids, mask, tt
