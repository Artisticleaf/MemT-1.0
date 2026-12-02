"""GLM direct-answer and reasoning continuations use the same MemT client."""

import unittest
from types import SimpleNamespace

from memt_sglang.models.glm53.client import GLMResponseParser


class Tokenizer:
    pieces = {1: "<think>", 2: "</think>", 3: "reason", 4: "answer", 5: "<eos>"}

    def convert_tokens_to_ids(self, text):
        return next(index for index, word in self.pieces.items() if text == word)

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[index] for index in ids)


class GLMParserTest(unittest.TestCase):
    def test_continuations(self):
        parser = GLMResponseParser(
            SimpleNamespace(tokenizer=Tokenizer(), eos_token_ids={5})
        )
        for prompt, generated, answer, reasoning in [
            ([1], [3, 2, 4, 5], "answer", "reason"),
            ([1, 2], [4, 5], "answer", ""),
            ([1], [3, 5], "", "reason"),
        ]:
            with self.subTest(prompt=prompt, generated=generated):
                text, _, message = parser.parse(generated, prompt, thinking=False)
                self.assertEqual(text, answer)
                self.assertEqual(message["reasoning_content"], reasoning)
