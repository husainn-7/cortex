class CharacterTokenizer:
    """Reversible character-level tokenizer."""

    def __init__(self, text: str):

        if not text:
            raise ValueError("Tokenizer requires non-empty text.")

        self.characters = sorted(set(text))

        self.char_to_id = {
            char: idx
            for idx, char in enumerate(self.characters)
        }

        self.id_to_char = {
            idx: char
            for char, idx in self.char_to_id.items()
        }

        self.vocab_size = len(self.characters)

    def encode(self, text: str) -> list[int]:

        return [
            self.char_to_id[char]
            for char in text
        ]

    def decode(self, tokens: list[int]) -> str:

        return "".join(
            self.id_to_char[token]
            for token in tokens
        )

    def __len__(self) -> int:

        return self.vocab_size