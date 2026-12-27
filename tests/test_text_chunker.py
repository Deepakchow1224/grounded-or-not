import unittest

from text_chunker import chunk_text


class ChunkTextTests(unittest.TestCase):
    def test_empty_and_whitespace_only_input(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text(" \n\t "), [])

    def test_single_sentence(self):
        self.assertEqual(chunk_text("One sentence."), ["One sentence."])

    def test_fewer_sentences_than_chunk_size(self):
        self.assertEqual(
            chunk_text("First. Second.", chunk_size=3),
            ["First. Second."],
        )

    def test_exact_chunk_size(self):
        self.assertEqual(
            chunk_text("First. Second. Third."),
            ["First. Second. Third."],
        )

    def test_default_multiple_chunks_and_overlap(self):
        self.assertEqual(
            chunk_text("Sentence one. Sentence two. Sentence three. Sentence four. Sentence five."),
            [
                "Sentence one. Sentence two. Sentence three.",
                "Sentence three. Sentence four. Sentence five.",
            ],
        )

    def test_final_short_chunk_is_kept(self):
        self.assertEqual(
            chunk_text("One. Two. Three. Four. Five. Six. Seven."),
            [
                "One. Two. Three.",
                "Three. Four. Five.",
                "Five. Six. Seven.",
            ],
        )
        self.assertEqual(
            chunk_text("One. Two. Three. Four.", chunk_size=3, overlap=1),
            ["One. Two. Three.", "Three. Four."],
        )

    def test_custom_overlap(self):
        self.assertEqual(
            chunk_text("One. Two. Three. Four. Five.", chunk_size=3, overlap=0),
            ["One. Two. Three.", "Four. Five."],
        )

    def test_invalid_input_type(self):
        for value in (None, 3, b"text", []):
            with self.subTest(value=value), self.assertRaises(TypeError):
                chunk_text(value)

    def test_invalid_chunk_size(self):
        for value in (0, -1, 1.5, "3", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                chunk_text("A sentence.", chunk_size=value)

    def test_invalid_overlap(self):
        for value in (-1, 1.5, "1", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                chunk_text("A sentence.", overlap=value)
        with self.assertRaisesRegex(ValueError, "smaller than chunk_size"):
            chunk_text("A sentence.", chunk_size=2, overlap=2)

    def test_abbreviations_initials_and_decimal_numbers(self):
        self.assertEqual(
            chunk_text("Dr. A. Rao measured 3.14 units. It was accurate."),
            ["Dr. A. Rao measured 3.14 units. It was accurate."],
        )

    def test_sentence_punctuation_and_wording_are_preserved(self):
        self.assertEqual(
            chunk_text("  First sentence!\nSecond sentence?  Third sentence."),
            ["First sentence! Second sentence? Third sentence."],
        )

    def test_closing_quotes_and_parentheses_stay_with_their_sentences(self):
        self.assertEqual(
            chunk_text('She said "Ready." (The test passed.) Next step.', chunk_size=1, overlap=0),
            ['She said "Ready."', "(The test passed.)", "Next step."],
        )

    def test_etc_can_end_a_sentence(self):
        self.assertEqual(
            chunk_text("We packed apples, oranges, etc. Then we left.", chunk_size=1, overlap=0),
            ["We packed apples, oranges, etc.", "Then we left."],
        )

    def test_etc_inside_sentence_does_not_force_a_split(self):
        self.assertEqual(
            chunk_text("We packed apples, oranges, etc. before sunrise."),
            ["We packed apples, oranges, etc. before sunrise."],
        )

    def test_wrapped_sentence_across_lines_stays_together(self):
        self.assertEqual(
            chunk_text("The reference sentence continues\non the next line. Another sentence."),
            ["The reference sentence continues on the next line. Another sentence."],
        )


if __name__ == "__main__":
    unittest.main()
