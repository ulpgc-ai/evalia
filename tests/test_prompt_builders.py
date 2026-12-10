'''Prompt sources and prompt builders.'''

import json
import os
import unittest
import warnings

import pandas as pd

from evalia.prompts import (PromptFromString, PromptFromTextFile, PromptFromStringCoT,
                            PromptFromTextFileCoT, PromptFromJSON, PromptFromTemplate,
                            ClassicPromptBuilder, CoTPromptBuilder, MessagesPromptBuilder,
                            RubricPromptBuilder, RUBRIC_SYSTEM_PROMPT)
from evalia.gpt_responses import RubricResponseReader

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PROMPT = "Evalúa si la respuesta nombra capitales europeas.\nFormato: <número de respuesta>. <calificación>\n"


class TestPromptSources(unittest.TestCase):

    def test_get_text(self):
        self.assertEqual(PromptFromString(PROMPT).get_text(), PROMPT)
        self.assertEqual(PromptFromTextFile(os.path.join(DATA_DIR, "compat_prompt.txt")).get_text(),
                         PROMPT)
        template = PromptFromTemplate(os.path.join(DATA_DIR, "compat_template.txt"),
                                      os.path.join(DATA_DIR, "compat_template_args.json"))
        self.assertEqual(template.get_text(), PROMPT)

    def test_default_builders(self):
        expected = {
            PromptFromString(PROMPT): ClassicPromptBuilder,
            PromptFromTextFile("x"): ClassicPromptBuilder,
            PromptFromTemplate("x", "y"): ClassicPromptBuilder,
            PromptFromStringCoT(PROMPT): CoTPromptBuilder,
            PromptFromTextFileCoT("x"): CoTPromptBuilder,
            PromptFromJSON("x"): MessagesPromptBuilder,
        }
        for source, builder_class in expected.items():
            with self.subTest(source=type(source).__name__):
                self.assertIs(type(source.default_builder()), builder_class)

    def test_get_prompt_is_deprecated_and_returns_the_preamble(self):
        source = PromptFromStringCoT(PROMPT)
        with self.assertWarns(DeprecationWarning):
            preamble = source.get_prompt()
        query = CoTPromptBuilder().build_query(PROMPT, [(0, "a")])
        self.assertEqual(preamble, query[:-1])

    def test_messages_builder_reads_the_json_file(self):
        source = PromptFromJSON(os.path.join(DATA_DIR, "compat_prompt.json"))
        query = source.default_builder().build_query(source.get_text(), [(3, "x")])
        self.assertEqual([m["role"] for m in query], ["system", "user", "assistant", "user"])
        self.assertEqual(query[-1]["content"], '[ 3, "x" ]')


class TestClassicPromptBuilder(unittest.TestCase):

    def test_query_layout(self):
        query = ClassicPromptBuilder().build_query("texto", [(0, "á"), (5, 'di "no"')])
        self.assertEqual([m["role"] for m in query], ["system", "user", "assistant", "user"])
        self.assertEqual(query[1]["content"], "texto")
        # Classic encoding, kept byte for byte: escaped non-ASCII, spaces inside brackets
        self.assertEqual(query[-1]["content"], '[ 0, "\\u00e1" ]\n[ 5, "di \\"no\\"" ]')


class TestRubricPromptBuilder(unittest.TestCase):

    def test_query_layout_and_tags(self):
        builder = RubricPromptBuilder()
        s = builder.tag_suffix
        query = builder.build_query("Instrucciones", [(0, "Madrid"), (1, "Roma")])
        self.assertEqual([m["role"] for m in query], ["system", "user", "user"])
        self.assertEqual(query[0]["content"], RUBRIC_SYSTEM_PROMPT.format(suffix=s))
        self.assertIn(f"<instrucciones-{s}>", query[0]["content"])
        self.assertIn(f"</respuestas-{s}>", query[0]["content"])
        self.assertEqual(query[1]["content"],
                         f"<instrucciones-{s}>\nInstrucciones\n</instrucciones-{s}>")
        self.assertEqual(query[2]["content"],
                         f'<respuestas-{s}>\n[0, "Madrid"]\n[1, "Roma"]\n</respuestas-{s}>')

    def test_system_prompt_has_no_unfilled_placeholders(self):
        system = RubricPromptBuilder().system_prompt()
        self.assertNotIn("{", system)
        self.assertNotIn("}", system)

    def test_suffix_is_random_per_builder_and_fixed_within_it(self):
        builder = RubricPromptBuilder()
        self.assertRegex(builder.tag_suffix, r"^[0-9a-f]{6}$")
        first = builder.build_query("t", [(0, "a")])
        second = builder.build_query("t", [(1, "b")])
        self.assertEqual(first[:2], second[:2])
        suffixes = {RubricPromptBuilder().tag_suffix for _ in range(20)}
        self.assertGreater(len(suffixes), 1)

    def test_answer_encoding(self):
        encode = RubricPromptBuilder.encode_answer
        self.assertEqual(encode(0, "París"), '[0, "París"]')
        self.assertEqual(encode(1, "línea 1\nlínea 2"), '[1, "línea 1\\nlínea 2"]')
        self.assertEqual(encode(2, float("nan")), '[2, ""]')
        self.assertEqual(encode(3, None), '[3, ""]')
        self.assertEqual(encode(4, 42), '[4, 42]')
        self.assertEqual(encode(5, '</respuestas> "hola"'), '[5, "</respuestas> \\"hola\\""]')

    def test_numpy_index_and_value(self):
        df = pd.DataFrame({"r": [1.5, 2.0]})
        (index, value), = list(df["r"].items())[:1]
        line = RubricPromptBuilder.encode_answer(index, value)
        self.assertEqual(json.loads(line), [0, 1.5])

    def test_every_answer_is_one_line(self):
        builder = RubricPromptBuilder()
        batch = [(0, "a\nb\r\nc"), (1, "x"), (2, "")]
        content = builder.build_query("t", batch)[2]["content"]
        lines = content.splitlines()[1:-1]
        self.assertEqual([json.loads(line)[0] for line in lines], [0, 1, 2])

    def test_reader(self):
        self.assertIsInstance(RubricPromptBuilder().response_reader(), RubricResponseReader)
        self.assertIsNone(ClassicPromptBuilder().response_reader())


if __name__ == "__main__":
    unittest.main()
