'''Reading of the model's replies: classic GPTResponse classes and ResponseReaders.'''

import unittest

from evalia.gpt_responses import (GPTResponseOneLine, GPTResponseJSON, GPTResponseMultiLine,
                                  AnswerStatus, AnswerResult,
                                  ClassicResponseReader, RubricResponseReader)

OK = AnswerStatus.OK
MISSING = AnswerStatus.MISSING
INVALID = AnswerStatus.INVALID_LINE
DUPLICATE = AnswerStatus.DUPLICATE_INDEX
TRUNCATED = AnswerStatus.TRUNCATED
REPAIRED = AnswerStatus.REPAIRED
MISMATCH = AnswerStatus.VALUE_COUNT_MISMATCH


class TestClassicResponses(unittest.TestCase):
    '''The former __main__ block of gpt_responses.py, plus edge cases.'''

    RAW = ("1. This is the first line\n"
           "2. This is the second line\n"
           "\n"
           "3. This is the third line\n"
           "This is the last line\n")

    def test_one_line(self):
        response = GPTResponseOneLine(self.RAW)
        self.assertEqual(response.get_index(), 1)
        self.assertEqual(response.get_assessment(), self.RAW)
        self.assertEqual(response.get_full_response(), self.RAW)

    def test_multi_line_takes_last_numbered_line(self):
        response = GPTResponseMultiLine(self.RAW)
        self.assertEqual(response.get_index(), 3)
        self.assertEqual(response.get_assessment(), "3. This is the third line")
        self.assertEqual(response.get_full_response(), self.RAW)

    def test_multi_line_without_numbered_line(self):
        response = GPTResponseMultiLine("sin nada")
        self.assertIsNone(response.get_index())
        self.assertIsNone(response.get_assessment())

    def test_json(self):
        response = GPTResponseJSON('[4, 1, "bien"]')
        self.assertEqual(response.get_index(), 4)
        self.assertEqual(response.get_assessment(), [1, "bien"])
        self.assertEqual(response.get_full_response(), [4, 1, "bien"])

    def test_json_malformed(self):
        for text, assessment in (("esto no", None), ('"hola"', "ola"),
                                 ('{"a": 1}', None), ("[]", [])):
            with self.subTest(text=text):
                response = GPTResponseJSON(text)
                self.assertIsNone(response.get_index())
                self.assertEqual(response.get_assessment(), assessment)

    def test_extract_responses_is_a_classmethod(self):
        lines = GPTResponseOneLine.extract_responses(["0. 1\n1. 0", "2. 1"])
        self.assertEqual([r.get_index() for r in lines], [0, 1, 2])
        blocks = GPTResponseJSON.extract_responses(['[0, 1]\n[1, 0]'])
        self.assertEqual([r.get_index() for r in blocks], [0, 1])
        blocks = GPTResponseMultiLine.extract_responses(['a\n0. 1#RESP#b\n1. 0'])
        self.assertEqual([r.get_index() for r in blocks], [0, 1])


class TestClassicResponseReader(unittest.TestCase):

    def test_ok_missing_and_last_duplicate_wins(self):
        reader = ClassicResponseReader(GPTResponseOneLine)
        replies = [("0. 1\n1. 0\n1. 1 otra vez", "stop"), None, ("4. 0", "length")]
        results = reader.read(replies, [[0, 1], [2, 3], [4]])
        self.assertEqual(results, [
            AnswerResult(0, "0. 1", OK, "0. 1"),
            AnswerResult(1, "1. 1 otra vez", OK, "1. 1 otra vez"),
            AnswerResult(2, None, MISSING, None),
            AnswerResult(3, None, MISSING, None),
            AnswerResult(4, "4. 0", OK, "4. 0"),
        ])

    def test_none_text(self):
        reader = ClassicResponseReader(GPTResponseJSON)
        results = reader.read([(None, "stop")], [[0]])
        self.assertEqual(results, [AnswerResult(0, None, MISSING, None)])


class TestRubricResponseReader(unittest.TestCase):

    def setUp(self):
        self.reader = RubricResponseReader()

    def read(self, replies, batch_indices):
        return self.reader.read(replies, batch_indices)

    def statuses(self, results):
        return [(r.index, r.status) for r in results]

    def test_valid_lines(self):
        text = '[0, 1, "bien"]\n[1, 0, "mal"]\n[2, 2, "regular"]'
        results = self.read([(text, "stop")], [[0, 1, 2]])
        self.assertEqual(results, [
            AnswerResult(0, [1, "bien"], OK, '[0, 1, "bien"]'),
            AnswerResult(1, [0, "mal"], OK, '[1, 0, "mal"]'),
            AnswerResult(2, [2, "regular"], OK, '[2, 2, "regular"]'),
        ])

    def test_results_follow_expected_order(self):
        text = '[2, 1]\n[0, 0]\n[1, 1]'
        results = self.read([(text, "stop")], [[0, 1, 2]])
        self.assertEqual([r.index for r in results], [0, 1, 2])
        self.assertEqual([r.values for r in results], [[0], [1], [1]])

    def test_skips_blank_lines_code_fences_and_spaces(self):
        text = '```json\n\n  [0, 1, "a"]  \n```\n[1, 0, "b"]\n'
        results = self.read([(text, "stop")], [[0, 1]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, OK)])
        self.assertEqual(results[0].raw, '[0, 1, "a"]')

    def test_non_ascii_and_nested_values(self):
        text = '[0, 1.5, "Bien, aunque falta París", ["Roma", "Berlín"]]'
        results = self.read([(text, "stop")], [[0]])
        self.assertEqual(results[0].values, [1.5, "Bien, aunque falta París", ["Roma", "Berlín"]])

    def test_unicode_line_separator_inside_a_string(self):
        # A model that copies a U+2028 from the answer must not break its line
        text = '[0, 1, "uno\u2028dos"]\r\n[1, 0, "tres"]'
        results = self.read([(text, "stop")], [[0, 1]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, OK)])
        self.assertEqual(results[0].values, [1, "uno\u2028dos"])

    def test_invalid_line_with_recognizable_index(self):
        text = '[0, 1, "bien"]\n[1, 0, "comillas sin cerrar]\n[2, 1, "ok"]'
        results = self.read([(text, "stop")], [[0, 1, 2]])
        self.assertEqual(results[1],
                         AnswerResult(1, None, INVALID, '[1, 0, "comillas sin cerrar]'))

    def test_line_without_index_is_logged_and_answer_missing(self):
        text = '[0, 1]\nLa respuesta 1 merece un 0\n'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "stop")], [[0, 1]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, MISSING)])

    def test_first_element_must_be_an_integer(self):
        text = '["0", 1]\n[true, 1]\n{"0": 1}\n[]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "stop")], [[0, 1]])
        self.assertEqual(self.statuses(results), [(0, MISSING), (1, MISSING)])
        # A float index is not valid, but its line starts like one of answer 1
        results = self.read([("[1.0, 1]", "stop")], [[0, 1]])
        self.assertEqual(self.statuses(results), [(0, MISSING), (1, INVALID)])

    def test_index_outside_the_batch_is_ignored(self):
        text = '[0, 1]\n[7, 1]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING") as logs:
            results = self.read([(text, "stop")], [[0, 1]])
        self.assertTrue(any("7" in message for message in logs.output))
        self.assertEqual(self.statuses(results), [(0, OK), (1, MISSING)])

    def test_index_of_another_batch_is_ignored(self):
        replies = [('[0, 1]\n[2, 1]', "stop"), ('[2, 0]', "stop")]
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read(replies, [[0, 1], [2]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, MISSING), (2, OK)])
        self.assertEqual(results[2].values, [0])

    def test_duplicate_index_keeps_first_values_and_all_lines(self):
        text = '[0, 1, "a"]\n[0, 0, "b"]\n[0, 2, "c"]\n[1, 1, "d"]'
        results = self.read([(text, "stop")], [[0, 1]])
        self.assertEqual(results[0], AnswerResult(
            0, [1, "a"], DUPLICATE, '[0, 1, "a"]\n[0, 0, "b"]\n[0, 2, "c"]'))
        self.assertEqual(results[1].status, OK)

    def test_failed_request_marks_its_batch_missing(self):
        replies = [None, ('[2, 1]', "stop")]
        results = self.read(replies, [[0, 1], [2]])
        self.assertEqual(self.statuses(results), [(0, MISSING), (1, MISSING), (2, OK)])

    def test_empty_or_none_text(self):
        results = self.read([("", "stop"), (None, "stop")], [[0], [1]])
        self.assertEqual(self.statuses(results), [(0, MISSING), (1, MISSING)])

    def test_truncated_reply(self):
        text = '[0, 1, "a"]\n[1, 0, "b"]\n[2, 1, "cortad'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "length")], [[0, 1, 2, 3]])
        self.assertEqual(self.statuses(results),
                         [(0, OK), (1, OK), (2, TRUNCATED), (3, TRUNCATED)])
        self.assertEqual(results[2].raw, '[2, 1, "cortad')
        self.assertIsNone(results[3].raw)

    def test_value_count_mismatch(self):
        text = '[0, 1, "a"]\n[1, 0, "b"]\n[2, 1]\n[3, 1, "c"]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "stop")], [[0, 1, 2, 3]])
        self.assertEqual(results[2], AnswerResult(2, [1], MISMATCH, '[2, 1]'))
        self.assertEqual([r.status for r in results].count(OK), 3)

    def test_value_count_is_checked_across_batches(self):
        replies = [('[0, 1, "a"]\n[1, 0, "b"]', "stop"), ('[2, 1, "c", "extra"]', "stop")]
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read(replies, [[0, 1], [2]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, OK), (2, MISMATCH)])

    def test_value_count_tie_marks_nothing(self):
        text = '[0, 1, "a"]\n[1, 0]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "stop")], [[0, 1]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, OK)])

    def test_value_count_ignores_answers_that_are_not_ok(self):
        # The duplicate has 1 value and the other two have 2: no tie, no mismatch
        text = '[0, 1]\n[0, 2]\n[1, 1, "a"]\n[2, 0, "b"]'
        results = self.read([(text, "stop")], [[0, 1, 2]])
        self.assertEqual(self.statuses(results), [(0, DUPLICATE), (1, OK), (2, OK)])

    # --- repair of invalid lines

    def read_one(self, line, finish_reason="stop"):
        return self.read([(line, finish_reason)], [[0]])[0]

    def test_repair_extra_closing_bracket(self):
        # As seen with a real model: one "]" too many at the end of the reply
        line = '[0, 1, ["sentir pena", "hablar"]]]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING") as logs:
            result = self.read_one(line)
        self.assertEqual(result, AnswerResult(0, [1, ["sentir pena", "hablar"]], REPAIRED, line))
        self.assertTrue(any("repaired" in message for message in logs.output))

    def test_repair_stray_character_instead_of_closing_bracket(self):
        # As seen with a real model: a Gujarati vowel sign where the last "]" should be
        line = '[0, 2, 1, "Errores de concordancia.", ["but", "and"]\u0ac0'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            result = self.read_one(line)
        self.assertEqual(result, AnswerResult(
            0, [2, 1, "Errores de concordancia.", ["but", "and"]], REPAIRED, line))

    def test_repair_text_after_a_complete_list(self):
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            result = self.read_one('[0, 1, "bien"] (revisar la ortografía)')
        self.assertEqual((result.values, result.status), ([1, "bien"], REPAIRED))

    def test_repair_missing_closing_brackets(self):
        for line, values in (('[0, 1, "a"', [1, "a"]),
                             ('[0, 1, ["x", "y"', [1, ["x", "y"]]),
                             ('[0, 1, {"nota": 2}', [1, {"nota": 2}]),
                             ('[0, 7', [7]),
                             ('[0, true', [True])):
            with self.subTest(line=line), self.assertLogs("evalia.gpt_responses", level="WARNING"):
                result = self.read_one(line)
                self.assertEqual((result.values, result.status), (values, REPAIRED))

    def test_brackets_and_quotes_inside_strings_do_not_count(self):
        line = '[0, 1, "usa ] y [ y \\"comillas\\"", ["a"]x'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            result = self.read_one(line)
        self.assertEqual(result.values, [1, 'usa ] y [ y "comillas"', ["a"]])
        self.assertEqual(result.status, REPAIRED)

    def test_extra_text_after_a_complete_list_is_always_dropped(self):
        for line in ('[0, 1, "a"]]] basura', '[0, 1, "a"] ]', '[0, 1, "a"],'):
            with self.subTest(line=line), self.assertLogs("evalia.gpt_responses", level="WARNING"):
                result = self.read_one(line)
                self.assertEqual((result.values, result.status), ([1, "a"], REPAIRED))

    def test_lines_that_are_not_repaired(self):
        for line in ('[0, 1, "cadena sin cerrar',     # a string is never closed
                     '[0, 1, "a"xxxx',                # more than 3 stray characters
                     '[0, 1, "a",',                   # a comma is not a stray character
                     '[0, 1, "a"}',                   # nor is a mismatched bracket
                     '[0, 1, "a":x',
                     '[0, 1, ["b"]}x',
                     '[0.0, 1, "a"]x'):               # index not an integer
            with self.subTest(line=line):
                self.assertEqual(self.read_one(line), AnswerResult(0, None, INVALID, line))

    def test_repaired_index_is_the_one_in_the_list(self):
        # The regex prefix and the repaired list agree on the index: checked
        # anyway, a repaired line outside the batch is ignored
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([('[5, 1]]', "stop")], [[0]])
        self.assertEqual(self.statuses(results), [(0, MISSING)])

    def test_last_line_of_a_truncated_reply_is_not_repaired(self):
        text = '[0, 1, ["a", "b"]]]\n[1, 0, ["c", "d"'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "length")], [[0, 1, 2]])
        self.assertEqual(self.statuses(results), [(0, REPAIRED), (1, TRUNCATED), (2, TRUNCATED)])
        self.assertIsNone(results[1].values)

    def test_repaired_lines_count_as_ok_for_duplicates(self):
        text = '[0, 1, "a"]]\n[0, 2, "b"]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            result = self.read_one(text)
        self.assertEqual((result.values, result.status), ([1, "a"], DUPLICATE))

    def test_repaired_lines_go_through_the_value_count_check(self):
        text = '[0, 1, "a"]\n[1, 0, "b"]\n[2, 1, "c"]\n[3, 1]]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "stop")], [[0, 1, 2, 3]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, OK), (2, OK), (3, MISMATCH)])
        self.assertEqual(results[3].values, [1])

    def test_repaired_lines_do_not_set_the_reference_count(self):
        text = '[0, 1, "a"]\n[1, 1, "b", "x"]]\n[2, 1, "c", "y"]]'
        with self.assertLogs("evalia.gpt_responses", level="WARNING"):
            results = self.read([(text, "stop")], [[0, 1, 2]])
        self.assertEqual(self.statuses(results), [(0, OK), (1, MISMATCH), (2, MISMATCH)])

    def test_replies_and_batches_must_match(self):
        with self.assertRaises(ValueError):
            self.read([('[0, 1]', "stop")], [[0], [1]])


if __name__ == "__main__":
    unittest.main()
