'''
End-to-end test of the new prompt format against the real model, with the
European capitals example (examples/example01.py): the grades of the model must
match the expected ones exactly.

It calls the OpenAI API, so it only runs with EVALIA_RUN_HIGH_COST_TESTS=1:

    EVALIA_RUN_HIGH_COST_TESTS=1 python -m unittest tests.test_capitals_example

The model is gpt-5.5; EVALIA_TEST_MODEL changes it. gpt-4o-mini, the model of
the example, graded the answer with six capitals as 0.

The prompt, the answers and the expected grades are a copy of example01.py, so
that the example can change without breaking this test.
'''

import os
import unittest

import pandas as pd

from evalia.evaluators import (Evaluator, COLNAME_AI_GRADES,
                               COLNAME_AI_FULL_EVALUATIONS, COLNAME_AI_STATUS)
from evalia.gpt_responses import AnswerStatus
from evalia.prompts import PromptFromString, RubricPromptBuilder

from .tests_gpt_manager.utils import high_cost

MODEL = os.getenv("EVALIA_TEST_MODEL", "gpt-5.5")

PROMPT = '''
Eres un profesor de geografía y vas a evaluar si tus estudiantes
conocen las capitales de los países europeos.
Al estudiante se le da la siguiente instrucción:
"escribe una lista de cinco capitales europeas".
La respuesta del estudiante es una lista de ciudades.

Tienes que calificar cada respuesta de la siguiente forma:
1 = hay al menos cinco nombres y todos son capitales europeas.
0 = cualquier otro caso.
No importan las faltas de ortografía, por ejemplo considera correctas "Berlin" y "Verlin".

Por cada respuesta, devuelve:
- La calificación (1 o 0)
- Una breve justificación de la calificación.
'''

# (answer, expected grade)
ANSWERS = [
    ("Madrid, París, Berlín, Roma, Lisboa", 1),                 # correct
    ("Madriz, Paris, Verlin, Rroma, Lisbona", 1),               # spelling mistakes
    ("París, Londres", 0),                                      # too few capitals
    ("Pekín, Tokio, París, Roma, Copenhague, Londres", 0),      # non-European capitals
    ("esto es una respuesta inválida", 0),
    ("Madrid, París, Berlín, Roma, Lisboa, Londres", 1),        # correct, six capitals
    ("Madrid, París, Berlín, Roma, Estambul, Londres", 0),      # Istanbul is not a capital
    ("Barcelona, Londres, Rotterdam, Salzburgo", 0),            # four cities, one capital
]


class TestCapitalsExample(unittest.TestCase):

    @high_cost
    def test_grades_match_expected(self):
        if MODEL != "mock" and not os.getenv("OPENAI_API_KEY"):
            self.fail("EVALIA_RUN_HIGH_COST_TESTS=1 but OPENAI_API_KEY is not set")

        df = pd.DataFrame({
            "respuesta": [answer for answer, _ in ANSWERS],
            "calificación real": [grade for _, grade in ANSWERS],
        })
        evaluator = Evaluator(
            evaluator_id="test-capitales-europeas",
            student_responses=df,
            responses_column="respuesta",
            prompt=PromptFromString(PROMPT),
            prompt_builder=RubricPromptBuilder(),
            gpt_manager=MODEL,
            # Nothing is written to the user's cache
            autosave_gpt_responses=False,
        )
        result = evaluator.run()
        self.assertEqual(len(result), len(ANSWERS))

        # All the problems are reported together, with the model's justification,
        # to tell a bug in Evalia from a debatable judgement of the model
        problems = []
        for index, row in result.iterrows():
            answer, expected = row["respuesta"], row["calificación real"]
            status = row[COLNAME_AI_STATUS]
            values = row[COLNAME_AI_GRADES]
            if status != AnswerStatus.OK.value:
                problems.append(f"{index}: status {status!r}, reply "
                                f"{row[COLNAME_AI_FULL_EVALUATIONS]!r}")
                continue
            if not isinstance(values, list) or len(values) != 2:
                problems.append(f"{index}: expected [grade, justification], got {values!r}")
                continue
            grade, justification = values
            if not isinstance(grade, int) or isinstance(grade, bool):
                problems.append(f"{index}: the grade is not an integer: {grade!r}")
            elif grade != expected:
                problems.append(f"{index}: {answer!r}: expected {expected}, got {grade} "
                                f"({justification})")
            if not isinstance(justification, str):
                problems.append(f"{index}: the justification is not a string: "
                                f"{justification!r}")

        if problems:
            self.fail(f"model {MODEL}:\n" + "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
