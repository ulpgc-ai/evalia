'''
EJEMPLO 1-1: Evaluación de oraciones compuestas
Versión sencilla, sin tratamiento posterior de las respuestas de GPT
'''

import pandas as pd
import os

# Clase para evaluador automático
from evalia.evaluators import Evaluator

# Para leer prompts desde ficheros de texto
from evalia.prompts import PromptFromTextFile, RubricPromptBuilder

# Para configurar el modelo GPT que se va a usar
MODELO_GPT = 'gpt-5.5'
# MODELO_GPT = 'gpt-4o-mini' -- este modelo no era capaz de resolver el ejercicio

# Directorio de salida
OUTPUT_DIR = "./output"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

respuestas_estudiantes = {
    "respuesta": [
        "El deporte femenino es el que está de moda",
        "El deporte es femenino y está de moda",
        "El deporte es femenino, pero poco conocido",
        "El deporte a sido lo mas conocido del mundo",
        "Aunque no es muy conocido, el deporte femenino está de moda"
        ],
    "calificación": [1, 1, 0, 0, 1]
}

PROMPT_FILE = "./examples/prompt_oraciones_compuestas.txt"

evaluador = Evaluator(
    evaluator_id = "oraciones_compuestas_11",
    student_responses = pd.DataFrame(respuestas_estudiantes),
    prompt = PromptFromTextFile(PROMPT_FILE),
    prompt_builder = RubricPromptBuilder(),
    gpt_manager = MODELO_GPT,
    query_batch_length=20
)

df_result = evaluador.run()

print(evaluador.get_stats())

# Guarda el resultado en un Excel
EXCEL_FILE = os.path.join(OUTPUT_DIR, "example11.xlsx")
df_result.to_excel(EXCEL_FILE)

