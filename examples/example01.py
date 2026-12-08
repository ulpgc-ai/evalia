'''
EJEMPLO 1. Evaluar capitales europeas
'''

import pandas as pd
import os

# Clase para evaluador automático
from evalia.evaluators import Evaluator

# Para leer prompts desde cadenas de texto, con el formato nuevo de prompts
# (el prompt describe cómo evaluar UNA respuesta y qué valores devolver)
from evalia.prompts import PromptFromString, RubricPromptBuilder

# Para configurar el modelo GPT que se va a usar
MODELO_GPT = 'gpt-4o-mini'

# Directorio de salida
OUTPUT_DIR = "./output"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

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

respuestas_estudiantes = {
    "respuesta": [
        "Madrid, París, Berlín, Roma, Lisboa", # correcto
        "Madriz, Paris, Verlin, Rroma, Lisbona", # con faltas de ortografía
        "París, Londres", # número insuficiente de capitales
        "Pekín, Tokio, París, Roma, Copenhague, Londres", # incluye capitales no europeas
        "esto es una respuesta inválida",  
        "Madrid, París, Berlín, Roma, Lisboa, Londres", # correcto, seis capitales 
        "Madrid, París, Berlín, Roma, Estambul, Londres", # cinco capitales correctas, pero hay una de más que está mal
        "Barcelona, Londres, Rotterdam, Salzburgo" # cuatro ciudades, y solo una es capital
        ],
    "calificación real": [1, 1, 0, 0, 0, 1, 0, 0]
}


evaluador = Evaluator(
    evaluator_id = "capitales europeas",
    student_responses = pd.DataFrame(respuestas_estudiantes),
    prompt = PromptFromString(PROMPT),
    prompt_builder = RubricPromptBuilder(),
    gpt_manager = MODELO_GPT,
    query_batch_length=20 # envía a GPT las respuestas en lotes de 20
)

# Ejecuta la evaluación y devuelve un dataframe con el resultado
df_result = evaluador.run()

print("Resultados:")
print(df_result)

# Imprime estadísticas: tokens y tiempo consumido
print(evaluador.get_stats())

# Guarda el resultado en un Excel
EXCEL_FILE = os.path.join(OUTPUT_DIR, "example01.xlsx")
df_result.to_excel(EXCEL_FILE)

