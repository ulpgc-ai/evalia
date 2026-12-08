'''
EJEMPLO 3. Evaluar capitales europeas.
Partiendo del ejemplo 2 (repuesta JSON con comentarios),
usamos el método Evaluator.postprocess_one_gpt_response() para
extraer la calificación numérica y depositarla en la columna
"Calificación GPT".

Este ejemplo utiliza la API por lotes de OpenAI (Batch API).
'''

import pandas as pd
import os

# Clase para evaluador automático
from evalia.evaluators import Evaluator

# Para leer prompts desde cadenas de texto
from evalia.prompts import PromptFromString, RubricPromptBuilder

# Para configurar el modelo GPT que se va a usar
MODELO_GPT = 'gpt-5.5'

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

# Definimos una nueva clase, ya que vamos a crear un método nuevo
class Evaluador(Evaluator):
    def __init__(self, id):
        super().__init__(
            evaluator_id = id,
            student_responses = pd.DataFrame(respuestas_estudiantes),
            prompt = PromptFromString(PROMPT),
            prompt_builder = RubricPromptBuilder(),
            gpt_manager = MODELO_GPT,
            batch_api=True,
            query_batch_length=20
        )

    def postprocess_one_gpt_response(self, text):
        '''Extrae la calificación numérica de la respuesta de GPT.
        Lo que devuelve esta función es lo que irá
        a la columna "Calificación GPT".
        La respuesta de GPT es una lista JSON: [ <calificación>, <'justificación'> ]
'''
        try:
            score = text[0]
            return score
        except:
            return None

# create_or_resume() recupera el evaluador guardado con este id o, si no hay
# ninguno, crea uno nuevo con Evaluador(id).
# El estado se guarda en un archivo (solo si el manager lo necesita, como la
# Batch API), así que la ejecución se reanuda volviendo a ejecutar este mismo
# programa. 
#
# Si se desea volver a empezar desde cero, elegir una de estas dos vías:
# - en código, llamar a: Evaluator.discard_saved("ejemplo03-capitales")
# - a mano, borrar el archivo "ejemplo03-capitales.pkl" en el dir. de cachés
evaluador = Evaluador.create_or_resume("ejemplo03-capitales")
df_result = evaluador.run()

print("Resultados:")
print(df_result)
print(evaluador.get_stats())

EXCEL_OUTPUT = os.path.join(OUTPUT_DIR, "example03.xlsx")
df_result.to_excel(EXCEL_OUTPUT)

