'''
EJEMPLO 2. Evaluar capitales europeas, formato de salida JSON.

**NOTA: esta variante de la API se va a retirar próximamente.**

Es el mismo ejemplo 1, pero utiliza el formato de respuesta JSON.
Este formato es más flexible y robusto que el texto libre,
pero requiere que un estilo de prompt diferente:
- Hay que indicar a GPT que se le pasa una lista de respuestas.
- Cada respuesta tiene un número de índice, y este debe estar en la salida de GPT.
- Hay que especificar el formato como una lista JSON válida: [ índice, ..., ...]
'''

import pandas as pd
import os

# Clase para evaluador automático
from evalia.evaluators import Evaluator

# Para leer prompts desde cadenas de texto
from evalia.prompts import PromptFromString

# Para trabajar con respuestas en formato JSON
from evalia.gpt_responses import GPTResponseJSON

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
A continuación te pasaré una lista de respuestas de estudiantes. 
Cada respuesta tiene un número de índice y la lista de ciudades.
Tienes que calificar cada respuesta de la siguiente forma:
1 = hay al menos cinco nombres y todos son capitales europeas.
0 = cualquier otro caso.
No importan las faltas de ortografía, por ejemplo considera correctas "Berlin" y "Verlin".
Tu calificación debe venir en este formato: [ <número de respuesta>, <calificación>, "<justificación de la calificación>" ]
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
    evaluator_id = "capitales europeas 02",
    student_responses = pd.DataFrame(respuestas_estudiantes),
    prompt = PromptFromString(PROMPT),
    gpt_response_class=GPTResponseJSON,
    gpt_manager = MODELO_GPT,
    query_batch_length=20
)

df_result = evaluador.run()

print("Resultados:")
print(df_result)
print(evaluador.get_stats())

# Guarda el resultado en un Excel
EXCEL_FILE = os.path.join(OUTPUT_DIR, "example02.xlsx")
df_result.to_excel(EXCEL_FILE)