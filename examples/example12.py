'''
EJEMPLO 1-2: Evaluación de oraciones compuestas
Versión con tratamiento posterior de las respuestas de GPT
'''

# añadir la ruta actual para poder importar los módulos
import pandas as pd
import os

# Evaluador automático
from evalia.evaluators import Evaluator

# Para leer prompts desde ficheros de texto
from evalia.prompts import PromptFromTextFile, RubricPromptBuilder

# Para configurar el modelo GPT que se va a usar
MODELO_GPT = 'gpt-5.5'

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

class EvaluadorOracionesCompuestas(Evaluator):

    # constructor que pasa todos los argumentos a la clase base
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)

    # GPT devuelve por cada respuesta unas listas con verbos y conectores.
    # El método postprocess_one_gpt_response() extrae una calificación
    # numérica a partir de esa respuesta estructurada.
    def postprocess_one_gpt_response(self,text):
        """
        Calcula si una respuesta de GPT está OK o no:
        - al menos 2 verbos
        - al menos 1 conector
        Ejemplos:
        [ ['piensa', 'está'], ['que']] --> ok, devuelve un 1
        [ ['estaba'], []] --> no ok, devuelve un 0
        """
        try:
            if isinstance(text, list) and len(text) >= 2:
                nverbos = len(text[0])
                nconectores = len(text[1])
                return int(nverbos>=2 and nconectores>=1)
            else:
                return 0
        except:
            return None
        

evaluador = EvaluadorOracionesCompuestas(
    evaluator_id = "oraciones_compuestas_12",
    student_responses = pd.DataFrame(respuestas_estudiantes),
    prompt = PromptFromTextFile(PROMPT_FILE),
    prompt_builder = RubricPromptBuilder(),
    gpt_manager = MODELO_GPT,
    query_batch_length=20
)

df_result = evaluador.run()

print(evaluador.get_stats())

# Guarda el resultado en un Excel
EXCEL_FILE = os.path.join(OUTPUT_DIR, "oraciones_compuestas.xlsx")
df_result.to_excel(EXCEL_FILE)
