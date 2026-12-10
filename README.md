# EVALIA - módulo para evaluación automática mediante LLM

Módulo Python para asistir en evaluación por IA, apoyada en la API de OpenAI (GPT).

---
© Universidad de Las Palmas de Gran Canaria, 2023-2026.

## Licencia de uso

Este proyecto se publica bajo la __licencia MIT__. Consulta el archivo [LICENSE](LICENSE) para más detalles.

_El archivo LICENSE está redactado en inglés, que es el único texto legalmente vinculante._
_A modo informativo: esta licencia te permite usar, copiar, modificar y distribuir_
_este software libremente, siempre que incluyas el aviso de copyright original._

## Configuración

### Instalación

El módulo está preparado para instalarse con PIP. 

El archivo [pyproject.toml](pyproject.toml) indica las dependencias de este módulo.

### Variables de entorno

* `OPENAI_API_KEY`. Para poder utilizar la API de OpenAI.
* `EVALIA_CACHE_DIR` Ruta de los archivos temporales de la aplicación (archivos _pickle_, copias de las respuestas de GPT y archivos JSONL de la Batch API). Si se omite, se usa la ruta por defecto para los archivos de caché de "evalia".
* `EVALIA_LOG_DIR` Ruta de los archivos de registro (_logs_) de la aplicación. Si se omite, se usa la ruta por defecto del sistema operativo para los _logs_ de "evalia".
* `EVALIA_RUN_HIGH_COST_TESTS` (para el desarrollador). Si vale 1, habilita la ejecución de unidades de test de alto coste potencial (que consumen mucho tiempo o que interactúan mucho con el motor de IA).
* `EVALIA_TEST_MODEL` (para el desarrollador). Modelo de los tests que llaman a la API (por defecto, `gpt-5.5`).

## Ejemplo básico

Pueden verse varios ejemplos en la carpeta [examples](examples).
Este es el inicial, [example01.py](examples/example01.py), algo abreviado:

```python
import pandas as pd
from evalia.evaluators import Evaluator
from evalia.prompts import PromptFromString, RubricPromptBuilder

# El prompt explica cómo evaluar UNA respuesta y qué valores devolver
mi_prompt = '''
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

respuestas_estudiantes = pd.DataFrame({
    "respuesta": [
        "Madrid, París, Berlín, Roma, Lisboa",
        "Madriz, Paris, Verlin, Rroma, Lisbona",    # con faltas de ortografía
        "París, Londres",
        "esto es una respuesta inválida",
    ]
})

evaluador = Evaluator(
    evaluator_id="capitales europeas",
    student_responses=respuestas_estudiantes,
    responses_column="respuesta",
    prompt=PromptFromString(mi_prompt),
    prompt_builder=RubricPromptBuilder(),    # formato nuevo de prompt
    gpt_manager="gpt-4o-mini",
    query_batch_length=20,                   # respuestas por petición
)

df_result = evaluador.run()     # el DataFrame original, con tres columnas más
print(df_result)
print(evaluador.get_stats())    # tokens y tiempo consumidos
```

## Comentarios al ejemplo

### El _prompt_

El _prompt_ dice **cómo evaluar una respuesta** y **qué valores devolver**.
Evalia se encarga de generar lotes de respuestas para evaluar y aplicarle a
cada respuesta las indicaciones del _prompt_.

La salida desde GPT es una lista JSON que tiene como primer elemento el 
índice numérico de la respuesta (empezando en cero) y después, los valores
que se han indicado en el _prompt_: una puntuación numérica y una cadena
de texto con la justificación.

```
[0, 1, "Las cinco ciudades son capitales europeas."]
[1, 1, "Hay faltas de ortografía, pero son cinco capitales."]
[2, 0, "Solo hay dos capitales."]
```

Algunos consejos:

- Termina con la lista de valores y escribe cuántos son: «Estos son los tres valores que debes devolver: …».
- Si un valor es una lista (p. ej. las palabras con errores), dilo: «Lista de …».
- Si pones ejemplos de valores, escríbelos como JSON: comillas dobles (`["está", "que"]`),
  nunca comillas simples ni paréntesis. El modelo tiende a imitar los ejemplos.
- Usa `gpt-4o` o un modelo más reciente. El ejemplo usa `gpt-4o-mini`, barato y antiguo, precisamente para ilustrar que corrige erróneamente alguna de las respuestas.

### El resultado

`run()` devuelve el DataFrame de entrada con tres columnas más:

| Columna | Contenido |
|---|---|
| `evaluación IA` | los valores, sin el índice: `[1, "Las cinco ciudades son…"]` |
| `respuesta completa IA` | la línea tal como la escribió el modelo |
| `estado IA` | si la línea se pudo leer bien |

Antes de usar las notas, conviene mirar `estado IA`:

- `ok`.
- `línea reparada`: la línea traía caracteres de más al final o le faltaba algún `]`, y Evalia la
  ha arreglado. La original queda en `respuesta completa IA`.
- `línea no válida`: no es una lista JSON y no se pudo reparar.
- `falta`: el modelo no devolvió esa respuesta, o la petición falló.
- `respuesta cortada`: el modelo se quedó sin tokens antes de llegar a ella.
- `índice duplicado`: hay dos líneas con el mismo índice (se queda la primera).
- `nº de valores distinto`: la línea tiene más o menos valores que la mayoría.

### Tratar los valores: `postprocess_one_gpt_response()`

Para quedarse con una nota numérica, o calcularla a partir de los valores, se redefine
`postprocess_one_gpt_response(values)` en una subclase de `Evaluator`: recibe la lista de valores
de cada respuesta, y lo que devuelva va a `evaluación IA`.
Hay ejemplos en [example03.py](examples/example03.py) y [example12.py](examples/example12.py).

### Agrupar las peticiones en lotes (`query_batch_length`)

Con `query_batch_length=20`, las respuestas se envían al modelo en grupos de 20.
Así se ahorran muchos _tokens_, porque todo el lote comparte el mismo _prompt_. El tamaño del lote no cambia
el DataFrame del resultado.

_NOTA:_ el tamaño del lote puede influir en las calificaciones, ya que el modelo ve todas las respuestas del lote y eso le ayuda a calibrar. Este efecto se observa sobre todo en rúbricas de evaluación ambiguas o poco objetivas. 

Además, si el lote es exageradamente grande, se puede alcanzar el límite del contexto, o se pueden notar defectos en la evaluación.

En tu uso diario de Evalia, tendrás que jugar con el tamaño del lote para obtener la mejor combinación de precisión y coste. En nuestra experiencia, un tamaño entre 20 y 40 funciona bien para textos cortos (100-200 palabras).

### El formato clásico

Sin `prompt_builder`, Evalia funciona como en versiones anteriores: el _prompt_ tiene que explicar
que cada respuesta lleva un índice y en qué formato hay que contestar, y la lectura la hace una
clase `GPTResponse` (parámetro `gpt_response_class`). Los programas escritos así siguen
funcionando, y ahora también tienen la columna `estado IA`.
Ver [example02.py](examples/example02.py). Este formato se mantiene por
compatibilidad con versiones antiguas y se retirará próximamente.

Al pasar un _prompt_ del formato clásico al nuevo, o al cambiar el tamaño del lote, compara las
notas con las de una muestra corregida por personas: en las escalas pueden moverse unas décimas, y
quizá haya que ajustar los umbrales.


## Código fuente: Ficheros principales

- __[evaluators.py](src/evalia/evaluators.py)__. Clases para implementar la evaluación de los ítems. Todas las evaluaciones implementan la interfaz de la clase abstracta `AbstractEvaluator`. La clase base concreta `Evaluator` contiene una implementación totalmente funcional de todas las operaciones.
- __[gpt_manager/gpt_manager.py](src/evalia/gpt_manager/gpt_manager.py)__. Clase abstracta `GPTManager`. 
Una interfaz sencilla con la API de OpenAI, adaptada a nuestro sistema. 
Implementa contención automática del tráfico con OpenAI,
para evitar superar los límites de tokens por minuto y de peticiones por minuto.
- __[gpt_responses.py](src/evalia/gpt_responses.py)__. Lectura de las respuestas del modelo. `RubricResponseReader` lee el formato nuevo (y repara las líneas que se pueden arreglar); `GPTResponseOneLine`, `GPTResponseMultiLine` y `GPTResponseJSON`, el formato clásico.
- __[prompts.py](src/evalia/prompts.py)__. De dónde sale el _prompt_ (`PromptFromString`, `PromptFromTextFile`…) y cómo se arma cada petición: `RubricPromptBuilder` para el formato nuevo, `ClassicPromptBuilder` para el clásico.

## Arquitectura del software

En el documento [class_architecture.md](class_architecture.md) se describe el diseño de clases Python de esta biblioteca _(documento pendiente de revisión)_.


## Ficheros que genera la ejecución de EVALIA

Cuando se ejecuta Evalia o un programa de prueba, esta biblioteca puede generar estos ficheros:

- __Ficheros pickle__ Se usan para persistir los objetos cuando se ejecutan tareas 
en modo lote (_batch_). Se almacenan en el directorio definido en la variable de entorno
__EVALIA_CACHE_DIR__ o, en su defecto, en la ruta de cachés de la aplicación "evalia", 
según el estándar de la máquina donde se ejecuta el módulo.
- __Copias de las respuestas de GPT__ (`<evaluator_id>_gpt_responses.json`). Cada evaluador guarda
las respuestas que recibe de GPT, salvo que se cree con `autosave_gpt_responses=False`; en ese caso
se pueden guardar a mano con `save_gpt_responses()`. Sirven para diagnosticar problemas o para
volver a procesar las respuestas con `rerun_gpt_responses()` sin invocar de nuevo a GPT. Se guardan en el mismo directorio que los ficheros pickle, pero son
independientes de ellos: `Evaluator.discard_saved(id)` no las borra; para eso está
`Evaluator.delete_gpt_responses(id)`.
- __Ficheros JSONL__ (`<evaluator_id>.jsonl`). Peticiones de una tarea de la Batch API. Son
temporales: se borran en cuanto se suben a OpenAI. También se guardan en el directorio de caché.
- __app.log__ Archivo de registro (_log_) de actividad de la aplicación. 
Se guarda en el directorio definido en la variable de entorno __EVALIA_LOG_DIR__ o, en su defecto, en la ruta de _logs_ de la aplicación "evalia", según el estándar
de la máquina en la que se ejecuta el módulo (ej. C:\App Data\evalia\logs).

