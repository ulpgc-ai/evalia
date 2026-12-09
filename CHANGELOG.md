# Changelog
Todas las modificaciones importantes de este proyecto quedan documentadas en este archivo.

El formato está basado en [Keep a Changelog](https://keepachangelog.com/) y sigue [Semantic Versioning](https://semver.org/).

---
## [0.6.0] - 2026-12-09

Formato nuevo de _prompt_: el _prompt_ describe cómo evaluar UNA respuesta y qué valores devolver;
Evalia se encarga del resto. Ver el README.

### Añadido
- `Evaluator(..., prompt_builder=RubricPromptBuilder())`: activa el formato nuevo. Evalia añade un
  _prompt_ de sistema con el protocolo y pide una lista JSON por respuesta, con el índice delante.
- Lectura del formato nuevo (`RubricResponseReader`). Repara las líneas con caracteres de más al
  final o con algún `]` de menos, y detecta respuestas que faltan, cortadas, con índice duplicado o
  con un número de valores distinto.
- Columna `estado IA` en el resultado, en todos los modos.
- `PromptBuilder` (`ClassicPromptBuilder`, `CoTPromptBuilder`, `MessagesPromptBuilder`): separan cómo
  se arma cada petición de dónde sale el texto del _prompt_ (`PromptSource`).
- Test de extremo a extremo con el ejemplo de las capitales. Llama a la API: solo se ejecuta con
  `EVALIA_RUN_HIGH_COST_TESTS=1`. `EVALIA_TEST_MODEL` elige el modelo (por defecto, `gpt-5.5`).

### Cambiado
- El resultado tiene una columna más (`estado IA`). Los programas que comprueben el número de
  columnas deben tenerlo en cuenta.
- El simulador (`mock`) devuelve una línea `[índice, 0, "mock"]` por respuesta.
- Los ejemplos 01, 03, 11 y 12 usan el formato nuevo. El 02 sigue con el clásico.

### Obsoleto
- `gpt_input_text()`, `build_prompt_preamble()` y `PromptSource.get_prompt()`. Se pueden seguir
  llamando (con un aviso), pero Evalia ya no los usa: redefinirlos en una subclase no tiene efecto.
  Para cambiar cómo se envía cada respuesta, `preprocess_one_answer()` o un `PromptBuilder`.
- El formato clásico (`gpt_response_class` y las clases `GPTResponse`) se retirará más adelante.

### Arreglado
- Batch API: las respuestas se ordenan por `custom_id`, y una petición fallida deja sus respuestas
  como `falta` en lugar de descolocar las demás. `save_gpt_responses()` y `rerun_gpt_responses()`
  admiten esas peticiones fallidas.


## [0.5.1] - 2026-12-06

### Arreglado
- `process_gpt_responses()` (y por tanto `run()`) fallaba con `TypeError` en pandas 3 si el
  DataFrame de entrada ya traía las columnas "evaluación IA" o "respuesta completa IA" con un
  tipo incompatible (p. ej. al reevaluar la salida de una evaluación anterior). Ahora esas
  columnas se sustituyen enteras.


## [0.5.0] - 2026-10-07

Mejora del tratamiento del archivo con las respuestas de GPT.

### Añadido
- `Evaluator(..., autosave_gpt_responses=True)`: permite desactivar la copia automática de las
  respuestas de GPT (`<evaluator_id>_gpt_responses.json`, junto a los pickles).
- `save_gpt_responses(filename=None)`: guarda la copia a mano, en la ruta por defecto o en otra.
- `Evaluator.delete_gpt_responses(evaluator_id)`: borra la copia.
- La vida de estos ficheros es independiente de los pickles. `discard_saved()` no borra las respuestas de GPT guardadas.

### Cambiado
- El JSONL temporal de la Batch API se crea en el directorio de caché, no en el de trabajo como hasta ahora.
- Si falla el guardado automático, se avisa en el log. Antes el error se ignoraba.

### Arreglado
- `rerun_gpt_responses()` fallaba con `AttributeError` al leer el JSON guardado.


## [0.4.0] - 2026-09-28
### Añadido
- `Evaluator.create_or_resume(evaluator_id, factory=None)`: 
  Recupera el evaluador guardado previamente con ese id (archivo pickle).
  Si no hay ninguno guardado, crea uno nuevo con `factory(evaluator_id)`. 
  Si se omite _factory_ se usa el constructor de la propia clase, que debe soportar
  construirse solo con un parámetro "id". 
  Si se reanuda desde pickle no se ejecutan ni el constructor ni la _factory_, y se avisa por consola.
- `Evaluator.discard_saved(evaluator_id)`: borra el evaluador guardado (el archivo pickle).
- Atributo de clase `GPTManager.requires_persistence` (verdadero en `GPTBatchManager`): indica si el
  evaluador debe persistir para poder reanudar la tarea más tarde.

### Cambiado
- El evaluador solo se guarda en disco si su manager lo necesita (Batch API). Antes se guardaba siempre,
  también en modo síncrono: un programa con `@Evaluator.persistent` que se volvía a ejecutar recuperaba
  las respuestas ya obtenidas. Ahora, en modo síncrono, la persistencia no tiene ningún efecto.
- Errores claros al crear o reanudar un evaluador guardado: si es de otra clase (p. ej. dos evaluaciones
  con el mismo id), si el evaluador creado tiene otro id o si el fichero guardado no se puede leer.

### Obsoleto
- `@Evaluator.persistent`: usar `Evaluator.create_or_resume(id, factory)`. Sigue funcionando, con un
  aviso `DeprecationWarning` y las mismas comprobaciones que `create_or_resume()`.


## [0.3.0] - 2026-09-28
### Añadido
- `GPTSmartManager` (modo síncrono) funciona con cualquier modelo de OpenAI, incluidos gpt-5.x y gpt-6.
  Antes solo admitía los modelos de una tabla interna de límites: gpt-3.5-turbo, gpt-4, gpt-4-turbo,
  gpt-4o y gpt-4o-mini.
- `accepts_temperature(model)` en `evalia.gpt_manager.gpt_manager`: indica si un modelo admite una
  temperatura distinta de la de por defecto.

### Cambiado
- Los límites RPM y TPM de la cuenta se descubren automáticamente al crear un `GPTSmartManager`, con una
  petición mínima al modelo (cabeceras `x-ratelimit-*`). Por tanto, crear el manager requiere red y una
  clave válida, desde el mismo instante de la construcción del objeto.
- La temperatura solo se envía a los modelos que la admiten (gpt-3.5, gpt-4.x y gpt-5.1). Los modelos de
  razonamiento (gpt-5, gpt-5.5, gpt-6…) usan su valor por defecto (1), porque la API rechaza cualquier
  otro. Es una solución provisional, en espera de un cambio en la API de temperatura.

### Eliminado
- La variable de entorno `OPENAI_TIER` ya no es necesaria. Si está definida, se ignora.

### Corregido
- Estimación de tokens: gpt-4o, gpt-4.1 y gpt-4.5 usaban el tokenizador `cl100k_base` en lugar de
  `o200k_base`. Los modelos que `tiktoken` no conoce (p. ej. gpt-6) usan ahora `o200k_base` en lugar
  de provocar un error.
- `GPTSmartManager.query()` aborta si se produce un error no recuperable mediante reintentos.
  Las versiones anteriores reintentaban en todas las situaciones, por ejemplo si había un error de 
  autenticación. Ahora solo se reintenta ante estos problemas: APITimeoutError, APIConnectionError, RateLimitError.

## [0.2.0] - 2025-03-31
### Añadido
- Se parametrizan los directorios de salida de la aplicación, mediante variables de entorno y, por defecto, mediante los directorios del sistema (módulo platformdirs).

## [0.1.0] - 2025-03-13
### Añadido
- Primera versión funcional subida a GitHub.

