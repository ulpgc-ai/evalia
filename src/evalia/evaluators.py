"""
class AbstractEvaluator
-----------------------
Abstract evaluation of an item.

Abstract methods:

- read_sample_answers(): read a sample of student answers (a DataFrame).
- build_gpt_queries(): turn the sample into the list of queries for the model.
- send_gpt_queries(), receive_gpt_responses_new(): send the queries and receive the replies.
- receive_gpt_responses(): (legacy) send the queries and wait for the replies.
- process_gpt_responses(): turn the replies into a DataFrame with the results.
- get_stats(): statistics of the interaction with the model.

The template method run() orchestrates these steps and returns the DataFrame.

class Evaluator
---------------
Concrete evaluator for most items. It combines:

- a PromptSource (where the prompt text comes from),
- a PromptBuilder (how the text and each batch of answers are wrapped into a
  query, and which ResponseReader reads the replies). By default, the source's
  default builder (classic mode).

Two extension points, which do nothing by default:

- preprocess_one_answer(text): transform each answer before it is sent.
- postprocess_one_gpt_response(values): transform the values read for each
  answer before they go to the result DataFrame.
"""

from abc import ABC, abstractmethod
from typing import Callable, Iterator, Type, TypeVar
import inspect
import time
import pandas as pd
import os
import re
import json
import pickle
import warnings
from openai.types.chat.chat_completion import ChatCompletion

from evalia.logs import get_logger
from evalia.prompts import PromptSource, PromptBuilder, ClassicPromptBuilder
from evalia.gpt_manager import GPTManager, GPTTask, gpt_factory
from evalia.gpt_responses import GPTResponse, GPTResponseOneLine, ClassicResponseReader
from evalia.config import cache_dir

DEFAULT_TEMPERATURE = 0.0

# Columnas que añade el evaluador automático al DataFrame de respuestas
COLNAME_AI_GRADES = "evaluación IA"
COLNAME_AI_FULL_EVALUATIONS = "respuesta completa IA"
COLNAME_AI_STATUS = "estado IA"

# Tiempo de espera para recibir respuesta de GPT (segundos)
GPT_TIMEOUT = 0

# Tiempo de espera para reintentar obtener respuesta de GPT (segundos)
GPT_RETRY = 1

# Tipo de la clase concreta (Evaluator o subclase) en create_or_resume()
EvaluatorT = TypeVar("EvaluatorT", bound="Evaluator")


class AbstractEvaluator(ABC):
    '''
    Clase abstracta para la evaluación de un ítem
    '''
   
    def __init__(self):
      self.temperature = DEFAULT_TEMPERATURE
   
    @abstractmethod
    def read_sample_answers(self):
        '''return a DataFrame with a sample of student answers'''
        pass

    @abstractmethod
    def build_gpt_queries(self):
        '''
        Transform the sample answers into a list of requests to be sent to GPT.
        Return the GPT-enabled list.
        '''
        pass

    @abstractmethod
    def send_gpt_queries(self):
        '''send the queries to GPT'''
        pass

    # TODO: rename this method as receive_gpt_responses()
    @abstractmethod
    def receive_gpt_responses_new(self):
        '''receive responses from GPT. Return a list of responses.'''
        pass

    # TODO: rename this method as dialog_with_gpt()
    @abstractmethod
    def receive_gpt_responses(self):
        '''(LEGACY) return a list of GPT responses'''

    @abstractmethod
    def get_stats(self):
        '''return a dict with statistics'''
        pass

    @abstractmethod
    def process_gpt_responses(self) -> pd.DataFrame:
        '''
        Post-process the gpt response after it is received.
        Return a DataFrame with added columns with the gpt
        responses for each student answer.
        '''
        pass

    def run(self) -> pd.DataFrame:
        '''template method that runs the whole evaluation process'''
        self.build_gpt_queries()
        self.send_gpt_queries()
        self.receive_gpt_responses_new()
        df_result = self.process_gpt_responses()
        return df_result 


# Logging
logger = get_logger(__name__)

# --- clase base para casi cualquier ítem

class Evaluator(AbstractEvaluator):
    '''Base class for most items'''

    def __init__ (self, 
                  evaluator_id='',
                  student_responses: pd.DataFrame | None = None,
                  responses_column: int | str = 0,
                  prompt: PromptSource | None = None,
                  sample_selector = None,
                  gpt_manager: str | GPTManager | None = None,
                  model: str | None = None,
                  batch_api: bool = False,
                  query_batch_length=20,
                  gpt_response_class: Type[GPTResponse] | None = None,
                  autosave_gpt_responses: bool = True,
                  prompt_builder: PromptBuilder | None = None,
                  ):
        '''
        Args:

        - evaluator_id: identifier of the evaluator, normally a string. It also
          names the files where the evaluator and the replies are saved.
        - student_responses: a DataFrame with at least one column of student answers.
        - responses_column: column of the answers in the DataFrame, by position (int)
          or by name (str). By default, the first column.
        - prompt: the PromptSource with the prompt text.
        - sample_selector: which answers are evaluated: a slice (e.g. slice(0, 15)),
          a list of indices (e.g. [1, 7, 99]), an integer N for a random sample of N
          answers, or a callable (e.g. a lambda). None: all the answers.
        - gpt_manager: an already initialised GPTManager, or a model name
          (alternative to model).
        - model: the model to use, e.g. 'gpt-4o' (alternative to gpt_manager).
        - batch_api: if True, use OpenAI's Batch API.
        - query_batch_length: number of answers sent in each query (1 or more).
        - gpt_response_class: classic mode only: the GPTResponse class that reads
          the replies. None means GPTResponseOneLine. Ignored (with a warning) if
          prompt_builder brings its own reader.
        - autosave_gpt_responses: if True (default), a copy of the replies is saved
          as JSON in EVALIA_CACHE_DIR when they arrive, to diagnose problems or to
          process them again with rerun_gpt_responses() without calling the model.
        - prompt_builder: how the prompt text and each batch of answers are
          wrapped into a query (e.g. RubricPromptBuilder() for the new prompt
          format). None: the prompt source's default builder (classic mode).
        '''
        super().__init__()

        if query_batch_length < 1:
            raise ValueError(
                f"query_batch_length debe ser 1 o más (se recibió {query_batch_length})")
        if gpt_response_class is not None and prompt_builder is not None \
                and prompt_builder.response_reader() is not None:
            warnings.warn(
                "gpt_response_class is ignored: the prompt builder provides its own reader",
                stacklevel=2)
        if type(self).gpt_input_text is not Evaluator.gpt_input_text:
            warnings.warn(
                f"{type(self).__name__} overrides gpt_input_text(), which is no longer "
                "used; override preprocess_one_answer() or provide a PromptBuilder",
                DeprecationWarning, stacklevel=2)

        # Set GPT manager
        self._gpt_manager = None
        self._model = None
        self._batch_api = batch_api
        if gpt_manager is not None and model is not None:
            raise ValueError(
            "No se pueden especificar al mismo tiempo gpt_manager y model."
            )
        if model is not None:
            self.gpt_manager = model
        elif gpt_manager is not None:
            self.gpt_manager = gpt_manager
        else:
            self._gpt_manager = None
        
        # Set other attributes
        self.evaluator_id = evaluator_id
        self.student_responses = student_responses
        self.responses_column = responses_column
        self.prompt = prompt
        self.prompt_builder = prompt_builder
        self.sample_selector = sample_selector
        self.query_batch_length = query_batch_length
        self.gpt_response_class = gpt_response_class or GPTResponseOneLine
        self.autosave_gpt_responses = autosave_gpt_responses

        # Reset execution state variables
        self.reset()

        logger.info(f'"{self.evaluator_id}" created')

    # --- getters and setters for the GPTManager attributes

    def _change_gpt_manager(self):
        if self._model is not None:
            self._gpt_manager = gpt_factory.get_manager(
                model=self._model, batch_api=self._batch_api
                )
        else:
            self._gpt_manager = None

    @property
    def gpt_manager(self) -> GPTManager:
        return self._gpt_manager
    
    @gpt_manager.setter
    def gpt_manager(self,gpt_manager):
        if isinstance(gpt_manager,str):
            self._model = gpt_manager
            self._change_gpt_manager()
        else:
            manager:GPTManager = gpt_manager
            self._gpt_manager = manager
            self._model = manager.model
            self._batch_api = manager.batch_api

    @property
    def model(self) -> str:
        return self._model
    
    @model.setter
    def model(self,model:str):
        try:
            old_model = self._model
        except:
            old_model = None
        if model != old_model:
            self._model = model
            self._change_gpt_manager()
            
    @property
    def batch_api(self) -> bool:
        return self._batch_api
    
    @batch_api.setter
    def batch_api(self,batch_api:bool):
        try:
            old_batch_api = self._batch_api
        except:
            old_batch_api = None
        if batch_api != old_batch_api:
            self._batch_api = batch_api
            self._change_gpt_manager()

    # --- end of getters and setters

    def reset(self):
        self.sample_answers = None
        self.queries = None
        self.task: GPTTask = None
        self.gpt_responses = None
        self.stats = None
        self.result = None

    # Load a serialized evaluator from a pickle file
    # so you can continue the evaluation process.
    # The object was serialized after executing send_gpt_queries()

    @classmethod
    def pickle_filename(cls, evaluator_id):
        return os.path.join(cache_dir(), evaluator_id + ".pkl")
    
    @classmethod
    def load_from_file(cls, evaluator_id) -> AbstractEvaluator:
        '''Load a serialized evaluator from a pickle file'''
        filename = cls.pickle_filename(evaluator_id)
        # if filename exists, load the evaluator from the pickle
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                evaluator = pickle.load(f)
            logger.debug(f'"{evaluator_id}" loaded from file "{filename}"')
        else:
            evaluator = None
        return evaluator
    
    # Internal function called in send_gpt_queries()
    def _persist_evaluator(self):
        filename = self.pickle_filename(self.evaluator_id)
        with open(filename,"wb") as f:
            pickle.dump(self,f)
        logger.debug(f'"{self.evaluator_id}" saved to file "{filename}"')
        

    # Redefine serialization. GPTSmartManager cannot be serialized
    # because it uses TikToken (a non-serializable module).
    def __getstate__(self):
        gpt_manager = self._gpt_manager
        self._gpt_manager = gpt_manager.model
        self.model = gpt_manager.model
        self.batch_api = gpt_manager.batch_api
        state = self.__dict__.copy()
        self._gpt_manager = gpt_manager
        return state
    
    def __setstate__(self,state):
        # Evaluadores guardados con versiones anteriores a autosave_gpt_responses
        state.setdefault('autosave_gpt_responses', True)
        # Evaluators saved before prompt builders existed (classic mode)
        state.setdefault('prompt_builder', None)
        self.__dict__.update(state)
        self.gpt_manager = state['_gpt_manager']
        self.model = self.gpt_manager.model

    # CONSTRUCTOR DE OBJETO PERSISTENTE: 
    # recupera el evaluador guardado en disco o, si no hay ninguno, crea uno nuevo. 
    @classmethod
    def create_or_resume(
        cls: type[EvaluatorT],
        evaluator_id: str,
        factory: Callable[[str], EvaluatorT] | None = None
    ) -> EvaluatorT:
        '''Recupera el evaluador guardado con este evaluator_id o, si no hay
        ninguno, crea uno nuevo llamando a factory(evaluator_id).

        Args:

        - evaluator_id: identificador del evaluador. También da nombre al
          fichero donde se guarda, así que debe ser único para cada evaluación.
        - factory: recibe el id y devuelve un evaluador nuevo (una función,
          una lambda, un functools.partial o una clase). Solo se llama si no
          hay nada guardado. Si se omite, se usa la propia clase, que en ese
          caso debe tener un constructor propio al que le baste con el id.

        Al reanudar se recupera el ESTADO guardado (prompt, respuestas, modelo,
        tarea en curso...), pero los MÉTODOS son los del código actual: un
        cambio en postprocess_one_gpt_response() se aplica, pero un cambio en
        el prompt o en los datos no. Para empezar de cero, discard_saved().

        El evaluador solo se guarda si su manager lo necesita (p. ej. la
        Batch API). Con un manager síncrono no se guarda nada.

        Ejemplos:

            evaluador = Evaluador.create_or_resume("capitales")

            evaluador = Evaluator.create_or_resume(
                "capitales",
                lambda id: Evaluator(id, prompt=..., student_responses=...))
        '''
        filename = cls.pickle_filename(evaluator_id)
        try:
            loaded = cls.load_from_file(evaluator_id)
        except Exception as e:
            raise RuntimeError(
                f'No se pudo recuperar "{evaluator_id}" de "{filename}": {e!r}. '
                f'Si ya no lo necesitas: Evaluator.discard_saved("{evaluator_id}")'
                ) from e
        if loaded is not None:
            if not isinstance(loaded, cls):
                raise TypeError(
                    f'"{evaluator_id}" está guardado como {type(loaded).__name__}, '
                    f'no como {cls.__name__}. '
                    f'¿Dos evaluadores distintos usan el mismo id?'
                    )
            print(f'"{evaluator_id}": reanudado desde "{filename}"')
            return loaded

        if factory is not None:
            evaluator = factory(evaluator_id)
        else:
            cls._check_id_only_constructor()
            evaluator = cls(evaluator_id)
        if not isinstance(evaluator, cls):
            raise TypeError(
                f'La factory devolvió un {type(evaluator).__name__}, '
                f'no un {cls.__name__}'
                )
        if evaluator.evaluator_id != evaluator_id:
            raise ValueError(
                f'El evaluador creado tiene evaluator_id="{evaluator.evaluator_id}" '
                f'en lugar de "{evaluator_id}": no se podría reanudar'
                )
        return evaluator

    @classmethod
    def _check_id_only_constructor(cls):
        '''Comprueba que la clase tiene constructor propio y le basta con el id.'''
        if cls.__init__ is not Evaluator.__init__:
            try:
                inspect.signature(cls).bind("id")
                return
            except TypeError:
                pass
        raise TypeError(
            f'{cls.__name__} necesita algo más que el id para crearse. '
            f'Pasa una factory: '
            f'{cls.__name__}.create_or_resume(id, lambda id: {cls.__name__}(id, ...))'
            )

    @classmethod
    def discard_saved(cls, evaluator_id: str) -> bool:
        '''Borra el evaluador guardado con este id, para que la próxima vez
        create_or_resume() cree uno nuevo. Devuelve True si había uno.

        No cancela su tarea si sigue en curso en el proveedor (p. ej. un
        batch de OpenAI): seguiría ejecutándose y facturándose.'''
        filename = cls.pickle_filename(evaluator_id)
        if os.path.exists(filename):
            os.remove(filename)
            logger.debug(f'"{evaluator_id}" discarded: file "{filename}" removed')
            return True
        return False

    # DECORADOR OBSOLETO: se mantiene para no romper los programas que lo
    # usan. La función decorada, func(id) -> evaluador, es una factory.
    @classmethod
    def persistent(cls, func):
        '''Obsoleto: usa create_or_resume(id, factory).'''
        warnings.warn(
            "Evaluator.persistent está obsoleto: usa Evaluator.create_or_resume(id, factory)",
            DeprecationWarning, stacklevel=2)
        return lambda item_id: Evaluator.create_or_resume(item_id, func)

    ### --- end of persistence section

    # --- copia de las respuestas de GPT
    # Independiente de la persistencia: discard_saved() no borra la copia
    # y delete_gpt_responses() no borra el evaluador guardado.

    @classmethod
    def gpt_responses_filename(cls, evaluator_id):
        '''Fichero con la copia de las respuestas de GPT, en el directorio de caché.'''
        return os.path.join(cache_dir(), evaluator_id + "_gpt_responses.json")

    def save_gpt_responses(self, filename=None):
        '''Guarda una copia de las respuestas de GPT en un JSON. Por defecto,
        en gpt_responses_filename(evaluator_id), que es donde se guardan
        automáticamente si autosave_gpt_responses es True.

        Se puede volver a procesar con rerun_gpt_responses(), sin invocar
        de nuevo a GPT.'''
        if self.gpt_responses is None:
            raise ValueError(
                f'"{self.evaluator_id}": todavía no hay respuestas de GPT que guardar'
                )
        if filename is None:
            filename = self.gpt_responses_filename(self.evaluator_id)
        # A failed request (None) is saved as null
        dictlist = [ None if x is None else x.model_dump() for x in self.gpt_responses ]
        with open(filename,"w") as f:
            json.dump(dictlist,f,indent=2)
        logger.debug(f'"{self.evaluator_id}" GPT responses saved to file "{filename}"')

    # Internal function called when GPT responses are received.
    # Solo se llama cuando ya han llegado TODAS las respuestas: si la petición
    # falla a medias, no se guarda nada (todo o nada). Si no se puede guardar,
    # solo se avisa en el log, para no interrumpir una evaluación ya pagada.
    def _autosave_gpt_responses(self):
        if not self.autosave_gpt_responses:
            return
        try:
            self.save_gpt_responses()
        except Exception as e:
            logger.warning(f'"{self.evaluator_id}" GPT responses not saved: {e!r}')

    @classmethod
    def delete_gpt_responses(cls, evaluator_id: str) -> bool:
        '''Borra la copia de las respuestas de GPT guardada con este id.
        Devuelve True si había una.

        No borra el evaluador guardado: para eso, discard_saved().'''
        filename = cls.gpt_responses_filename(evaluator_id)
        if os.path.exists(filename):
            os.remove(filename)
            logger.debug(f'"{evaluator_id}" GPT responses deleted: file "{filename}" removed')
            return True
        return False

    # --- end of GPT responses section

    def build_prompt_preamble(self):
        '''Deprecated: queries are now built by the PromptBuilder.
        Kept only for scripts that call it directly; the evaluator no longer uses it.'''
        warnings.warn(
            "Evaluator.build_prompt_preamble() is deprecated; "
            "queries are built by the PromptBuilder",
            DeprecationWarning, stacklevel=2)
        assert self.prompt is not None
        # Same as self.prompt.get_prompt(), without a second warning
        return self.prompt.default_builder().build_preamble(self.prompt.get_text())

    def _resolved_builder(self) -> PromptBuilder:
        '''The prompt builder in use: the given one or the source's default.
        Without either (e.g. rerun_gpt_responses() on an evaluator with no
        prompt), the classic builder, which reads the replies as before.'''
        if self.prompt_builder is not None:
            return self.prompt_builder
        if self.prompt is not None:
            return self.prompt.default_builder()
        return ClassicPromptBuilder()

    def read_sample_answers(self):
        '''Lee una muestra de respuestas de los estudiantes'''
        assert self.student_responses is not None
        if self.sample_answers is None:
            if self.sample_selector is None:
                self.sample_answers = self.student_responses
            elif isinstance(self.sample_selector,int):
                self.sample_answers = self.student_responses.sample(n=self.sample_selector,random_state=42)
            elif isinstance(self.sample_selector,slice):
                self.sample_answers = self.student_responses[self.sample_selector]
            elif isinstance(self.sample_selector,list):
                intersection = self.student_responses.index.intersection(self.sample_selector)
                self.sample_answers = self.student_responses.iloc[intersection]
            elif callable(self.sample_selector):
                self.sample_answers = self.sample_selector(self.student_responses)
            else:
                raise TypeError("Tipo de selector no soportado.")
        return self.sample_answers
    
    def preprocess_one_answer(self,text):
        '''(override this method as needed)
        transform one student answer from the dataframe
        representation into a text to be delivered to GPT
        '''
        return text

    def gpt_input_text(self, index, student_answer):
        '''Deprecated: answers are now formatted by the PromptBuilder.
        Kept only for scripts that call it directly; the evaluator no longer uses it.'''
        warnings.warn(
            "Evaluator.gpt_input_text() is deprecated; "
            "answers are formatted by the PromptBuilder",
            DeprecationWarning, stacklevel=2)
        processed_answer = self.preprocess_one_answer(student_answer)
        return ClassicPromptBuilder().encode_answer(index, processed_answer)

    def _iter_batches(self) -> Iterator[list[tuple[int, object]]]:
        '''Yield the sample answers in batches of query_batch_length
        consecutive (index, raw answer) pairs. The last batch may be shorter.'''
        answers = self.read_sample_answers()
        if isinstance(self.responses_column, int):
            column = answers.iloc[:, self.responses_column]
        elif isinstance(self.responses_column, str):
            column = answers.loc[:, self.responses_column]
        else:
            raise TypeError("Tipo de columna de respuestas no soportado.")
        pairs = list(column.items())
        for start in range(0, len(pairs), self.query_batch_length):
            yield pairs[start:start + self.query_batch_length]

    def _batch_indices(self) -> list[list[int]]:
        '''Indices of each batch, in query order. Derived from the sample and
        query_batch_length, so they are also available in rerun_gpt_responses().'''
        return [[i for i, _ in batch] for batch in self._iter_batches()]

    def build_gpt_queries(self):
        '''One query per batch of answers, built by the prompt builder.'''
        if self.queries is not None:
            return self.queries
        if self.prompt is None:
            raise ValueError(f'"{self.evaluator_id}": no hay prompt')
        builder = self._resolved_builder()
        text = self.prompt.get_text()
        self.queries = []
        for batch in self._iter_batches():
            prepared = [(i, self.preprocess_one_answer(a)) for i, a in batch]
            self.queries.append(builder.build_query(text, prepared))
        return self.queries

    def send_gpt_queries(self):
        if self.task is None:
            self.build_gpt_queries()
            self.task = self.gpt_manager.start_task(
                self.evaluator_id,
                self.queries,
                self.temperature)
            # Solo persiste si el manager lo necesita (p. ej. Batch API):
            # es una tarea externa de larga duración que puede sobrevivir
            # a un reinicio del proceso. El manager síncrono no lo necesita.
            if self.gpt_manager.requires_persistence:
                self._persist_evaluator()
        return self.task

    def receive_gpt_responses_new(self):
        if self.gpt_responses is None:
            self.send_gpt_queries()
            self.gpt_responses, self.stats = self.gpt_manager.get_response(
                self.task,
                GPT_TIMEOUT, GPT_RETRY
                )
            self._autosave_gpt_responses()
        return self.gpt_responses

    def receive_gpt_responses(self):
        if self.gpt_responses is None:
            self.read_sample_answers()
            queries = self.build_gpt_queries()
            self.gpt_responses, self.stats = self.gpt_manager.send_queries(
                query_id=self.evaluator_id,
                query_list=queries,
                temperature=self.temperature
                )
            self._autosave_gpt_responses()
        return self.gpt_responses
        
    def get_stats(self):
        return self.stats
    
    def postprocess_one_gpt_response(self, values):
        '''(override this method as needed)
        Transform the values read for one answer before they go to the result
        DataFrame. Classic mode: the assessment extracted by gpt_response_class.
        New prompt format (RubricPromptBuilder): the list of values.
        '''
        return values

    def process_gpt_responses(self) -> pd.DataFrame:
        '''
        Read the replies and return the sample with three result columns,
        matched by index: COLNAME_AI_GRADES (values after
        postprocess_one_gpt_response), COLNAME_AI_FULL_EVALUATIONS (full
        response for each answer) and COLNAME_AI_STATUS (status of each answer).
        '''
        df = self.read_sample_answers().copy()
        responses = self.receive_gpt_responses()
        reader = self._resolved_builder().response_reader() \
                 or ClassicResponseReader(self.gpt_response_class)
        replies = [None if r is None
                   else (r.choices[0].message.content, r.choices[0].finish_reason)
                   for r in responses]
        results = reader.read(replies, self._batch_indices())
        grades = {r.index: self.postprocess_one_gpt_response(r.values)
                  for r in results if r.values is not None}
        full = {r.index: r.raw for r in results if r.raw is not None}
        status = {r.index: r.status.value for r in results}
        # Whole columns are replaced (not .loc): if the input already has these
        # columns, their previous dtype is not inherited. Missing answers: NaN.
        df[COLNAME_AI_GRADES] = df.index.map(grades)
        df[COLNAME_AI_FULL_EVALUATIONS] = df.index.map(full)
        df[COLNAME_AI_STATUS] = df.index.map(status)

        self.result = df
        logger.info(f'"{self.evaluator_id}" {COLNAME_AI_STATUS}: '
                    f'{df[COLNAME_AI_STATUS].value_counts().to_dict()}')
        logger.info(f'"{self.evaluator_id}" run successfully')
        return df

    def rerun_gpt_responses(self, gpt_responses_file):
        '''
        Process again the replies received in a previous run (saved by
        save_gpt_responses()), without calling the model.
        '''
        with open(gpt_responses_file, "r") as f:
            gpt_responses = json.load(f)
        # The JSON holds dicts: rebuild the OpenAI objects (null: failed request)
        self.gpt_responses = [None if x is None else ChatCompletion.model_validate(x)
                              for x in gpt_responses]
        df_result = self.process_gpt_responses()
        return df_result


def extract_indicators(gpt_text_answer):
    '''
    Extrae indicadores de una respuesta de GPT
    Los indicadores vendrán como parejas indicador_alfanumérico.valor_numérico,
    por ejemplo: "a.1 b.2 c.3 d.4 e.5 f.6".
    Ojo: normalizamos indicadores a minúsculas.
    Retorna un dict con los indicadores y sus valores, ej. {'a':1,'b':2,...}
    '''
    try:
        matches = re.findall(r'([a-z0-9]+\.\d+)',str.lower(gpt_text_answer))
        pairs = [ m.split('.') for m in matches ]
        indicators = { k:int(v) for k,v in pairs }
    except:
        indicators = {}
    return indicators


def save_excel(df, ITEM, output_dir = None):
    '''
    Guarda un DataFrame (resultado) en un Excel
    con el mismo nombre que el ítem evaluado.
    El directorio de salida por defecto es el CWD.
    '''
    if output_dir is None:
        base_path = ITEM
    else:
        base_path = os.path.join(output_dir,ITEM)
    extension = ".xlsx"
    counter = 0
    while True:
      if counter == 0:
        pathname = base_path + extension
      else:
        pathname = f"{base_path}-{counter}{extension}"
      if not os.path.exists(pathname):
        df.to_excel(pathname)
        break
      counter += 1

def simple_report(item : Evaluator,
                  gpt_response, df_result, elapsed_time):
    print(f"elapsed time (secs): {elapsed_time}")
    print("tokens spent: ")
    print(gpt_response["usage"])

    print("Answer: ")
    gpt_text_answer : str = gpt_response["choices"][0]["message"]["content"]
    print(gpt_text_answer)

    save_excel(df_result,item.evaluator_id)

def save_result(eva : Evaluator):
    '''
    Imprime las estadísticas de la última evaluación
    y genera un archivo Excel con los resultados
    '''
    stats = eva.get_stats()
    print(stats)
    save_excel(eva.result,eva.evaluator_id)