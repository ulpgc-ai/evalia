'''
Reading of the model's replies.

- GPTResponse and its subclasses (GPTResponseOneLine, GPTResponseJSON,
  GPTResponseMultiLine): classic mode, where each prompt defines its own
  output format. The evaluator picks one with gpt_response_class.
- ResponseReader: turns the replies of an evaluation into one AnswerResult
  per expected answer.
    - ClassicResponseReader: adapter over a GPTResponse class.
    - RubricResponseReader: new prompt format (one JSON list per answer:
      [index, value 1, value 2, ...]).
'''

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from typing import List
import json
import re

from .logs import get_logger

logger = get_logger(__name__)


# --- classic mode: one GPTResponse object per answer found in the replies

class GPTResponse(ABC):

    @abstractmethod
    def get_full_response(self) -> str:
        '''get the whole text of the response'''
        pass

    @abstractmethod
    def get_index(self):
        '''find the index of the answer being evaluated'''
        pass

    @abstractmethod
    def get_assessment(self):
        '''extract the assessment/scoring part of this response'''
        pass

    @classmethod
    def extract_responses(cls, gpt_messages_list) -> List['GPTResponse']:
        '''get a list of OpenAI response messages and transform them
        into a list of GPTResponse objects.
        Every input message should come from an API response, in the
        path response['choices'][0]['message']['content'].
        '''
        pass


class GPTResponseOneLine(GPTResponse):
    '''
    Single line responses that are easy to handle.
    Example: "17. 2.5"
    '''

    def __init__(self, response: str):
        self.response = response

    def get_full_response(self) -> str:
        return self.response

    def get_index(self):
        # find a number at the beginning of the string followed by a dot
        # skip initial non-digit characters
        id = re.search(r'^\D*(\d+)\.', self.response)
        if id:
            return int(id.group(1))
        else:
            return None

    def get_assessment(self):
        return self.response

    @classmethod
    def extract_responses(cls, gpt_messages_list) -> List[GPTResponse]:
        '''flatten the messages into a list of lines'''
        gpt_responses = [cls(line)
                         for text in gpt_messages_list
                         for line in text.splitlines()]
        return gpt_responses


class GPTResponseJSON(GPTResponse):
    '''
    Each response is a JSON list: [ index, score, comment... ]
    Lists are separated by a separator string
    '''
    separator = '\n'

    def __init__(self, response: str):
        self.raw_response = response
        try:
            self.json_response = json.loads(response)
        except (ValueError, TypeError):
            self.json_response = None

    def get_full_response(self) -> str:
        return self.json_response

    def get_index(self):
        '''
        return the first element of the list.
        It must be an integer.'''
        try:
            return int(self.json_response[0])
        except (TypeError, IndexError, KeyError, ValueError):
            return None

    def get_assessment(self):
        try:
            return self.json_response[1:]
        except (TypeError, KeyError):
            return None

    @classmethod
    def extract_responses(cls, gpt_messages_list) -> List[GPTResponse]:
        '''JSON responses are separated by a separator string'''
        gpt_responses = [cls(block)
                         for text in gpt_messages_list
                         for block in text.split(cls.separator)]
        return gpt_responses


class GPTResponseMultiLine(GPTResponse):

    separator = '#RESP#'

    def __init__(self, response: str):
        self.response = response
        self.search_is_done = False
        self.assessment = None

    def get_full_response(self) -> str:
        return self.response

    def get_index(self):
        # find a number at the beginning of the string followed by a dot
        # skip initial non-digit characters
        try:
            id = re.search(r'^\D*(\d+)\.', self.get_assessment())
        except TypeError:
            return None
        if id:
            return int(id.group(1))
        else:
            return None

    def get_assessment(self):
        if self.search_is_done:
            return self.assessment
        # the assessment should be the last ocurrence of a
        # number followed by a dot and any characters until
        # the end of that line
        self.search_is_done = True
        try:
            reversed_lines = self.response.split('\n')[::-1]
        except AttributeError:
            return None
        for line in reversed_lines:
            assessment = re.search(r'^\D*(\d+\..*$)', line)
            if assessment:
                self.assessment = assessment.group(1)
                return self.assessment
        return None

    @classmethod
    def extract_responses(cls, gpt_messages_list) -> List[GPTResponse]:
        '''multi-line responses are separated by a separator string'''
        gpt_responses = [cls(block)
                         for text in gpt_messages_list
                         for block in text.split(cls.separator)]
        return gpt_responses


# --- readers: one AnswerResult per expected answer

class AnswerStatus(Enum):
    '''Status of one answer. The value is the text of the "estado IA" column.'''
    OK = "ok"
    MISSING = "falta"
    INVALID_LINE = "línea no válida"
    REPAIRED = "línea reparada"
    DUPLICATE_INDEX = "índice duplicado"
    TRUNCATED = "respuesta cortada"
    VALUE_COUNT_MISMATCH = "nº de valores distinto"


@dataclass(frozen=True)
class AnswerResult:
    index: int
    values: object               # what goes to postprocess_one_gpt_response; None if absent
    status: AnswerStatus
    raw: object                  # full response for this answer, as the reader defines it


Reply = tuple[str | None, str | None]     # (text, finish_reason) of one batch


class ResponseReader(ABC):
    '''Turns the replies of an evaluation into one AnswerResult per expected answer.'''

    @abstractmethod
    def read(self, replies: list[Reply | None],
             batch_indices: list[list[int]]) -> list[AnswerResult]:
        '''replies[i]: (text, finish_reason) of batch i, or None if the request failed.
        batch_indices[i]: indices of the answers sent in batch i.
        Returns one result per expected index.'''


class ClassicResponseReader(ResponseReader):
    '''Adapter: reads replies with a classic GPTResponse class.
    Keeps the classic behaviour: answers are matched by index, the last line
    wins if an index is repeated and lines without an index are dropped.
    Only produces "ok" and "falta".'''

    def __init__(self, response_class: type[GPTResponse]):
        self.response_class = response_class

    def read(self, replies, batch_indices):
        texts = [r[0] for r in replies if r is not None and r[0] is not None]
        parsed = self.response_class.extract_responses(texts)
        found = {p.get_index(): p for p in parsed}      # last duplicate wins, as before
        return [AnswerResult(i, found[i].get_assessment(), AnswerStatus.OK,
                             found[i].get_full_response())
                if i in found else AnswerResult(i, None, AnswerStatus.MISSING, None)
                for batch in batch_indices for i in batch]


class RubricResponseReader(ResponseReader):
    '''Reader of the new prompt format: each line of a reply is a JSON list
    [index, value 1, value 2, ...]. It knows nothing about the prompt.'''

    INDEX_PREFIX = re.compile(r'^\[\s*(\d+)')
    CODE_FENCE = '```'
    # Repair of invalid lines (see _repair_line)
    MAX_TRAILING_JUNK = 3
    _VALUE_END = frozenset('"]}0123456789el')     # last character of a JSON value
    _JSON_SYNTAX = frozenset(',:[]{}"')           # never dropped as stray characters
    _decoder = json.JSONDecoder()

    def read(self, replies, batch_indices):
        if len(replies) != len(batch_indices):
            raise ValueError(
                f"{len(replies)} replies for {len(batch_indices)} batches: "
                "each batch needs its reply (None if the request failed)")
        results = []
        for reply, expected in zip(replies, batch_indices):
            results.extend(self._read_batch(reply, expected))
        return self._check_value_counts(results)

    @staticmethod
    def _split(data):
        '''(index, values) if data is a non-empty list headed by an int, else (None, None).'''
        if isinstance(data, list) and data \
                and isinstance(data[0], int) and not isinstance(data[0], bool):
            return data[0], data[1:]
        return None, None

    @classmethod
    def _parse_line(cls, line: str):
        '''(index, values) of a valid line, or (None, None).'''
        try:
            data = json.loads(line)
        except ValueError:
            return None, None
        return cls._split(data)

    @staticmethod
    def _closers(text: str) -> str | None:
        '''Brackets that close the ones left open in text, innermost first.
        None if text ends inside a string or has an unmatched closing bracket.'''
        stack, in_string, escaped = [], False, False
        for char in text:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char in "[{":
                stack.append("]" if char == "[" else "}")
            elif char in "]}":
                if not stack or stack.pop() != char:
                    return None
        return None if in_string else "".join(reversed(stack))

    @classmethod
    def _repair_line(cls, line: str):
        '''(index, values, description) of an invalid line that can be recovered,
        or (None, None, None). Two repairs, for slips of the model at the end of a line:
        1. A complete JSON list followed by extra text: the extra text is dropped
           (e.g. one "]" too many).
        2. Closing brackets missing: up to MAX_TRAILING_JUNK stray characters
           (not JSON syntax: no commas, colons, brackets or quotes) are dropped at
           the end and the missing brackets are added (e.g. a stray character
           where the last "]" should be). An unfinished string is never closed.'''
        try:
            data, end = cls._decoder.raw_decode(line)
            index, values = cls._split(data)
            if index is not None:
                return index, values, f"dropped {line[end:]!r}"
        except ValueError:
            pass
        for cut in range(cls.MAX_TRAILING_JUNK + 1):
            head = line[:len(line) - cut]
            if cut and line[-cut] in cls._JSON_SYNTAX:
                break
            if not head or head[-1] not in cls._VALUE_END:
                continue
            closers = cls._closers(head)
            if not closers:
                continue
            try:
                data = json.loads(head + closers)
            except ValueError:
                continue
            index, values = cls._split(data)
            if index is not None:
                return index, values, f"dropped {line[len(head):]!r}, added {closers!r}"
        return None, None, None

    def _read_batch(self, reply: Reply | None, expected: list[int]) -> list[AnswerResult]:
        if reply is None:
            return [AnswerResult(i, None, AnswerStatus.MISSING, None) for i in expected]
        text, finish_reason = reply
        expected_set = set(expected)
        found: dict[int, AnswerResult] = {}
        lines_by_index: dict[int, list[str]] = {}

        truncated = finish_reason == "length"
        # Split on "\n" only: splitlines() would also break a valid JSON line
        # at a U+2028 or U+2029 copied into a string. strip() removes any "\r".
        lines = [line.strip() for line in (text or "").split("\n")]
        lines = [line for line in lines if line and not line.startswith(self.CODE_FENCE)]
        for position, line in enumerate(lines):
            index, values = self._parse_line(line)
            status = AnswerStatus.OK
            if index is None:
                match = self.INDEX_PREFIX.match(line)
                if match is None:
                    logger.warning(f"Line without a recognizable index, ignored: {line[:80]!r}")
                    continue
                index, values, status = int(match.group(1)), None, AnswerStatus.INVALID_LINE
                # The last line of a reply cut by length is not repaired: closing
                # its brackets would hide the values lost in the cut
                if not (truncated and position == len(lines) - 1):
                    repaired_index, repaired_values, description = self._repair_line(line)
                    if repaired_index is not None:
                        index, values, status = repaired_index, repaired_values, AnswerStatus.REPAIRED
                        logger.warning(f"Line {index} repaired ({description}): ...{line[-60:]!r}")
            if index not in expected_set:
                logger.warning(f"Index {index} does not belong to its batch, ignored: {line[:80]!r}")
                continue
            if index in found:
                lines_by_index[index].append(line)
                found[index] = AnswerResult(index, found[index].values,
                                            AnswerStatus.DUPLICATE_INDEX,
                                            "\n".join(lines_by_index[index]))
                continue
            lines_by_index[index] = [line]
            found[index] = AnswerResult(index, values, status, line)

        if truncated:
            logger.warning(f"Reply cut by length (finish_reason=length) in the batch "
                           f"of indices {expected[0]}-{expected[-1]}")
        results = []
        for i in expected:
            result = found.get(i)
            if result is None:
                status = AnswerStatus.TRUNCATED if truncated else AnswerStatus.MISSING
                results.append(AnswerResult(i, None, status, None))
            elif truncated and result.status is AnswerStatus.INVALID_LINE:
                results.append(replace(result, status=AnswerStatus.TRUNCATED))
            else:
                results.append(result)
        return results

    @staticmethod
    def _check_value_counts(results: list[AnswerResult]) -> list[AnswerResult]:
        '''Mark the "ok" and repaired answers whose number of values differs from
        the most frequent one among the "ok" answers. On a tie for the most
        frequent, mark nothing.'''
        counts = Counter(len(r.values) for r in results if r.status is AnswerStatus.OK)
        if not counts:
            return results
        ranked = counts.most_common(2)
        if len(ranked) == 2 and ranked[0][1] == ranked[1][1]:
            logger.warning(f"Value-count check skipped: no single most frequent "
                           f"number of values {dict(counts)}")
            return results
        reference = ranked[0][0]
        checked_statuses = (AnswerStatus.OK, AnswerStatus.REPAIRED)
        checked = [replace(r, status=AnswerStatus.VALUE_COUNT_MISMATCH)
                   if r.status in checked_statuses and len(r.values) != reference else r
                   for r in results]
        mismatched = [r.index for r, c in zip(results, checked) if r is not c]
        if mismatched:
            logger.warning(f"{len(mismatched)} answers with a number of values other than "
                           f"{reference} (the most frequent, {dict(counts)}): {mismatched}")
        return checked
