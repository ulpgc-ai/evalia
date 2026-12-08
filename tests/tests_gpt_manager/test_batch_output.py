'''Batch API output: replies in query order, None for the failed requests.
No calls to OpenAI.'''

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from evalia.gpt_manager.gpt_batch_manager import GPTBatchManager
from evalia.gpt_manager.gpt_mock_manager import chat_completion_mock


def output_line(custom_id, content=None, status_code=200, error=None):
    if status_code == 200:
        body = chat_completion_mock.model_dump()
        body["choices"][0]["message"]["content"] = content
    else:
        body = {"error": {"message": "fallo"}}
    record = {"id": f"batch_req_{custom_id}", "custom_id": str(custom_id),
              "response": {"status_code": status_code, "body": body}, "error": error}
    return json.dumps(record)


class TestBatchOutput(unittest.TestCase):

    read = staticmethod(GPTBatchManager._responses_from_output)

    def contents(self, responses):
        return [None if r is None else r.choices[0].message.content for r in responses]

    def test_unordered_output_is_put_in_query_order(self):
        lines = [output_line(3, "c"), output_line(1, "a"), output_line(2, "b")]
        self.assertEqual(self.contents(self.read(lines, 3)), ["a", "b", "c"])

    def test_missing_and_failed_requests_are_none(self):
        lines = [output_line(1, "a"), output_line(3, status_code=500), ""]
        with self.assertLogs("evalia.gpt_manager.gpt_batch_manager", level="WARNING"):
            responses = self.read(lines, 4)
        self.assertEqual(self.contents(responses), ["a", None, None, None])

    def test_bytes_lines(self):
        lines = [output_line(1, "a").encode()]
        self.assertEqual(self.contents(self.read(lines, 1)), ["a"])

    def test_no_output_file(self):
        with self.assertLogs("evalia.gpt_manager.gpt_batch_manager", level="WARNING"):
            self.assertEqual(self.read([], 2), [None, None])


class TestGetResponse(unittest.TestCase):

    def test_get_response_with_a_failed_request(self):
        manager = GPTBatchManager.__new__(GPTBatchManager)    # no OpenAI client
        batch = SimpleNamespace(
            status="completed", output_file_id="file-out", errors=None,
            request_counts=SimpleNamespace(total=3, completed=2),
            created_at=100, completed_at=160, cancelled_at=None,
            expired_at=None, failed_at=None)
        output = "\n".join([output_line(3, "c"), output_line(1, "a")]).encode()
        manager.client = Mock()
        manager.client.batches.retrieve.return_value = batch
        manager.client.files.content.return_value = SimpleNamespace(content=output)
        with self.assertLogs("evalia.gpt_manager.gpt_batch_manager", level="WARNING"):
            responses, stats = manager.get_response(GPTBatchManager.GPTBatchTask("b"))
        self.assertEqual([None if r is None else r.choices[0].message.content
                          for r in responses], ["a", None, "c"])
        usage = chat_completion_mock.usage
        self.assertEqual(stats, {"input_tokens": 2 * usage.prompt_tokens,
                                 "output_tokens": 2 * usage.completion_tokens,
                                 "elapsed_time": 60})


if __name__ == "__main__":
    unittest.main()
