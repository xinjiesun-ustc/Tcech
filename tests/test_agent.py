"""Offline and mocked-transport checks. No request leaves the test process."""

import io
import json
import os
import unittest
from unittest.mock import patch

from tcech.agent import Agent, _task_cues


def event(i=1, **fields):
    return dict(
        {
            "event_id": f"source-{i}",
            "problem_id": "p1",
            "language": "Python",
            "code": "for i in range(n): print(a[i])",
            "feedback": "Wrong answer",
            "passed": 0,
            "description": "List traversal",
            "changes": "initial",
        },
        **fields,
    )


def reply(obj):
    data = {"choices": [{"message": {"content": json.dumps(obj)}}]}
    return io.BytesIO(json.dumps(data).encode())


class AgentTests(unittest.TestCase):
    @patch("tcech.agent.urlopen", side_effect=AssertionError("Unexpected network I/O"))
    def test_offline_memory_is_train_only_and_task_cues_can_reenter(self, _):
        agent = Agent()
        history = [event(), event(2, problem_id="p2", code="x = 1", passed=1), event(3)]
        memory = agent.build([history])
        self.assertEqual(memory, agent.build([history, history]))
        before = json.dumps(memory)
        self.assertGreater(len(agent.retrieve(history[:1], memory)), 3)
        self.assertNotIn("boundary", agent.retrieve(history[:2], memory))
        self.assertEqual(agent.retrieve(history, memory)["boundary"], ["source-1", "source-3"])
        unseen = agent.retrieve([event(4, feedback="Runtime error")], memory)
        self.assertNotIn("runtime", unseen)
        self.assertEqual(before, json.dumps(memory))

    def test_invalid_inputs_fail_before_induction(self):
        agent = Agent()
        for invalid in [[], [[]], [[event(split="test")]], [[event(), event()]]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                agent.build(invalid)

    def test_offline_prefixes_scan_once_and_preserve_evidence_across_task_switches(self):
        agent = Agent()
        history = [
            event(),
            event(2, code="x = 1", passed=1),
            event(3, problem_id="p2", code="b[0]", feedback="Runtime error"),
            event(4, feedback="Compile error"),
        ]
        memory = agent.build([history])
        expected = [agent.retrieve(history[:i], memory) for i in range(1, len(history) + 1)]
        with patch("tcech.agent._task_cues", wraps=_task_cues) as scan:
            snapshots = list(agent.prefixes(history, memory))
            self.assertEqual(scan.call_count, len(history))
        self.assertEqual(snapshots, expected)
        self.assertNotIn("revision", snapshots[2])
        self.assertEqual(snapshots[3]["revision"], ["source-2"])
        self.assertEqual(snapshots[3]["indexing"], ["source-1", "source-4"])
        self.assertEqual(snapshots[3]["knowledge_gap"], ["source-1", "source-3", "source-4"])
        self.assertNotIn("runtime", snapshots[3])
        self.assertEqual(list(agent.prefixes([], memory)), [])

    def test_prefixes_validate_lazily_and_return_independent_snapshots(self):
        agent = Agent()
        memory = agent.build([[event()]])
        stream = agent.prefixes([event(), event(2), event(2)], memory)
        first = next(stream)
        first["implementation"].clear()
        self.assertEqual(next(stream)["implementation"], ["source-1", "source-2"])
        with self.assertRaisesRegex(ValueError, "event_id"):
            next(stream)

    def test_llm_prefixes_send_only_observed_events(self):
        agent = Agent("llm")
        memory = [{"id": "h1", "text": "Boundary"}]
        response = {"candidates": [{"id": "h1", "evidence": ["e1"]}]}
        with patch.object(agent, "_chat", return_value=response) as chat:
            stream = agent.prefixes([event(), event(2, code="later")], memory)
            self.assertEqual(next(stream), {"h1": ["source-1"]})
            self.assertEqual(chat.call_count, 1)
            self.assertNotIn("later", json.dumps(chat.call_args.args))
            self.assertEqual(next(stream), {"h1": ["source-1"]})
            self.assertEqual(chat.call_count, 2)
            self.assertEqual(
                [row["event_id"] for row in chat.call_args.args[1]["events"]], ["e1", "e2"]
            )

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True)
    @patch("tcech.agent.urlopen")
    def test_induction_merge_and_grounded_retrieval(self, post):
        # Two equivalent proposals, one distinct explanation and one rejected.
        post.side_effect = [
            reply(
                {
                    "hypotheses": [
                        {"text": "Boundary", "evidence": ["e1"]},
                        {"text": "Endpoint", "evidence": ["e2"]},
                        {"text": "Implementation", "evidence": ["e2"]},
                        {"text": "Vague", "evidence": ["e2"]},
                    ]
                }
            ),
            reply({"groups": [["p1", "p2"], ["p3"]], "reject": ["p4"]}),
            reply(
                {
                    "candidates": [
                        {"id": "h2", "evidence": ["e2"], "confidence": 0.99},
                        {"id": "h1", "evidence": ["e1"]},
                        {"id": "h2", "evidence": ["e1", "e2"]},
                    ]
                }
            ),
        ]
        agent = Agent("llm")
        events = [event(learner_id="private-user", next_problem="future"), event(2)]
        memory = agent.build([events])
        self.assertEqual(
            memory, [{"id": "h1", "text": "Boundary"}, {"id": "h2", "text": "Implementation"}]
        )
        self.assertEqual(
            agent.retrieve(events, memory), {"h1": ["source-1"], "h2": ["source-1", "source-2"]}
        )
        self.assertEqual(post.call_count, 3)
        for call in post.call_args_list:
            request = call.args[0]
            self.assertEqual(request.full_url, "https://api.openai.com/v1/chat/completions")
            body = json.loads(request.data)
            self.assertEqual(body["model"], "gpt-4o-mini")
            payload = body["messages"][1]["content"]
            self.assertNotIn("private-user", payload)
            self.assertNotIn("source-", payload)
            self.assertNotIn("future", payload)

    def test_invalid_evidence_and_unknown_candidates_are_rejected(self):
        agent = Agent("llm")
        memory = [{"id": "h1", "text": "Boundary"}]
        for candidates in [
            [],
            [{"id": "h1", "evidence": ["e2"]}],
            [{"id": "unknown", "evidence": ["e1"]}],
            [{"id": "h1", "evidence": []}],
        ]:
            with patch.object(agent, "_chat", return_value={"candidates": candidates}):
                with self.assertRaises(ValueError):
                    agent.retrieve([event()], memory)

    def test_canonicalization_must_partition_proposals(self):
        agent = Agent("llm")
        proposed = {"hypotheses": [{"text": "Boundary", "evidence": ["e1"]}]}
        invalid = {"groups": [["p1"]], "reject": ["p1"]}
        with patch.object(agent, "_chat", side_effect=[proposed, invalid]):
            with self.assertRaisesRegex(ValueError, "exactly once"):
                agent.build([[event()]])

    @patch.dict(os.environ, {"OPENAI_API_KEY": "private"}, clear=True)
    @patch("tcech.agent.urlopen")
    def test_custom_endpoint_never_gets_the_default_secret(self, post):
        history = [event()]
        with self.assertRaisesRegex(ValueError, "TCECH_API_KEY"):
            Agent("llm", base_url="https://example.invalid/v1").build([history])
        post.assert_not_called()
        post.return_value = reply({"candidates": [{"id": "h1", "evidence": ["e1"]}]})
        agent = Agent("llm", base_url="http://127.0.0.1:8000/v1/")
        agent.retrieve(history, [{"id": "h1", "text": "Boundary"}])
        self.assertIsNone(post.call_args.args[0].get_header("Authorization"))


if __name__ == "__main__":
    unittest.main()
