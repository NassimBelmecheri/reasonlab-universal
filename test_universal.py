import json
import sys
import tempfile
import unittest
from pathlib import Path

from abstractions import Abstraction, AbstractionLibrary
from copilot_adapter import _extract_json_value
from evaluation import CaseResult, aggregate
from parallel_search import ParallelSearch
from repository import RepositoryIndex
from repository_agent import RepositoryAgent
from repository_graph import RepositoryGraph
import reasonlab_universal
from sandbox import detect_sandbox
from search_control import SearchController


class UniversalChecks(unittest.TestCase):
    def test_public_package_exports_core_api(self):
        self.assertEqual("0.1.0", reasonlab_universal.__version__)
        self.assertTrue(callable(reasonlab_universal.RepositoryAgent))

    def test_model_json_prefers_outer_proposal(self):
        payload = _extract_json_value(
            json.dumps(
                {
                    "summary": "change",
                    "files": [{"path": "a.py", "content": "x"}],
                }
            )
        )
        self.assertEqual("a.py", payload["files"][0]["path"])

    def test_repository_index_search_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text(
                "def calculate_total(values):\n    return sum(values)\n",
                encoding="utf-8",
            )
            (root / "README.md").write_text("total calculation\n", encoding="utf-8")
            index = RepositoryIndex.build(root)
            self.assertIn("app.py", [record.path for record in index.search("total")])
            saved = index.save()
            loaded = RepositoryIndex.load(saved)
            self.assertEqual(set(index.records), set(loaded.records))
            self.assertIn("calculate_total", loaded.context("calculate total"))

    def test_repository_graph_tracks_imports_and_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text(
                "from helper import value\n\ndef run(): return value()\n",
                encoding="utf-8",
            )
            (root / "helper.py").write_text(
                "def value(): return 2\n",
                encoding="utf-8",
            )
            (root / "test_app.py").write_text(
                "from app import run\n",
                encoding="utf-8",
            )
            graph = RepositoryGraph.from_index(RepositoryIndex.build(root))
            self.assertIn("helper.py", graph.edges["app.py"])
            self.assertIn("test_app.py", graph.tests_for(["app.py"]))

    def test_parallel_search_and_evaluation(self):
        results = ParallelSearch(max_workers=2).run(
            [1, 2, 3],
            lambda value: (value, float(value)),
        )
        self.assertEqual(3, results[0].value)
        summary = aggregate(
            [CaseResult("a", True, cost=2), CaseResult("b", False, cost=1)]
        )
        self.assertEqual(0.5, summary.accuracy)
        self.assertLess(summary.wilson_low, summary.accuracy)

    def test_sandbox_reports_platform_capabilities(self):
        capabilities = detect_sandbox()
        self.assertTrue(capabilities.mechanisms)

    def test_abstraction_library_requires_holdout_for_promotion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "abstractions.json"
            library = AbstractionLibrary(path)
            item = Abstraction.create("total", "sum values", "def solve(x): return sum(x)")
            item_id = library.add(item)
            self.assertEqual([], library.retrieve("sum values"))
            library.promote(item_id, True, True, {"test": "passed"})
            self.assertEqual(["def solve(x): return sum(x)"], library.sources("sum values"))
            reloaded = AbstractionLibrary(path)
            self.assertEqual(1, len(reloaded.retrieve("sum values")))

    def test_search_controller_learns_successful_strategy(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = SearchController(Path(directory) / "search.json")
            self.assertIn(controller.choose(["mutation", "model"]), {"mutation", "model"})
            controller.update("mutation", reward=1, cost=2, success=True)
            controller.update("model", reward=0, cost=10, success=False)
            self.assertEqual("mutation", controller.choose(["mutation", "model"]))
            self.assertEqual(1, controller.snapshot()["mutation"]["successes"])

    def test_repository_agent_validates_and_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text(
                "def value():\n    return 1\n",
                encoding="utf-8",
            )
            (root / "test_app.py").write_text(
                "import unittest\nfrom app import value\n\n"
                "class TestApp(unittest.TestCase):\n"
                "    def test_value(self):\n"
                "        self.assertEqual(value(), 2)\n",
                encoding="utf-8",
            )
            agent = RepositoryAgent(root)

            class FakeProvider:
                def __init__(self):
                    self.calls = 0

                def propose_files(self, goal, context, memory):
                    self.calls += 1
                    content = (
                        "def value():\n    return 1\n"
                        if self.calls == 1
                        else "def value():\n    return 2\n"
                    )
                    return {"summary": "fix value", "files": [{"path": "app.py", "content": content}]}, {}

            result = agent.solve("make value return two", FakeProvider(), attempts=2)
            self.assertTrue(result["passed"])
            self.assertEqual(2, len(result["history"]))
            self.assertFalse(result["applied"])

    def test_repository_agent_rejects_escape_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            agent = RepositoryAgent(Path(directory))
            with self.assertRaises(ValueError):
                agent._candidate_files(
                    {"files": [{"path": "..\\outside.py", "content": "x"}]}
                )

    def test_repository_agent_applies_transactionally(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "app.py"
            target.write_text("old\n", encoding="utf-8")
            agent = RepositoryAgent(root)
            applied = agent.apply({"app.py": "new\n"})
            self.assertEqual(["app.py"], applied)
            self.assertEqual("new\n", target.read_text(encoding="utf-8"))
            self.assertTrue(list((root / ".reasonlab" / "backups").rglob("app.py")))


if __name__ == "__main__":
    unittest.main()
