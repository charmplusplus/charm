#!/usr/bin/env python3
"""Unit tests for check.py and the shared loop; no network and no API key.

A fake `gh` on PATH keeps issue comments in a JSON file, so the find-or-update
logic runs against the real gh command lines. A fake `anthropic` module replays
scripted responses through claude_bot.ask.

  python3 .github/fc-check/test_check.py
"""

import json
import os
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check  # noqa: E402
import claude_bot  # noqa: E402

FAKE_GH = textwrap.dedent('''\
    #!/usr/bin/env python3
    import json, os, re, sys
    state_path, log_path = os.environ["FAKE_GH_STATE"], os.environ["FAKE_GH_LOG"]
    state = json.load(open(state_path))
    args = sys.argv[1:]
    with open(log_path, "a") as log:
        log.write(" ".join(a for a in args if not a.endswith(".json")) + "\\n")
    def body_from_input():
        return json.load(open(args[args.index("--input") + 1]))["body"]
    if args[:2] == ["api", "--paginate"] and re.fullmatch(r"repos/[^/]+/[^/]+/issues/\\d+/comments\\?per_page=100", args[2]):
        assert args[3:] == ["--jq", ".[]"], args
        for c in state["comments"]:
            print(json.dumps(c))
    elif args[:3] == ["api", "-X", "PATCH"] and re.fullmatch(r"repos/[^/]+/[^/]+/issues/comments/\\d+", args[3]):
        cid = int(args[3].rsplit("/", 1)[1])
        c = next(c for c in state["comments"] if c["id"] == cid)
        c["body"] = body_from_input()
        print(json.dumps(c))
    elif args[:3] == ["api", "-X", "POST"] and re.fullmatch(r"repos/[^/]+/[^/]+/issues/\\d+/comments", args[3]):
        c = {"id": state["next_id"], "user": {"login": "github-actions[bot]"}, "body": body_from_input()}
        state["next_id"] += 1
        state["comments"].append(c)
        print(json.dumps(c))
    else:
        sys.stderr.write("fake gh: unexpected command\\n")
        sys.exit(1)
    json.dump(state, open(state_path, "w"))
''')

BOT = "github-actions[bot]"
REPO = "charmplusplus/charm"


class FakeGh(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        gh = d / "gh"
        gh.write_text(FAKE_GH.replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1))
        gh.chmod(0o755)
        self.state, self.log = d / "state.json", d / "log.txt"
        self.log.write_text("")
        self.old_env = {k: os.environ.get(k) for k in ("PATH", "FAKE_GH_STATE", "FAKE_GH_LOG")}
        os.environ["PATH"] = f"{d}{os.pathsep}{os.environ['PATH']}"
        os.environ["FAKE_GH_STATE"], os.environ["FAKE_GH_LOG"] = str(self.state), str(self.log)

    def tearDown(self):
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def put(self, comments):
        self.state.write_text(json.dumps({"comments": comments, "next_id": 100}))

    def comments(self):
        return json.loads(self.state.read_text())["comments"]

    def writes(self):
        return [line for line in self.log.read_text().splitlines() if " -X " in f" {line}"]

    def test_creates_when_there_is_none(self):
        self.put([{"id": 1, "user": {"login": "someone"}, "body": "LGTM"}])
        how, cid = check.upsert_comment(REPO, 7, f"{check.MARKER}\nfirst", BOT)
        self.assertEqual((how, cid), ("created", 100))
        self.assertEqual(len(self.comments()), 2)
        self.assertEqual(self.writes(), [f"api -X POST repos/{REPO}/issues/7/comments --input"])

    def test_ignores_marker_from_a_person_and_bot_comment_without_marker(self):
        self.put([{"id": 1, "user": {"login": "someone"}, "body": f"quoting {check.MARKER}"},
                  {"id": 2, "user": {"login": BOT}, "body": "design-qa answer"}])
        how, _ = check.upsert_comment(REPO, 7, f"{check.MARKER}\nnew", BOT)
        self.assertEqual(how, "created")
        self.assertEqual(self.comments()[0]["body"], f"quoting {check.MARKER}")
        self.assertEqual(self.comments()[1]["body"], "design-qa answer")

    def test_updates_the_oldest_marked_bot_comment(self):
        self.put([{"id": 5, "user": {"login": BOT}, "body": f"{check.MARKER}\nold A"},
                  {"id": 9, "user": {"login": BOT}, "body": f"{check.MARKER}\nold B"}])
        how, cid = check.upsert_comment(REPO, 7, f"{check.MARKER}\nnew", BOT)
        self.assertEqual((how, cid), ("updated", 5))
        self.assertEqual([c["body"] for c in self.comments()],
                         [f"{check.MARKER}\nnew", f"{check.MARKER}\nold B"])
        self.assertEqual(self.writes(), [f"api -X PATCH repos/{REPO}/issues/comments/5 --input"])

    def test_two_runs_leave_one_comment(self):
        self.put([])
        self.assertEqual(check.upsert_comment(REPO, 7, f"{check.MARKER}\nrun 1", BOT)[0], "created")
        self.assertEqual(check.upsert_comment(REPO, 7, f"{check.MARKER}\nrun 2", BOT), ("updated", 100))
        self.assertEqual([c["body"] for c in self.comments()], [f"{check.MARKER}\nrun 2"])


TEMPLATE = """## Summary

## Feature combinations
**Runtime-core changes only**; otherwise write "not runtime-core".

- [ ] **Cells (F1, F3).** Feature, turn N.
- [ ] **Simple-mode cost (F6).** Listed files.

## Review notes
"""


SIX = ["Cells (F1, F3)", "Supported cells (F5)", "Refused and rule-checked cells (F2, F5)",
       "Holds and added mechanisms (F3, F4)", "Review findings (F2)", "Simple-mode cost (F6)"]


def answer(n=2, status="satisfied"):
    return {"items": [{"item": f"i{k}", "status": status, "evidence": f"e{k}"} for k in range(n)],
            "notes": []}


class Pieces(unittest.TestCase):
    def test_template_items(self):
        section = check.template_section(TEMPLATE)
        self.assertTrue(section.startswith("## Feature combinations"))
        self.assertNotIn("Review notes", section)
        self.assertEqual(check.template_items(section), ["Cells (F1, F3)", "Simple-mode cost (F6)"])

    def test_policy_missing_posts_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(check.read_policy(Path(d)))
            (Path(d) / ".github").mkdir()
            (Path(d) / check.TEMPLATE).write_text(TEMPLATE)
            self.assertIsNone(check.read_policy(Path(d)))
            (Path(d) / "doc/internals").mkdir(parents=True)
            (Path(d) / check.POLICY).write_text("# policy")
            self.assertEqual(check.read_policy(Path(d))[2], ["Cells (F1, F3)", "Simple-mode cost (F6)"])

    def test_parse_answer(self):
        ok = check.parse_answer("Here:\n```json\n" + json.dumps(answer()) + "\n```", 2)
        self.assertEqual(ok["items"][1]["evidence"], "e1")
        for bad, why in ((answer(3), "entries"), (answer(status="passed"), "status"), ("{x", "JSON")):
            with self.assertRaisesRegex(ValueError, why):
                check.parse_answer(bad if isinstance(bad, str) else json.dumps(bad), 2)

    def test_render_comment(self):
        ans = answer()
        ans["items"][0] = {"item": "x", "status": "not satisfied", "evidence": "a | b by @someone\nline 2"}
        ans["notes"] = ["note one"]
        body = check.render_comment(ans, ["Cells (F1, F3)", "Simple-mode cost (F6)"], "abc123", "recharm",
                                    0.4567, "[Run log](u)")
        self.assertTrue(body.startswith(check.MARKER))
        self.assertIn("`abc123`", body)
        self.assertIn("| Cells (F1, F3) | **not satisfied** | a \\| b by @​someone line 2 |", body)
        self.assertIn("Summary: 1 satisfied, 1 not satisfied, 0 not stated.", body)
        self.assertNotIn("Not triggered", body)
        last = body.splitlines()[-1]
        self.assertIn(check.FOOTER, last)
        self.assertIn("$0.46", last)

    def test_parse_answer_new_statuses(self):
        ans = answer()
        ans["items"][0]["status"], ans["items"][1]["status"] = "not stated", "not triggered"
        self.assertEqual(check.parse_answer(json.dumps(ans), 2)["items"][1]["status"], "not triggered")

    def test_trigger_rules(self):
        def ans(*statuses):
            return json.dumps({"items": [{"item": t, "status": s, "evidence": "e"}
                                         for t, s in zip(SIX, statuses)], "notes": []})
        nt, ok = "not triggered", "satisfied"
        # Cells and Refused not triggered: Supported cells and Review findings follow.
        check.parse_answer(ans(nt, nt, nt, nt, nt, ok), 6, SIX)
        # Refused triggered alone: Supported cells and Review findings are judged.
        check.parse_answer(ans(nt, "not stated", ok, nt, ok, nt), 6, SIX)
        check.parse_answer(ans(*["not applicable"] * 6), 6, SIX)
        with self.assertRaisesRegex(ValueError, '"Supported cells" is "not triggered", but Cells'):
            check.parse_answer(ans(ok, nt, nt, nt, ok, nt), 6, SIX)
        with self.assertRaisesRegex(ValueError, '"Review findings" must be "not triggered"'):
            check.parse_answer(ans(nt, nt, nt, ok, ok, ok), 6, SIX)
        # Without the titles, and for a template without those items, no trigger rule applies.
        check.parse_answer(ans(ok, nt, nt, nt, ok, nt), 6)
        check.parse_answer(json.dumps(answer(2, "not triggered")), 2, ["Cells (F1, F3)", "Simple-mode cost (F6)"])

    def test_render_not_triggered(self):
        statuses = ["not triggered", "not triggered", "satisfied", "not triggered", "not stated", "not triggered"]
        ans = {"items": [{"item": t, "status": s, "evidence": "e"} for t, s in zip(SIX, statuses)], "notes": []}
        body = check.render_comment(ans, SIX, "abc", "recharm", 0.1, "x")
        self.assertIn("| Refused and rule-checked cells (F2, F5) | **satisfied** | e |", body)
        self.assertIn("| Review findings (F2) | **not stated** | e |", body)
        self.assertNotIn("| Cells (F1, F3)", body)
        self.assertIn("Not triggered by this diff: Cells (F1, F3); Supported cells (F5); "
                      "Holds and added mechanisms (F3, F4); Simple-mode cost (F6).", body)
        self.assertIn("Summary: 1 satisfied, 0 not satisfied, 1 not stated.", body)
        ans["items"][2]["status"] = ans["items"][4]["status"] = "not triggered"
        body = check.render_comment(ans, SIX, "abc", "recharm", 0.1, "x")
        self.assertIn("No item is triggered by this diff.", body)
        self.assertNotIn("| Item |", body)
        ans = {"items": [{"item": t, "status": "unclear", "evidence": "e"} for t in SIX], "notes": []}
        body = check.render_comment(ans, SIX, "abc", "recharm", 0.1, "x")
        self.assertIn("Summary: 0 satisfied, 0 not satisfied, 0 not stated, 6 unclear.", body)

    def test_facts(self):
        files = ["src/ck-core/cklocation.C", "src/ck-core/ckpersistent.C", "src/util/pup.h",
                 "doc/internals/feature-combinations.md", "contrib/reconverse"]
        text, core = check.facts(files, ["src/scheduler.cpp", "tests/x.cpp"], ("a" * 40, "b" * 40))
        self.assertTrue(core)
        self.assertIn("- src/ck-core/cklocation.C [core] [F6]", text)
        self.assertIn("- src/ck-core/ckpersistent.C [core]\n", text)
        self.assertIn("- src/util/pup.h [util: judge]", text)
        self.assertIn("- src/scheduler.cpp [core] [F6]", text)
        self.assertIn(f"The diff changes {check.POLICY}: yes.", text)
        text, core = check.facts(["tests/a.C"], ["tests/x.cpp"], ("a" * 40, "b" * 40))
        self.assertFalse(core)
        self.assertIn("F6 listed file changed: no.", text)

    def test_submodule_bump(self):
        diff = ("diff --git a/src/a.C b/src/a.C\n+x\n"
                "diff --git a/contrib/reconverse b/contrib/reconverse\nindex 1..2 160000\n"
                f"--- a/contrib/reconverse\n+++ b/contrib/reconverse\n@@ -1 +1 @@\n"
                f"-Subproject commit {'1' * 40}\n+Subproject commit {'2' * 40}\n")
        self.assertEqual(check.submodule_bump(diff), ("1" * 40, "2" * 40))
        self.assertEqual(check.changed_files(REPO, 1, diff), ["src/a.C", "contrib/reconverse"])
        self.assertIsNone(check.submodule_bump("diff --git a/x b/x\n"))


class FakeAnthropic(unittest.TestCase):
    """claude_bot.ask with scripted responses: the correction turn and the budget stop."""

    def setUp(self):
        ns = types.SimpleNamespace
        self.script = []
        self.requests = []
        test = self

        class Stream:
            def __init__(self, kw):
                test.requests.append(kw)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get_final_message(self):
                r = test.script.pop(0)
                return ns(stop_reason=r["stop"], content=[ns(**b) for b in r["content"]],
                          usage=ns(input_tokens=1000, output_tokens=r.get("out", 100),
                                   cache_read_input_tokens=0, cache_creation_input_tokens=0))

        fake = types.ModuleType("anthropic")
        fake.Anthropic = lambda: ns(messages=ns(stream=lambda **kw: Stream(kw)))
        self.saved = sys.modules.get("anthropic")
        sys.modules["anthropic"] = fake
        claude_bot.ROOTS.clear()
        claude_bot.ROOTS["pr"] = HERE

    def tearDown(self):
        if self.saved is None:
            sys.modules.pop("anthropic", None)
        else:
            sys.modules["anthropic"] = self.saved

    def ask(self, **kw):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return claude_bot.ask("sys", "q", check.TOOLS, model="m", effort="high", max_tokens=10,
                                  max_turns=5, cost_limit=2.0, **kw)

    def test_bad_answer_gets_one_correction(self):
        self.script = [{"stop": "end_turn", "content": [{"type": "text", "text": "not json"}]},
                       {"stop": "end_turn", "content": [{"type": "text", "text": json.dumps(answer())}]}]
        text, usage = self.ask(check_answer=lambda t: None if t.startswith("{") else "not JSON.")
        self.assertEqual(json.loads(text), answer())
        self.assertEqual(usage["turns"], 2)
        self.assertIn("does not have the required form: not JSON.", self.requests[1]["messages"][2]["content"])

    def test_budget_stop_and_partial_cost(self):
        tool = {"type": "tool_use", "id": "t1", "name": "read_file",
                "input": {"root": "pr", "path": "instructions.md", "num_lines": 1}}
        self.script = [{"stop": "tool_use", "content": [tool], "out": 200000},   # $4: over the limit
                       {"stop": "tool_use", "content": [dict(tool, id="t2")]}]
        usage = {}
        with self.assertRaisesRegex(RuntimeError, "kept calling tools"):
            self.ask(usage=usage, budget_message="budget used up")
        sent = self.requests[1]["messages"][2]["content"][0]
        self.assertEqual((sent["content"], sent["is_error"]), ("budget used up", True))
        self.assertGreater(usage["cost"], 4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
