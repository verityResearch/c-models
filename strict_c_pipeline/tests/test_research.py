import os, sys, asyncio, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # strict_c_pipeline/
from src.generation.research import (
    curate, ResearchPhase, load_grounding, grounding_for_topic, slug, DEFAULT_RESEARCH_CATEGORIES)
from src.generation.teacher import TeacherModel

ANCHORED = "Cite MEM35-C and ARR30-C; compile with -fanalyzer; check -Wanalyzer-use-after-free."
VAGUE = "Be careful with memory and make sure the code is correct and clean."

TREE = {
    "Undefined Behavior Cartography": ["signed overflow", "OOB pointers"],
    "Data Structures": ["linked lists"],   # not in DEFAULT_RESEARCH_CATEGORIES -> skipped
}


class MockTeacher:
    """Records calls; returns a configurable brief from _call_llm."""
    api_key = "k"; base_url = "http://x"; model_name = "m"

    def __init__(self, brief=ANCHORED):
        self.brief = brief
        self.calls = 0
        self.last_tools = "unset"

    async def _call_llm(self, messages, required_keys, n=1, temperature=0.7, tools=None):
        self.calls += 1
        self.last_tools = tools
        return {"brief": self.brief}


# ---- curation ----
def test_curate_keeps_anchored_rejects_vague():
    assert curate(ANCHORED) == ANCHORED.strip()
    assert curate(VAGUE) is None
    assert curate(None) is None


# ---- research + cache ----
def test_run_caches_only_targeted_categories():
    with tempfile.TemporaryDirectory() as tmp:
        t = MockTeacher()
        g = asyncio.run(ResearchPhase(t, cache_dir=tmp).run(TREE))
        assert "Undefined Behavior Cartography" in g
        assert "Data Structures" not in g                      # not a research target
        assert os.path.exists(os.path.join(tmp, slug("Undefined Behavior Cartography") + ".md"))
        assert t.calls == 1                                    # only the targeted category


def test_second_run_reuses_cache_without_calling_teacher():
    with tempfile.TemporaryDirectory() as tmp:
        t = MockTeacher()
        asyncio.run(ResearchPhase(t, cache_dir=tmp).run(TREE))
        calls_after_first = t.calls
        asyncio.run(ResearchPhase(t, cache_dir=tmp).run(TREE))   # cached -> no new call
        assert t.calls == calls_after_first
        # force re-research
        asyncio.run(ResearchPhase(t, cache_dir=tmp).run(TREE, force=True))
        assert t.calls == calls_after_first + 1


def test_thin_research_falls_back_to_seed():
    with tempfile.TemporaryDirectory() as tmp:
        t = MockTeacher(brief=VAGUE)                            # fails curation
        g = asyncio.run(ResearchPhase(t, cache_dir=tmp, seed=ANCHORED).run(TREE))
        assert g["Undefined Behavior Cartography"] == ANCHORED.strip()


def test_thin_research_without_seed_is_dropped():
    with tempfile.TemporaryDirectory() as tmp:
        t = MockTeacher(brief=VAGUE)
        g = asyncio.run(ResearchPhase(t, cache_dir=tmp).run(TREE))
        assert g == {}


# ---- web-search opt-in ----
def test_tools_are_forwarded_only_when_set():
    with tempfile.TemporaryDirectory() as tmp:
        t = MockTeacher()
        asyncio.run(ResearchPhase(t, cache_dir=tmp).run(TREE))          # default: no tools
        assert t.last_tools is None
    with tempfile.TemporaryDirectory() as tmp:
        t = MockTeacher()
        asyncio.run(ResearchPhase(t, cache_dir=tmp, tools=["WebSearch"]).run(TREE))
        assert t.last_tools == ["WebSearch"]


def test_call_llm_payload_includes_tools_only_when_set():
    from unittest.mock import patch, AsyncMock, MagicMock
    from src.generation.teacher import TeacherModel

    def make_cm(payload):
        resp = MagicMock(); resp.status = 200
        resp.json = AsyncMock(return_value=payload); resp.text = AsyncMock(return_value="")
        cm = MagicMock(); cm.__aenter__ = AsyncMock(return_value=resp); cm.__aexit__ = AsyncMock(return_value=False)
        return cm

    teacher = TeacherModel(api_key="k")
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    with patch("aiohttp.ClientSession.post") as mp:
        mp.return_value = make_cm({"output": {"brief": "MEM35-C -fanalyzer"}})
        asyncio.run(teacher._call_llm(msgs, required_keys=["brief"]))
        assert "tools" not in mp.call_args.kwargs["json"]
    with patch("aiohttp.ClientSession.post") as mp:
        mp.return_value = make_cm({"output": {"brief": "MEM35-C -fanalyzer"}})
        asyncio.run(teacher._call_llm(msgs, required_keys=["brief"], tools=["WebSearch"]))
        assert mp.call_args.kwargs["json"]["tools"] == ["WebSearch"]


# ---- topic -> grounding lookup ----
def test_grounding_for_topic_maps_category():
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(ResearchPhase(MockTeacher(), cache_dir=tmp).run(TREE))
        brief = grounding_for_topic("Undefined Behavior Cartography: signed overflow", cache_dir=tmp)
        assert "MEM35-C" in brief
        assert grounding_for_topic("Data Structures: linked lists", cache_dir=tmp) == ""


# ---- teacher injects grounding into the system prompt ----
def test_generate_quadruplet_injects_grounding():
    captured = {}

    async def fake_call_llm(messages, required_keys, n=1, temperature=0.7, **kwargs):
        captured["system"] = next(m["content"] for m in messages if m["role"] == "system")
        return {"instruction": "i", "reasoning": "per MEM35-C", "code": "int f(void){return 0;}",
                "testbench": "int main(void){return 0;}"}

    teacher = TeacherModel(api_key="k")
    teacher._call_llm = fake_call_llm
    asyncio.run(teacher.generate_quadruplet("UB: x", grounding=ANCHORED))
    assert "GROUNDING" in captured["system"] and "ARR30-C" in captured["system"]
    # without grounding the fast path system prompt is unchanged
    captured.clear()
    asyncio.run(teacher.generate_quadruplet("UB: x"))
    assert "GROUNDING" not in captured["system"]


def test_research_one_except_path_does_not_raise_and_logs():
    """Per codex T10:15Z (lead-relay): the 5127557 fix for sp's 18th HIGH had
    a NameError bug — referenced `topic` var that doesn't exist in scope
    (function uses `category`). On actual teacher/API failure the except
    branch would NameError instead of emitting [RESEARCH_FAILED] + returning
    None. Codex probed it live and confirmed NameError. The committed tests
    passed because they don't exercise the except path — exactly the
    test-infrastructure-as-production-mirror gap sp's umbrella #3 (a)
    behavior-level discipline catches.

    This test EXERCISES the except path: teacher raises → except branch
    runs → must emit [RESEARCH_FAILED] to stderr + return None
    (degrade-to-fallback semantics; no NameError).
    """
    import io
    from unittest import mock

    class RaisingTeacher:
        api_key = "k"; base_url = "http://x"; model_name = "m"
        async def _call_llm(self, *args, **kwargs):
            raise RuntimeError("synthetic teacher failure")

    rp = ResearchPhase(teacher=RaisingTeacher(), categories=["Test Category"])
    stderr_buf = io.StringIO()
    with mock.patch("sys.stderr", stderr_buf):
        result = asyncio.run(rp._research_one(
            "Test Category", ["signed overflow", "OOB pointers"]))
    # Must NOT raise (NameError or otherwise) — must return None for fallback
    assert result is None, (
        "REGRESSION: research _research_one except path failed to return None. "
        "Codex T10:15Z lead-relay: the 5127557 fix had NameError(topic); fixed "
        "to use category."
    )
    # Must emit [RESEARCH_FAILED] with the operator-visible label
    stderr_text = stderr_buf.getvalue()
    assert "[RESEARCH_FAILED]" in stderr_text, (
        "REGRESSION: research failure should emit LOUD stderr signal "
        "(sp T03:07Z 18th-pass NEW HIGH fix-shape)"
    )
    assert "Test Category" in stderr_text, (
        "stderr should name the category that failed so the operator can "
        "diagnose which research run degraded to fallback"
    )
