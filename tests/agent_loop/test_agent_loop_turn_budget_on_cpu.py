import asyncio
import types

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

RESPONSE_LENGTH = 100_000  # the episode's token budget
USED = 40_000  # response tokens of the earlier turns
TURN_TOKENS = 32_769  # the tokens of one long turn, within the budget that remains


class FakeGeneration:
    """The base class's generation step: records the allowance it got and generates a set number of tokens."""

    def __init__(self, tokens: int | None) -> None:
        self.tokens = tokens  # None: all of the allowance
        self.max_tokens = None

    async def __call__(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
        self.max_tokens = sampling_params["max_tokens"]
        generated = self.max_tokens if self.tokens is None else self.tokens
        agent_data.response_ids = [1] * generated
        agent_data.response_mask = agent_data.response_mask + [1] * generated
        return AgentState.TERMINATED


class TurnHarness:
    """One generating turn of a PearAgentLoop without tools, tokenizer or server: only the turn's budgeting runs."""

    def __init__(self, monkeypatch, tokens: int | None) -> None:
        monkeypatch.setenv("PEAR_LOG_TURNS", "0")  # the turn log needs the tokenizer
        self.generation = FakeGeneration(tokens)
        monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", self.generation)

        self.loop = object.__new__(PearAgentLoop)
        self.loop.response_budget = RESPONSE_LENGTH
        self.loop.end_reason = None
        self.agent_data = types.SimpleNamespace(response_mask=[1] * USED, response_ids=[], tool_calls=["the action"])

    def run(self) -> AgentState:
        return asyncio.run(self.loop._handle_generating_state(self.agent_data, {"temperature": 1.0}))


def test_a_turn_may_use_the_whole_remaining_budget(monkeypatch):
    harness = TurnHarness(monkeypatch, tokens=TURN_TOKENS)

    state = harness.run()

    assert harness.generation.max_tokens == RESPONSE_LENGTH - USED
    assert state == AgentState.PROCESSING_TOOLS
    assert harness.loop.end_reason is None


def test_a_turn_that_spends_the_budget_ends_the_episode_by_budget(monkeypatch):
    harness = TurnHarness(monkeypatch, tokens=None)

    state = harness.run()

    assert state == AgentState.TERMINATED
    assert harness.loop.end_reason is EndReason.BUDGET


class FakeTokenizer:
    """Minimal word/tag tokenizer for testing soft wrap-up and forced </think> closing on CPU."""

    VOCAB = {
        "<think>": 100,
        "</think>": 101,
        "\n": 102,
        "\n\n": 103,
        "think": 104,
        "action": 105,
        "soft_a": 106,
        "soft_b": 107,
    }
    INV = {v: k for k, v in VOCAB.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "</think>":
            return [101]
        if text == "\n</think>\n\n":
            return [102, 101, 103]
        if text == PearAgentLoop.DEFAULT_THINK_SOFT_PROMPT or text == "SOFT_CUE":
            return [106, 107]
        return [104] * max(1, len(text.split()))

    def decode(self, ids: list[int]) -> str:
        return "".join(self.INV.get(i, "x") for i in ids)


class FakeToolParser:
    THINK_END = "</think>"

    def __init__(self) -> None:
        self.extracted_ids: list[list[int]] = []

    async def extract_tool_calls(self, response_ids: list[int], tools) -> tuple[str, list[str]]:
        self.extracted_ids.append(list(response_ids))
        # Valid action iff token 105 appears after token 101
        if 101 in response_ids:
            last_end = len(response_ids) - 1 - response_ids[::-1].index(101)
            if 105 in response_ids[last_end + 1 :]:
                return "combined_action_text", ["parsed_action"]
        return "partial_text", []

    async def parse(self, response_ids: list[int], tools):
        _, calls = await self.extract_tool_calls(response_ids, tools)
        return "text", calls


class ScriptedTwoPhaseGeneration:
    """Simulates ToolAgentLoop._handle_generating_state across phase 1 and phase 2 calls."""

    def __init__(self, responses: list[tuple[list[int], list[str]]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def __call__(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
        self.calls.append({"max_tokens": sampling_params["max_tokens"], "prompt_len": len(agent_data.prompt_ids)})
        toks, tool_calls = self.responses.pop(0)
        agent_data.assistant_turns += 1
        agent_data.response_ids = list(toks)
        agent_data.prompt_ids = list(agent_data.prompt_ids) + list(toks)
        agent_data.response_mask = list(agent_data.response_mask) + [1] * len(toks)
        if agent_data.response_logprobs is not None:
            agent_data.response_logprobs = list(agent_data.response_logprobs) + [-0.1] * len(toks)
        agent_data.tool_calls = list(tool_calls)
        agent_data.messages.append({"role": "assistant", "content": f"msg_{len(self.calls)}"})
        return AgentState.PROCESSING_TOOLS if tool_calls else AgentState.TERMINATED


class ForcedCloseHarness:
    """Minimal harness to test turn-0 unlimited thinking, guided soft wrap-up, and forced </think> fallback."""

    def __init__(
        self,
        monkeypatch,
        *,
        turn: int,
        responses: list[tuple[list[int], list[str]]],
        budget: int = 2000,
        wrapup_budget: int = 512,
        answer_budget: int = 512,
    ):
        monkeypatch.setenv("PEAR_LOG_TURNS", "0")
        monkeypatch.setenv("PEAR_TURN_THINK_BUDGET", str(budget))
        monkeypatch.setenv("PEAR_TURN_THINK_START_TURN", "1")
        monkeypatch.setenv("PEAR_TURN_WRAPUP_BUDGET", str(wrapup_budget))
        monkeypatch.setenv("PEAR_TURN_ANSWER_BUDGET", str(answer_budget))
        monkeypatch.delenv("PEAR_THINK_SOFT_PROMPT", raising=False)
        monkeypatch.delenv("PEAR_THINK_CLOSE_SUFFIX", raising=False)
        self.gen = ScriptedTwoPhaseGeneration(responses)
        monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", self.gen)

        self.loop = object.__new__(PearAgentLoop)
        self.loop.response_budget = RESPONSE_LENGTH
        self.loop.end_reason = None
        self.loop._mid_think_hinted_next = False
        self.loop.episode = types.SimpleNamespace(uid="ep1", env_args={"suite": "libero_10"}, num_chunks=turn)
        self.loop.tokenizer = FakeTokenizer()
        self.loop.tool_parser = FakeToolParser()
        self.loop.tool = types.SimpleNamespace(tool_schema="schema")
        self.loop.tools = {"libero": self.loop.tool}
        self.loop._build_assistant_message = lambda content, data: {"role": "assistant", "content": content}
        self.logged_turns: list[dict] = []

        async def capture_log_turn(agent_data, **kwargs):
            self.logged_turns.append(kwargs)

        self.loop._log_turn = capture_log_turn

        async def fake_merge(prompt_ids, token_ids, response_mask, response_logprobs=None, assistant_logprobs=None):
            merged_prompt = list(prompt_ids) + list(token_ids)
            merged_mask = list(response_mask) + [1] * len(token_ids)
            merged_lp = (
                list(response_logprobs) + list(assistant_logprobs)
                if response_logprobs is not None and assistant_logprobs is not None
                else None
            )
            return types.SimpleNamespace(token_ids=merged_prompt), merged_mask, merged_lp

        self.loop.ct_merge_assistant_token = fake_merge
        self.agent_data = types.SimpleNamespace(
            prompt_ids=[1, 2, 3],
            response_mask=[1] * 100,
            response_logprobs=[-0.5] * 100,
            response_ids=[],
            tool_calls=[],
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "obs"}],
            assistant_turns=turn,
        )

    def run(self) -> AgentState:
        async def _run():
            self.loop.loop = asyncio.get_running_loop()
            return await self.loop._handle_generating_state(self.agent_data, {"temperature": 1.0})

        return asyncio.run(_run())


def test_default_soft_prompt_omits_think_end_marker():
    assert "</think>" not in PearAgentLoop.DEFAULT_THINK_SOFT_PROMPT
    assert PearAgentLoop.DEFAULT_THINK_SOFT_PROMPT.endswith(":")
    assert "finish my reasoning now" not in PearAgentLoop.DEFAULT_THINK_SOFT_PROMPT.lower()


def test_turn_zero_keeps_unlimited_thinking(monkeypatch):
    # Turn 0 (< start_turn=1) gets the full remaining episode budget in a single call.
    harness = ForcedCloseHarness(monkeypatch, turn=0, responses=[([104] * 3500 + [101, 105], ["parsed_action"])])
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 1
    assert harness.gen.calls[0]["max_tokens"] == RESPONSE_LENGTH - 100


def test_turn_ge_1_fast_path_under_budget(monkeypatch):
    # Turn 1 finishes naturally under 2000 tokens -> single generation call, no soft prompt or forced close.
    harness = ForcedCloseHarness(monkeypatch, turn=1, responses=[([104] * 400 + [101, 105], ["parsed_action"])])
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 1
    assert harness.gen.calls[0]["max_tokens"] == 2000
    assert harness.agent_data.assistant_turns == 2
    assert harness.logged_turns[-1]["soft_think_prompted"] is False
    assert harness.logged_turns[-1]["forced_think_close"] is False


def test_turn_ge_1_guided_soft_wrapup_closes_naturally(monkeypatch):
    # Phase 1 hits 2000 tokens inside <think> -> injects soft wrap-up cue ([106, 107]) ->
    # Phase 2 concludes naturally, emits </think> (101) + action (105) without forced hard close!
    harness = ForcedCloseHarness(
        monkeypatch,
        turn=1,
        responses=[
            ([104] * 2000, []),
            ([104, 104, 101, 105, 105], ["parsed_action"]),
        ],
    )
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 2
    assert harness.gen.calls[0]["max_tokens"] == 2000
    assert harness.gen.calls[1]["max_tokens"] == 512
    assert harness.gen.calls[1]["prompt_len"] == 3 + 2000 + 2
    assert harness.agent_data.response_ids == [104] * 2000 + [106, 107] + [104, 104, 101, 105, 105]
    assert harness.agent_data.assistant_turns == 2
    assert len(harness.agent_data.messages) == 3
    assert harness.agent_data.messages[-1]["content"] == "combined_action_text"
    assert len(harness.agent_data.response_mask) == 100 + 2000 + 2 + 5
    assert len(harness.agent_data.response_logprobs) == len(harness.agent_data.response_mask)
    assert harness.logged_turns[-1]["soft_think_prompted"] is True
    assert harness.logged_turns[-1]["forced_think_close"] is False


def test_turn_ge_1_soft_wrapup_falls_back_to_forced_close_if_still_open(monkeypatch):
    # Phase 1 hits 2000 inside <think> -> soft cue ([106, 107]) -> Phase 2 still exhausts 512 inside <think> ->
    # Phase 3 injects \n</think>\n\n ([102, 101, 103]) and emits action.
    harness = ForcedCloseHarness(
        monkeypatch,
        turn=1,
        responses=[
            ([104] * 2000, []),
            ([104] * 512, []),
            ([105, 105], ["parsed_action"]),
        ],
    )
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 3
    assert harness.gen.calls[0]["max_tokens"] == 2000
    assert harness.gen.calls[1]["max_tokens"] == 512
    assert harness.gen.calls[2]["max_tokens"] == 512
    assert harness.gen.calls[2]["prompt_len"] == 3 + 2000 + 2 + 512 + 3
    assert harness.agent_data.response_ids == [104] * 2000 + [106, 107] + [104] * 512 + [102, 101, 103] + [105, 105]
    assert harness.agent_data.assistant_turns == 2
    assert len(harness.agent_data.messages) == 3
    assert len(harness.agent_data.response_mask) == 100 + 2000 + 2 + 512 + 3 + 2
    assert harness.logged_turns[-1]["soft_think_prompted"] is True
    assert harness.logged_turns[-1]["forced_think_close"] is True


def test_turn_ge_1_soft_wrapup_closes_think_mid_json_continues_without_duplicate_close(monkeypatch):
    # Phase 2 closes </think> at token 512 (cut mid-JSON) -> Phase 3 finishes JSON without injecting duplicate </think>.
    harness = ForcedCloseHarness(
        monkeypatch,
        turn=1,
        responses=[
            ([104] * 2000, []),
            ([104] * 511 + [101], []),
            ([105], ["parsed_action"]),
        ],
    )
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 3
    assert harness.gen.calls[2]["prompt_len"] == 3 + 2000 + 2 + 512
    assert harness.agent_data.response_ids == [104] * 2000 + [106, 107] + [104] * 511 + [101] + [105]
    assert harness.logged_turns[-1]["soft_think_prompted"] is True
    assert harness.logged_turns[-1]["forced_think_close"] is False


def test_turn_ge_1_legacy_hard_close_when_wrapup_budget_is_zero(monkeypatch):
    # Setting PEAR_TURN_WRAPUP_BUDGET=0 recovers the legacy 2-phase forced </think> close behavior.
    harness = ForcedCloseHarness(
        monkeypatch,
        turn=1,
        wrapup_budget=0,
        responses=[
            ([104] * 2000, []),
            ([105, 105], ["parsed_action"]),
        ],
    )
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 2
    assert harness.gen.calls[0]["max_tokens"] == 2000
    assert harness.gen.calls[1]["max_tokens"] == 512
    assert harness.gen.calls[1]["prompt_len"] == 3 + 2000 + 3
    assert harness.agent_data.response_ids == [104] * 2000 + [102, 101, 103] + [105, 105]
    assert harness.agent_data.assistant_turns == 2
    assert len(harness.agent_data.messages) == 3
    assert harness.agent_data.messages[-1]["content"] == "combined_action_text"
    assert len(harness.agent_data.response_mask) == 100 + 2000 + 3 + 2
    assert len(harness.agent_data.response_logprobs) == len(harness.agent_data.response_mask)
    assert harness.logged_turns[-1]["soft_think_prompted"] is False
    assert harness.logged_turns[-1]["forced_think_close"] is True


def test_turn_ge_1_continues_without_duplicate_close_if_already_closed(monkeypatch):
    # Turn 2 already emitted </think> (101) at token 1999 and got truncated mid-JSON -> skips soft cue & close suffix.
    harness = ForcedCloseHarness(
        monkeypatch,
        turn=2,
        responses=[
            ([104] * 1999 + [101], []),
            ([105], ["parsed_action"]),
        ],
    )
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 2
    assert harness.gen.calls[1]["prompt_len"] == 3 + 2000
    assert harness.agent_data.response_ids == [104] * 1999 + [101] + [105]
    assert harness.agent_data.assistant_turns == 3
    assert len(harness.agent_data.messages) == 3
    assert harness.logged_turns[-1]["soft_think_prompted"] is False
    assert harness.logged_turns[-1]["forced_think_close"] is False


def test_mid_turn_think_hint_modes_and_window(monkeypatch):
    for key in (
        "PEAR_MID_THINK_MODE",
        "PEAR_MID_THINK_START_TURN",
        "PEAR_MID_THINK_END_TURN",
        "PEAR_MID_THINK_EFFORT",
        "PEAR_MID_THINK_HINT",
        "PEAR_MID_THINK_STOPPED_HINT",
    ):
        monkeypatch.delenv(key, raising=False)

    # Disabled by default
    assert PearAgentLoop._mid_turn_think_hint(1, "reached") is None

    # Mode 'all' with middle window [1, 8]
    monkeypatch.setenv("PEAR_MID_THINK_MODE", "all")
    monkeypatch.setenv("PEAR_MID_THINK_START_TURN", "1")
    monkeypatch.setenv("PEAR_MID_THINK_END_TURN", "8")
    monkeypatch.setenv("PEAR_MID_THINK_EFFORT", "low")
    assert PearAgentLoop._mid_turn_think_hint(0, "reached") is None
    assert "set to low" in PearAgentLoop._mid_turn_think_hint(1, "reached")
    assert "set to low" in PearAgentLoop._mid_turn_think_hint(8, "stopped")
    assert PearAgentLoop._mid_turn_think_hint(9, "reached") is None

    # Mode 'adaptive': low effort in free space, lifts low in contact zone (z <= 12) or on phys feedback, recovery on stopped
    monkeypatch.setenv("PEAR_MID_THINK_MODE", "adaptive")
    monkeypatch.setenv("PEAR_MID_THINK_END_TURN", "0")
    monkeypatch.setenv("PEAR_MID_THINK_CONTACT_Z", "12.0")
    assert "set to low" in PearAgentLoop._mid_turn_think_hint(3, "reached", min_arm_z=22.0)
    assert PearAgentLoop._mid_turn_think_hint(3, "reached", min_arm_z=8.5) is None
    assert PearAgentLoop._mid_turn_think_hint(3, "reached", min_arm_z=22.0, has_phys_feedback=True) is None
    assert "stopped before reaching" in PearAgentLoop._mid_turn_think_hint(3, "stopped", min_arm_z=5.0)
    monkeypatch.setenv("PEAR_MID_THINK_STOPPED_HINT", "")
    assert PearAgentLoop._mid_turn_think_hint(3, "stopped", min_arm_z=5.0) is None


def test_physical_feedback_detects_empty_grasp_and_blocked_motion(monkeypatch):
    monkeypatch.setenv("PEAR_PHYS_FEEDBACK", "1")
    monkeypatch.setenv("PEAR_EMPTY_GRASP_WIDTH", "1.0")

    loop = object.__new__(PearAgentLoop)
    loop._consecutive_stopped = 0

    # Empty grasp: closed gripper from 8.0 down to 0.4
    prev_state = {"arm": {"x": 60.0, "y": -9.0, "z": 5.5}, "gripper": {"width": 8.0}}
    curr_state = {"arm": {"x": 60.0, "y": -9.0, "z": 5.5}, "gripper": {"width": 0.4}}
    close_action = {"arm": {"x": 0, "y": 0, "z": 0}, "gripper": {"width": -5}}
    note = loop._detect_physical_feedback(close_action, prev_state, curr_state, "reached")
    assert note is not None and "width=0.4 cm" in note

    # Normal successful grasp (width=4.2 cm): no warning
    good_state = {"arm": {"x": 60.0, "y": -9.0, "z": 5.5}, "gripper": {"width": 4.2}}
    assert loop._detect_physical_feedback(close_action, prev_state, good_state, "reached") is None

    # Jammed single stopped move (commanded 10cm, moved 0.5cm)
    loop._consecutive_stopped = 1
    jam_state = {"arm": {"x": 60.5, "y": -9.0, "z": 5.5}, "gripper": {"width": 4.2}}
    move_action = {"arm": {"x": 10, "y": 0, "z": 0}, "gripper": {"width": 0}}
    jam_note = loop._detect_physical_feedback(move_action, prev_state, jam_state, "stopped")
    assert jam_note is not None and "blocked" in jam_note

    # Disabled when PEAR_PHYS_FEEDBACK=0
    monkeypatch.setenv("PEAR_PHYS_FEEDBACK", "0")
    assert loop._detect_physical_feedback(close_action, prev_state, curr_state, "reached") is None


def test_append_mid_turn_hint_preserves_image_blocks():
    obs = [
        {"type": "text", "text": "state"},
        {"type": "text", "text": "[agentview]"},
        {"type": "image", "image": "IMG1"},
        {"type": "text", "text": "[wrist]"},
        {"type": "image", "image": "IMG2"},
    ]
    out = PearAgentLoop._append_mid_turn_hint(obs, "Be concise.")
    assert len(obs) == 5  # original list not mutated
    assert len(out) == 6
    assert out[-1] == {"type": "text", "text": "\nBe concise."}
    assert [b["image"] for b in out if b["type"] == "image"] == ["IMG1", "IMG2"]


def test_processing_tools_injects_mid_turn_hint_and_logs_flag(monkeypatch):
    monkeypatch.setenv("PEAR_MID_THINK_MODE", "adaptive")
    monkeypatch.setenv("PEAR_MID_THINK_START_TURN", "1")
    monkeypatch.delenv("PEAR_MID_THINK_END_TURN", raising=False)
    monkeypatch.delenv("PEAR_MID_THINK_HINT", raising=False)
    monkeypatch.delenv("PEAR_MID_THINK_STOPPED_HINT", raising=False)

    loop = object.__new__(PearAgentLoop)
    loop.end_reason = None
    loop._mid_think_hinted_next = False
    loop.episode = types.SimpleNamespace(
        uid="ep1",
        env_args={"suite": "libero_object"},
        num_chunks=0,
        done=False,
        update=lambda r: setattr(loop.episode, "num_chunks", loop.episode.num_chunks + 1),
    )

    class FakeTool:
        async def step(self, ep, action):
            return [{"type": "text", "text": "obs"}, {"type": "image", "image": "IMG"}], {
                "outcome": "reached",
                "done": False,
            }

    resumed_messages: list[dict] = []

    async def fake_resume(agent_data, message):
        resumed_messages.append(message)
        return AgentState.GENERATING

    loop.tool = FakeTool()
    loop._resume_generating = fake_resume
    agent_data = types.SimpleNamespace(
        tool_calls=[types.SimpleNamespace(arguments='{"arm": {"x": 1}}')],
        metrics={},
    )

    state = asyncio.run(loop._handle_processing_tools_state(agent_data))
    assert state == AgentState.GENERATING
    assert loop._mid_think_hinted_next is True
    assert len(resumed_messages) == 1
    assert resumed_messages[0]["content"][-1]["type"] == "text"
    assert "set to low" in resumed_messages[0]["content"][-1]["text"]
