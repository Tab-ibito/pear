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
    """Minimal word/tag tokenizer for testing forced </think> closing on CPU."""

    VOCAB = {
        "<think>": 100,
        "</think>": 101,
        "\n": 102,
        "\n\n": 103,
        "think": 104,
        "action": 105,
    }
    INV = {v: k for k, v in VOCAB.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "</think>":
            return [101]
        if text == "\n</think>\n\n":
            return [102, 101, 103]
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
    """Minimal harness to test turn-0 unlimited thinking and turn>=1 forced </think> closing."""

    def __init__(self, monkeypatch, *, turn: int, responses: list[tuple[list[int], list[str]]], budget: int = 2000):
        monkeypatch.setenv("PEAR_LOG_TURNS", "0")
        monkeypatch.setenv("PEAR_TURN_THINK_BUDGET", str(budget))
        monkeypatch.setenv("PEAR_TURN_THINK_START_TURN", "1")
        monkeypatch.setenv("PEAR_TURN_ANSWER_BUDGET", "512")
        self.gen = ScriptedTwoPhaseGeneration(responses)
        monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", self.gen)

        self.loop = object.__new__(PearAgentLoop)
        self.loop.response_budget = RESPONSE_LENGTH
        self.loop.end_reason = None
        self.loop.episode = types.SimpleNamespace(uid="ep1", env_args={"suite": "libero_10"}, num_chunks=turn)
        self.loop.tokenizer = FakeTokenizer()
        self.loop.tool_parser = FakeToolParser()
        self.loop.tool = types.SimpleNamespace(tool_schema="schema")
        self.loop.tools = {"libero": self.loop.tool}
        self.loop._build_assistant_message = lambda content, data: {"role": "assistant", "content": content}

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


def test_turn_zero_keeps_unlimited_thinking(monkeypatch):
    # Turn 0 (< start_turn=1) gets the full remaining episode budget in a single call.
    harness = ForcedCloseHarness(monkeypatch, turn=0, responses=[([104] * 3500 + [101, 105], ["parsed_action"])])
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 1
    assert harness.gen.calls[0]["max_tokens"] == RESPONSE_LENGTH - 100


def test_turn_ge_1_fast_path_under_budget(monkeypatch):
    # Turn 1 finishes naturally under 2000 tokens -> single generation call, no forced close.
    harness = ForcedCloseHarness(monkeypatch, turn=1, responses=[([104] * 400 + [101, 105], ["parsed_action"])])
    state = harness.run()

    assert state == AgentState.PROCESSING_TOOLS
    assert len(harness.gen.calls) == 1
    assert harness.gen.calls[0]["max_tokens"] == 2000
    assert harness.agent_data.assistant_turns == 2


def test_turn_ge_1_forces_think_close_at_2000_tokens(monkeypatch):
    # Turn 1 hits 2000 tokens still inside <think> (no 101) -> injects \n</think>\n\n ([102, 101, 103]) -> phase 2 emits action.
    harness = ForcedCloseHarness(
        monkeypatch,
        turn=1,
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
    # Phase 2 prompt includes original prompt (3) + phase1 (2000) + forced close suffix (3)
    assert harness.gen.calls[1]["prompt_len"] == 3 + 2000 + 3
    # Combined response_ids contains phase1 + forced close + phase2
    assert harness.agent_data.response_ids == [104] * 2000 + [102, 101, 103] + [105, 105]
    # Single assistant turn & single assistant message appended
    assert harness.agent_data.assistant_turns == 2
    assert len(harness.agent_data.messages) == 3
    assert harness.agent_data.messages[-1]["content"] == "combined_action_text"
    assert len(harness.agent_data.response_mask) == 100 + 2000 + 3 + 2
    assert len(harness.agent_data.response_logprobs) == len(harness.agent_data.response_mask)


def test_turn_ge_1_continues_without_duplicate_close_if_already_closed(monkeypatch):
    # Turn 2 already emitted </think> (101) at token 1995 and got truncated mid-JSON -> phase 2 continues directly.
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
    # No duplicate </think> injected: phase 2 prompt is original (3) + phase1 (2000)
    assert harness.gen.calls[1]["prompt_len"] == 3 + 2000
    assert harness.agent_data.response_ids == [104] * 1999 + [101] + [105]
    assert harness.agent_data.assistant_turns == 3
    assert len(harness.agent_data.messages) == 3
