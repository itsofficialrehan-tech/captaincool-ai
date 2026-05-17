"""
orchestrator.py — CaptainCool AI v3.0
Optimized multi-agent debate pipeline with free-tier stability.

AGENT MODEL MAP:
  Stage 1: Strategist       → Gemini 2.5 Flash
  Stage 2: Stats Analyst    → Gemini 2.5 Flash + tools
  Stage 3: Devil's Advocate → Gemini 2.5 Flash Lite
  Stage 4: Strategist Rev.  → Gemini 2.5 Flash
  Stage 5: Commentator      → LOCAL (no API call)
  Stage 6: Oracle           → LOCAL JSON synthesis (no API call)

Total Gemini calls: 4 (down from 6-8) → ~50-60% token reduction
"""

import asyncio
import json
import time
from typing import Any, AsyncGenerator, Dict

import prompts
from gemini_manager import (
    compress_debate_history,
    get_health_status,
    get_local_commentator,
    get_local_fallback_strategy,
    get_local_oracle_decision,
    managed_chat_round,
    managed_generate,
    _get_client,
    _extract_text,
    _wait_for_rate_limit,
)
from google.genai import types
from tools import CRICKET_TOOLS, execute_tool

# ─────────────────────────────────────────────────────────────────────────────
# MODEL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

MODEL_FLASH      = "gemini-2.5-flash"       # Strategist + Stats
MODEL_FLASH_LITE = "gemini-2.5-flash-lite"  # Devil's Advocate (cheaper)

# Token output limits per agent (keep responses concise)
MAX_TOKENS_STRATEGIST = 512
MAX_TOKENS_STATS      = 512
MAX_TOKENS_DEVIL      = 400
MAX_TOKENS_REVISION   = 400

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _sse(data: dict) -> str:
    """Format a dict as an SSE data line."""
    return f"data: {json.dumps(data)}\n\n"


def _stage_event(msg: str, stage: int) -> str:
    return _sse({"agent": "system", "message": msg, "type": "stage", "stage": stage})


def _health_event() -> str:
    return _sse({"agent": "system", "type": "health", "data": get_health_status()})


# ─────────────────────────────────────────────────────────────────────────────
# AGENT RUNNERS
# ─────────────────────────────────────────────────────────────────────────────

async def _run_agent(
    model: str,
    system_prompt: str,
    user_content: str,
    agent_label: str,
    max_tokens: int = 512,
    match_state: Dict = None,
    fallback_agent: str = None,
) -> str:
    """
    Run a simple non-tool agent with managed_generate.
    Falls back to local template if all retries fail.
    """
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.8,
        max_output_tokens=max_tokens,
    )
    success, text = await managed_generate(
        model=model,
        contents=user_content,
        config=config,
        agent_label=agent_label,
    )
    if success and text:
        return text

    # Gemini failed — use local fallback
    if fallback_agent and match_state:
        return get_local_fallback_strategy(match_state, fallback_agent)
    return f"[{agent_label} — tactical engine offline. Core strategy holds.]"


async def _run_stats_agent_with_tools(
    model: str,
    match_state: str,
    strat_msg: str,
    match_state_dict: Dict,
):
    """
    Run Stats Analyst agent with real tool calling.
    Yields event dicts. Returns (events_list, stats_msg_str).
    """
    events    = []
    stats_msg = ""

    try:
        config = types.GenerateContentConfig(
            tools=CRICKET_TOOLS,
            system_instruction=prompts.STATS_ANALYST_PROMPT,
            temperature=0.5,
            max_output_tokens=MAX_TOKENS_STATS,
        )

        await _wait_for_rate_limit()
        client = _get_client()
        chat   = client.aio.chats.create(model=model, config=config)

        # Compressed user message — strip verbose state, keep essentials
        user_msg = (
            f"MATCH: {match_state_dict.get('batting_team')} vs {match_state_dict.get('bowling_team')}, "
            f"inn{match_state_dict.get('innings')}, "
            f"{match_state_dict.get('runs')}/{match_state_dict.get('wickets')} after {match_state_dict.get('overs_completed')} overs, "
            f"target={match_state_dict.get('target')}, venue={match_state_dict.get('venue')}, "
            f"dew={match_state_dict.get('dew_factor')}, striker={match_state_dict.get('striker')}, "
            f"bowler={match_state_dict.get('current_bowler')}\n\n"
            f"STRATEGY SUMMARY: {strat_msg[:400]}\n\n"
            "Analyze with 2 tools, then give your verdict."
        )

        ok, response = await managed_chat_round(chat, user_msg, "Stats Analyst")
        if not ok:
            return events, get_local_fallback_strategy(match_state_dict, "stats")

        # Tool loop — max 4 rounds to avoid runaway calls
        max_rounds = 4
        for round_num in range(max_rounds):
            fn_calls = getattr(response, "function_calls", None) or []
            if not fn_calls:
                break

            tool_responses = []
            for fn in fn_calls:
                tool_name = fn.name
                try:
                    tool_args = dict(fn.args) if fn.args else {}
                except Exception:
                    tool_args = {}

                print(f"[TOOL] {tool_name}({list(tool_args.keys())})")
                events.append({
                    "agent": "tool_call",
                    "message": f"🔧 {tool_name}({', '.join(f'{k}={repr(v)[:30]}' for k, v in tool_args.items())})",
                    "type": "tool_call",
                    "tool_name": tool_name,
                })

                result = execute_tool(tool_name, tool_args)

                events.append({
                    "agent": "tool_result",
                    "message": json.dumps(result, indent=1),
                    "type": "tool_result",
                    "tool_name": tool_name,
                })

                tool_responses.append(
                    types.Part.from_function_response(name=tool_name, response=result)
                )

            ok, response = await managed_chat_round(chat, tool_responses, "Stats Tools")
            if not ok:
                break

        stats_msg = _extract_text(response) if response else ""
        if not stats_msg:
            stats_msg = get_local_fallback_strategy(match_state_dict, "stats")

    except Exception as e:
        print(f"[ERROR] Stats agent failed: {e}")
        stats_msg = get_local_fallback_strategy(match_state_dict, "stats")

    return events, stats_msg


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DEBATE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

async def run_debate(match_state: Dict[str, Any]) -> AsyncGenerator[str, None]:
    """
    Optimized 6-stage debate pipeline:
      1. Strategist (Gemini Flash)
      2. Stats Analyst with tools (Gemini Flash)
      3. Devil's Advocate (Gemini Flash Lite)
      4. Strategist Revision (Gemini Flash)
      5. Commentator (LOCAL — no API)
      6. Oracle (LOCAL JSON — no API)

    Gemini calls: 4 | Token reduction: ~60% vs v2.0
    Executed in a non-blocking background queue with active 15s keepalives.
    """
    queue = asyncio.Queue()

    async def debate_runner():
        try:
            state_str = json.dumps(match_state, indent=1)

            await queue.put(_sse({"agent": "system", "message": "⚡ Activating CaptainCool AI — Gemini Multi-Agent War Room…", "type": "system"}))
            await queue.put(_health_event())
            await asyncio.sleep(0.2)

            debate_history = (
                f"MATCH: {match_state.get('batting_team')} vs {match_state.get('bowling_team')}, "
                f"inn{match_state.get('innings')}, "
                f"{match_state.get('runs')}/{match_state.get('wickets')} "
                f"after {match_state.get('overs_completed')} overs, "
                f"target={match_state.get('target')}\n\n"
            )

            strat_msg = revision_msg = stats_msg = devil_msg = comm_msg = ""

            # ── STAGE 1: STRATEGIST ───────────────────────────────────────────────────
            await queue.put(_stage_event("🎯 Strategist Agent initializing tactical assessment…", 1))
            await asyncio.sleep(0.1)

            strat_msg = await _run_agent(
                model=MODEL_FLASH,
                system_prompt=prompts.STRATEGIST_PROMPT,
                user_content=(
                    f"MATCH STATE:\n"
                    f"Teams: {match_state.get('batting_team')} (batting) vs {match_state.get('bowling_team')}\n"
                    f"Score: {match_state.get('runs')}/{match_state.get('wickets')} after {match_state.get('overs_completed')} overs\n"
                    f"Target: {match_state.get('target')} | Venue: {match_state.get('venue')}\n"
                    f"Dew: {match_state.get('dew_factor')} | Striker: {match_state.get('striker')} | "
                    f"Bowler: {match_state.get('current_bowler')}\n"
                    f"Available: {', '.join(match_state.get('available_bowlers', []))}\n"
                    f"Impact player: {match_state.get('impact_player_name')} "
                    f"(available={match_state.get('impact_player_available')})\n\n"
                    "Provide your tactical decision."
                ),
                agent_label="Strategist",
                max_tokens=MAX_TOKENS_STRATEGIST,
                match_state=match_state,
                fallback_agent="strategist",
            )

            await queue.put(_sse({"agent": "strategist", "message": strat_msg, "type": "message", "stage": 1}))
            debate_history += f"STRATEGIST:\n{strat_msg}\n\n"
            await asyncio.sleep(0.4)

            # ── STAGE 2: STATS ANALYST (with tools) ──────────────────────────────────
            await queue.put(_stage_event("📊 Stats Analyst deploying data tools…", 2))
            await asyncio.sleep(0.1)

            tool_events, stats_msg = await _run_stats_agent_with_tools(
                model=MODEL_FLASH,
                match_state=state_str,
                strat_msg=strat_msg,
                match_state_dict=match_state,
            )

            for evt in tool_events:
                await queue.put(_sse(evt))
                await asyncio.sleep(0.1)

            await queue.put(_sse({"agent": "stats_analyst", "message": stats_msg, "type": "message", "stage": 2}))
            debate_history += f"STATS ANALYST:\n{stats_msg}\n\n"
            await asyncio.sleep(0.4)

            # ── STAGE 3: DEVIL'S ADVOCATE ─────────────────────────────────────────────
            await queue.put(_stage_event("🔴 Devil's Advocate entering the war room…", 3))
            await asyncio.sleep(0.1)

            # Compress history before feeding to Devil's Advocate
            compressed = compress_debate_history(debate_history)

            devil_msg = await _run_agent(
                model=MODEL_FLASH_LITE,
                system_prompt=prompts.DEVILS_ADVOCATE_PROMPT,
                user_content=f"DEBATE SO FAR:\n{compressed}\n\nChallenge the strategy.",
                agent_label="Devil's Advocate",
                max_tokens=MAX_TOKENS_DEVIL,
                match_state=match_state,
                fallback_agent="devils_advocate",
            )

            await queue.put(_sse({"agent": "devils_advocate", "message": devil_msg, "type": "message", "stage": 3}))
            debate_history += f"DEVIL'S ADVOCATE:\n{devil_msg}\n\n"
            await asyncio.sleep(0.4)

            # ── STAGE 4: STRATEGIST REVISION ──────────────────────────────────────────
            await queue.put(_stage_event("🔄 Strategist revising under pressure…", 4))
            await asyncio.sleep(0.1)

            revision_msg = await _run_agent(
                model=MODEL_FLASH,
                system_prompt=prompts.STRATEGIST_REVISION_PROMPT,
                user_content=(
                    f"YOUR PLAN:\n{strat_msg[:300]}\n\n"
                    f"STATS SAID:\n{stats_msg[:300]}\n\n"
                    f"DEVIL ATTACKED:\n{devil_msg[:300]}\n\n"
                    "Revise or defend your plan."
                ),
                agent_label="Strategist Revision",
                max_tokens=MAX_TOKENS_REVISION,
                match_state=match_state,
                fallback_agent="strategist",
            )

            await queue.put(_sse({"agent": "strategist_revision", "message": revision_msg, "type": "message", "stage": 4}))
            debate_history += f"STRATEGIST REVISED:\n{revision_msg}\n\n"
            await asyncio.sleep(0.3)

            # ── STAGE 5: COMMENTATOR (LOCAL — no Gemini call) ─────────────────────────
            await queue.put(_stage_event("🎙️ Commentator narrating the tactical drama…", 5))
            await asyncio.sleep(0.2)

            comm_msg = get_local_commentator(strat_msg, stats_msg, devil_msg, revision_msg, match_state)
            await queue.put(_sse({"agent": "commentator", "message": comm_msg, "type": "message", "stage": 5}))
            await asyncio.sleep(0.3)

            # ── STAGE 6: ORACLE (LOCAL JSON synthesis — no Gemini call) ───────────────
            await queue.put(_stage_event("⚙️ Oracle synthesizing final decision…", 6))
            await asyncio.sleep(0.2)

            synth_msg = ""
            oracle_used_gemini = False

            # First try: local synthesis (fast, no quota)
            synth_msg = get_local_oracle_decision(match_state, strat_msg, stats_msg, devil_msg, revision_msg)

            # Validate JSON
            try:
                json.loads(synth_msg)
            except Exception:
                # Fallback: try Gemini Oracle once
                try:
                    compressed_debate = compress_debate_history(debate_history)
                    oracle_config = types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.3,
                        max_output_tokens=600,
                    )
                    oracle_prompt = (
                        prompts.FINAL_SYNTHESIZER_PROMPT
                        + f"\n\nDEBATE SUMMARY:\n{compressed_debate[:1500]}"
                        + "\n\nReturn ONLY valid JSON."
                    )
                    ok, text = await managed_generate(
                        model=MODEL_FLASH,
                        contents=oracle_prompt,
                        config=oracle_config,
                        agent_label="Oracle",
                        use_cache=False,
                    )
                    if ok and text:
                        clean = text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
                        json.loads(clean)   # validate
                        synth_msg = clean
                        oracle_used_gemini = True
                except Exception as e:
                    print(f"[Oracle Gemini fallback failed: {e}] Using local synthesis.")
                    synth_msg = get_local_oracle_decision(match_state, strat_msg, stats_msg, devil_msg, revision_msg)

            await queue.put(_sse({
                "agent":   "oracle",
                "type":    "analytics",
                "message": synth_msg,
                "stage":   6,
                "source":  "gemini" if oracle_used_gemini else "local",
            }))

            await queue.put(_health_event())
            await queue.put(_sse({"agent": "system", "message": "✅ Analysis complete. Captain's decision locked.", "type": "complete"}))
            await queue.put(None)
        except Exception as err:
            await queue.put(err)

    async def heartbeat_runner():
        try:
            while True:
                await asyncio.sleep(15.0)
                await queue.put(": keepalive\n\n")
        except asyncio.CancelledError:
            pass

    runner_task = asyncio.create_task(debate_runner())
    hb_task = asyncio.create_task(heartbeat_runner())

    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                print(f"[CRITICAL ERROR] Debate pipeline failed: {item}")
                yield _sse({
                    "agent": "system",
                    "type": "system",
                    "message": "⚠️ War room tactical engine experienced a critical failure. Standby.",
                })
                break
            yield item
    finally:
        runner_task.cancel()
        hb_task.cancel()
        await asyncio.gather(runner_task, hb_task, return_exceptions=True)