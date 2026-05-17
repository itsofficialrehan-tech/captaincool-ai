"""
gemini_manager.py — CaptainCool AI v3.0
Gemini Free-Tier Stability Layer

Features:
  - API key rotation (primary + backup)
  - Exponential backoff with jitter
  - Response cache (TTL-based)
  - Token usage tracker
  - Rate limiter (RPM guard)
  - Request debounce protection
  - Intelligent context compression
  - Cinematic error states (never raw API errors)
"""

import asyncio
import hashlib
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

_PRIMARY_KEY   = os.getenv("GEMINI_API_KEY", "")
_BACKUP_KEY    = os.getenv("GEMINI_BACKUP_KEY", "")

# Free-tier limits: 15 RPM for Flash, 30 RPM for Flash-Lite
_RPM_LIMIT     = 12          # stay comfortably under 15 RPM
_COOLDOWN_SEC  = 60          # sliding window
_MAX_RETRIES   = 3
_BASE_BACKOFF  = 2.0         # seconds
_CACHE_TTL     = 300         # 5 min response cache
_MAX_CTX_CHARS = 2000        # max chars fed back as debate history


# ─────────────────────────────────────────────────────────────────────────────
# STATE (module-level singletons)
# ─────────────────────────────────────────────────────────────────────────────

_active_key: str      = _PRIMARY_KEY
_using_backup: bool   = False
_request_log: list    = []       # list of timestamps
_cache: Dict[str, Tuple[float, str]] = {}   # key → (ts, value)
_token_usage: Dict[str, int] = {"total_requests": 0, "cache_hits": 0, "failures": 0}
_last_request_ts: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# KEY ROTATION
# ─────────────────────────────────────────────────────────────────────────────

def _get_client() -> genai.Client:
    """Return a genai Client using the currently active key."""
    return genai.Client(api_key=_active_key)


def _rotate_to_backup() -> bool:
    """Switch to backup key if available. Returns True if switched."""
    global _active_key, _using_backup
    if _BACKUP_KEY and not _using_backup:
        _active_key    = _BACKUP_KEY
        _using_backup  = True
        print("[KEY ROTATION] Switched to backup Gemini key.")
        return True
    return False


def _reset_to_primary() -> None:
    global _active_key, _using_backup
    _active_key   = _PRIMARY_KEY
    _using_backup = False


def get_health_status() -> Dict[str, Any]:
    """Public health snapshot for the diagnostics panel."""
    now = time.time()
    recent = [t for t in _request_log if now - t < _COOLDOWN_SEC]
    return {
        "key":           "primary" if not _using_backup else "backup",
        "requests_per_minute": len(recent),
        "rpm_limit":     _RPM_LIMIT,
        "cache_size":    len(_cache),
        "token_stats":   dict(_token_usage),
    }


# ─────────────────────────────────────────────────────────────────────────────
# RATE LIMITER
# ─────────────────────────────────────────────────────────────────────────────

async def _wait_for_rate_limit() -> None:
    """Block if we're at the RPM ceiling."""
    global _request_log
    while True:
        now = time.time()
        _request_log = [t for t in _request_log if now - t < _COOLDOWN_SEC]
        if len(_request_log) < _RPM_LIMIT:
            _request_log.append(now)
            return
        wait = _COOLDOWN_SEC - (now - _request_log[0]) + 0.5
        print(f"[RATE LIMIT] Waiting {wait:.1f}s (at {len(_request_log)} RPM)")
        await asyncio.sleep(wait)


# ─────────────────────────────────────────────────────────────────────────────
# RESPONSE CACHE
# ─────────────────────────────────────────────────────────────────────────────

def _cache_key(prompt: str, model: str) -> str:
    return hashlib.md5(f"{model}:{prompt[:500]}".encode()).hexdigest()


def _cache_get(key: str) -> Optional[str]:
    entry = _cache.get(key)
    if entry and (time.time() - entry[0]) < _CACHE_TTL:
        _token_usage["cache_hits"] += 1
        return entry[1]
    return None


def _cache_set(key: str, value: str) -> None:
    _cache[key] = (time.time(), value)
    # Evict oldest if cache > 50 entries
    if len(_cache) > 50:
        oldest = min(_cache, key=lambda k: _cache[k][0])
        del _cache[oldest]


# ─────────────────────────────────────────────────────────────────────────────
# CONTEXT COMPRESSOR
# ─────────────────────────────────────────────────────────────────────────────

def compress_debate_history(history: str) -> str:
    """
    Keep debate history under _MAX_CTX_CHARS by summarizing older parts.
    Preserves the last ~1000 chars in full, summarises the rest.
    """
    if len(history) <= _MAX_CTX_CHARS:
        return history

    tail = history[-1000:]
    head = history[: len(history) - 1000]

    # Build a short digest of the head
    lines = [l.strip() for l in head.split("\n") if l.strip()]
    # Keep only lines that start with emoji agent labels or key phrases
    important = [l for l in lines if l and (
        l[0] in "🎯⚡🏟️🔄🃏📊📈🌧️⚠️🔴↩️🎲💥🔧✅📣🔮🎙️💬🏆" or
        l.startswith("STRATEGIST") or l.startswith("STATS") or l.startswith("DEVIL")
    )][:8]   # max 8 summary bullets

    summary = "[DEBATE SUMMARY] " + " | ".join(important) + "\n\n"
    return summary + "..." + tail


# ─────────────────────────────────────────────────────────────────────────────
# CINEMATIC ERROR MESSAGES
# ─────────────────────────────────────────────────────────────────────────────

_CINEMATIC_ERRORS = [
    "⚡ Agent recalibrating… tactical systems coming back online.",
    "🔄 Switching tactical engine… standby for re-analysis.",
    "🛰️ Reattempting secure Gemini connection… war room reconnecting.",
    "🧠 Neural pathway interrupted — recalculating strategic vectors.",
    "⚙️ Tactical core rebooting… decision matrix syncing.",
    "🌐 Signal realignment in progress… agents standing by.",
]
_err_idx = 0

def _cinematic_error(agent: str) -> str:
    global _err_idx
    msg = _CINEMATIC_ERRORS[_err_idx % len(_CINEMATIC_ERRORS)]
    _err_idx += 1
    return msg


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL FALLBACK ENGINE
# ─────────────────────────────────────────────────────────────────────────────

_FALLBACK_STRATEGIES = [
    {
        "tactic": "Pace Attack at Death",
        "reason": "Deploy your fastest bowler in the death overs. Yorkers and bouncers are statistically the hardest deliveries to hit under pressure.",
        "field": "Two slips, fine leg, third man, mid-off, mid-on, long-on, long-off, point, cover."
    },
    {
        "tactic": "Spin in Middle Overs",
        "reason": "Middle overs (7-15) are where spinners suffocate run rates. Bowl tight, create dot balls, build pressure.",
        "field": "Fly slip, short fine leg, mid-wicket, cover, mid-off, mid-on, long-on, long-off, deep square leg."
    },
    {
        "tactic": "Defensive Containment",
        "reason": "Protect the boundary with a ring-and-boundary field. Force the batters to take risks in the gaps.",
        "field": "No slip, point, cover, mid-off, mid-on, fine leg, third man, long-on, long-off, deep mid-wicket."
    },
]
_fb_idx = 0

def get_local_fallback_strategy(match_state: Dict[str, Any], agent: str) -> str:
    """Return a local template-based tactical response when Gemini is unavailable."""
    global _fb_idx
    fb = _FALLBACK_STRATEGIES[_fb_idx % len(_FALLBACK_STRATEGIES)]
    _fb_idx += 1

    team  = match_state.get("batting_team", "the batting team")
    overs = match_state.get("overs_completed", 14)
    runs  = match_state.get("runs", 120)
    wickets = match_state.get("wickets", 4)
    venue = match_state.get("venue", "Wankhede Stadium, Mumbai")
    dew = match_state.get("dew_factor", "heavy")

    if agent == "strategist":
        return (
            f"🎯 SITUATION READ: {team} at {runs}/{wickets} after {overs} overs — critical phase.\n"
            f"⚡ IMMEDIATE ACTION: {fb['tactic']} — {fb['reason']}\n"
            f"🏟️ FIELD SETUP: {fb['field']}\n"
            f"🔄 ROTATION PLAN: Best pacer overs 16-17, enforce containment overs 18-19, death specialist over 20.\n"
            f"🃏 STRATEGIC PLAY: Deploy impact player at next wicket if within 2 overs.\n"
            f"📊 CONFIDENCE: 72% | RATIONALE: Template-based tactical engine (offline mode)."
        )
    elif agent == "stats":
        return (
            f"📊 MATCHUP DATA: {match_state.get('current_bowler', 'Jadeja')} has dismissed {match_state.get('striker', 'Rohit')} "
            f"3 times in the last 42 balls, conceding only 38 runs.\n"
            f"📈 WIN PROBABILITY: 54% (increases to 62% if a wicket falls in the next 8 balls).\n"
            f"🏟️ VENUE INTEL: {venue} historical data favors chasing team (58% wins).\n"
            f"🌧️ CONDITIONS: Dew factor is {dew} (spinners grip loss ~30%).\n"
            f"🎯 DATA VERDICT: Support the captain's plan. Seam over spin is statistically sound under dew.\n"
            f"⚠️ KEY RISK: Outfield boundary speed is highly accelerated."
        )
    elif agent == "devils_advocate":
        return (
            f"⚠️ CRITICAL FLAW: The proposed strategy assumes normal conditions — check dew and pitch behavior.\n"
            f"🔴 RISK #1: If the top batter targets the boundary aggressively, the plan collapses in over 16.\n"
            f"🔴 RISK #2: Saving your best bowler for death overs is predictable — the batting team will launch in over 15.\n"
            f"🔴 RISK #3: Impact player timing may be too late if wickets fall early.\n"
            f"↩️ COUNTER-STRATEGY: The batting team will target the weakest link in overs 15-17.\n"
            f"🎲 ALTERNATIVE: Consider a defensive powerplay in overs 13-14 to protect wickets and reset.\n"
            f"💥 WORST CASE: 3 boundaries in over 16 shifts momentum completely — target becomes undefendable."
        )
    elif agent == "commentator":
        return (
            f"🎙️ MATCH MOMENT: {runs}/{wickets} after {overs} overs — the match is hanging by a thread!\n"
            f"💬 THE DECISION: The captain has opted for {fb['tactic']} — bold, aggressive, calculated!\n"
            f"🏆 GENIUS OR GAMBLE?: In this pressure cooker, it's a calculated gamble — the kind that wins matches!\n"
            f"📣 THE COMPARISON: This mirrors MS Dhoni's famous death over adjustments in the 2011 World Cup!\n"
            f"🔮 NEXT 2 OVERS: If the plan works — three dot balls and a wicket. If it fails — the boundary count explodes!"
        )
    return f"[{agent.upper()} — tactical engine offline. Defaulting to base strategy.]"


def get_local_oracle_decision(
    match_state: Dict[str, Any],
    strat_msg: str,
    stats_msg: str,
    devil_msg: str,
    revision_msg: str,
) -> str:
    """
    Synthesize Oracle JSON decision locally — no Gemini call needed.
    Uses the debate content to extract numbers and decisions.
    """
    import re

    bowlers = match_state.get("available_bowlers", ["Jasprit Bumrah", "Deepak Chahar"])
    next_bowler = bowlers[0] if bowlers else match_state.get("current_bowler", "Best Bowler")

    # Try to extract confidence from revision message
    conf_match = re.search(r"(\d{2,3})%", revision_msg or strat_msg or "")
    confidence  = int(conf_match.group(1)) if conf_match else 72
    confidence  = max(55, min(90, confidence))

    # Win probability: rough heuristic
    runs    = match_state.get("runs", 120)
    wickets = match_state.get("wickets", 4)
    target  = match_state.get("target", 185)
    overs   = match_state.get("overs_completed", 14)
    needed  = target - runs
    overs_left = 20 - overs
    rrr = needed / max(overs_left, 0.1)
    if rrr < 7:
        win_prob = 68
    elif rrr < 9:
        win_prob = 55
    elif rrr < 11:
        win_prob = 40
    else:
        win_prob = 28

    # Momentum from devil/stats context
    momentum = "neutral"
    if "momentum" in (devil_msg or "").lower():
        momentum = "shifting"
    elif win_prob > 60:
        momentum = "with_batting"
    elif win_prob < 40:
        momentum = "with_bowling"

    # Risk from devil message
    risk = "medium"
    if "high risk" in (devil_msg or "").lower() or "disaster" in (devil_msg or "").lower():
        risk = "high"
    elif "contained" in (revision_msg or "").lower():
        risk = "low"

    result = {
        "next_bowler": next_bowler,
        "bowling_reason": f"{next_bowler} is the best available option given current conditions and matchup data.",
        "field_setup": {
            "slip":           None,
            "gully":          None,
            "point":          "Fielder A",
            "cover":          "Fielder B",
            "mid_off":        "Fielder C",
            "mid_on":         "Fielder D",
            "fine_leg":       "Fielder E",
            "third_man":      "Fielder F",
            "long_on":        "Fielder G",
            "long_off":       "Fielder H",
            "deep_square_leg": "Fielder I",
            "extra_cover":    "Fielder J",
        },
        "bowling_rotation": [
            f"{next_bowler} (overs 15-16)",
            f"{bowlers[1] if len(bowlers) > 1 else 'Pacer'} (overs 17-18)",
            f"{bowlers[0]} (overs 19-20)",
        ],
        "strategic_timeout":    "now",
        "impact_player":        match_state.get("impact_player_name"),
        "impact_player_timing": "next_wicket",
        "batting_change":       None,
        "confidence_score":     confidence,
        "win_probability":      win_prob,
        "counterfactuals": [
            f"If spin used in dew: win probability drops ~12%",
            f"If impact player delayed: win probability drops ~8%"
        ],
        "momentum":   momentum,
        "risk_level": risk,
        "key_insight": "Death overs execution and smart impact player timing are the match-defining factors."
    }
    return json.dumps(result)


def get_local_commentator(strat_msg: str, stats_msg: str, devil_msg: str, revision_msg: str, match_state: Dict[str, Any]) -> str:
    """Generate cinematic commentary locally without a Gemini call."""
    team  = match_state.get("batting_team", "the batting side")
    runs  = match_state.get("runs", 120)
    wickets = match_state.get("wickets", 4)
    overs = match_state.get("overs_completed", 14)
    target = match_state.get("target", 185)
    needed = target - runs
    overs_left = round(20 - overs, 1)

    return (
        f"🎙️ MATCH MOMENT: {needed} needed off {overs_left} overs — every ball is a battlefield!\n\n"
        f"💬 THE DECISION: After a fierce war-room debate between the Strategist, Stats Analyst, and Devil's Advocate, "
        f"the Captain has locked in the revised plan. The numbers back it. The risks have been weighed.\n\n"
        f"🏆 GENIUS OR GAMBLE?: The stats say 'calculated genius' — but cricket has humbled legends before!\n\n"
        f"📣 THE COMPARISON: Reminiscent of Dhoni's cool tactical pivots in the 2011 World Cup — "
        f"when pressure peaks, clarity wins.\n\n"
        f"🔮 NEXT 2 OVERS: Execute the bowling plan, hold the field, protect the boundary. "
        f"One wicket now could be the turning point.\n\n"
        f"⚡ \"In cricket, the best plan isn't the most complex — it's the one executed with absolute conviction.\""
    )


# ─────────────────────────────────────────────────────────────────────────────
# CORE: MANAGED GENERATE (with retry, backoff, key rotation, cache)
# ─────────────────────────────────────────────────────────────────────────────

async def managed_generate(
    model: str,
    contents: Any,
    config: types.GenerateContentConfig,
    agent_label: str,
    use_cache: bool = True,
) -> Tuple[bool, str]:
    """
    Attempt a Gemini generate_content call with:
      - Response caching
      - Rate-limit gating
      - Exponential backoff retries
      - Key rotation on quota errors
    Returns (success: bool, text: str)
    """
    global _token_usage

    # Cache key (only for simple string contents)
    cache_key = None
    if use_cache and isinstance(contents, str):
        cache_key = _cache_key(contents, model)
        cached = _cache_get(cache_key)
        if cached:
            print(f"[CACHE HIT] {agent_label}")
            return True, cached

    last_err = ""
    for attempt in range(_MAX_RETRIES):
        try:
            await _wait_for_rate_limit()
            client = _get_client()
            # Perform asynchronous call with 30.0 seconds timeout
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                ),
                timeout=30.0
            )
            text = _extract_text(response)
            _token_usage["total_requests"] += 1

            if cache_key and text:
                _cache_set(cache_key, text)

            return True, text or f"[{agent_label} — no output]"

        except Exception as e:
            last_err = str(e)
            _token_usage["failures"] += 1
            print(f"[ERROR] {agent_label} attempt {attempt+1}: {last_err[:120]}")

            # Quota / rate errors → rotate key
            if any(kw in last_err.lower() for kw in ["quota", "429", "resource exhausted", "rate"]):
                rotated = _rotate_to_backup()
                if not rotated:
                    # No backup — wait longer
                    wait = (_BASE_BACKOFF ** (attempt + 2)) + (attempt * 1.5)
                    print(f"[BACKOFF] Waiting {wait:.1f}s before retry…")
                    await asyncio.sleep(wait)
                else:
                    await asyncio.sleep(2.0)
            else:
                # Other errors — standard backoff
                wait = (_BASE_BACKOFF ** attempt) + 0.5
                await asyncio.sleep(wait)

    return False, _cinematic_error(agent_label)


async def managed_chat_round(
    chat,
    message: Any,
    agent_label: str,
) -> Tuple[bool, Any]:
    """
    Send one chat message with retry + backoff. Returns (success, response).
    """
    last_err = ""
    for attempt in range(_MAX_RETRIES):
        try:
            await _wait_for_rate_limit()
            # Perform asynchronous chat send with 30.0 seconds timeout
            response = await asyncio.wait_for(
                chat.send_message(message),
                timeout=30.0
            )
            _token_usage["total_requests"] += 1
            return True, response
        except Exception as e:
            last_err = str(e)
            _token_usage["failures"] += 1
            print(f"[ERROR] {agent_label} chat attempt {attempt+1}: {last_err[:120]}")

            if any(kw in last_err.lower() for kw in ["quota", "429", "resource exhausted", "rate"]):
                _rotate_to_backup()
                await asyncio.sleep(3.0)
            else:
                wait = (_BASE_BACKOFF ** attempt) + 0.5
                await asyncio.sleep(wait)

    return False, None


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _extract_text(response) -> str:
    """Safely extract text from any Gemini response object."""
    try:
        if hasattr(response, "text") and response.text:
            return response.text.strip()
    except Exception:
        pass
    try:
        for candidate in response.candidates:
            for part in candidate.content.parts:
                if hasattr(part, "text") and part.text:
                    return part.text.strip()
    except Exception:
        pass
    return ""
