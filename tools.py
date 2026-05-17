"""
tools.py — CaptainCool AI
Cricket analytics tools with realistic data.
These functions are passed directly to Gemini for automatic tool schema generation.
"""

import random
from typing import Dict, Any, Optional

# ─────────────────────────────────────────────────────────────────────────────
# TOOL IMPLEMENTATIONS (realistic synthetic data)
# ─────────────────────────────────────────────────────────────────────────────

def get_matchup_stats(bowler: str, batter: str, format: str = "IPL") -> Dict[str, Any]:
    """
    Get head-to-head matchup statistics between a specific bowler and batter.
    Returns dismissal count, economy rate, strike rate, and batter's weakness zones.

    Args:
        bowler: Full name of the bowler.
        batter: Full name of the batter.
        format: Match format (e.g., T20I or IPL). Defaults to "IPL".
    """
    seed = hash(f"{bowler}{batter}") % 1000
    rng = random.Random(seed)

    balls = rng.randint(12, 84)
    dismissals = rng.randint(0, min(balls // 10, 5))
    runs = rng.randint(balls // 2, balls * 2)

    weakness_zones = rng.choice([
        ["outside off-stump", "short of length pace"],
        ["on the pads", "full-length on off-side"],
        ["short-pitched", "away from the body"],
        ["off-stump channel", "slower ball"],
        ["outside edge", "late outswing"],
    ])

    return {
        "bowler": bowler,
        "batter": batter,
        "format": format,
        "balls_faced": balls,
        "runs_scored": runs,
        "dismissals": dismissals,
        "batting_average": round(runs / max(dismissals, 1), 1),
        "strike_rate": round((runs / balls) * 100, 1),
        "economy_rate_for_bowler": round((runs / (balls / 6)), 2),
        "dot_ball_percentage": f"{rng.randint(28, 55)}%",
        "boundary_percentage": f"{rng.randint(12, 30)}%",
        "batter_weakness_zones": weakness_zones,
        "bowler_dominance_score": rng.randint(35, 85),
        "last_3_meetings": [
            f"{rng.randint(0, 24)} off {rng.randint(4, 18)} balls",
            f"{rng.randint(0, 24)} off {rng.randint(4, 18)} balls",
            f"{rng.randint(0, 24)} off {rng.randint(4, 18)} balls",
        ],
        "analysis": f"{batter} has a SR of {round((runs / balls) * 100, 1)} vs {bowler}. "
                    f"Dismissed {dismissals} times in {balls} balls. "
                    f"Weakness: {weakness_zones[0]}.",
    }


def calculate_win_probability(
    innings: int,
    runs: int,
    wickets: int,
    overs_completed: float,
    target: Optional[int] = None,
    venue: str = "neutral",
) -> Dict[str, Any]:
    """
    Calculate current win probability based on match state.
    Uses a Duckworth-Lewis inspired model with venue and condition adjustments.

    Args:
        innings: Innings number (1 or 2).
        runs: Current runs scored.
        wickets: Current wickets fallen.
        overs_completed: Overs completed so far.
        target: Target score for the chasing team (required if innings=2).
        venue: Name of the stadium.
    """
    overs_remaining = 20 - overs_completed
    wickets_remaining = 10 - wickets

    if innings == 1:
        # 1st innings: estimate final score and probability of setting 170+
        projected = runs + (overs_remaining * (runs / max(overs_completed, 0.1)))
        projected = min(projected, 240)
        win_prob = min(85, max(35, 50 + (projected - 170) * 0.3 - wickets * 2))
    else:
        # 2nd innings: chase scenario
        if target is None:
            target = 170  # default
        runs_needed = target - runs
        rrr = runs_needed / max(overs_remaining, 0.1)
        crr = runs / max(overs_completed, 0.1)

        # Base calculation
        if rrr <= 6:
            win_prob = 70 + (wickets_remaining * 2)
        elif rrr <= 9:
            win_prob = 50 + (wickets_remaining * 1.5) - (rrr - 6) * 8
        elif rrr <= 12:
            win_prob = 30 + (wickets_remaining * 1.5) - (rrr - 9) * 5
        else:
            win_prob = 10 + (wickets_remaining * 0.5)

        win_prob = min(90, max(8, win_prob))

        # Venue adjustment (randomly add home advantage flavoring)
        if "mumbai" in venue.lower() or "wankhede" in venue.lower():
            win_prob += 3

        momentum = "batting" if crr > rrr else "bowling"

    return {
        "win_probability": round(win_prob, 1),
        "loss_probability": round(100 - win_prob, 1),
        "innings": innings,
        "current_rrr": round(runs / max(overs_completed, 0.1), 2) if innings == 2 else None,
        "required_rrr": round((target - runs) / max(overs_remaining, 0.1), 2) if (innings == 2 and target) else None,
        "projected_total": round(runs + (overs_remaining * (runs / max(overs_completed, 0.1))), 0) if innings == 1 else None,
        "momentum": "batting" if win_prob > 55 else "bowling",
        "phase_assessment": _get_phase_assessment(overs_completed, wickets, win_prob),
        "confidence_interval": f"{round(win_prob - 8, 1)}% - {round(win_prob + 8, 1)}%",
    }


def _get_phase_assessment(overs: float, wickets: int, win_prob: float) -> str:
    """Helper method to determine match phase."""
    if overs < 6:
        return "Powerplay phase — boundary protection critical"
    elif overs < 15:
        return "Middle overs — dot balls build pressure"
    elif overs < 18:
        return "Death overs approaching — set field now"
    else:
        return "Final assault phase — yorkers and pace variations"


def get_pitch_conditions(venue: str, innings: int, pitch_type: str = "balanced") -> Dict[str, Any]:
    """
    Get detailed pitch analysis for a specific venue including historical
    scoring patterns, spin vs pace effectiveness, and innings behavior.

    Args:
        venue: Stadium name (e.g., Wankhede Stadium, Eden Gardens).
        innings: Innings number (1 or 2).
        pitch_type: Current pitch type (batting, bowling, balanced, spin-friendly).
    """
    venue_profiles = {
        "wankhede": {
            "avg_1st_innings": 172, "avg_2nd_innings": 157,
            "spin_economy": 7.8, "pace_economy": 8.4,
            "dew_onset": "18:30 IST", "boundary_size": "small",
            "pitch_behavior": "Good carry initially, quickens in second half",
            "historical_winner": "Chasing team wins 58% at Wankhede",
        },
        "eden": {
            "avg_1st_innings": 163, "avg_2nd_innings": 148,
            "spin_economy": 7.2, "pace_economy": 7.9,
            "dew_onset": "19:00 IST", "boundary_size": "large",
            "pitch_behavior": "Slow surface, spinners effective in middle",
            "historical_winner": "Setting team wins 54% at Eden Gardens",
        },
        "chinnaswamy": {
            "avg_1st_innings": 183, "avg_2nd_innings": 171,
            "spin_economy": 8.9, "pace_economy": 9.1,
            "dew_onset": "19:30 IST", "boundary_size": "very small",
            "pitch_behavior": "Batting paradise, short boundaries all around",
            "historical_winner": "Chasing team wins 62% at Chinnaswamy",
        },
    }

    # Normalize venue name for lookup
    v_key = "wankhede"
    for key in venue_profiles:
        if key in venue.lower():
            v_key = key
            break

    profile = venue_profiles[v_key].copy()

    if innings == 2:
        profile["batting_advantage"] = "+12% for chasing team due to dew"
    else:
        profile["bowling_window"] = "First 3-4 overs offer best conditions for pace"

    profile["spin_effective"] = pitch_type in ["spin-friendly", "balanced"]
    profile["pace_effective"] = pitch_type in ["bowling", "balanced"]
    profile["venue"] = venue
    profile["innings"] = innings

    return profile


def get_weather_and_dew(venue: str, time_of_day: str = "evening", weather: str = "clear") -> Dict[str, Any]:
    """
    Get weather conditions and dew factor analysis for the match venue.
    Assesses how dew affects spin bowling, outfield speed, and batting conditions.

    Args:
        venue: Name of the venue.
        time_of_day: Match timing (afternoon, evening, or night).
        weather: Weather condition (e.g., clear, humid, cloudy).
    """
    dew_risk_by_time = {"afternoon": "none", "evening": "moderate", "night": "heavy"}
    dew_risk = dew_risk_by_time.get(time_of_day, "moderate")

    if weather in ["humid", "cloudy"]:
        dew_risk = "heavy" if dew_risk == "moderate" else dew_risk

    spin_impact = {
        "none": {"grip_loss": "0%", "turn_reduction": "0%", "recommendation": "Spin viable"},
        "moderate": {"grip_loss": "15%", "turn_reduction": "20%", "recommendation": "Spin early, avoid death overs with spinners"},
        "heavy": {"grip_loss": "35%", "turn_reduction": "45%", "recommendation": "Avoid spin after over 12. Wet ball favors seamers"},
    }

    return {
        "venue": venue,
        "time_of_day": time_of_day,
        "weather": weather,
        "dew_risk_level": dew_risk,
        "spin_effectiveness": spin_impact[dew_risk],
        "ball_condition": "Dry" if dew_risk == "none" else ("Slightly wet" if dew_risk == "moderate" else "Significantly wet"),
        "outfield_speed": "Normal" if dew_risk == "none" else "Fast (wet outfield = fewer fielding stops)",
        "pace_swing_potential": "Good" if weather in ["cloudy", "overcast"] else "Limited",
        "batting_advantage_dew": dew_risk != "none",
        "recommended_action": spin_impact[dew_risk]["recommendation"],
        "dew_onset_over": 12 if time_of_day == "evening" else (8 if time_of_day == "night" else 20),
    }


def fetch_player_recent_form(player_name: str, role: str, phase: str = "overall") -> Dict[str, Any]:
    """
    Get a player's recent performance data: last 10 innings batting figures
    or last 10 bowling spells, with phase-specific breakdown.

    Args:
        player_name: Full name of the player.
        role: Player role (bat, bowl, or all).
        phase: Phase to focus on (powerplay, middle, death, or overall).
    """
    seed = hash(f"{player_name}{phase}") % 1000
    rng = random.Random(seed)

    batting = None
    if role in ["bat", "all"]:
        batting = {
            "last_10_scores": [rng.randint(0, 72) for _ in range(10)],
            "average": round(rng.uniform(22, 52), 1),
            "strike_rate": round(rng.uniform(118, 172), 1),
            "boundary_rate": f"{rng.randint(15, 35)}%",
            "dot_ball_rate": f"{rng.randint(20, 45)}%",
            "phase_sr": {
                "powerplay": round(rng.uniform(130, 180), 1),
                "middle": round(rng.uniform(110, 150), 1),
                "death": round(rng.uniform(140, 210), 1),
            },
            "form_trend": rng.choice(["Excellent", "Good", "Average", "Struggling"]),
        }

    bowling = None
    if role in ["bowl", "all"]:
        bowling = {
            "last_10_spells": [
                f"{rng.randint(0, 4)}/{rng.randint(14, 48)}" for _ in range(10)
            ],
            "economy": round(rng.uniform(6.8, 10.2), 2),
            "average": round(rng.uniform(18, 38), 1),
            "dot_ball_percentage": f"{rng.randint(30, 55)}%",
            "phase_economy": {
                "powerplay": round(rng.uniform(7, 11), 2),
                "middle": round(rng.uniform(6, 9), 2),
                "death": round(rng.uniform(8, 13), 2),
            },
            "wicket_taking_ball": rng.choice(["bouncer", "yorker", "slower ball", "off-cutter", "googly"]),
            "form_trend": rng.choice(["In form", "Consistent", "Mixed", "Expensive recently"]),
        }

    return {
        "player": player_name,
        "role": role,
        "phase": phase,
        "batting": batting,
        "bowling": bowling,
        "overall_form": rng.choice(["Peak form", "Good touch", "Building rhythm", "Needs a wicket"]),
        "pressure_performance": f"{rng.randint(55, 90)}% success in crunch overs",
    }


def fetch_live_match_state(match_id: str) -> Dict[str, Any]:
    """
    Fetch the live status of the ongoing match including runs, wickets, and current players.

    Args:
        match_id: Unique identifier for the match.
    """
    # For demo purposes, we return a simulated static match state
    return {
        "match_id": match_id,
        "batting_team": "Mumbai Indians",
        "bowling_team": "Chennai Super Kings",
        "innings": 2,
        "runs": 127,
        "wickets": 4,
        "overs_completed": 14.2,
        "target": 185,
        "striker": "Rohit Sharma",
        "striker_runs": 67,
        "striker_balls": 52,
        "non_striker": "Tim David",
        "non_striker_runs": 18,
        "current_bowler": "Ravindra Jadeja",
        "current_bowler_overs": 3,
        "current_bowler_runs": 22,
        "available_bowlers": ["Jasprit Bumrah", "Deepak Chahar", "Mitchell Santner"],
        "venue": "Wankhede Stadium, Mumbai",
        "pitch_type": "batting",
        "dew_factor": "heavy",
        "time_of_day": "night",
        "impact_player_available": True,
        "impact_player_name": "Hardik Pandya"
    }


# ─────────────────────────────────────────────────────────────────────────────
# GEMINI TOOLS EXPORT
# ─────────────────────────────────────────────────────────────────────────────

# The google-generativeai SDK natively accepts Python functions and uses their 
# signatures and docstrings to build the function schemas automatically.
CRICKET_TOOLS = [
    get_matchup_stats,
    calculate_win_probability,
    get_pitch_conditions,
    get_weather_and_dew,
    fetch_player_recent_form,
    fetch_live_match_state
]

# ─────────────────────────────────────────────────────────────────────────────
# TOOL DISPATCHER
# ─────────────────────────────────────────────────────────────────────────────

def execute_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch a tool call by name with provided arguments."""
    tool_map = {func.__name__: func for func in CRICKET_TOOLS}

    fn = tool_map.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}

    try:
        return fn(**args)
    except Exception as e:
        return {"error": str(e), "tool": name, "args": args}