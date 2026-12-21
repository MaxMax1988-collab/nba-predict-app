from datetime import datetime, timedelta
import json
import os
import pandas as pd
import requests
import streamlit as st
from supabase import create_client, Client
import altair as alt
import numpy as np

st.set_page_config(
    page_title="Advanced Multi-Factor NBA Predictor", page_icon="🏀", layout="wide"
)

# --- NOWOCZESNY DESIGN CSS ---
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
    }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 15px;
    }
    .metric-title {
        color: #8b949e;
        font-size: 14px;
        font-weight: 500;
        margin-bottom: 6px;
    }
    .metric-value {
        color: #f0f6fc;
        font-size: 32px;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .metric-badge-green {
        display: inline-block;
        background-color: rgba(46, 160, 67, 0.15);
        color: #3fb950;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 13px;
        font-weight: 600;
        margin-top: 8px;
    }
    .metric-badge-red {
        display: inline-block;
        background-color: rgba(248, 81, 73, 0.15);
        color: #f85149;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 13px;
        font-weight: 600;
        margin-top: 8px;
    }
    .injury-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 15px;
    }
    .warning-box {
        background-color: rgba(248, 81, 73, 0.1);
        border: 1px solid #f85149;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 15px;
        color: #f85149;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

DEFAULT_API_KEY = "c9feca2c719bae2236c1d94457d522fc"
ODDS_BASE_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba"

# --- INICJALIZACJA CHMURY SUPABASE ---
@st.cache_resource
def get_supabase_client() -> Client:
    url = st.secrets.get("SUPABASE_URL", os.environ.get("SUPABASE_URL"))
    key = st.secrets.get("SUPABASE_KEY", os.environ.get("SUPABASE_KEY"))
    if not url or not key:
        st.error("Brak kluczy SUPABASE_URL lub SUPABASE_KEY w Secrets Streamlit Cloud!")
        st.stop()
    return create_client(url, key)

supabase = get_supabase_client()

# Kalibracja pod sezon NBA 2026/27 (na bazie NET_RATING z eksportu 2026-12-21)
HISTORICAL_POWER_RATINGS = {
    "Boston Celtics": 3.09,
    "San Antonio Spurs": 2.75,
    "Houston Rockets": 2.13,
    "Minnesota Timberwolves": 2.06,
    "Memphis Grizzlies": 1.51,
    "Los Angeles Lakers": 1.48,
    "Detroit Pistons": 0.86,
    "Portland Trail Blazers": 0.65,
    "New York Knicks": 0.34,
    "Miami Heat": 0.21,
    "Dallas Mavericks": 0.17,
    "Atlanta Hawks": 0.1,
    "Oklahoma City Thunder": 0.07,
    "Toronto Raptors": -0.48,
    "Phoenix Suns": -0.58,
    "Orlando Magic": -0.72,
    "Philadelphia 76ers": -0.79,
    "Golden State Warriors": -0.93,
    "Denver Nuggets": -0.96,
    "Indiana Pacers": -1.0,
    "Chicago Bulls": -1.55,
    "Cleveland Cavaliers": -1.61,
    "Charlotte Hornets": -2.16,
    "Brooklyn Nets": -2.27,
    "LA Clippers": -2.85,
    "New Orleans Pelicans": -2.89,
    "Utah Jazz": -2.92,
    "Washington Wizards": -2.92,
    "Milwaukee Bucks": -3.92,
    "Sacramento Kings": -4.5,
}

TEAM_NAME_MAPPING = {
    "Los Angeles Lakers": "Los Angeles Lakers",
    "LA Lakers": "Los Angeles Lakers",
    "Los Angeles Clippers": "Los Angeles Clippers",
    "LA Clippers": "Los Angeles Clippers",
    "Golden State Warriors": "Golden State Warriors",
    "Boston Celtics": "Boston Celtics",
    "Oklahoma City Thunder": "Oklahoma City Thunder",
    "Denver Nuggets": "Denver Nuggets",
    "New York Knicks": "New York Knicks",
    "Minnesota Timberwolves": "Minnesota Timberwolves",
    "Dallas Mavericks": "Dallas Mavericks",
    "Milwaukee Bucks": "Milwaukee Bucks",
    "Philadelphia 76ers": "Philadelphia 76ers",
    "Cleveland Cavaliers": "Cleveland Cavaliers",
    "Indiana Pacers": "Indiana Pacers",
    "Orlando Magic": "Orlando Magic",
    "Phoenix Suns": "Phoenix Suns",
    "Memphis Grizzlies": "Memphis Grizzlies",
    "Sacramento Kings": "Sacramento Kings",
    "Miami Heat": "Miami Heat",
    "New Orleans Pelicans": "New Orleans Pelicans",
    "San Antonio Spurs": "San Antonio Spurs",
    "Chicago Bulls": "Chicago Bulls",
    "Houston Rockets": "Houston Rockets",
    "Atlanta Hawks": "Atlanta Hawks",
    "Toronto Raptors": "Toronto Raptors",
    "Utah Jazz": "Utah Jazz",
    "Brooklyn Nets": "Brooklyn Nets",
    "Charlotte Hornets": "Charlotte Hornets",
    "Portland Trail Blazers": "Portland Trail Blazers",
    "Detroit Pistons": "Detroit Pistons",
    "Washington Wizards": "Washington Wizards",
}

# --- OPERACJE NA BAZIE CHMUROWEJ SUPABASE ---
def load_bets():
    try:
        response = supabase.table("bets").select("*").order("id", desc=False).execute()
        return response.data or []
    except Exception:
        return []

def save_bet(date, match, pick, odds):
    try:
        existing = supabase.table("bets").select("id").eq("date", date).eq("match", match).eq("pick", pick).execute()
        if existing.data:
            st.warning("⚠️ Ten typ jest już w bazie – pomijam duplikat.")
            return

        data = {
            "date": date,
            "match": match,
            "pick": pick,
            "odds": odds,
            "status": "Oczekujący",
            "score": ""
        }
        supabase.table("bets").insert(data).execute()
    except Exception as e:
        st.error(f"Błąd zapisu typu do Supabase: {e}")

def update_bet_status(bet_id, status, score):
    try:
        supabase.table("bets").update({"status": status, "score": score}).eq("id", bet_id).execute()
    except Exception as e:
        st.error(f"Błąd aktualizacji statusu typu: {e}")

def clear_bets():
    try:
        supabase.table("bets").delete().neq("id", 0).execute()
    except Exception as e:
        st.error(f"Błąd czyszczenia bazy typów: {e}")

def load_model_weights():
    try:
        res = supabase.table("model_weights").select("*").execute()
        weights_dict = {}
        for row in (res.data or []):
            weights_dict[row.get("team_name")] = {
                "off_corr": float(row.get("off_corr", 0.0)),
                "def_corr": float(row.get("def_corr", 0.0))
            }
        return weights_dict
    except Exception:
        return {}

def save_model_weights(weights_dict):
    if not weights_dict:
        return
    try:
        payload = [
            {
                "team_name": team_name,
                "off_corr": round(float(np.clip(vals.get("off_corr", 0.0), -3.0, 3.0)), 2),
                "def_corr": round(float(np.clip(vals.get("def_corr", 0.0), -3.0, 3.0)), 2)
            }
            for team_name, vals in weights_dict.items()
        ]
        supabase.table("model_weights").upsert(payload, on_conflict="team_name").execute()
    except Exception:
        pass

@st.cache_data(ttl=43200, show_spinner=False)
def update_model_weights_from_bets():
    bets = load_bets()
    settled_bets = [
        b for b in bets
        if b.get("status") in ["Wygrany", "Przegrany"] and ":" in str(b.get("score", ""))
    ]
    settled_bets = sorted(settled_bets, key=lambda x: (x.get("date", ""), x.get("id", 0)))
    existing_weights = load_model_weights()
    error_logs = {
        k: {"off_corr": float(v.get("off_corr", 0.0)) * 0.5, "def_corr": float(v.get("def_corr", 0.0)) * 0.5}
        for k, v in existing_weights.items()
    }
    lr = 0.12
    decay = 0.97
    league_avg = 113.5

    for bet in settled_bets:
        match = str(bet.get("match", ""))
        score_str = str(bet.get("score", ""))
        if "@" not in match or ":" not in score_str:
            continue
        try:
            a_team, h_team = [p.strip() for p in match.split(" @ ")[:2]]
            a_pts, h_pts = [float(x) for x in score_str.split(":")[:2]]
        except Exception:
            continue

        for t in (h_team, a_team):
            if t not in error_logs:
                error_logs[t] = {"off_corr": 0.0, "def_corr": 0.0}
        for t in error_logs:
            error_logs[t]["off_corr"] *= decay
            error_logs[t]["def_corr"] *= decay

        res_h = (h_pts - league_avg) / 20.0
        res_a = (a_pts - league_avg) / 20.0
        error_logs[h_team]["off_corr"] = float(np.clip(error_logs[h_team]["off_corr"] + lr * res_h, -3.0, 3.0))
        error_logs[a_team]["off_corr"] = float(np.clip(error_logs[a_team]["off_corr"] + lr * res_a, -3.0, 3.0))
        error_logs[h_team]["def_corr"] = float(np.clip(error_logs[h_team]["def_corr"] + lr * res_a, -3.0, 3.0))
        error_logs[a_team]["def_corr"] = float(np.clip(error_logs[a_team]["def_corr"] + lr * res_h, -3.0, 3.0))

    save_model_weights(error_logs)

def auto_settle_from_odds_api(api_key):
    if not api_key:
        return
    bets = load_bets()
    pending_bets = [b for b in bets if b.get("status") == "Oczekujący"]
    if not pending_bets:
        return

    url = f"{ODDS_BASE_URL}/scores"
    params = {"apiKey": api_key, "daysFrom": 3}
    try:
        res = requests.get(url, params=params, timeout=5)
        if res.status_code == 200:
            scores_data = res.json()
            for match in scores_data:
                if match.get("completed", False):
                    home_team_raw = match.get("home_team", "")
                    away_team_raw = match.get("away_team", "")
                    h_team = TEAM_NAME_MAPPING.get(home_team_raw, home_team_raw)
                    a_team = TEAM_NAME_MAPPING.get(away_team_raw, away_team_raw)
                    scores = match.get("scores", [])
                    if scores and len(scores) >= 2:
                        h_score, a_score = 0, 0
                        for s in scores:
                            s_name = s.get("name")
                            mapped_s_name = TEAM_NAME_MAPPING.get(s_name, s_name)
                            if mapped_s_name == h_team or s_name == home_team_raw:
                                h_score = int(s.get("score", 0))
                            elif mapped_s_name == a_team or s_name == away_team_raw:
                                a_score = int(s.get("score", 0))
                        score_str = f"{a_score}:{h_score}"
                        total_pts = h_score + a_score

                        for bet in pending_bets:
                            match_str = bet.get("match", "")
                            if (h_team.lower() in match_str.lower() or h_team.split()[-1].lower() in match_str.lower()) and \
                               (a_team.lower() in match_str.lower() or a_team.split()[-1].lower() in match_str.lower()):
                                pick = str(bet.get("pick", ""))
                                new_status = "Oczekujący"
                                if pick.lower().startswith("under ") or pick.lower().startswith("over "):
                                    try:
                                        parts = pick.split()
                                        direction = parts[0].lower()
                                        line = float(parts[1])
                                        if total_pts == line:
                                            new_status = "Zwrot"
                                        elif direction == "under":
                                            new_status = "Wygrany" if total_pts < line else "Przegrany"
                                        else:
                                            new_status = "Wygrany" if total_pts > line else "Przegrany"
                                    except Exception:
                                        pass
                                elif "(" in pick and ")" in pick:
                                    try:
                                        team_part = pick.split("(")[0].strip()
                                        spread_val = float(pick.split("(")[1].replace(")", ""))
                                        if team_part.lower() in h_team.lower() or h_team.lower() in team_part.lower():
                                            adj = h_score + spread_val
                                            if adj == a_score:
                                                new_status = "Zwrot"
                                            else:
                                                new_status = "Wygrany" if adj > a_score else "Przegrany"
                                        else:
                                            adj = a_score + spread_val
                                            if adj == h_score:
                                                new_status = "Zwrot"
                                            else:
                                                new_status = "Wygrany" if adj > h_score else "Przegrany"
                                    except Exception:
                                        pass
                                else:
                                    winner = h_team if h_score > a_score else a_team
                                    new_status = "Wygrany" if pick.lower() in winner.lower() or winner.lower() in pick.lower() else "Przegrany"
                                update_bet_status(bet.get("id"), new_status, score_str)
    except Exception:
        pass

@st.cache_data(ttl=1800)
def fetch_nba_standings():
    now = datetime.now()
    season_year = now.year + 1 if now.month >= 10 else now.year
    url = f"https://site.api.espn.com/apis/v2/sports/basketball/nba/standings?season={season_year}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.espn.com/"
    }
    teams_dict = {}
    for _ in range(3):
        try:
            res = requests.get(url, headers=headers, timeout=10)
            if res.status_code == 200:
                data = res.json()
                error_logs = load_model_weights()
                for children in data.get("children", []):
                    for entry in children.get("standings", {}).get("entries", []):
                        team_name = entry.get("team", {}).get("displayName", "Unknown")
                        stats_list = entry.get("stats", [])
                        def get_stat(name, default=0.0):
                            for s in stats_list:
                                if s.get("name") == name:
                                    return float(s.get("value", default))
                            return float(default)
                        gp = int(get_stat("gamesPlayed", 0))
                        wins = int(get_stat("wins", 0))
                        losses = int(get_stat("losses", 0))
                        if gp == 0 and (wins + losses) > 0:
                            gp = wins + losses
                        avg_pts_for = get_stat("avgPointsFor", 112.0) or 112.0
                        avg_pts_against = get_stat("avgPointsAgainst", 112.0) or 112.0
                        if gp < 5:
                            w = gp / 5.0
                            avg_pts_for = w * avg_pts_for + (1 - w) * 112.0
                            avg_pts_against = w * avg_pts_against + (1 - w) * 112.0
                        base_power = HISTORICAL_POWER_RATINGS.get(team_name, 0.0)
                        team_errs = error_logs.get(team_name, {"off_corr": 0.0, "def_corr": 0.0})
                        off_corr = float(np.clip(team_errs.get("off_corr", 0.0), -3.0, 3.0))
                        def_corr = float(np.clip(team_errs.get("def_corr", 0.0), -3.0, 3.0))
                        adj_for = round(avg_pts_for + off_corr, 1)
                        adj_ag = round(avg_pts_against + def_corr, 1)
                        history_weight = round(max(0.1, 1.0 - (gp * 0.05)), 2)
                        teams_dict[team_name] = {
                            "TEAM_NAME": team_name,
                            "GP": gp,
                            "W": wins,
                            "L": losses,
                            "AVG_PTS_FOR": adj_for,
                            "AVG_PTS_AGAINST": adj_ag,
                            "NET_RATING": round(adj_for - adj_ag, 2),
                            "OFF_CORR": round(off_corr, 2),
                            "DEF_CORR": round(def_corr, 2),
                            "TOTAL_POWER": round(base_power * history_weight, 2),
                        }
                break
        except Exception:
            pass
    if not teams_dict:
        st.error("⚠️ Nie udało się pobrać aktualnej tabeli z API ESPN (błąd dostępu). Odśwież stronę za chwilę lub sprawdź połączenie z siecią.")
        st.stop()
    return teams_dict, season_year

@st.cache_data(ttl=300)
def fetch_live_odds(api_key):
    if not api_key:
        return []
    url = f"{ODDS_BASE_URL}/odds?apiKey={api_key}&regions=us,eu&markets=h2h,spreads,totals&oddsFormat=decimal"
    try:
        res = requests.get(url, timeout=5)
        return res.json() if res.status_code == 200 else []
    except Exception:
        return []

def get_user_team_modifier(team_name):
    try:
        bets = load_bets()
        settled = [b for b in bets if b.get("status") in ["Wygrany", "Przegrany"]]
        if not settled:
            return 0.0, 0
        team_bets = [
            b for b in settled
            if team_name.lower() in str(b.get("pick", "")).lower() or
               team_name.split()[-1].lower() in str(b.get("pick", "")).lower()
        ]
        if len(team_bets) < 3:
            return 0.0, len(team_bets)
        wins = len([b for b in team_bets if b.get("status") == "Wygrany"])
        wr = (wins / len(team_bets)) * 100
        if wr >= 70.0:
            return 0.04, len(team_bets)
        elif wr <= 40.0:
            return -0.05, len(team_bets)
    except Exception:
        pass
    return 0.0, 0

def predict_matchup_advanced(home_team, away_team, home_injury_adj=0.0, away_injury_adj=0.0, home_b2b=False, away_b2b=False):
    b2b_home_penalty = 2.5 if home_b2b else 0.0
    b2b_away_penalty = 2.5 if away_b2b else 0.0
    h_off = max(80.0, home_team.get("AVG_PTS_FOR") - home_injury_adj - b2b_home_penalty)
    h_def = home_team.get("AVG_PTS_AGAINST")
    a_off = max(80.0, away_team.get("AVG_PTS_FOR") - away_injury_adj - b2b_away_penalty)
    a_def = away_team.get("AVG_PTS_AGAINST")
    h_for_raw = home_team.get("AVG_PTS_FOR", 112.0)
    h_ag_raw = home_team.get("AVG_PTS_AGAINST", 112.0)
    a_for_raw = away_team.get("AVG_PTS_FOR", 112.0)
    a_ag_raw = away_team.get("AVG_PTS_AGAINST", 112.0)

    tactical_delta_home = 0.0
    tactical_delta_away = 0.0
    if h_for_raw >= 115.0 and a_for_raw >= 115.0 and (h_ag_raw >= 112.0 or a_ag_raw >= 112.0):
        tactical_delta_home += 1.0
        tactical_delta_away += 1.0
    elif h_ag_raw <= 108.0 and a_ag_raw <= 108.0:
        tactical_delta_home -= 1.0
        tactical_delta_away -= 1.0

    h_net = home_team.get("NET_RATING", 0.0)
    a_net = away_team.get("NET_RATING", 0.0)
    if home_team.get("W", 0) < home_team.get("L", 0) and h_net > 2.0:
        tactical_delta_home += 0.8
    if away_team.get("W", 0) < away_team.get("L", 0) and a_net > 2.0:
        tactical_delta_away += 0.8

    net_diff = h_net - a_net
    power_diff = home_team.get("TOTAL_POWER") - away_team.get("TOTAL_POWER")
    home_advantage = 3.0
    expected_home_pts = (h_off + a_def) / 2 + (net_diff / 5) + (power_diff / 3) + (home_advantage / 2) + tactical_delta_home
    expected_away_pts = (a_off + h_def) / 2 - (net_diff / 5) - (power_diff / 3) - (home_advantage / 2) + tactical_delta_away
    expected_diff = expected_home_pts - expected_away_pts
    base_prob_home = 1 / (1 + 10 ** (-expected_diff / 16.0))
    h_mod, _ = get_user_team_modifier(home_team.get("TEAM_NAME", ""))
    a_mod, _ = get_user_team_modifier(away_team.get("TEAM_NAME", ""))
    prob_home = max(0.12, min(0.88, base_prob_home + h_mod - a_mod))
    prob_away = 1 - prob_home
    handicap = -round(expected_diff * 2) / 2
    return {
        "home_pts": round(expected_home_pts, 1),
        "away_pts": round(expected_away_pts, 1),
        "prob_home": prob_home,
        "prob_away": prob_away,
        "handicap": handicap,
        "expected_diff": expected_diff,
    }

def analyze_matchup_archetype(home_team, away_team):
    h_for = home_team.get("AVG_PTS_FOR", 112.0)
    h_ag = home_team.get("AVG_PTS_AGAINST", 112.0)
    a_for = away_team.get("AVG_PTS_FOR", 112.0)
    a_ag = away_team.get("AVG_PTS_AGAINST", 112.0)
    tags = []
    if h_for >= 115.0 and a_for >= 115.0 and (h_ag >= 112.0 or a_ag >= 112.0):
        tags.append("⚡ **SHOOTOUT (Szybkie Strzelanie - Automatyczna korekta +2.0 pkt):** Obie drużyny generują potężną ofensywę. Wysoki potencjał na OVER.")
    elif h_ag <= 108.0 and a_ag <= 108.0:
        tags.append("🛡️ **WOJNA W OKOPACH (Defensive Battle - Automatyczna korekta -2.0 pkt):** Spotkanie dwóch szczelnych defensyw (kandydat na UNDER).")
    elif (h_for >= 116.0 and h_ag <= 108.0) or (a_for >= 116.0 and h_ag <= 108.0):
        tags.append("⚔️ **ZDERZENIE ŻYWIOŁÓW:** Elitarna defensywa zderza się z ultra-ofensywą. Kluczem będzie skuteczność rzutów za 3.")
    else:
        tags.append("⚖️ **POJEDYNEK ZBALANSOWANY:** Standardowy profil matchupu ligowego.")
    h_net = home_team.get("NET_RATING", 0.0)
    a_net = away_team.get("NET_RATING", 0.0)
    if home_team.get("W", 0) < home_team.get("L", 0) and h_net > 2.0:
        tags.append(f"💎 **UKRYTY GIGANT (Automatyczny boost +0.8 pkt dla {home_team.get('TEAM_NAME')}):** Ujemny bilans przy wysokim Net Ratingu ({h_net:+.1f}).")
    elif away_team.get("W", 0) < away_team.get("L", 0) and a_net > 2.0:
        tags.append(f"💎 **UKRYTY GIGANT (Automatyczny boost +0.8 pkt dla {away_team.get('TEAM_NAME')}):** Ujemny bilans przy silnym Net Ratingu ({a_net:+.1f}).")
    h_off_corr = home_team.get("OFF_CORR", 0.0)
    if h_off_corr < -0.6:
        tags.append(f"📉 **SPADEK FORMY ATAKU:** {home_team.get('TEAM_NAME')} notuje ostatnio niższą produkcję punktową niż średnia sezonowa.")
    elif h_off_corr > 0.3:
        tags.append(f"📈 **ROZPĘDZONA OFENSYWA:** {home_team.get('TEAM_NAME')} jest w wyraźnym gazie strzeleckim.")
    return tags

def analyze_upset_potential(home_team_name, away_team_name, home_inj, away_inj, expected_diff, bookie_h_odds, bookie_a_odds, prob_home, prob_away):
    reasons = []
    is_home_fav = expected_diff > 0
    fav_team = home_team_name if is_home_fav else away_team_name
    dog_team = away_team_name if is_home_fav else home_team_name
    fav_inj = home_inj if is_home_fav else away_inj
    dog_odds = bookie_a_odds if is_home_fav else bookie_h_odds
    dog_prob = prob_away if is_home_fav else prob_home
    fair_dog_odds = 1.0 / dog_prob if dog_prob > 0 else 99.0
    if fav_inj >= 2.5:
        reasons.append(f"Faworyt ({fav_team}) jest mocno osłabiony absencjami (kara: {fav_inj} pkt).")
    if abs(expected_diff) < 5.0:
        reasons.append(f"Bardzo wyrównany mecz na papierze (różnica tylko {abs(expected_diff):.1f} pkt).")
    if dog_odds > 0:
        if dog_odds > fair_dog_odds:
            reasons.append(f"Wykryto +EV dla underdoga ({dog_team}): Kurs bukmachera ({dog_odds}) przewyższa sprawiedliwą wycenę modelu ({fair_dog_odds:.2f}).")
        else:
            reasons.append(f"⚠️ Uwaga: Kurs bukmachera na underdoga ({dog_team}) wynosi {dog_odds}, podczas gdy model wycenia go na {fair_dog_odds:.2f} (brak Value).")
    return fav_team, dog_team, reasons, fair_dog_odds

def calculate_kelly_stake(bankroll, probability, odds):
    if odds <= 1.0:
        return 0.0
    kelly_fraction = (probability * odds - 1.0) / (odds - 1.0)
    safe_kelly = max(0.0, kelly_fraction * 0.25)
    return round(bankroll * safe_kelly, 2)

st.title("🏀 Advanced Multi-Factor NBA Predictor (Zautomatyzowane Korekty & Realne Linie)")

api_key_input = st.sidebar.text_input("The Odds API Key", value=DEFAULT_API_KEY, type="password")
bankroll = st.sidebar.number_input("Twój Budżet (Bankroll PLN / USD)", min_value=10.0, value=1000.0, step=50.0)

if st.sidebar.button("🔄 Rozlicz zaległe mecze (The Odds API)"):
    with st.spinner("Rozliczanie bezbłędnie przez The Odds API..."):
        auto_settle_from_odds_api(api_key_input)
    st.cache_data.clear()
    st.sidebar.success("Zakończono rozliczanie!")
    st.rerun()

st.sidebar.success("🟢 System (Automatyczne Korekty + Realne Linie + Supabase) Aktywny")

teams_dict, season_year = fetch_nba_standings()
live_odds_data = fetch_live_odds(api_key_input)

try:
    update_model_weights_from_bets()
except Exception:
    pass

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏀 Terminarz & Value Bets",
    "📊 Tabela Ligi & Korekty",
    "🎯 Terminal Analityczny & ROI",
    "🧠 Granularny Profiler Drużyn i Rynków",
    "📅 Audyt Kolejki",
])

with tab1:
    st.subheader("Nadchodzące mecze & Automatyczny Audyt Decyzyjny")
    if not live_odds_data:
        st.info("Brak meczów z Odds API. Wybierz drużyny ręcznie z bazy ESPN:")
        all_teams = sorted(list(teams_dict.keys()))
        if all_teams:
            c1, c2 = st.columns(2)
            with c1:
                manual_home = st.selectbox("Gospodarz:", all_teams, index=0)
            with c2:
                manual_away = st.selectbox("Gość:", all_teams, index=1 if len(all_teams) > 1 else 0)
            if manual_home in teams_dict and manual_away in teams_dict:
                res = predict_matchup_advanced(teams_dict[manual_home], teams_dict[manual_away])
                st.markdown("---")
                st.metric("Skorygowany Przewidywany Wynik", f"{res.get('home_pts')} : {res.get('away_pts')}")
    else:
        match_labels = [f"[{m.get('commence_time', '')[:16].replace('T', ' ')} UTC] {m.get('away_team')} @ {m.get('home_team')}" for m in live_odds_data]
        selected_match_label = st.selectbox("Wybierz nadchodzący mecz:", match_labels)
        match_info = live_odds_data[match_labels.index(selected_match_label)]
        raw_home = match_info.get("home_team")
        raw_away = match_info.get("away_team")
        matched_home = TEAM_NAME_MAPPING.get(raw_home, raw_home)
        matched_away = TEAM_NAME_MAPPING.get(raw_away, raw_away)
        if matched_home not in teams_dict:
            matched_home = list(teams_dict.keys())[0]
        if matched_away not in teams_dict:
            matched_away = list(teams_dict.keys())[1]

        st.markdown("<div class='injury-box'>", unsafe_allow_html=True)
        st.subheader("⚙️ Automatyczne Czynniki Obciążeniowe (Match Context)")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            home_b2b = st.checkbox(f"🚨 {matched_home} gra dzień po dniu (B2B)", value=False)
            home_inj_adj = st.slider(f"Kara kontuzji: {matched_home}", 0.0, 8.0, 0.0, 0.5, key="h_inj")
        with col_c2:
            away_b2b = st.checkbox(f"🚨 {matched_away} gra dzień po dniu (B2B)", value=False)
            away_inj_adj = st.slider(f"Kara kontuzji: {matched_away}", 0.0, 8.0, 0.0, 0.5, key="a_inj")
        st.markdown("</div>", unsafe_allow_html=True)

        total_injuries = home_inj_adj + away_inj_adj
        res = predict_matchup_advanced(teams_dict[matched_home], teams_dict[matched_away], home_inj_adj, away_inj_adj, home_b2b, away_b2b)

        bookie_h_odds, bookie_a_odds = 0.0, 0.0
        home_spread_line, home_spread_odds = None, None
        away_spread_line, away_spread_odds = None, None
        for bookie in match_info.get("bookmakers", []):
            for market in bookie.get("markets", []):
                if market.get("key") == "h2h":
                    for out in market.get("outcomes", []):
                        out_name = out.get("name")
                        if out_name == raw_home or TEAM_NAME_MAPPING.get(out_name, out_name) == matched_home:
                            bookie_h_odds = float(out.get("price", 1.9))
                        elif out_name == raw_away or TEAM_NAME_MAPPING.get(out_name, out_name) == matched_away:
                            bookie_a_odds = float(out.get("price", 1.9))
                elif market.get("key") == "spreads":
                    for out in market.get("outcomes", []):
                        out_name = out.get("name")
                        if out_name == raw_home or TEAM_NAME_MAPPING.get(out_name, out_name) == matched_home:
                            home_spread_line = float(out.get("point", 0.0))
                            home_spread_odds = float(out.get("price", 1.9))
                        elif out_name == raw_away or TEAM_NAME_MAPPING.get(out_name, out_name) == matched_away:
                            away_spread_line = float(out.get("point", 0.0))
                            away_spread_odds = float(out.get("price", 1.9))
            if home_spread_line is not None and away_spread_line is not None and bookie_h_odds > 0:
                break

        fav, dog, upset_reasons, fair_dog = analyze_upset_potential(
            matched_home, matched_away, home_inj_adj, away_inj_adj,
            res.get('expected_diff'), bookie_h_odds, bookie_a_odds, res.get('prob_home'), res.get('prob_away')
        )
        is_high_risk = (0.40 < res.get('prob_home') < 0.60) and total_injuries > 4.0
        if is_high_risk:
            st.markdown(f"<div class='warning-box'>⚠️ WYSOKIE RYZYKO / UPSET ALERT: Suma kar: {total_injuries:.1f} pkt.</div>", unsafe_allow_html=True)

        matchup_tags = analyze_matchup_archetype(teams_dict[matched_home], teams_dict[matched_away])
        if matchup_tags:
            st.markdown("<div class='injury-box' style='border-color: #1f6feb;'>", unsafe_allow_html=True)
            st.subheader("🧬 Profil Taktyczny i Automatyczne Korekty Modelu")
            for tag in matchup_tags:
                st.markdown(f"• {tag}")
            st.markdown("</div>", unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Skorygowany Wynik", f"{res.get('home_pts')} : {res.get('away_pts')}")
        c2.metric("Szacowana Różnica", f"{res.get('expected_diff'):+.1f} pkt")
        c3.metric(f"Szansa {matched_home} (ML)", f"{res.get('prob_home')*100:.1f}%")
        c4.metric(f"Szansa {matched_away} (ML)", f"{res.get('prob_away')*100:.1f}%")

        st.markdown("---")
        st.subheader("🎯 Kalkulator Value Betów (Moneyline w Korytarzu Zysku) + Stawka Kelly'ego")
        fair_home = round(1 / res.get("prob_home"), 2)
        fair_away = round(1 / res.get("prob_away"), 2)
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.write(f"**{matched_home} (Gospodarz)**")
            st.write(f"Kurs Sprawiedliwy: **{fair_home:.2f}** | Bukmacher: **{bookie_h_odds if bookie_h_odds > 0 else 'Brak'}**")
            if bookie_h_odds > 0:
                ev_h = (res.get("prob_home") * bookie_h_odds) - 1
                kelly_h = calculate_kelly_stake(bankroll, res.get("prob_home"), bookie_h_odds)
                if not is_high_risk and ev_h > 0 and 1.40 <= bookie_h_odds <= 2.80:
                    st.success(f"✅ OPTYMALNY VALUE! EV: +{ev_h*100:.1f}% | Kelly: **{kelly_h:.2f} PLN**")
                if st.button("➕ Zapisz typ gospodarza", key="save_home_btn"):
                    save_bet(datetime.now().strftime("%Y-%m-%d"), f"{matched_away} @ {matched_home}", matched_home, bookie_h_odds)
                    st.rerun()
        with col_b2:
            st.write(f"**{matched_away} (Gość)**")
            st.write(f"Kurs Sprawiedliwy: **{fair_away:.2f}** | Bukmacher: **{bookie_a_odds if bookie_a_odds > 0 else 'Brak'}**")
            if bookie_a_odds > 0:
                ev_a = (res.get("prob_away") * bookie_a_odds) - 1
                kelly_a = calculate_kelly_stake(bankroll, res.get("prob_away"), bookie_a_odds)
                if not is_high_risk and ev_a > 0 and 1.40 <= bookie_a_odds <= 2.80:
                    st.success(f"✅ OPTYMALNY VALUE! EV: +{ev_a*100:.1f}% | Kelly: **{kelly_a:.2f} PLN**")
                if st.button("➕ Zapisz typ gościa", key="save_away_btn"):
                    save_bet(datetime.now().strftime("%Y-%m-%d"), f"{matched_away} @ {matched_home}", matched_away, bookie_a_odds)
                    st.rerun()

with tab2:
    st.subheader(f"📊 Tabela Sezonu {season_year-1}/{season_year} (Wieloczynnikowa)")
    df = pd.DataFrame(list(teams_dict.values())).sort_values(by="NET_RATING", ascending=False).reset_index(drop=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("🎯 Terminal Analityczny & Krzywa Kapitału")
    bets = load_bets()
    if not bets:
        st.info("Brak zapisanych typów w bazie chmurowej Supabase.")
    else:
        df_bets = pd.DataFrame(bets)
        settled = [b for b in bets if b.get("status") in ["Wygrany", "Przegrany"]]
        if settled:
            settled_sorted = sorted(settled, key=lambda x: (x.get("date", ""), x.get("id", 0)))
            won = [b for b in settled_sorted if b.get("status") == "Wygrany"]
            win_rate = (len(won) / len(settled_sorted)) * 100
            total_staked = len(settled_sorted)
            total_returns = sum([float(b.get("odds", 1.9)) for b in won])
            total_profit = total_returns - total_staked
            roi = ((total_returns - total_staked) / total_staked) * 100 if total_staked > 0 else 0.0
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rozliczone typy", f"{len(settled_sorted)}")
            c2.metric("Zysk (jednostki)", f"{total_profit:+.2f}")
            c3.metric("Win Rate", f"{win_rate:.1f}%")
            c4.metric("ROI", f"{roi:+.2f}%")

            # Krzywa kapitału (Altair)
            cap = float(bankroll)
            curve = [{"Nr": 0, "Kapitał": cap, "Data": "Start"}]
            stake_unit = 10.0
            for idx, b in enumerate(settled_sorted, 1):
                odds_val = float(b.get("odds", 1.9))
                if b.get("status") == "Wygrany":
                    cap += (odds_val - 1.0) * stake_unit
                else:
                    cap -= stake_unit
                curve.append({"Nr": idx, "Kapitał": round(cap, 2), "Data": str(b.get("date", ""))})
            df_curve = pd.DataFrame(curve)
            chart = (
                alt.Chart(df_curve)
                .mark_line(color="#00E676", strokeWidth=2.5)
                .encode(
                    x=alt.X("Nr:Q", title="Numer zakładu"),
                    y=alt.Y("Kapitał:Q", title="Kapitał (PLN)", scale=alt.Scale(zero=False)),
                    tooltip=["Nr", "Data", "Kapitał"],
                )
                .properties(height=300)
            )
            st.altair_chart(chart, use_container_width=True)

        st.dataframe(df_bets, use_container_width=True, hide_index=True)
        if st.button("Wyczyść całą bazę typów w chmurze", key="clear_db_btn"):
            clear_bets()
            st.rerun()

with tab4:
    st.subheader("🧠 Granularny Profiler Skuteczności Drużyn i Rynków")
    bets_all = load_bets()
    settled_all = [b for b in bets_all if b.get("status") in ["Wygrany", "Przegrany"]]
    if not settled_all:
        st.info("Brak rozliczonych zakładów.")
    else:
        df_full = pd.DataFrame(settled_all)
        df_full['is_won'] = df_full['status'].apply(lambda x: 1 if x == "Wygrany" else 0)
        st.dataframe(df_full[['date', 'match', 'pick', 'odds', 'status', 'score']], use_container_width=True, hide_index=True)

with tab5:
    st.subheader("📅 Audyt Kolejki (Matchday & Gameweek Analytics)")
    bets_all_tab5 = load_bets()
    if not bets_all_tab5:
        st.info("Brak zapisanych typów.")
    else:
        df_tab5 = pd.DataFrame(bets_all_tab5)
        available_dates = sorted(df_tab5['date'].dropna().unique(), reverse=True)
        selected_date = st.selectbox("Wybierz datę kolejki:", available_dates, key="select_gameweek_date")
        df_gw = df_tab5[df_tab5['date'] == selected_date]
        st.dataframe(df_gw, use_container_width=True, hide_index=True)
