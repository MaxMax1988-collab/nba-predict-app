from datetime import datetime, timedelta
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
    url = st.secrets.get("SUPABASE_URL", os.environ.get("SUPABASE_URL")) if hasattr(st, "secrets") else os.environ.get("SUPABASE_URL")
    key = st.secrets.get("SUPABASE_KEY", os.environ.get("SUPABASE_KEY")) if hasattr(st, "secrets") else os.environ.get("SUPABASE_KEY")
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
                "def_corr": round(float(np.clip(vals.get("def_corr", 0.0), -3.0, 3.0)), 2),
            }
            for team_name, vals in weights_dict.items()
        ]
        supabase.table("model_weights").upsert(payload, on_conflict="team_name").execute()
    except Exception:
        pass

@st.cache_data(ttl=43200, show_spinner=False)
def update_model_weights_from_bets():
    """Kalibracja rezydualna z wygaszaniem (zamiast ślepego karania za przegrany kupon)."""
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
        res = requests.get(url, params=params, timeout=8)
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
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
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
        st.error("⚠️ Nie udało się pobrać aktualnej tabeli z API ESPN.")
        st.stop()
    return teams_dict, season_year

@st.cache_data(ttl=300)
def fetch_live_odds(api_key):
    if not api_key:
        return []
    url = f"{ODDS_BASE_URL}/odds?apiKey={api_key}&regions=us,eu&markets=h2h,spreads,totals&oddsFormat=decimal"
    try:
        res = requests.get(url, timeout=8)
        return res.json() if res.status_code == 200 else []
    except Exception:
        return []

def calculate_kelly_stake(bankroll, probability, odds):
    if odds <= 1.0:
        return 0.0
    kelly_fraction = (probability * odds - 1.0) / (odds - 1.0)
    return round(bankroll * max(0.0, kelly_fraction * 0.25), 2)

def predict_matchup_advanced(home_team, away_team, home_injury_adj=0.0, away_injury_adj=0.0, home_b2b=False, away_b2b=False):
    h_off = max(80.0, home_team.get("AVG_PTS_FOR") - home_injury_adj - (2.5 if home_b2b else 0.0))
    a_off = max(80.0, away_team.get("AVG_PTS_FOR") - away_injury_adj - (2.5 if away_b2b else 0.0))
    h_def = home_team.get("AVG_PTS_AGAINST")
    a_def = away_team.get("AVG_PTS_AGAINST")
    net_diff = home_team.get("NET_RATING", 0.0) - away_team.get("NET_RATING", 0.0)
    power_diff = home_team.get("TOTAL_POWER", 0.0) - away_team.get("TOTAL_POWER", 0.0)
    exp_h = (h_off + a_def) / 2 + net_diff / 5 + power_diff / 3 + 1.5
    exp_a = (a_off + h_def) / 2 - net_diff / 5 - power_diff / 3 - 1.5
    diff = exp_h - exp_a
    prob_h = max(0.12, min(0.88, 1 / (1 + 10 ** (-diff / 16.0))))
    return {
        "home_pts": round(exp_h, 1),
        "away_pts": round(exp_a, 1),
        "prob_home": prob_h,
        "prob_away": 1 - prob_h,
        "expected_diff": diff,
    }

st.title("🏀 Advanced Multi-Factor NBA Predictor (Kalibracja 2026/27 & Auto-Sync)")

api_key_input = st.sidebar.text_input("The Odds API Key", value=DEFAULT_API_KEY, type="password")
bankroll = st.sidebar.number_input("Twój Budżet (Bankroll PLN)", min_value=10.0, value=1000.0, step=50.0)
staking_mode = st.sidebar.radio("Tryb stawek (ROI / Wykres)", ["Płaska (10 PLN)", "Kelly 0.25x (z bankrolla)"])

if st.sidebar.button("🔄 Rozlicz zaległe mecze (The Odds API)"):
    auto_settle_from_odds_api(api_key_input)
    st.cache_data.clear()
    st.rerun()

teams_dict, season_year = fetch_nba_standings()
live_odds_data = fetch_live_odds(api_key_input)
try:
    update_model_weights_from_bets()
except Exception:
    pass

tab1, tab2, tab3 = st.tabs(["🏀 Terminarz & Filtr 1.40 / P>=70% / +EV", "📊 Tabela Ligi", "🎯 ROI & Krzywa Kapitału"])

with tab1:
    st.caption("Twardy filtr selekcji głównej: Kurs ≥ 1.40, P_post ≥ 70%, EV > 0.")
    if not live_odds_data:
        st.info("Brak aktywnych linii z The Odds API – tryb ręczny:")
        teams_list = sorted(teams_dict.keys())
        c1, c2 = st.columns(2)
        h_t = c1.selectbox("Gospodarz", teams_list, index=0)
        a_t = c2.selectbox("Gość", teams_list, index=1)
        pred = predict_matchup_advanced(teams_dict[h_t], teams_dict[a_t])
        st.metric("Prognoza wyniku", f"{pred['home_pts']} : {pred['away_pts']}")
    else:
        labels = [f"[{m.get('commence_time','')[:16]}] {m.get('away_team')} @ {m.get('home_team')}" for m in live_odds_data]
        sel = st.selectbox("Wybierz mecz:", labels)
        m = live_odds_data[labels.index(sel)]
        h_raw, a_raw = m.get("home_team"), m.get("away_team")
        h_t = TEAM_NAME_MAPPING.get(h_raw, h_raw if h_raw in teams_dict else list(teams_dict.keys())[0])
        a_t = TEAM_NAME_MAPPING.get(a_raw, a_raw if a_raw in teams_dict else list(teams_dict.keys())[1])
        pred = predict_matchup_advanced(teams_dict[h_t], teams_dict[a_t])
        c1, c2, c3 = st.columns(3)
        c1.metric("Prognoza", f"{pred['home_pts']} : {pred['away_pts']}")
        c2.metric(f"P_post {h_t}", f"{pred['prob_home']*100:.1f}%")
        c3.metric(f"P_post {a_t}", f"{pred['prob_away']*100:.1f}%")

with tab2:
    df_t = pd.DataFrame(list(teams_dict.values())).sort_values("NET_RATING", ascending=False)
    st.dataframe(df_t, use_container_width=True, hide_index=True)

with tab3:
    bets = load_bets()
    settled = [b for b in bets if b.get("status") in ["Wygrany", "Przegrany"]]
    if not settled:
        st.info("Brak rozliczonych zakładów w Supabase.")
    else:
        settled = sorted(settled, key=lambda x: (x.get("date", ""), x.get("id", 0)))
        cap = float(bankroll)
        curve = [{"Nr": 0, "Kapitał": cap}]
        total_stake = 0.0
        total_ret = 0.0
        for i, b in enumerate(settled, 1):
            odds = float(b.get("odds", 1.9))
            p_est = 1.0 / odds
            stake = 10.0 if staking_mode.startswith("Płaska") else max(5.0, calculate_kelly_stake(cap, min(0.85, p_est + 0.05), odds))
            total_stake += stake
            if b.get("status") == "Wygrany":
                ret = odds * stake
                total_ret += ret
                cap += (ret - stake)
            else:
                cap -= stake
            curve.append({"Nr": i, "Kapitał": round(cap, 2)})
        profit = total_ret - total_stake
        roi = (profit / total_stake * 100) if total_stake else 0.0
        c1, c2, c3 = st.columns(3)
        c1.metric("Zysk", f"{profit:+.2f} PLN")
        c2.metric("ROI", f"{roi:+.2f}%")
        c3.metric("Kapitał końcowy", f"{cap:.2f} PLN")
        df_c = pd.DataFrame(curve)
        chart = alt.Chart(df_c).mark_line(color="#00E676", strokeWidth=3).encode(x="Nr:Q", y=alt.Y("Kapitał:Q", scale=alt.Scale(zero=False)))
        st.altair_chart(chart, use_container_width=True) 
