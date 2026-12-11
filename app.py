import json
import random
from datetime import date, timedelta
from pathlib import Path
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import streamlit as st
from ai_engine import FEATURE_NAMES, LEVELS, load_feedback, add_feedback, train_model, explain
from study_scheduler import build_schedule, export_excel
from arunaz_chat import interpret, explain_changes, parse_calendar_dates, parse_hours
from gemini_assistant import ask_gemini, understand_arunaz

st.set_page_config(page_title='AI Student Planner 2.0', page_icon='🎓', layout='wide')
DATA = Path(__file__).with_name('tasks.json')
st.markdown("""<style>

/* Reference-inspired lavender hero banner, scoped to home page. */
.study-hero{position:relative;overflow:hidden;padding:24px 26px 18px;border-radius:27px;background:linear-gradient(125deg,#f0e7ff 0%,#eae0ff 57%,#e8dcff 100%);border:1px solid #e5d8fc;color:#30214e;margin:0 0 14px;box-shadow:0 9px 28px rgba(105,73,158,.055)}
.study-hero-top{display:flex;align-items:center;justify-content:space-between;gap:12px}
.study-hero-pill{display:inline-flex;padding:5px 13px;border:2px solid #9266dc;border-radius:999px;color:#8052cf;font-weight:800;font-size:.78rem;letter-spacing:.075em}
.study-hero-spark{font-size:2.1rem;color:#8d61d8;line-height:1}
.study-hero-main{display:flex;justify-content:space-between;align-items:center;gap:10px}
.study-hero-copy{max-width:670px;padding:17px 0 12px}
.study-hero-copy h1{color:#30214e!important;font-size:clamp(2rem,3.7vw,3.25rem)!important;line-height:1.1!important;letter-spacing:-.055em!important;font-weight:850!important;margin:0 0 17px!important}
.study-hero-copy p{font-size:clamp(.95rem,1.35vw,1.16rem);font-weight:560;line-height:1.55;color:#675a80;margin:0!important;max-width:600px}
.study-hero-art{width:205px;min-width:155px;max-width:28%;filter:drop-shadow(0 13px 13px rgba(94,62,160,.13))}
.study-hero-art svg{display:block;width:100%;height:auto}
.study-hero-features{display:grid;grid-template-columns:1fr 1fr;gap:13px;margin-top:7px}
.study-feature{background:#fff;border-radius:18px;padding:16px 19px;display:flex;flex-direction:column;gap:4px;min-width:0}
.study-feature-icon{font-size:1.75rem;line-height:1;color:#8657d6;margin-bottom:6px}
.study-feature strong{font-size:1.22rem;color:#252037;line-height:1.2}
.study-feature>span:last-child{font-size:.91rem;color:#80748e}
.study-hero-footer{text-align:right;font-size:.82rem;letter-spacing:.02em;color:#8959d7;font-weight:850;margin-top:16px}
@media(max-width:680px){.study-hero{padding:18px 17px 15px;border-radius:22px}.study-hero-copy{padding:18px 0 12px}.study-hero-copy h1{font-size:2rem!important}.study-hero-copy p{font-size:.92rem}.study-hero-art{min-width:85px;width:115px}.study-hero-features{gap:8px}.study-feature{padding:12px 11px;border-radius:13px}.study-feature strong{font-size:.95rem}.study-feature>span:last-child{font-size:.75rem}.study-hero-pill{font-size:.66rem;padding:4px 9px}}

/* One light visual system. Streamlit widget colours come from config.toml. */
/* Compact dashboard: show key information without scrolling at desktop heights. */
.dashboard-greeting { padding: 22px 27px !important; min-height: 0 !important; margin-bottom: 10px !important; }
.dashboard-greeting h1 { font-size: 1.72rem !important; margin: 6px 0 !important; }
.dashboard-greeting p { margin: 0 !important; font-size: .91rem !important; }
.dashboard-greeting .greeting-icon { font-size: 2rem !important; }
.date-strip { margin: 13px 0 17px !important; gap: 7px !important; }
.date-tile { min-height: 91px !important; padding: 13px 8px !important; }
.date-tile strong { font-size: 1.38rem !important; }
.date-tile small, .date-tile span { font-size: .79rem !important; }
.task-card { padding: 15px 17px !important; margin-bottom: 10px !important; }
.task-card p { margin: 3px 0 0 !important; }
[data-testid="stMetric"] { padding: 17px 19px !important; }
[data-testid="stMetricValue"] { font-size: 1.85rem !important; }
.block-container { padding-top: 1.15rem !important; }

:root { color-scheme: light; }
html, body, .stApp, [data-testid="stAppViewContainer"] { background: #f6f7fc !important; color: #28243d !important; }
[data-testid="stHeader"] { background: rgba(246,247,252,.95) !important; }
[data-testid="stSidebar"] { background: #fff !important; border-right: 1px solid #eceaf3 !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .5rem !important; }
[data-testid="stSidebar"] h1 { font-size: 1.35rem !important; color: #674ac0 !important; margin: 0 0 18px !important; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 6px !important; }
[data-testid="stSidebar"] [role="radiogroup"] label { width: 100%; border: 0 !important; border-radius: 11px !important; padding: 12px 14px !important; background: transparent !important; min-height: 46px !important; font-size: .94rem !important; font-weight: 550 !important; transition: background .16s ease; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #f4f0ff !important; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #eee7ff !important; color: #6245bc !important; font-weight: 750 !important; }
[data-testid="stSidebar"] [role="radiogroup"] label [data-testid="stWidgetLabel"] { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label [data-baseweb="radio"], [data-testid="stSidebar"] [role="radiogroup"] label [role="radio"] { display: none !important; }
.block-container { max-width: 1240px !important; padding: 2rem 2.3rem 4rem !important; }
h1, h2, h3, h4 { color: #29233e !important; letter-spacing: -.035em; }
h1 { font-size: 2.05rem !important; font-weight: 800 !important; margin-bottom: 1.2rem !important; }
h2 { font-size: 1.45rem !important; } h3 { font-size: 1.12rem !important; }
[data-testid="stCaptionContainer"] { color: #79758c !important; }
[data-testid="stMetric"], .home-panel, .donut-panel { background: #fff !important; border: 1px solid #eceaf3 !important; border-radius: 16px !important; box-shadow: 0 6px 24px rgba(58,42,105,.035) !important; }
[data-testid="stMetric"] { padding: 18px 20px !important; }
[data-testid="stMetricLabel"] { color: #77738b !important; font-size: .87rem !important; }
[data-testid="stMetricValue"] { color: #332951 !important; font-weight: 750 !important; }
.stButton > button, [data-testid="stDownloadButton"] button, [data-testid="stFormSubmitButton"] button { min-height: 43px !important; padding: 9px 18px !important; border-radius: 10px !important; background: #fff !important; border: 1px solid #e3dcef !important; color: #5b478e !important; box-shadow: none !important; font-weight: 650 !important; }
.stButton > button:hover, [data-testid="stDownloadButton"] button:hover { background: #f5f0ff !important; border-color: #bba9e6 !important; color: #4b357f !important; }
.stButton > button[kind="primary"], [data-testid="stDownloadButton"] button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] { background: #7958db !important; color: white !important; border-color: #7958db !important; }
.stButton > button[kind="primary"]:hover { background: #6948c8 !important; color: white !important; }
.stButton button p, [data-testid="stDownloadButton"] button p, [data-testid="stFormSubmitButton"] button p { color: inherit !important; }
[data-testid="stAlert"] { border-radius: 12px !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span, [data-testid="stAlert"] div { color: #2d2940 !important; }
[data-testid="stExpander"], [data-testid="stForm"] { background: #fff !important; border: 1px solid #eceaf3 !important; border-radius: 12px !important; }
[data-testid="stExpander"] summary { padding: 7px 12px !important; font-weight: 600 !important; }
[data-testid="stExpander"] summary:hover { color: #6d4bc8 !important; }
[data-testid="stProgress"] [role="progressbar"] > div { background: #7958db !important; }
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea { color: #28243d !important; background: white !important; }
[data-baseweb="tab"][aria-selected="true"] { color: #6d4bc8 !important; }
[data-testid="stChatMessage"] { background: #fff !important; border: 1px solid #eceaf3 !important; border-radius: 14px !important; padding: 14px !important; }
[data-testid="stChatInput"] { background: white !important; }
[data-testid="stChatInput"] textarea { color: #28243d !important; -webkit-text-fill-color: #28243d !important; }
[data-testid="stChatInput"] textarea::placeholder { color: #817b93 !important; }
.pixel-hero { display: flex; justify-content: space-between; align-items: center; min-height: 142px; padding: 25px 30px; border: 1px solid #e5dcfb; border-radius: 18px; background: linear-gradient(115deg,#eee7ff,#f6f1ff 70%,#e9e0ff); margin-bottom: 18px; overflow: hidden; }
.pixel-hero h2 { color: #3d2c67 !important; font-size: 1.5rem !important; margin: 0 0 7px !important; }
.pixel-hero p { color: #6f618c !important; margin: 0 !important; }
.pixel-face { display: flex; align-items: center; justify-content: center; width: 76px; height: 76px; border-radius: 23px; background: #fff; border: 3px solid #a58bdf; flex: 0 0 auto; position: relative; }
.pixel-face::before, .pixel-face::after { content: ""; position: absolute; top: 24px; width: 10px; height: 13px; background: #7855c9; border-radius: 50%; }
.pixel-face::before { left: 19px; } .pixel-face::after { right: 19px; }
.pixel-face .smile { position: absolute; bottom: 15px; width: 23px; height: 11px; border-bottom: 3px solid #7855c9; border-radius: 0 0 50% 50%; }
.home-task { background: #fff !important; border: 1px solid #eae7f2 !important; border-radius: 12px !important; padding: 15px 17px !important; margin-bottom: 10px !important; }
.home-task strong { color: #332951 !important; }
.home-task .meta { color: #79758b !important; margin-top: 5px; font-size: .85rem; }
.week-grid { display: grid !important; grid-template-columns: repeat(7,minmax(0,1fr)) !important; gap: 9px !important; margin: 16px 0 !important; }
.week-day { background: white !important; border: 1px solid #eae7f2 !important; border-radius: 12px !important; min-height: 132px !important; padding: 11px !important; color: #332951 !important; }
.week-day b { color: #3c3154 !important; }
.week-item { background: #eee7ff !important; border-radius: 8px !important; padding: 7px !important; font-size: .76rem !important; color: #59418c !important; margin-top: 7px !important; overflow-wrap: anywhere; }
.week-item.review { background: #e9f2ff !important; color: #3c648f !important; }
.week-item.rest { background: #e8f7ef !important; color: #347255 !important; }
.week-item.blocked { background: #fff0f2 !important; color: #a64e6b !important; }
hr { border-color: #eae7f2 !important; }
@media(max-width:900px){ .block-container{padding:1.5rem 1rem!important}.week-grid{grid-template-columns:repeat(4,minmax(0,1fr))!important} }
@media(max-width:600px){ .week-grid{grid-template-columns:repeat(2,minmax(0,1fr))!important}.pixel-face{display:none!important} }
.dashboard-greeting{display:flex;align-items:center;justify-content:space-between;background:linear-gradient(105deg,#f1eaff 0%,#e9e0ff 75%,#e0d3ff 100%);padding:28px 32px;border:1px solid #e5dbfb;border-radius:19px;margin-bottom:16px}
.dashboard-greeting h1{margin:5px 0 7px!important;font-size:2rem!important}
.dashboard-greeting p{color:#6e6088;margin:0;font-size:.96rem}
.eyebrow,.section-kicker{font-size:.73rem;letter-spacing:.12em;font-weight:800;color:#8a71bd}
.greeting-icon{font-size:4rem;color:#8868dc;line-height:1}
.section-kicker{margin:28px 0 12px}
.date-strip{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:10px;margin:10px 0 26px}
.date-tile{background:white;border:1px solid #eae7f2;border-radius:14px;padding:14px 8px;display:flex;flex-direction:column;align-items:center;gap:7px}
.date-tile small{color:#817a96;font-size:.7rem;font-weight:700}
.date-tile strong{font-size:1.4rem;color:#342b4d}
.date-tile span{font-size:.76rem;color:#765f9c}
.date-tile-today{background:#eee6ff;border-color:#bea9ef}
.task-card{background:#fff;border:1px solid #ebe7f3;border-radius:14px;padding:17px 18px;margin-bottom:10px}
.task-card-top{display:flex;justify-content:space-between;gap:12px;align-items:center}
.task-card-top strong{font-size:.95rem;color:#342b4d}
.task-card-top span{font-size:.76rem;color:#7259a5;background:#f1ebff;border-radius:20px;padding:5px 10px;white-space:nowrap}
.task-card p{margin:8px 0 0;color:#817a96;font-size:.85rem}
@media(max-width:700px){.date-strip{grid-template-columns:repeat(4,minmax(0,1fr))}.dashboard-greeting{padding:22px}.greeting-icon{display:none}}
</style>""", unsafe_allow_html=True)

def pixel_card(title, message, busy=False):
    mood='busy' if busy else ''
    st.markdown(f"""<div class="pixel-hero"><div><h2>{title}</h2><p>{message}</p></div><div class="pixel-face {mood}" role="img" aria-label="Пиксель"><span class="smile"></span></div></div>""", unsafe_allow_html=True)

from html import escape as html_escape
def week_view(df, view_key):
    if df.empty:
        st.info('Занятий в выбранном периоде нет.')
        return
    days=sorted(df['Дата'].unique())
    start=st.selectbox('📆 Неделя',list(range(0,len(days),7)),format_func=lambda x:days[x].strftime('%d.%m')+' — '+days[min(x+6,len(days)-1)].strftime('%d.%m'),key='week_'+view_key)
    cards=[]
    for d in days[start:start+7]:
        items=[]
        for _,r in df[df['Дата']==d].iterrows():
            status=str(r['Статус'])
            kind='blocked' if 'Недоступ' in status else 'rest' if 'Отдых' in status else 'review' if 'Повтор' in status else ''
            label='⛔ Недоступен' if kind=='blocked' else '🌿 Отдых' if kind=='rest' else ('🔁 ' if kind=='review' else '📚 ')+str(r['Предмет'])+' · '+str(r['Часов'])+' ч'
            items.append('<div class="week-item '+kind+'">'+html_escape(label)+'</div>')
        cards.append('<div class="week-day"><b>'+d.strftime('%d.%m')+'</b>'+''.join(items)+'</div>')
    st.markdown('<div class="week-grid">'+''.join(cards)+'</div>',unsafe_allow_html=True)

# Each browser keeps its own private planner state. Never load shared tasks.json.
browser_storage = components.declare_component(
    "planner_browser_storage", path=str(Path(__file__).with_name("browser_storage"))
)
PREF_KEYS = ("plan_hours", "plan_auto_horizon", "plan_horizon", "plan_start",
             "plan_end", "plan_weekends", "arunaz_limits")
if "_browser_loaded" not in st.session_state:
    result = browser_storage(mode="read", key="planner_storage", default=None)
    if result is None:
        st.stop()
    if result.get("kind") == "error":
        st.error("Не удалось прочитать данные браузера: " + result.get("message", ""))
        st.stop()
    stored = result.get("data") or {}
    st.session_state.tasks = stored.get("tasks", []) if isinstance(stored.get("tasks", []), list) else []
    st.session_state.blocked_days = [
        date.fromisoformat(x) for x in stored.get("blocked_days", [])
        if isinstance(x, str)
    ]
    for key in PREF_KEYS:
        if key in stored:
            value = stored[key]
            if key in ("plan_start", "plan_end") and isinstance(value, str):
                value = date.fromisoformat(value)
            st.session_state[key] = value
    if isinstance(st.session_state.get('arunaz_limits'), dict):
        st.session_state.arunaz_limits = {str(k): float(v) for k,v in st.session_state.arunaz_limits.items()}
    st.session_state.pixel_memory = stored.get("pixel_memory", {}) if isinstance(stored.get("pixel_memory"), dict) else {}
    saved_messages = stored.get("arunaz_messages")
    if isinstance(saved_messages, list):
        st.session_state.arunaz_messages = [m for m in saved_messages[-80:] if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
    st.session_state._browser_loaded = True
    st.rerun()

def save():
    # A rerun flushes the updated session state to browser storage.
    pass

def browser_payload():
    payload = {"tasks": st.session_state.tasks,
               "blocked_days": [d.isoformat() for d in st.session_state.get("blocked_days", [])]}
    for key in PREF_KEYS:
        if key in st.session_state:
            value = st.session_state[key]
            payload[key] = value.isoformat() if isinstance(value, date) else value
    if isinstance(st.session_state.get("arunaz_messages"), list):
        payload["arunaz_messages"] = st.session_state.arunaz_messages[-80:]
    payload["pixel_memory"] = st.session_state.get("pixel_memory", {})
    return payload

def days_left(t): return (date.fromisoformat(t['deadline'])-date.today()).days

def features(t): return [max(-10,min(90,days_left(t))),int(t['difficulty']),float(t['hours'])]

@st.cache_resource
def get_model(feedback_json):
    return train_model(json.loads(feedback_json))

feedback = load_feedback()
MODEL, REAL_MODE = get_model(json.dumps(feedback, sort_keys=True))
LEVEL = LEVELS

def priority(t):
    label, _, _ = explain(MODEL, features(t), days_left(t))
    return label

def pending(): return [t for t in st.session_state.tasks if not t.get('done',False)]

def ranked(): return sorted(pending(),key=lambda t:(-priority(t),days_left(t),-int(t['difficulty'])))

st.sidebar.title('🎓 AI Planner')
if 'home_target' in st.session_state:
    st.session_state.main_page=st.session_state.pop('home_target')
page=st.sidebar.radio('Навигация',['🏠 Главная','📚 Мои задания','🧠 AI-анализ','🗓️ Расписание','💬 Пиксель'],key='main_page')

if page=='🏠 Главная':
    from html import escape
    st.markdown("""<section class="study-hero">
      <div class="study-hero-top"><span class="study-hero-pill">AI STUDENT PLANNER</span><span class="study-hero-spark">✧</span></div>
      <div class="study-hero-main"><div class="study-hero-copy">
        <h1>Учись умнее.<br>Успевай больше.</h1>
        <p>Твой персональный AI-помощник для планирования учёбы, заданий и дедлайнов.</p>
      </div><div class="study-hero-art" aria-hidden="true">
        <svg viewBox="0 0 210 185" xmlns="http://www.w3.org/2000/svg" fill="none">
          <circle cx="105" cy="92" r="80" fill="#D9C7FF" opacity=".6"/>
          <rect x="44" y="22" width="126" height="140" rx="22" fill="#fff" stroke="#B9A0EF" stroke-width="3" transform="rotate(9 107 92)"/>
          <rect x="55" y="31" width="126" height="140" rx="20" fill="#F9F6FF" stroke="#8D67D7" stroke-width="3"/>
          <rect x="80" y="20" width="76" height="22" rx="10" fill="#8D67D7"/>
          <rect x="74" y="65" width="19" height="19" rx="5" fill="#E8DFFF" stroke="#9B76E2" stroke-width="2"/>
          <path d="m79 74 5 5 9-12" stroke="#7C50D0" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
          <rect x="103" y="71" width="54" height="7" rx="3.5" fill="#B6A0E8"/>
          <rect x="74" y="100" width="19" height="19" rx="5" fill="#E8DFFF" stroke="#9B76E2" stroke-width="2"/>
          <path d="m79 109 5 5 9-12" stroke="#7C50D0" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
          <rect x="103" y="106" width="45" height="7" rx="3.5" fill="#B6A0E8"/>
          <rect x="74" y="134" width="75" height="7" rx="3.5" fill="#DDD2F5"/>
          <circle cx="165" cy="142" r="28" fill="#8457D6"/>
          <path d="M153 144c8-3 12-8 13-17 3 10 8 14 17 17-10 2-15 7-17 17-2-10-7-15-13-17Z" fill="#fff"/>
        </svg>
      </div></div>
      <div class="study-hero-features">
        <div class="study-feature"><span class="study-feature-icon">▣</span><strong>Планирование</strong><span>Задачи и расписание</span></div>
        <div class="study-feature"><span class="study-feature-icon">✧</span><strong>AI-помощник</strong><span>Умная организация</span></div>
      </div>
      <div class="study-hero-footer">YOUR STUDY JOURNEY ✦</div>
    </section>""", unsafe_allow_html=True)
    c1,c2,c3=st.columns([1,1,1])
    if c1.button('＋ Добавить задание',use_container_width=True,type='primary',key='home_add'):
        st.session_state.home_target='📚 Мои задания'
        st.rerun()
    if c2.button('📅 Расписание',use_container_width=True,key='home_schedule'):
        st.session_state.home_target='🗓️ Расписание'
        st.rerun()
    if c3.button('✦ Спросить Пикселя',use_container_width=True,key='home_pixel'):
        st.session_state.home_target='💬 Пиксель'
        st.rerun()
    tasks=st.session_state.tasks
    done=sum(bool(t.get('done')) for t in tasks)
    total=len(tasks)
    active=ranked()
    study_hours=sum(float(t.get('hours',0)) for t in active)
    m1,m2,m3,m4=st.columns(4)
    m1.metric('Все задания',total)
    m2.metric('Выполнено',done)
    m3.metric('Осталось',total-done)
    m4.metric('Учебная нагрузка',f'{study_hours:g} ч')
    today=date.today()
    preview=pd.DataFrame()
    if active:
        preview_end=today+timedelta(days=6)
        preview,_,_=build_schedule(active,st.session_state.get('plan_hours',3),7,
            prefer_weekends=st.session_state.get('plan_weekends',True),
            allow_overload=False,return_details=True,start_date=today,end_date=preview_end,
            blocked_dates=st.session_state.get('blocked_days',[]),
            daily_limits=st.session_state.get('arunaz_limits',{}))
    strip=[]
    day_hours=[]
    for offset in range(7):
        day=today+timedelta(days=offset)
        entries=preview[preview['Дата']==day] if not preview.empty else pd.DataFrame()
        hours=float(entries['Часов'].sum()) if not entries.empty else 0
        blocked=day in st.session_state.get('blocked_days',[]) or st.session_state.get('arunaz_limits',{}).get(day.isoformat())==0
        day_hours.append({'День':day.strftime('%a %d'),'Часы':round(hours,2)})
        strip.append('<div class="date-tile '+('date-tile-today' if offset==0 else '')+'"><small>'+['ПН','ВТ','СР','ЧТ','ПТ','СБ','ВС'][day.weekday()]+'</small><strong>'+str(day.day)+'</strong><span>'+('Выходной' if blocked else f'{hours:g} ч')+'</span></div>')
    st.markdown('<div class="date-strip">'+''.join(strip)+'</div>',unsafe_allow_html=True)
    left,right=st.columns([1.45,1],gap='medium')
    with left:
        st.subheader('Срочные задания')
        if not active:
            st.info('Нет активных заданий. Добавь первое задание.')
        for t in active[:2]:
            left_days=days_left(t)
            marker='🔴' if left_days<=2 else '🟡' if left_days<=5 else '🟣'
            label='Просрочено' if left_days<0 else 'Сегодня' if left_days==0 else f'Через {left_days} дн.'
            st.markdown('<div class="task-card"><div class="task-card-top"><strong>'+marker+' '+escape(t['name'])+'</strong><span>'+escape(label)+'</span></div><p>'+escape(t['subject'])+' · '+f"{float(t['hours']):g} ч"+' · Сложность '+str(t['difficulty'])+'</p></div>',unsafe_allow_html=True)
        if st.button('Все задания',key='home_all_tasks',use_container_width=True):
            st.session_state.home_target='📚 Мои задания'
            st.rerun()
    with right:
        st.subheader('Нагрузка на неделю')
        st.bar_chart(pd.DataFrame(day_hours).set_index('День'),color='#9475E8',height=225)

elif page=='📚 Мои задания':
    st.title('Мои задания')
    total = len(st.session_state.tasks)
    done_count = sum(bool(t.get('done')) for t in st.session_state.tasks)
    c1,c2,c3 = st.columns(3)
    c1.metric('Всего', total)
    c2.metric('Готово', done_count)
    c3.metric('Осталось', total-done_count)
    with st.expander('＋ Новое задание', expanded=not bool(st.session_state.tasks)):
        with st.form('add', clear_on_submit=True):
            name=st.text_input('Задание',placeholder='Например, лабораторная №5')
            subject=st.text_input('Предмет',placeholder='Python')
            c1,c2=st.columns(2)
            task_start=c1.date_input('Начало',value=date.today())
            deadline=c2.date_input('Дедлайн',value=date.today()+timedelta(days=3))
            c3,c4=st.columns(2)
            difficulty=c3.select_slider('Сложность',options=[1,2,3,4,5],value=3)
            hours=c4.number_input('Часы',min_value=.5,max_value=100.,value=2.,step=.5)
            if st.form_submit_button('Добавить',type='primary',use_container_width=True):
                if not name.strip() or not subject.strip():
                    st.error('Заполни задание и предмет.')
                elif task_start>deadline:
                    st.error('Проверь даты.')
                else:
                    import uuid
                    st.session_state.tasks.append(dict(id=str(uuid.uuid4()),name=name.strip(),subject=subject.strip(),start_date=task_start.isoformat(),deadline=deadline.isoformat(),difficulty=difficulty,hours=float(hours),done=False))
                    save()
                    st.rerun()
    if st.session_state.tasks:
        view=st.radio('Показать',options=['Активные','Выполненные','Все'],horizontal=True,key='task_filter')
        shown=[t for t in st.session_state.tasks if view=='Все' or bool(t.get('done'))==(view=='Выполненные')]
        if not shown:
            st.info('Здесь пока пусто.')
        for t in sorted(shown,key=lambda x:x['deadline']):
            left, middle, right = st.columns([5,2,2])
            left.markdown(('~~' if t.get('done') else '**')+html_escape(t['name'])+('~~' if t.get('done') else '**'))
            left.caption(f"{t['subject']} · {t['deadline']} · {float(t['hours']):g} ч")
            if middle.button('↩ Вернуть' if t.get('done') else '✓ Готово',key='toggle_'+t['id'],use_container_width=True):
                t['done']=not bool(t.get('done'))
                save()
                st.rerun()
            if right.button('Изменить',key='open_edit_'+t['id'],use_container_width=True):
                st.session_state.task_editing=t['id'] if st.session_state.get('task_editing')!=t['id'] else None
                st.rerun()
            if st.session_state.get('task_editing')==t['id']:
                with st.form('edit_'+t['id']):
                    n=st.text_input('Название',value=t['name'])
                    subj=st.text_input('Предмет',value=t['subject'])
                    x1,x2=st.columns(2)
                    sd=x1.date_input('Начало',value=date.fromisoformat(t.get('start_date') or date.today().isoformat()))
                    d=x2.date_input('Дедлайн',value=date.fromisoformat(t['deadline']))
                    x3,x4=st.columns(2)
                    dif=x3.slider('Сложность',1,5,int(t['difficulty']))
                    h=x4.number_input('Часы',min_value=.5,max_value=100.,value=float(t['hours']),step=.5)
                    save_clicked=st.form_submit_button('Сохранить',type='primary')
                    delete_clicked=st.form_submit_button('Удалить')
                    if save_clicked:
                        if not n.strip() or not subj.strip() or sd>d:
                            st.error('Проверь название, предмет и даты.')
                        else:
                            t.update(name=n.strip(),subject=subj.strip(),start_date=sd.isoformat(),deadline=d.isoformat(),difficulty=dif,hours=float(h))
                            st.session_state.task_editing=None
                            save()
                            st.rerun()
                    if delete_clicked:
                        st.session_state.tasks=[x for x in st.session_state.tasks if x['id']!=t['id']]
                        st.session_state.task_editing=None
                        save()
                        st.rerun()

elif page=='🧠 AI-анализ':
    st.title('🧠 AI-анализ')
    st.caption('Приоритеты заданий')
    tasks=ranked()
    if not tasks:
        st.info('Добавь задание, чтобы увидеть анализ.')
    else:
        total_hours=sum(float(t['hours']) for t in tasks)
        soon=sum(days_left(t)<=3 for t in tasks)
        high=sum(priority(t)==2 for t in tasks)
        c1,c2,c3=st.columns(3)
        c1.metric('Заданий',len(tasks))
        c2.metric('Срочных',high)
        c3.metric('Часов',f'{total_hours:g}')
        a,b,c=st.columns(3)
        a.metric('🔴 Высокий',sum(priority(t)==2 for t in tasks))
        b.metric('🟡 Средний',sum(priority(t)==1 for t in tasks))
        c.metric('🟢 Низкий',sum(priority(t)==0 for t in tasks))
        st.subheader('Что делать первым?')
        for t in tasks[:8]:
            level=priority(t)
            marker=['🟢','🟡','🔴'][level]
            with st.container(border=True):
                left,right=st.columns([5,2])
                left.markdown(f"**{html_escape(t['name'])}**")
                left.caption(f"{t['subject']} · {t['deadline']} · {float(t['hours']):g} ч")
                right.markdown(marker+' '+LEVEL[level])
        if st.button('📅 Открыть расписание',use_container_width=True,key='ai_go_schedule'):
            st.session_state.home_target='🗓️ Расписание'
            st.rerun()
        with st.expander('📋 Все задания'):
            rows=[{'Задание':t['name'],'Предмет':t['subject'],'Дедлайн':t['deadline'],'Часы':t['hours'],'Приоритет':LEVEL[priority(t)]} for t in tasks]
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        with st.expander('❔ Почему такой приоритет?'):
            selected_id=st.selectbox('Задание',[t['id'] for t in tasks],format_func=lambda i:next(t['name'] for t in tasks if t['id']==i))
            selected=next(t for t in tasks if t['id']==selected_id)
            predicted,confidence,reasons=explain(MODEL,features(selected),days_left(selected))
            st.metric('Приоритет',LEVEL[predicted])
            st.caption(f'Оценка модели: {confidence:.0%} · {reasons}')
        with st.expander('📊 Графики'):
            by_subject={}
            for t in tasks:
                by_subject[t['subject']]=by_subject.get(t['subject'],0)+float(t['hours'])
            st.bar_chart(pd.Series(by_subject,name='Часы'))
            st.bar_chart(pd.Series([sum(priority(t)==i for t in tasks) for i in range(3)],index=['Низкий','Средний','Высокий']))
        with st.expander('🎯 Изменить оценку AI'):
            st.caption('Random Forest · 120 деревьев · '+('Пользовательские оценки' if REAL_MODE else 'Демонстрационные данные'))
            chosen=st.selectbox('Задание для оценки',[t['id'] for t in tasks],format_func=lambda i:next(t['name'] for t in tasks if t['id']==i),key='ai_feedback_task')
            item=next(t for t in tasks if t['id']==chosen)
            corrected=st.selectbox('Правильный приоритет',[0,1,2],format_func=lambda i:LEVEL[i],key='ai_feedback_level')
            if st.button('Сохранить оценку',type='primary'):
                try:
                    add_feedback(features(item),corrected)
                    st.success('Оценка сохранена.')
                except OSError as error:
                    st.error(str(error))

elif page=='💬 Пиксель':
    from pixel_agent import interpret_pixel, validate_task_fields, remember_facts, local_answer
    import re
    import uuid
    st.title('Пиксель')
    st.caption('Задания · расписание · вопросы')
    gemini_key = st.secrets.get('GEMINI_API_KEY', '')
    if 'arunaz_messages' not in st.session_state:
        st.session_state.arunaz_messages = [{'role':'assistant','content':'Привет! Я Пиксель. Могу показать план, объяснить приоритеты, добавить или изменить задания и освободить день.'}]

    def pixel_schedule(limits=None):
        active = ranked()
        if not active:
            return None, [], {'warnings': [], 'unplanned_hours': 0}
        today = date.today()
        end = max(today, max(date.fromisoformat(t['deadline']) for t in active))
        horizon = max(1, min(365, (end-today).days+1))
        return build_schedule(active, st.session_state.get('plan_hours', 3), horizon,
            prefer_weekends=st.session_state.get('plan_weekends', True),
            return_details=True, blocked_dates=st.session_state.get('blocked_days', []),
            daily_limits=limits if limits is not None else st.session_state.get('arunaz_limits', {}))

    def pixel_context():
        task_rows = []
        for t in st.session_state.tasks:
            label, confidence, reasons = explain(MODEL, features(t), days_left(t))
            task_rows.append({**t, 'priority': LEVEL[label], 'confidence': round(float(confidence), 3),
                              'priority_factors': str(reasons), 'days_left': days_left(t)})
        return {'tasks': task_rows, 'today': date.today().isoformat(),
                'total': len(task_rows), 'completed': sum(bool(t.get('done')) for t in task_rows),
                'settings': {'hours_per_day': st.session_state.get('plan_hours', 3),
                             'prefer_weekends': st.session_state.get('plan_weekends', True),
                             'blocked_days': [str(d) for d in st.session_state.get('blocked_days', [])],
                             'daily_limits': st.session_state.get('arunaz_limits', {})},
                'memory': st.session_state.get('pixel_memory', {}),
                'available_pages': ['Главная','Мои задания','AI-анализ','Расписание','Пиксель']}

    def pixel_read_action(intent, action, question):
        tasks = ranked()
        if intent == 'overview':
            total = len(st.session_state.tasks)
            done = sum(bool(t.get('done')) for t in st.session_state.tasks)
            return f'В твоём планировщике {total} заданий, выполнено {done}, осталось {total-done}. Доступны пять вкладок: Главная, Мои задания, AI-анализ, Расписание и Пиксель.'
        if intent == 'settings':
            limits = st.session_state.get('arunaz_limits', {})
            return f"Сейчас установлено {st.session_state.get('plan_hours', 3)} ч в день. Ограничения по дням: {limits or 'нет'}. Заблокированные даты: {st.session_state.get('blocked_days', []) or 'нет'}."
        if intent in ('tasks', 'priority'):
            if not tasks:
                return 'Пока нет невыполненных заданий.'
            rows = []
            for t in tasks[:15]:
                label, confidence, reasons = explain(MODEL, features(t), days_left(t))
                line = f"• {t['name']} ({t['subject']}): {LEVEL[label]}, до {t['deadline']}, {t['hours']} ч"
                if intent == 'priority':
                    line += f'; оценка модели {confidence:.0%}, факторы: {reasons}'
                rows.append(line)
            return ('Приоритеты рассчитаны Random Forest по сроку, сложности и часам.\n' if intent=='priority' else 'Твои задания:\n') + '\n'.join(rows)
        if intent in ('schedule', 'export'):
            df, missing, details = pixel_schedule()
            if df is None or df.empty:
                return 'Пока нет заданий для построения расписания. Я могу добавить их по твоей просьбе.'
            q = question.lower().replace('ё','е')
            filtered = df
            dates = pd.to_datetime(df['Дата']).dt.date
            if 'завтра' in q:
                filtered = df[dates == date.today()+timedelta(days=1)]
            elif 'сегодня' in q:
                filtered = df[dates == date.today()]
            elif 'недел' in q:
                filtered = df[(dates >= date.today()) & (dates < date.today()+timedelta(days=7))]
            st.session_state.pixel_schedule_view = filtered
            st.session_state.pixel_show_schedule = True
            st.session_state.pixel_export = intent == 'export'
            if filtered.empty:
                return 'На выбранный день занятий нет. Полное расписание доступно во вкладке «Расписание».'
            note = ' Есть нераспределённые часы — проверь предупреждения в расписании.' if missing or details.get('unplanned_hours',0) else ''
            return f"Показываю учебный план: {len(filtered)} записей, {filtered['Часов'].sum():g} ч.{note}"
        return action.get('reply') or 'Чем помочь с учебным планом?'

    def fallback_intent(question):
        q = question.lower().replace('ё','е')
        if re.search(r'добав|созда.*задан|запиши.*задан', q): return 'create_task'
        if re.search(r'удали.*задан', q): return 'delete_task'
        if re.search(r'измен.*задан|редакт.*задан|поменя.*дедлайн', q): return 'edit_task'
        if re.search(r'выполн.*задан|отмет.*готов', q): return 'complete_task'
        if re.search(r'освобод|выходн.*день|не могу заниматься|поставь.*минут|поменя.*расписан|измен.*нагрузк', q): return 'set_availability'
        if re.search(r'скача|эксел|excel|xlsx|экспорт', q): return 'export'
        if re.search(r'расписан|план на|заняти', q): return 'schedule'
        if re.search(r'приоритет|срочн', q): return 'priority'
        if re.search(r'задан|дедлайн', q): return 'tasks'
        if re.search(r'поменя.*часов в день|установи.*часов в день|измен.*настройк', q): return 'set_preferences'
        if re.search(r'настройк|сколько часов', q): return 'settings'
        if re.search(r'прогресс|обзор|что у меня', q): return 'overview'
        return 'chat'

    st.caption('Например: «Покажи завтра» · «Добавь задание» · «Освободи выходные»')
    for m in st.session_state.arunaz_messages[-35:]:
        with st.chat_message(m['role']):
            st.write(m['content'])

    question = st.chat_input('Спроси Пикселя или попроси изменить учебный план...')
    if question:
        st.session_state.arunaz_messages.append({'role':'user','content':question})
        st.session_state.pixel_memory = remember_facts(st.session_state.get('pixel_memory', {}), question)
        try:
            direct_reply = local_answer(question, st.session_state.pixel_memory)
            if direct_reply is not None:
                action = {'intent':'chat','reply':direct_reply,'fields':{}}
            elif gemini_key:
                action = interpret_pixel(st.session_state.arunaz_messages, gemini_key, pixel_context())
            else:
                action = {'intent':fallback_intent(question), 'reply':'', 'fields':{}}
            intent = action.get('intent','chat')
            # When Gemini misclassifies a clear request, the site-level command wins.
            obvious = fallback_intent(question)
            if direct_reply is None and obvious != 'chat' and intent == 'chat':
                intent = obvious
            if intent == 'set_availability':
                # Explicit date ranges take precedence over Gemini's single-date extraction.
                import re as _re
                from calendar import monthrange as _monthrange
                qrange = question.lower().replace('ё', 'е')
                match = _re.search(r'с\s+(\d{1,2})(?:\s+[а-я]+)?\s+до\s+(\d{1,2})(?:\s+([а-я]+))?', qrange)
                if match:
                    months = {'января':1,'февраля':2,'марта':3,'апреля':4,'мая':5,'июня':6,
                              'июля':7,'августа':8,'сентября':9,'октября':10,'ноября':11,'декабря':12}
                    month = months.get(match.group(3))
                    if month is None:
                        month = next((v for k,v in months.items() if k in qrange), date.today().month)
                    year = date.today().year
                    try:
                        d1, d2 = date(year, month, int(match.group(1))), date(year, month, int(match.group(2)))
                        if d2 >= d1:
                            action['range_start'], action['range_end'] = d1.isoformat(), d2.isoformat()
                    except ValueError:
                        pass
                previous = st.session_state.get('pixel_pending') or {}
                if not action.get('range_start') and previous.get('intent') == 'set_availability':
                    if _re.search(r'эти дни|этот период|те дни|как я сказал|как говорил|их|снова', qrange):
                        for key in ('range_start','range_end'):
                            if previous.get(key):
                                action[key] = previous[key]
                if action.get('range_start') and action.get('range_end'):
                    st.session_state.pixel_last_range = (action['range_start'], action['range_end'])
                elif _re.search(r'эти дни|этот период|те дни|как я сказал|как говорил', qrange):
                    prior = st.session_state.get('pixel_last_range')
                    if prior:
                        action['range_start'], action['range_end'] = prior
                if _re.search(r'не могу|никак|не получится|отдых|освобод|не буду', qrange) and action.get('minutes') is None:
                    action['minutes'] = 0
            if intent in ('overview','tasks','schedule','priority','export','settings'):
                reply = pixel_read_action(intent, action, question)
            elif intent in ('create_task','edit_task','delete_task','complete_task','set_availability','set_preferences'):
                st.session_state.pixel_pending = action | {'intent':intent}
                reply = 'Подготовил действие. Проверь данные ниже и подтверди. Пока ничего не изменено.'
            elif intent == 'cancel':
                st.session_state.pop('pixel_pending', None)
                reply = 'Отменено. Данные не изменились.'
            elif intent == 'confirm':
                reply = 'Если есть предложенное изменение, нажми «Подтвердить» под карточкой — это защищает от случайных действий.'
            else:
                reply = action.get('reply') or ('Gemini не подключён. Для обычного разговора добавь ключ в Streamlit Secrets.' if not gemini_key else 'Я помогу с твоими заданиями.')
        except (RuntimeError, ValueError, TypeError) as exc:
            reply = 'Не удалось обработать запрос: ' + str(exc)
        st.session_state.arunaz_messages.append({'role':'assistant','content':reply})
        st.rerun()

    if st.session_state.get('pixel_show_schedule'):
        shown = st.session_state.get('pixel_schedule_view')
        if shown is not None and not shown.empty:
            st.markdown('**📅 Актуальное расписание**')
            st.dataframe(shown, use_container_width=True, hide_index=True)
            if st.session_state.get('pixel_export'):
                st.download_button('📥 Скачать Excel', export_excel(shown),
                    file_name='pixel_schedule.xlsx',
                    mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    key='pixel_download')
        if st.button('Скрыть расписание', key='pixel_hide'):
            st.session_state.pixel_show_schedule = False
            st.rerun()

    pending_action = st.session_state.get('pixel_pending')
    if pending_action:
        intent = pending_action['intent']
        fields = pending_action.get('fields') or {}
        st.markdown('### 🔎 Подтверждение действия Пикселя')
        tasks = st.session_state.tasks
        target_id = pending_action.get('task_id')
        target = next((t for t in tasks if t['id']==target_id), None)
        if intent in ('edit_task','delete_task','complete_task'):
            if not tasks:
                st.warning('Заданий пока нет.')
            else:
                ids = [t['id'] for t in tasks]
                selected_id = st.selectbox('Выбери задание', ids,
                    index=ids.index(target_id) if target_id in ids else 0,
                    format_func=lambda x: next((t['name']+' · '+t['subject'] for t in tasks if t['id']==x), x),
                    key='pixel_target_id')
                target = next(t for t in tasks if t['id']==selected_id)
        if intent in ('create_task','edit_task') and (intent=='create_task' or target):
            source = target if intent=='edit_task' else {}
            with st.form('pixel_task_edit_form'):
                st.caption('Пиксель предложил данные. Их можно поправить перед подтверждением.')
                name = st.text_input('Название', value=str(fields.get('name') or source.get('name') or ''))
                subject = st.text_input('Предмет', value=str(fields.get('subject') or source.get('subject') or ''))
                start_default = fields.get('start_date') or source.get('start_date') or date.today().isoformat()
                end_default = fields.get('deadline') or source.get('deadline') or (date.today()+timedelta(days=7)).isoformat()
                try: start_default = date.fromisoformat(str(start_default))
                except ValueError: start_default = date.today()
                try: end_default = date.fromisoformat(str(end_default))
                except ValueError: end_default = date.today()+timedelta(days=7)
                c1,c2 = st.columns(2)
                start = c1.date_input('Начало', value=start_default)
                deadline = c2.date_input('Дедлайн', value=end_default)
                difficulty = st.slider('Сложность', 1, 5, max(1,min(5,int(fields.get('difficulty') or source.get('difficulty') or 3))))
                hours = st.number_input('Часы', .5, 100., value=max(.5,min(100.,float(fields.get('hours') or source.get('hours') or 3.))), step=.5)
                done = st.checkbox('Выполнено', value=bool(fields.get('done', source.get('done',False))))
                approved = st.form_submit_button('✅ Подтвердить и сохранить', type='primary')
                if approved:
                    try:
                        validated = validate_task_fields({'name':name,'subject':subject,
                            'start_date':start.isoformat(),'deadline':deadline.isoformat(),
                            'difficulty':difficulty,'hours':hours,'done':done}, source)
                        if intent=='create_task':
                            validated['id'] = str(uuid.uuid4())
                            st.session_state.tasks.append(validated)
                        else:
                            target.update(validated)
                        save()
                        st.session_state.pop('pixel_pending',None)
                        st.session_state.arunaz_messages.append({'role':'assistant','content':'Готово! Задание сохранено. Анализ и расписание теперь учитывают изменения.'})
                        st.rerun()
                    except (ValueError, TypeError, KeyError) as exc:
                        st.error('Проверь данные: '+str(exc))
        elif intent in ('delete_task','complete_task') and target:
            if intent=='delete_task':
                st.warning(f"Удалить задание «{target['name']}»? Это действие нельзя отменить.")
            else:
                st.info(f"Изменить статус задания «{target['name']}»?")
            if st.button('✅ Подтвердить действие', type='primary', key='pixel_task_confirm'):
                if intent=='delete_task':
                    st.session_state.tasks = [t for t in tasks if t['id']!=target['id']]
                else:
                    target['done'] = bool(fields.get('done', True))
                save()
                st.session_state.pop('pixel_pending',None)
                st.session_state.arunaz_messages.append({'role':'assistant','content':'Готово. Изменение применено.'})
                st.rerun()
        elif intent=='set_preferences':
            with st.form('pixel_preferences_form'):
                st.caption('Настройки планировщика — применятся только после подтверждения.')
                f = pending_action.get('fields') or {}
                hours = st.slider('Часов в день', 1, 12,
                    max(1,min(12,int(f.get('hours_per_day') or st.session_state.get('plan_hours',3)))))
                weekends = st.checkbox('По возможности оставлять выходные свободными',
                    value=bool(f.get('prefer_weekends',st.session_state.get('plan_weekends',True))))
                if st.form_submit_button('✅ Сохранить настройки', type='primary'):
                    st.session_state.plan_hours = hours
                    st.session_state.plan_weekends = weekends
                    st.session_state.pop('pixel_pending',None)
                    st.session_state.arunaz_messages.append({'role':'assistant','content':'Настройки изменены. Расписание будет пересчитано.'})
                    st.rerun()
        elif intent=='set_availability':
            with st.form('pixel_availability_form'):
                st.caption('0 минут = день без занятий. Ограничение учитывается при пересчёте расписания.')
                try: selected_day = date.fromisoformat(str(pending_action.get('date')))
                except (TypeError, ValueError): selected_day = date.today()
                range_start = pending_action.get('range_start')
                range_end = pending_action.get('range_end')
                has_range = bool(range_start and range_end)
                if has_range:
                    try:
                        start_value = date.fromisoformat(range_start)
                        end_value = date.fromisoformat(range_end)
                    except ValueError:
                        has_range = False
                if has_range:
                    st.info(f'Выбран период: {start_value:%d.%m.%Y} — {end_value:%d.%m.%Y} включительно.')
                    start_value = st.date_input('С какого дня', value=start_value, key='pixel_range_start')
                    end_value = st.date_input('По какой день (включительно)', value=end_value, key='pixel_range_end')
                weekday_raw = (pending_action.get('fields') or {}).get('weekday')
                weekdays = ['Понедельник','Вторник','Среда','Четверг','Пятница','Суббота','Воскресенье']
                try: weekday_index = int(weekday_raw)
                except (ValueError,TypeError): weekday_index = None
                if weekday_index not in range(7): weekday_index = None
                recurring = st.checkbox('Каждую неделю в этот день', value=weekday_index is not None, disabled=has_range)
                if has_range:
                    pass
                elif recurring:
                    weekday_index = st.selectbox('День недели', list(range(7)),
                        index=weekday_index if weekday_index is not None else date.today().weekday(),
                        format_func=lambda i: weekdays[i])
                else:
                    selected_day = st.date_input('Дата', value=max(selected_day,date.today()))
                raw_minutes = pending_action.get('minutes')
                try: initial = int(float(raw_minutes)) if raw_minutes is not None else 60
                except (TypeError, ValueError): initial = 60
                minutes = st.number_input('Максимум минут в этот день', 0, 1440, value=max(0,min(1440,initial)), step=15)
                approved = st.form_submit_button('🔎 Проверить и применить', type='primary')
                if approved:
                    limits = dict(st.session_state.get('arunaz_limits',{}))
                    if has_range:
                        if end_value < start_value or (end_value-start_value).days > 365:
                            st.error('Проверь даты: конец периода должен быть не раньше начала, максимум 366 дней.')
                            st.stop()
                        for offset in range((end_value-start_value).days+1):
                            limits[(start_value+timedelta(days=offset)).isoformat()] = minutes/60
                    else:
                        limits[str(weekday_index) if recurring else selected_day.isoformat()] = minutes/60
                    _, missing, details = pixel_schedule(limits)
                    st.session_state.arunaz_limits = limits
                    st.session_state.pop('pixel_pending',None)
                    period_label = (str(start_value)+' — '+str(end_value)) if has_range else (weekdays[weekday_index] if recurring else str(selected_day))
                    reply = f'Готово! Для {period_label} установлено {minutes} минут в день. Расписание пересчитано.'
                    if missing or details.get('unplanned_hours',0)>0.001:
                        reply += ' Внимание: часть часов не помещается до дедлайнов. Ограничение всё равно сохранено; проверь предупреждения в расписании.'
                    st.session_state.arunaz_messages.append({'role':'assistant','content':reply})
                    st.rerun()
        if st.button('❌ Отменить предложение', key='pixel_cancel_pending'):
            st.session_state.pop('pixel_pending',None)
            st.rerun()

elif page=='🗓️ Расписание':
    st.title('Расписание')
    tasks=ranked()
    st.markdown('''<style>
    div[data-testid="stTabs"] button {border-radius:12px!important;padding:10px 16px!important}
    div[data-testid="stMetric"] {background:white;border:1px solid #ebe5f7;border-radius:16px;padding:14px}
    div[data-testid="stExpander"] {border:1px solid #e9e3f5;border-radius:14px;background:white}
    </style>''',unsafe_allow_html=True)
    per_day=st.session_state.get('plan_hours',3)
    auto_horizon=st.session_state.get('plan_auto_horizon',True)
    if auto_horizon and tasks:
        last_deadline=max(date.fromisoformat(t['deadline']) for t in tasks)
        horizon=max(1,min(365,(last_deadline-date.today()).days+1))
    else:
        horizon=st.slider('📆 Дней в плане',1,365,14,key='plan_horizon')
    default_end=date.today()+timedelta(days=horizon-1)
    # A persisted date_input key otherwise keeps the old end date after a new task is added.
    if auto_horizon and tasks and st.session_state.get('plan_end') != max(st.session_state.get('plan_start',date.today()),default_end):
        st.session_state['plan_end']=max(st.session_state.get('plan_start',date.today()),default_end)
    if 'blocked_days' not in st.session_state:
        st.session_state.blocked_days=[]
    action_cols=st.columns(4,gap='small')
    with action_cols[0].popover('📅 Даты',use_container_width=True):
        c1,c2=st.columns(2)
        with c1:
            start_date=st.date_input('С',value=date.today(),min_value=date.today(),key='plan_start')
        with c2:
            end_date=st.date_input('По',value=max(start_date,default_end),min_value=start_date,key='plan_end')
        prefer_weekends=st.session_state.get('plan_weekends',True)
    with action_cols[1].popover('🌿 Отдых',use_container_width=True):
        with st.form('schedule_block_range'):
            bc1, bc2 = st.columns(2)
            block_start = bc1.date_input('С', value=start_date, min_value=start_date, max_value=end_date, key='block_start')
            block_end = bc2.date_input('По', value=start_date, min_value=start_date, max_value=end_date, key='block_end')
            if st.form_submit_button('➕ Освободить дни', type='primary'):
                if block_end < block_start:
                    st.error('Конец периода раньше начала.')
                else:
                    current = set(st.session_state.blocked_days)
                    for i in range((block_end-block_start).days+1):
                        current.add(block_start+timedelta(days=i))
                    st.session_state.blocked_days = sorted(current)
                    save()
                    st.rerun()
        blocked_dates = sorted(d for d in st.session_state.blocked_days if start_date <= d <= end_date)
        if blocked_dates:
            st.caption('Без учёбы: '+', '.join(d.strftime('%d.%m') for d in blocked_dates))
            remove_day = st.selectbox('Вернуть учебный день', options=blocked_dates,
                format_func=lambda d: d.strftime('%d.%m'), key='schedule_unblock')
            c_remove, c_clear = st.columns(2)
            if c_remove.button('Вернуть день', use_container_width=True):
                st.session_state.blocked_days.remove(remove_day)
                save()
                st.rerun()
            if c_clear.button('Очистить все', use_container_width=True):
                st.session_state.blocked_days = []
                save()
                st.rerun()
    with action_cols[2].popover('⏱ Время',use_container_width=True):
        with st.form('schedule_day_limit'):
            lc1, lc2 = st.columns(2)
            limit_day = lc1.date_input('Дата', value=start_date, min_value=start_date, max_value=end_date, key='limit_day')
            limit_hours = lc2.number_input('Часов', min_value=0., max_value=12., value=float(per_day), step=.5, key='limit_hours')
            if st.form_submit_button('Сохранить время', type='primary'):
                limits = dict(st.session_state.get('arunaz_limits', {}))
                limits[limit_day.isoformat()] = float(limit_hours)
                st.session_state.arunaz_limits = limits
                save()
                st.rerun()
        active_limits = {k:v for k,v in st.session_state.get('arunaz_limits',{}).items()
                         if len(str(k))==10 and start_date.isoformat()<=str(k)<=end_date.isoformat()}
        if active_limits:
            st.caption('Индивидуальные часы: '+', '.join(f"{date.fromisoformat(k):%d.%m} — {v:g} ч" for k,v in sorted(active_limits.items())))
            remove_limit = st.selectbox('Сбросить ограничение', list(sorted(active_limits)),
                format_func=lambda k: f"{date.fromisoformat(k):%d.%m} — {active_limits[k]:g} ч", key='schedule_limit_remove')
            if st.button('Сбросить время'):
                limits = dict(st.session_state.arunaz_limits)
                limits.pop(remove_limit, None)
                st.session_state.arunaz_limits = limits
                save()
                st.rerun()
    blocked_dates=[d for d in st.session_state.blocked_days if start_date <= d <= end_date]
    with action_cols[3].popover('⚙️ Настройки',use_container_width=True):
        st.slider('Часов в день',1,12,3,key='plan_hours')
        st.checkbox('До последнего дедлайна',value=True,key='plan_auto_horizon')
        st.checkbox('🌿 Отдыхать по выходным',value=True,key='plan_weekends')
    quick1,quick2=st.columns(2)
    if quick1.button('💬 Пиксель',use_container_width=True,key='schedule_pixel_quick'):
        st.session_state.home_target='💬 Пиксель'
        st.rerun()
    if quick2.button('➕ Задание',use_container_width=True,key='schedule_new_task'):
        st.session_state.home_target='📚 Мои задания'
        st.rerun()
    if end_date < default_end:
        st.warning('Выбранный период короче планового. Часть заданий может не поместиться.')
    if tasks:
        horizon=max(horizon,(end_date-date.today()).days+1)
        regular, regular_missing, regular_info = build_schedule(
            tasks, per_day, horizon, prefer_weekends=prefer_weekends,
            allow_overload=False, return_details=True, start_date=start_date, end_date=end_date, blocked_dates=blocked_dates, daily_limits=st.session_state.get('arunaz_limits',{}))
        smart, smart_missing, smart_info = build_schedule(
            tasks, per_day, horizon, prefer_weekends=prefer_weekends,
            allow_overload=True, return_details=True, start_date=start_date, end_date=end_date, blocked_dates=blocked_dates)
        st.markdown('### 📅 Календарь')
        tab1, tab2 = st.tabs(['Мой режим', 'Оптимизированный'])
        for tab, df, missing, details, name, filename in [
            (tab1, regular, regular_missing, regular_info, 'Мой режим', 'study_plan_my_limit.xlsx'),
            (tab2, smart, smart_missing, smart_info, 'Оптимизированный план', 'study_plan_optimized.xlsx')
        ]:
            with tab:
                c1,c2=st.columns(2)
                c1.metric('Лимит', f"{details['daily_limit']:g} ч/день")
                c2.metric('Запланировано', f"{df['Часов'].sum():.1f} ч")
                if details['daily_limit'] > per_day:
                    st.warning(f"Оптимизированный вариант увеличивает дневной лимит с {per_day:g} до {details['daily_limit']:g} ч. Это рекомендация, а не обязательство.")
                for message in details['warnings']:
                    st.warning(message)
                if missing:
                    st.error(f"Не распределено {details['unplanned_hours']:g} ч основного изучения. Этот вариант частичный.")
                week_view(df, filename)
                with st.expander('Таблица и график'):
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    st.bar_chart(df.groupby('Дата')['Часов'].sum())
                st.download_button('⬇️ Скачать Excel', export_excel(df),
                    file_name=filename,
                    mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    key=filename, type='primary')
    else:
        st.info('Добавь задания для создания расписания.')



# Persist the final state after all page actions, not the state from before them.
browser_storage(mode="write", data=browser_payload(), key="planner_storage", default=None)
