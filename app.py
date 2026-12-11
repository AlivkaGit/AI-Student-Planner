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
st.markdown('''<style> .stApp{background:#10131d;color:#e8edf8} [data-testid="stSidebar"]{background:#171d2b} div[data-testid="stMetric"]{background:#1c2942;padding:18px;border-radius:16px;border:1px solid #34435d} h1,h2,h3{color:#f2f5ff} .stButton>button[kind="primary"]{background:#6574ed;border:0;border-radius:10px} </style>''', unsafe_allow_html=True)

st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at 85% 0%,#24204c 0%,#101426 40%,#0b1020 100%);color:#eef0ff}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#16152e,#11162a);border-right:1px solid #343052}
div[data-testid="stMetric"] {background:linear-gradient(135deg,#29234d,#1b2845);border:1px solid #4b3b78;border-radius:20px;padding:20px}
div[data-testid="stMetricValue"] {color:#f4efff}
.stButton>button[kind="primary"],div[data-testid="stDownloadButton"] button[kind="primary"] {background:linear-gradient(110deg,#763ff0,#a04ff5);border:0;border-radius:14px}
div[data-testid="stExpander"],div[data-testid="stForm"] {border-color:#40365d;border-radius:16px}
[data-testid="stTabs"] button {border-radius:12px}
.pixel-hero {display:flex;align-items:center;justify-content:space-between;gap:20px;padding:24px 28px;border-radius:24px;background:linear-gradient(110deg,#28204f,#1a2850);border:1px solid #53407b;margin:10px 0 24px}
.pixel-hero h2 {margin:0;font-size:1.75rem}
.pixel-hero p {color:#c8c4eb;margin:8px 0 0}
.pixel-face {position:relative;width:115px;height:95px;flex-shrink:0;border:7px solid #d6d0ff;border-radius:34px;background:#181433;box-shadow:0 0 25px #7c4df477}
.pixel-face:before,.pixel-face:after {content:"";position:absolute;top:24px;width:17px;height:27px;border-radius:50%;background:#a57cff;box-shadow:0 0 14px #a57cff}
.pixel-face:before {left:27px}.pixel-face:after {right:27px}
.pixel-face .smile {position:absolute;left:43px;bottom:12px;width:20px;height:12px;border-bottom:3px solid #ba9aff;border-radius:50%}
.pixel-face.busy:before,.pixel-face.busy:after {background:transparent;box-shadow:none;content:"×";color:#ff8bad;font-size:32px;line-height:25px;font-weight:800}
.pixel-face.busy .smile {border-bottom:0;border-top:3px solid #ff8bad;bottom:8px}
.pixel-tip {font-size:.93rem;color:#e3dcff}
@media(max-width:650px){.pixel-hero{padding:16px;gap:10px}.pixel-hero h2{font-size:1.2rem}.pixel-face{transform:scale(.72);transform-origin:right center;margin-left:-25px}}
</style>""",unsafe_allow_html=True)

def pixel_card(title, message, busy=False):
    mood='busy' if busy else ''
    st.markdown(f"""<div class="pixel-hero"><div><h2>{title}</h2><p class="pixel-tip">{message}</p></div><div class="pixel-face {mood}" role="img" aria-label="Пиксель, {'устал' if busy else 'улыбается'}"><span class="smile"></span></div></div>""",unsafe_allow_html=True)


st.markdown("""<style>
.block-container{max-width:1320px;padding-top:2rem}
[data-testid="stForm"]{background:#191b35;padding:16px;border:1px solid #443767;border-radius:18px}
[data-testid="stDataFrame"]{border:1px solid #443767;border-radius:16px;overflow:hidden}
.week-grid{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:9px;margin:18px 0}
.week-day{min-height:155px;padding:12px;border:1px solid #4d3e76;border-radius:18px;background:linear-gradient(145deg,#30274e,#1b2542)}
.week-item{padding:7px;margin:7px 0;border-radius:9px;background:#543b88;font-size:.8rem;overflow-wrap:anywhere}
.week-item.review{background:#2b5276}.week-item.rest{background:#24514b}.week-item.blocked{background:#6a344e}
@media(max-width:950px){.week-grid{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:550px){.week-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
[data-testid="stSidebar"] [role="radiogroup"]{gap:12px}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:14px 16px!important;min-height:58px;border:1px solid #4d4176;border-radius:15px;background:#25203e;font-size:1.05rem;font-weight:700;transition:background .2s}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#49346f}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(100deg,#6342ad,#3b316b);border-color:#9471ea;box-shadow:0 0 16px #6241aa44}
.pixel-hero{box-shadow:0 16px 42px #080b2199;transition:box-shadow .2s ease}
.pixel-hero:hover{box-shadow:0 18px 48px #5e39b433}
[data-testid="stMetric"]{transition:transform .18s ease,border-color .18s ease}
[data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:#9472e8}
[data-testid="stProgress"]{margin-bottom:1.2rem}

.home-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin:18px 0}
.home-stat{background:linear-gradient(135deg,#382765,#1b3154);border:1px solid #554486;border-radius:19px;padding:17px 18px;transition:transform .18s,border-color .18s}
.home-stat:hover,.home-task:hover{transform:translateY(-3px);border-color:#9975f3}
.home-stat .emoji{font-size:1.5rem}.home-stat .value{font-size:1.9rem;font-weight:800;color:#fff}
.home-stat .caption{font-size:.87rem;color:#c7c2e7}
.home-layout{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(230px,1fr);gap:18px;margin:18px 0}
.home-panel{background:linear-gradient(145deg,#1d2343,#18182f);border:1px solid #473b73;border-radius:21px;padding:19px}
.home-panel h3{margin:0 0 16px;font-size:1.12rem}
.home-task{padding:12px 13px;margin:9px 0;background:#29234e;border:1px solid #4a3a75;border-radius:12px;transition:transform .18s,border-color .18s}
.home-task .meta{font-size:.78rem;color:#c5bfe0;margin-top:5px}
.home-chip{float:right;font-size:.75rem;border-radius:12px;padding:4px 8px;background:#59388d;color:white}
.home-calendar{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:5px}
.home-calendar .day{text-align:center;padding:8px 0;border-radius:10px;background:#252747;color:#dfdafa;font-size:.81rem}
.home-calendar .day.today{background:#7044bc;color:white;font-weight:800}
.home-calendar .day.deadline{outline:1px solid #e67cba}
.home-legend{font-size:.79rem;color:#bbb4dc;margin-top:13px}
.home-day-icon{font-size:1.1rem;margin-top:5px}
.home-day-notes{display:grid;gap:5px;margin-top:12px}
.home-day-note{font-size:.8rem;color:#ddd6f6;padding:6px 9px;border-radius:8px;background:#272342}
.home-day-note b{color:#bca8ff;margin-right:6px}
@media(max-width:900px){.home-layout{grid-template-columns:1fr}.home-stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:450px){.home-stat .value{font-size:1.45rem}.home-stat{padding:13px}.home-panel{padding:13px}}

.donut-panel{display:flex;gap:28px;align-items:center;padding:22px;background:linear-gradient(130deg,#252349,#1a2440);border:1px solid #4c4077;border-radius:20px;margin:12px 0 22px}
.donut{width:180px;height:180px;flex-shrink:0;border-radius:50%;display:grid;place-items:center}
.donut-center{width:112px;height:112px;background:#1a203b;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:1.45rem;font-weight:800;color:white}
.donut-center small{font-size:.76rem;font-weight:400;color:#c3c0dd}
.donut-labels{display:grid;gap:10px;min-width:0}.donut-legend{font-size:.91rem;overflow-wrap:anywhere}
.donut-legend span{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}
@media(max-width:530px){.donut-panel{flex-direction:column;gap:15px}.donut{width:150px;height:150px}.donut-center{width:94px;height:94px}}
</style>""",unsafe_allow_html=True)
# Clean interface: simple navigation, clear contrast, minimal decoration.
st.markdown("""<style>
.stApp{background:#101522!important;color:#eef2ff!important}
[data-testid="stSidebar"]{background:#151b2b!important;border-right:1px solid #2d354a!important}
.block-container{max-width:1150px!important;padding-top:1.4rem!important}
h1{font-size:2rem!important;letter-spacing:-.025em}
h2,h3{letter-spacing:-.015em}
.stButton>button,div[data-testid="stDownloadButton"] button{border-radius:10px!important;box-shadow:none!important;transition:none!important;min-height:40px}
.stButton>button[kind="primary"],div[data-testid="stDownloadButton"] button[kind="primary"]{background:#7456df!important;color:#fff!important;border:1px solid #7456df!important}
div[data-testid="stMetric"],.home-stat,.home-panel,.donut-panel{background:#1b2336!important;border:1px solid #344057!important;border-radius:12px!important;box-shadow:none!important;transition:none!important}
.home-stat:hover,.home-task:hover,[data-testid="stMetric"]:hover{transform:none!important;box-shadow:none!important}
.home-task,.home-day-note,.home-calendar .day{background:#232d43!important;border:1px solid #344057!important;border-radius:9px!important}
.home-stat .value{font-size:1.65rem!important}
.pixel-hero{background:#1b2336!important;border:1px solid #344057!important;border-radius:14px!important;box-shadow:none!important;transition:none!important;padding:20px!important}
.pixel-hero:hover{box-shadow:none!important}
.pixel-hero h2{font-size:1.45rem!important}
.pixel-face{width:80px!important;height:70px!important;border-width:5px!important;border-radius:22px!important;box-shadow:none!important}
.pixel-face:before,.pixel-face:after{top:16px!important;width:12px!important;height:20px!important}
.pixel-face:before{left:17px!important}.pixel-face:after{right:17px!important}
.pixel-face .smile{left:28px!important;bottom:9px!important}
[data-testid="stForm"]{background:#1b2336!important;border:1px solid #344057!important;border-radius:12px!important}
[data-testid="stExpander"],[data-testid="stDataFrame"]{border:1px solid #344057!important;border-radius:10px!important}
[data-testid="stSidebar"] [role="radiogroup"]{gap:5px!important}
[data-testid="stSidebar"] [role="radiogroup"] label{min-height:43px!important;padding:9px 12px!important;border:1px solid transparent!important;border-radius:9px!important;background:transparent!important;font-size:.96rem!important;font-weight:500!important;box-shadow:none!important}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#242d43!important}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#352c5d!important;border-color:#6352a8!important;box-shadow:none!important}
.week-grid{gap:7px!important;margin:12px 0!important}
.week-day{min-height:115px!important;padding:10px!important;border-radius:10px!important;border:1px solid #344057!important;background:#1b2336!important}
.week-item{border-radius:6px!important;font-size:.78rem!important;margin:5px 0!important;padding:6px!important;background:#3a315c!important}
.week-item.review{background:#24425c!important}.week-item.rest{background:#24443d!important}.week-item.blocked{background:#583342!important}
.donut-center{background:#1b2336!important}
@media(max-width:650px){.block-container{padding:1rem!important}.pixel-hero{padding:14px!important}}
</style>""",unsafe_allow_html=True)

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
    busy_today=sum(float(t['hours']) for t in pending() if days_left(t)<=1)>4
    if 'pixel_splash' not in st.session_state:
        regular_phrases = [
            'Главный босс сегодня — дедлайн 🎯',
            'Учёба — это тоже прокачка персонажа 🎮',
            'Один маленький шаг к большому диплому 📚',
            'Мозг загружается… 99% 🧠',
            'План готов. Ты готов? ⚡',
            'Каждое выполненное задание — плюс к опыту 🏆',
            'Не забывай отдыхать, человек 💜',
            'Твой прогресс важнее идеального плана ✨',
            'Сначала один пункт, потом следующий ☕',
            'Даже роботам иногда нужна перезагрузка 🌙',
        ]
        rare_phrases = [
            'Ошибка 404: мотивация не найдена 🤖',
            'Пиксель рекомендует поспать. Дедлайн против 😴',
            'Квест обновлён: пережить эту неделю 🎮',
        ]
        st.session_state.pixel_splash = random.choice(rare_phrases if random.random() < 0.08 else regular_phrases)
    pixel_card('Привет! Я Пиксель 👋', st.session_state.pixel_splash, busy_today)
    if st.button('💬 Поговорить с Пиксель · изменить расписание', use_container_width=True, type='primary', key='open_arunaz'):
        st.session_state.home_target='💬 Пиксель'
        st.rerun()
    tasks=st.session_state.tasks
    done=sum(bool(t.get('done')) for t in tasks)
    stats=[('📚','Задания',len(tasks)),('✅','Выполнено',done),('📌','Осталось',len(tasks)-done),('✨','Прогресс',f'{done/len(tasks)*100:.0f}%' if tasks else '0%')]
    st.markdown('<div class="home-stats">'+''.join('<div class="home-stat"><div class="emoji">'+icon+'</div><div class="value">'+str(value)+'</div><div class="caption">'+label+'</div></div>' for icon,label,value in stats)+'</div>',unsafe_allow_html=True)
    st.progress(done/len(tasks) if tasks else 0)
    upcoming=ranked()[:5]
    task_cards=[]
    for t in upcoming:
        remaining=days_left(t)
        timing='Просрочено' if remaining<0 else 'Сегодня' if remaining==0 else f'Через {remaining} дн.'
        task_cards.append('<div class="home-task"><span class="home-chip">'+html_escape(LEVEL[priority(t)])+'</span><strong>📘 '+html_escape(t['name'])+'</strong><div class="meta">'+html_escape(t['subject'])+' · '+timing+' · '+f"{float(t['hours']):g} ч"+'</div></div>')
    if not task_cards:
        task_cards=['<div class="home-task">✨ Всё выполнено! Добавь новое задание.</div>']
    today=date.today()
    deadline_dates={date.fromisoformat(t['deadline']) for t in pending()}
    # Preview uses the same scheduler and saved settings as the full timetable.
    preview_start=max(today,st.session_state.get('plan_start',today))
    preview_end=max(preview_start,st.session_state.get('plan_end',today+timedelta(days=6)))
    preview_end=max(preview_end,today+timedelta(days=6))
    preview_horizon=max(7,(preview_end-today).days+1)
    preview_blocked=st.session_state.get('blocked_days',[])
    preview_df, _, _ = build_schedule(
        ranked(), st.session_state.get('plan_hours',3), preview_horizon,
        prefer_weekends=st.session_state.get('plan_weekends',True),
        allow_overload=False, return_details=True, start_date=preview_start,
        end_date=preview_end, blocked_dates=preview_blocked, daily_limits=st.session_state.get('arunaz_limits',{}))
    calendar_cells=[]
    today_message=''
    for offset in range(7):
        day=today+timedelta(days=offset)
        cls='day'+(' today' if offset==0 else '')+(' deadline' if day in deadline_dates else '')
        entries=preview_df[preview_df['Дата']==day] if not preview_df.empty else preview_df
        statuses=entries['Статус'].astype(str).tolist() if not entries.empty else []
        blocked=day in preview_blocked
        study=any('Изучен' in x for x in statuses)
        review=any('Повтор' in x for x in statuses)
        if blocked:
            symbol,message='⛔','Занятий нет'
        elif study and review:
            symbol,message='📚','Учёба и повторение'
        elif study:
            symbol,message='📚','Нужно поучиться'
        elif review:
            symbol,message='🔁','Повторение материала'
        else:
            symbol,message='🌿','Можно отдохнуть'
        calendar_cells.append('<div class="'+cls+'"><small>'+['Пн','Вт','Ср','Чт','Пт','Сб','Вс'][day.weekday()]+'</small><br>'+str(day.day)+'<div class="home-day-icon">'+symbol+'</div></div>')
        if offset==0:
            today_message='<div class="home-day-note">'+symbol+' Сегодня '+message.lower()+'</div>'
    st.markdown('<div class="home-layout"><section class="home-panel"><h3>📋 Ближайшие задания</h3>'+''.join(task_cards)+'</section><section class="home-panel"><h3>📅 План на 7 дней</h3><div class="home-calendar">'+''.join(calendar_cells)+'</div><div class="home-day-notes">'+today_message+'</div><div class="home-legend">Подробности — в разделе «Расписание».</div></section></div>',unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1:
        if st.button('➕ Добавить задание',use_container_width=True,type='primary',key='home_add'):
            st.session_state.home_target='📚 Мои задания'
            st.rerun()
    with c2:
        if st.button('🗓️ Открыть расписание',use_container_width=True,key='home_schedule'):
            st.session_state.home_target='🗓️ Расписание'
            st.rerun()

elif page=='📚 Мои задания':
    st.title('Мои задания')
    st.caption('Добавляй задания и отмечай выполненные')
    with st.form('add',clear_on_submit=True):
        name=st.text_input('Название задания')
        subject=st.text_input('Предмет')
        task_start=st.date_input('С',value=date.today())
        deadline=st.date_input('По (дедлайн)',value=date.today()+timedelta(days=3))
        difficulty=st.slider('Сложность',1,5,3)
        hours=st.number_input('Необходимое время (часы)',min_value=.5,max_value=100.,value=2.,step=.5)
        if st.form_submit_button('➕ Добавить задание',type='primary'):
            if not name.strip() or not subject.strip(): st.error('Заполни название и предмет.')
            elif task_start > deadline: st.error('Дата «С» не может быть позже даты «По».')
            else:
                import uuid
                st.session_state.tasks.append(dict(id=str(uuid.uuid4()),name=name.strip(),subject=subject.strip(),start_date=task_start.isoformat(),deadline=deadline.isoformat(),difficulty=difficulty,hours=float(hours),done=False))
                save();st.rerun()
    st.divider()
    for t in list(st.session_state.tasks):
        with st.expander(('✅ ' if t.get('done') else '📌 ')+t['name']+' · '+t['subject']):
            with st.form('edit_'+t['id']):
                n=st.text_input('Название',value=t['name'])
                s=st.text_input('Предмет',value=t['subject'])
                sd=st.date_input('С',value=date.fromisoformat(t['start_date']) if t.get('start_date') else date.today())
                d=st.date_input('По (дедлайн)',value=date.fromisoformat(t['deadline']))
                dif=st.slider('Сложность',1,5,int(t['difficulty']))
                h=st.number_input('Часы',min_value=.5,max_value=100.,value=float(t['hours']),step=.5)
                done=st.checkbox('Выполнено',value=bool(t.get('done')))
                c1,c2=st.columns(2)
                update=c1.form_submit_button('💾 Сохранить')
                delete=c2.form_submit_button('🗑️ Удалить')
                if update:
                    if sd > d:
                        st.error('Дата «С» не может быть позже даты «По».')
                    elif n.strip() and s.strip():
                        t.update(name=n.strip(),subject=s.strip(),start_date=sd.isoformat(),deadline=d.isoformat(),difficulty=dif,hours=float(h),done=done)
                        save();st.rerun()
                    else: st.error('Название и предмет обязательны.')
                if delete:
                    st.session_state.tasks=[x for x in st.session_state.tasks if x['id']!=t['id']]
                    save();st.rerun()

elif page=='🧠 AI-анализ':
    st.title('AI-анализ')
    st.caption('⚡ Высокий · 🟡 Средний · 🟢 Низкий')
    tasks=ranked()
    if tasks:
        rows=[]
        for t in tasks:
            rows.append({'Задание':t['name'],'Предмет':t['subject'],'Дедлайн':t['deadline'],'Дней осталось':days_left(t),'Сложность':t['difficulty'],'Часы':t['hours'],'Приоритет':LEVEL[priority(t)]})
        df=pd.DataFrame(rows)
        total_hours=sum(float(t['hours']) for t in tasks)
        soon=sum(days_left(t)<=3 for t in tasks)
        high=sum(priority(t)==2 for t in tasks)
        st.markdown('<div class="home-stats">'+''.join('<div class="home-stat"><div class="emoji">'+icon+'</div><div class="value">'+str(value)+'</div><div class="caption">'+label+'</div></div>' for icon,label,value in [('🧠','В анализе',len(tasks)),('📅','Скоро дедлайн',soon),('⏱️','Нагрузка',f'{total_hours:g} ч'),('⚡','Высокий приоритет',high)])+'</div>',unsafe_allow_html=True)
        st.subheader('🎯 Приоритеты')
        for t in tasks[:5]:
            label=LEVEL[priority(t)]
            st.markdown('<div class="home-task"><span class="home-chip">'+html_escape(label)+'</span><strong>📚 '+html_escape(t['name'])+'</strong><div class="meta">'+html_escape(t['subject'])+' · '+str(days_left(t))+' дн. до срока · '+f"{float(t['hours']):g} ч"+'</div></div>',unsafe_allow_html=True)
        by_subject={}
        for t in tasks:
            by_subject[t['subject']]=by_subject.get(t['subject'],0)+float(t['hours'])
        st.subheader('🍩 Нагрузка по предметам')
        chart_values=list(by_subject.values())
        palette=['#a66bff','#ff669c','#49bfe9','#63d4a5','#ffc36b','#6e84f6']
        angle=0
        stops=[]
        for i,value in enumerate(chart_values):
            next_angle=angle+360*value/total_hours if total_hours else angle
            stops.append(palette[i%len(palette)]+' '+f'{angle:.2f}deg '+f'{next_angle:.2f}deg')
            angle=next_angle
        legend=''.join('<div class="donut-legend"><span style="background:'+palette[i%len(palette)]+'"></span>'+html_escape(subject)+' · '+f'{hours:g} ч'+'</div>' for i,(subject,hours) in enumerate(by_subject.items()))
        st.markdown('<div class="donut-panel"><div class="donut" style="background:conic-gradient('+','.join(stops)+')"><div class="donut-center">'+f'{total_hours:g} ч'+'<small>всего</small></div></div><div class="donut-labels">'+legend+'</div></div>',unsafe_allow_html=True)
        with st.expander('📋 Все приоритеты'):
            st.dataframe(df,use_container_width=True,hide_index=True)
        st.subheader('🎯 Оценка задания')
        selected_id = st.selectbox('Выбери задание', [t['id'] for t in tasks], format_func=lambda task_id: next((t['name'] + ' · ' + t['subject'] for t in tasks if t['id'] == task_id), 'Задание'))
        selected = next(t for t in tasks if t['id'] == selected_id)
        predicted, confidence, reasons = explain(MODEL, features(selected), days_left(selected))
        st.metric('🎯 Приоритет',LEVEL[predicted])
        st.caption(f'Оценка модели: {confidence:.0%} · не гарантия правильности')
        with st.expander('🧠 Почему такой приоритет?'):
            st.write(f'Факторы: {reasons}. Это описание входных признаков, а не точное объяснение внутренней логики модели.')
        with st.expander('⚙️ Как работает модель?'):
            st.caption('Random Forest (120 деревьев). ' + ('Обучена на пользовательских оценках.' if REAL_MODE else 'Демонстрационный режим: обучена на синтетических примерах по правилам.'))
            st.write('Важность признаков:')
            st.bar_chart(pd.Series(MODEL.feature_importances_, index=FEATURE_NAMES))
        with st.expander('🎓 Обучить AI — моя оценка', expanded=False):
            with st.form('priority_feedback'):
                corrected = st.selectbox('Какой приоритет правильный по твоему мнению?', [0, 1, 2], format_func=lambda x: LEVEL[x], index=predicted)
                if st.form_submit_button('🧠 Сохранить оценку для обучения'):
                    try:
                        add_feedback(features(selected), corrected)
                        st.success('Оценка сохранена. После 12 оценок с минимум двумя классами модель переключится на обучение по ним.')
                        st.rerun()
                    except OSError as error:
                        st.error(f'Не удалось сохранить оценку: {error}')
        with st.expander('📊 Распределение приоритетов'):
            st.bar_chart(df['Приоритет'].value_counts())
        first=tasks[0]
        st.success(f"Рекомендуем начать с «{first['name']}» ({first['subject']}): приоритет {LEVEL[priority(first)]}, срок {first['deadline']}, примерно {first['hours']} ч.")
    else: st.info('Добавь хотя бы одно невыполненное задание.')

elif page=='💬 Пиксель':
    from pixel_agent import interpret_pixel, validate_task_fields
    import re
    import uuid
    st.title('Пиксель')
    st.caption('Пиксель видит задания, приоритеты, настройки и расписание. Любые изменения — после подтверждения.')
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

    st.caption('Примеры: «Покажи расписание на завтра», «Добавь лабораторную по Python», «Перенеси дедлайн», «Отметь задание выполненным», «Освободи субботу», «Скачай Excel».')
    for m in st.session_state.arunaz_messages[-35:]:
        with st.chat_message(m['role']):
            st.write(m['content'])

    question = st.chat_input('Спроси Пикселя или попроси изменить учебный план...')
    if question:
        st.session_state.arunaz_messages.append({'role':'user','content':question})
        try:
            if gemini_key:
                action = interpret_pixel(st.session_state.arunaz_messages, gemini_key, pixel_context())
            else:
                action = {'intent':fallback_intent(question), 'reply':'', 'fields':{}}
            intent = action.get('intent','chat')
            # When Gemini misclassifies a clear request, the site-level command wins.
            obvious = fallback_intent(question)
            if obvious != 'chat' and intent == 'chat':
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
    per_day=st.slider('⏱️ Часов в день',1,12,3,key='plan_hours')
    auto_horizon=st.checkbox('📅 До последнего дедлайна',value=True,key='plan_auto_horizon')
    if auto_horizon and tasks:
        last_deadline=max(date.fromisoformat(t['deadline']) for t in tasks)
        horizon=max(1,min(365,(last_deadline-date.today()).days+1))
    else:
        horizon=st.slider('📆 Дней в плане',1,365,14,key='plan_horizon')
    default_end=date.today()+timedelta(days=horizon-1)
    # A persisted date_input key otherwise keeps the old end date after a new task is added.
    if auto_horizon and tasks:
        st.session_state['plan_end']=max(st.session_state.get('plan_start',date.today()),default_end)
    if 'blocked_days' not in st.session_state:
        st.session_state.blocked_days=[]
    with st.expander('⚙️ Даты и выходные',expanded=False):
        c1,c2=st.columns(2)
        with c1:
            start_date=st.date_input('С',value=date.today(),min_value=date.today(),key='plan_start')
        with c2:
            end_date=st.date_input('По',value=max(start_date,default_end),min_value=start_date,key='plan_end')
        prefer_weekends=st.checkbox('🌿 Отдыхать по выходным',value=True,key='plan_weekends')
    with st.expander('🚫 Свободные дни', expanded=False):
        with st.form('schedule_block_range'):
            st.caption('Выбери один день или период без учёбы.')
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
    with st.expander('⏱️ Время по дням', expanded=False):
        st.caption('Можно уменьшить или увеличить время в конкретный день. 0 часов = выходной.')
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
        st.session_state.blocked_days=blocked_dates
        if blocked_dates:
            st.caption('Выбрано: '+', '.join(d.strftime('%d.%m') for d in blocked_dates))
            remove_day=st.selectbox('Убрать дату',options=[None]+blocked_dates,
                format_func=lambda d: 'Выбери дату' if d is None else d.strftime('%d.%m'))
            if st.button('➖ Удалить',disabled=remove_day is None):
                st.session_state.blocked_days.remove(remove_day)
                st.rerun()
            if st.button('🗑️ Очистить все даты'):
                st.session_state.blocked_days=[]
                st.rerun()
    blocked_dates=[d for d in st.session_state.blocked_days if start_date <= d <= end_date]
    st.caption(f'📅 {start_date:%d.%m} – {end_date:%d.%m} · ⏱️ {per_day} ч/день · ⛔ {len(blocked_dates)} недоступных дней')
    if end_date < default_end:
        st.warning('Выбранный период короче планового. Часть заданий может не поместиться.')
    if tasks:
        regular, regular_missing, regular_info = build_schedule(
            tasks, per_day, horizon, prefer_weekends=prefer_weekends,
            allow_overload=False, return_details=True, start_date=start_date, end_date=end_date, blocked_dates=blocked_dates, daily_limits=st.session_state.get('arunaz_limits',{}))
        smart, smart_missing, smart_info = build_schedule(
            tasks, per_day, horizon, prefer_weekends=prefer_weekends,
            allow_overload=True, return_details=True, start_date=start_date, end_date=end_date, blocked_dates=blocked_dates)
        st.caption('Мой режим учитывает твои ограничения. Оптимизированный может предложить больше часов.')
        tab1, tab2 = st.tabs(['👤 Мой режим', '🧠 Оптимизированный план'])
        for tab, df, missing, details, name, filename in [
            (tab1, regular, regular_missing, regular_info, 'Мой режим', 'study_plan_my_limit.xlsx'),
            (tab2, smart, smart_missing, smart_info, 'Оптимизированный план', 'study_plan_optimized.xlsx')
        ]:
            with tab:
                c1,c2=st.columns(2)
                c1.metric('В день', f"{details['daily_limit']:g} ч")
                c2.metric('В плане', f"{df['Часов'].sum():.1f} ч")
                if details['daily_limit'] > per_day:
                    st.warning(f"Оптимизированный вариант увеличивает дневной лимит с {per_day:g} до {details['daily_limit']:g} ч. Это рекомендация, а не обязательство.")
                for message in details['warnings']:
                    st.warning(message)
                if missing:
                    st.error(f"Не распределено {details['unplanned_hours']:g} ч основного изучения. Этот вариант частичный.")
                week_view(df, filename)
                with st.expander('📋 Подробная таблица и график'):
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    st.bar_chart(df.groupby('Дата')['Часов'].sum())
                st.download_button(f'📥 Скачать: {name}', export_excel(df),
                    file_name=filename,
                    mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    key=filename, type='primary')
    else:
        st.info('Добавь задания для создания расписания.')
    st.caption('Расписание создаёт алгоритм с учётом дедлайнов и отдыха; Random Forest отдельно оценивает приоритеты задач.')


# Persist the final state after all page actions, not the state from before them.
browser_storage(mode="write", data=browser_payload(), key="planner_storage", default=None)
