import json
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from ai_engine import FEATURE_NAMES, LEVELS, load_feedback, add_feedback, train_model, explain
from study_scheduler import build_schedule, export_excel

st.set_page_config(page_title='AI Student Planner 2.0', page_icon='🎓', layout='wide')
DATA = Path(__file__).with_name('tasks.json')
st.markdown('''<style> .stApp{background:#10131d;color:#e8edf8} [data-testid="stSidebar"]{background:#171d2b} div[data-testid="stMetric"]{background:#1c2942;padding:18px;border-radius:16px;border:1px solid #34435d} h1,h2,h3{color:#f2f5ff} .stButton>button[kind="primary"]{background:#6574ed;border:0;border-radius:10px} </style>''', unsafe_allow_html=True)

def load():
    if not DATA.exists(): return []
    try:
        value=json.loads(DATA.read_text(encoding='utf-8'))
        return value if isinstance(value,list) else []
    except (OSError,ValueError): return []

def save():
    DATA.write_text(json.dumps(st.session_state.tasks,ensure_ascii=False,indent=2),encoding='utf-8')

if 'tasks' not in st.session_state: st.session_state.tasks=load()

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
page=st.sidebar.radio('Навигация',['🏠 Главная','📚 Мои задания','🧠 AI-анализ','🗓️ Расписание'])

if page=='🏠 Главная':
    st.title('🎓 AI Student Planner 2.0')
    st.caption('Планируй задачи, оценивай приоритеты и распределяй время')
    tasks=st.session_state.tasks
    done=sum(bool(t.get('done')) for t in tasks)
    cols=st.columns(4)
    for col,label,value in zip(cols,['Всего заданий','Выполнено','Осталось','Прогресс'],[len(tasks),done,len(tasks)-done,f'{done/len(tasks)*100:.0f}%' if tasks else '0%']): col.metric(label,value)
    st.progress(done/len(tasks) if tasks else 0)
    st.subheader('Что делать в первую очередь')
    for t in ranked()[:5]:
        d=days_left(t)
        st.info(f"{LEVEL[priority(t)]} · **{t['name']}** ({t['subject']}) · {('просрочено на '+str(-d)+' дн.') if d<0 else ('осталось '+str(d)+' дн.')} · {t['hours']} ч")
    if not pending(): st.success('Добавь первое задание или все задачи уже выполнены!')

elif page=='📚 Мои задания':
    st.title('📚 Мои задания')
    with st.form('add',clear_on_submit=True):
        name=st.text_input('Название задания')
        subject=st.text_input('Предмет')
        deadline=st.date_input('Дедлайн',value=date.today()+timedelta(days=3))
        difficulty=st.slider('Сложность',1,5,3)
        hours=st.number_input('Необходимое время (часы)',min_value=.5,max_value=100.,value=2.,step=.5)
        if st.form_submit_button('➕ Добавить задание',type='primary'):
            if not name.strip() or not subject.strip(): st.error('Заполни название и предмет.')
            else:
                import uuid
                st.session_state.tasks.append(dict(id=str(uuid.uuid4()),name=name.strip(),subject=subject.strip(),deadline=deadline.isoformat(),difficulty=difficulty,hours=float(hours),done=False))
                save();st.rerun()
    st.divider()
    for t in list(st.session_state.tasks):
        with st.expander(('✅ ' if t.get('done') else '📌 ')+t['name']+' · '+t['subject']):
            with st.form('edit_'+t['id']):
                n=st.text_input('Название',value=t['name'])
                s=st.text_input('Предмет',value=t['subject'])
                d=st.date_input('Дедлайн',value=date.fromisoformat(t['deadline']))
                dif=st.slider('Сложность',1,5,int(t['difficulty']))
                h=st.number_input('Часы',min_value=.5,max_value=100.,value=float(t['hours']),step=.5)
                done=st.checkbox('Выполнено',value=bool(t.get('done')))
                c1,c2=st.columns(2)
                update=c1.form_submit_button('💾 Сохранить')
                delete=c2.form_submit_button('🗑️ Удалить')
                if update:
                    if n.strip() and s.strip():
                        t.update(name=n.strip(),subject=s.strip(),deadline=d.isoformat(),difficulty=dif,hours=float(h),done=done)
                        save();st.rerun()
                    else: st.error('Название и предмет обязательны.')
                if delete:
                    st.session_state.tasks=[x for x in st.session_state.tasks if x['id']!=t['id']]
                    save();st.rerun()

elif page=='🧠 AI-анализ':
    st.title('🧠 Анализ приоритетов')
    tasks=ranked()
    if tasks:
        rows=[]
        for t in tasks:
            rows.append({'Задание':t['name'],'Предмет':t['subject'],'Дедлайн':t['deadline'],'Дней осталось':days_left(t),'Сложность':t['difficulty'],'Часы':t['hours'],'Приоритет':LEVEL[priority(t)]})
        df=pd.DataFrame(rows)
        st.dataframe(df,use_container_width=True,hide_index=True)
        st.subheader('🔍 Почему ИИ выбрал этот приоритет')
        selected_name = st.selectbox('Выбери задание для объяснения', [t['name'] + ' · ' + t['id'] for t in tasks])
        selected = next(t for t in tasks if t['id'] == selected_name.rsplit(' · ', 1)[-1])
        predicted, confidence, reasons = explain(MODEL, features(selected), days_left(selected))
        st.write(f"**Прогноз:** {LEVEL[predicted]}")
        st.write(f"**Уверенность модели:** {confidence:.0%} (вероятность класса по деревьям, не гарантия правильности)")
        st.write(f"**Факторы:** {reasons}. Это понятное описание входных признаков, а не точное объяснение внутренней логики модели.")
        st.caption('Модель: Random Forest (120 деревьев). ' + ('Обучена на пользовательских оценках.' if REAL_MODE else 'Демонстрационный режим: обучена на синтетических примерах по правилам.'))
        st.write('Важность признаков в модели:')
        st.bar_chart(pd.Series(MODEL.feature_importances_, index=FEATURE_NAMES))
        with st.form('priority_feedback'):
            corrected = st.selectbox('Какой приоритет правильный по твоему мнению?', [0, 1, 2], format_func=lambda x: LEVEL[x], index=predicted)
            if st.form_submit_button('🧠 Сохранить оценку для обучения'):
                try:
                    add_feedback(features(selected), corrected)
                    st.success('Оценка сохранена. После 12 оценок с минимум двумя классами модель переключится на обучение по ним.')
                    st.rerun()
                except OSError as error:
                    st.error(f'Не удалось сохранить оценку: {error}')
        st.subheader('Количество задач по приоритетам')
        st.bar_chart(df['Приоритет'].value_counts())
        first=tasks[0]
        st.success(f"Рекомендуем начать с «{first['name']}» ({first['subject']}): приоритет {LEVEL[priority(first)]}, срок {first['deadline']}, примерно {first['hours']} ч.")
    else: st.info('Добавь хотя бы одно невыполненное задание.')

elif page=='🗓️ Расписание':
    st.title('🗓️ Умное расписание')
    per_day=st.slider('Максимум часов учёбы в день',1,12,3)
    tasks=ranked()
    auto_horizon=st.checkbox('📅 Планировать до самого позднего дедлайна',value=True)
    if auto_horizon and tasks:
        last_deadline=max(date.fromisoformat(t['deadline']) for t in tasks)
        horizon=max(1,min(365,(last_deadline-date.today()).days+1))
        st.info(f'Расписание до {last_deadline:%d.%m.%Y} — {horizon} дн. (максимум 365 дней).')
    else:
        horizon=st.slider('На сколько дней составить план?',1,365,14)
    st.subheader('📆 Когда можно заниматься')
    start_date=st.date_input('Первый доступный день',value=date.today(),min_value=date.today())
    default_end=date.today()+timedelta(days=horizon-1)
    end_date=st.date_input('Последний доступный день',value=max(start_date,default_end),min_value=start_date)
    st.caption('Выбирай недоступные дни через календарь — вводить даты вручную больше не нужно.')
    if 'blocked_days' not in st.session_state:
        st.session_state.blocked_days=[]
    def add_blocked_day():
        chosen=st.session_state.get('blocked_choice')
        if chosen is not None and chosen not in st.session_state.blocked_days:
            st.session_state.blocked_days.append(chosen)
            st.session_state.blocked_days.sort()
    st.date_input('Выбрать недоступный день',value=None,
        min_value=start_date,max_value=end_date,key='blocked_choice',
        on_change=add_blocked_day)
    st.caption('Выбранная дата добавляется автоматически. В этот день не будет ни занятий, ни повторений.')
    if st.button('🗑️ Очистить недоступные дни'):
        st.session_state.blocked_days=[]
    blocked_dates=[d for d in st.session_state.blocked_days if start_date <= d <= end_date]
    st.session_state.blocked_days=blocked_dates
    if blocked_dates:
        st.write('**Выбранные недоступные дни:** '+', '.join(d.strftime('%d.%m.%Y') for d in blocked_dates))
        remove_day=st.selectbox('Убрать день из списка',options=[None]+blocked_dates,
            format_func=lambda d: 'Выбери дату' if d is None else d.strftime('%d.%m.%Y'))
        if st.button('➖ Удалить выбранный день',disabled=remove_day is None):
            st.session_state.blocked_days.remove(remove_day)
            st.rerun()
    if end_date < default_end:
        st.info('Подготовка закончится раньше последнего дедлайна. Планировщик постарается завершить задания до выбранной даты.')
    prefer_weekends=st.checkbox('🌿 По возможности отдыхать в субботу и воскресенье',value=True)
    if tasks:
        regular, regular_missing, regular_info = build_schedule(
            tasks, per_day, horizon, prefer_weekends=prefer_weekends,
            allow_overload=False, return_details=True, start_date=start_date, end_date=end_date, blocked_dates=blocked_dates)
        smart, smart_missing, smart_info = build_schedule(
            tasks, per_day, horizon, prefer_weekends=prefer_weekends,
            allow_overload=True, return_details=True, start_date=start_date, end_date=end_date, blocked_dates=blocked_dates)
        st.caption('Два варианта: по вашему лимиту и оптимизированный с возможным увеличением нагрузки. Оба можно скачать отдельно.')
        tab1, tab2 = st.tabs(['👤 Мой режим', '🧠 Оптимизированный план'])
        for tab, df, missing, details, name, filename in [
            (tab1, regular, regular_missing, regular_info, 'Мой режим', 'study_plan_my_limit.xlsx'),
            (tab2, smart, smart_missing, smart_info, 'Оптимизированный план', 'study_plan_optimized.xlsx')
        ]:
            with tab:
                st.subheader(name)
                st.metric('Максимум часов в день', f"{details['daily_limit']:g} ч")
                st.metric('Всего запланировано', f"{df['Часов'].sum():.1f} ч")
                if details['daily_limit'] > per_day:
                    st.warning(f"Оптимизированный вариант увеличивает дневной лимит с {per_day:g} до {details['daily_limit']:g} ч. Это рекомендация, а не обязательство.")
                for message in details['warnings']:
                    st.warning(message)
                if missing:
                    st.error(f"Не распределено {details['unplanned_hours']:g} ч основного изучения. Этот вариант частичный.")
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.bar_chart(df.groupby('Дата')['Часов'].sum())
                st.download_button(f'📥 Скачать: {name}', export_excel(df),
                    file_name=filename,
                    mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    key=filename, type='primary')
    else:
        st.info('Добавь задания для создания расписания.')
    st.caption('Расписание создаёт алгоритм с учётом дедлайнов и отдыха; Random Forest отдельно оценивает приоритеты задач.')
