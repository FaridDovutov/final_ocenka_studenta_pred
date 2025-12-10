import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- ТАРТИБ (КОНФИГУРАЦИЯ) ---
MODEL_PATH = 'final_model_pipeline.joblib'
MAX_TARGET_GRADE = 100.0
GRADE_INFO = "Баҳо тибқи ҷадвали 100-хола пешгӯӣ карда мешавад."

# --- 1. БОРГУЗОРӢ (ЗАГРУЗКА) ВА ПЕШГӮӢ ---

@st.cache_resource
def load_model():
    """Боргузории пайплайни (препроцессор + модел) захирашуда."""
    try:
        # Модел ва препроцессор бояд бо joblib захира шуда бошанд
        pipeline = joblib.load(MODEL_PATH)
        return pipeline
    except FileNotFoundError:
        st.error(f"Файли модел '{MODEL_PATH}' ёфт нашуд. Лутфан, боварӣ ҳосил кунед, ки он ба репозиторий бор шудааст.")
        return None

# Таърифи хусусиятҳо (Хусусиятҳои тасвириро ба забони тоҷикӣ тарҷума мекунем, аммо арзишҳои моделро нигоҳ медорем)
FEATURE_DEFS = {
    'Student_Age': {'type': 'slider', 'min': 18, 'max': 30, 'default': 20, 'label': 'Синни донишҷӯ'},
    'Sex': {'type': 'selectbox', 'options': {'Мард': 'Male', 'Зан': 'Female'}, 'default': 'Мард', 'label': 'Ҷинс'},
    'High_School_Type': {'type': 'selectbox', 'options': {'Хусусӣ': 'Private', 'Давлатӣ': 'State', 'Дигар': 'Other'}, 'default': 'Давлатӣ', 'label': 'Намуди мактаби миёна'},
    'Scholarship': {'type': 'slider', 'min': 0, 'max': 100, 'default': 50, 'step': 25, 'label': 'Стипендия (%)'},
    'A6itional_Work': {'type': 'radio', 'options': {'Ҳа': 'Yes', 'Не': 'No'}, 'default': 'Не', 'label': 'Кори иловагӣ'},
    'Sports_activity': {'type': 'radio', 'options': {'Ҳа': 'Yes', 'Не': 'No'}, 'default': 'Не', 'label': 'Фаъолияти варзишӣ'},
    'Transportation': {'type': 'selectbox', 'options': {'Автобус': 'Bus', 'Шахсӣ': 'Private', 'Пиёда': 'Walk'}, 'default': 'Автобус', 'label': 'Нақлиёт'},
    'Weekly_Study_Hours': {'type': 'slider', 'min': 0, 'max': 20, 'default': 4, 'step': 1, 'label': 'Соатҳои таълимии ҳафтаина'},
    'Attendance': {'type': 'selectbox', 'options': {'Доимӣ': 'Always', 'Баъзан': 'Sometimes', 'Ҳеҷ гоҳ': 'Never'}, 'default': 'Доимӣ', 'label': 'Ҳозиршавӣ ба дарс'},
    'Reading': {'type': 'radio', 'options': {'Ҳа': 'Yes', 'Не': 'No'}, 'default': 'Ҳа', 'label': 'Мутолиаи иловагӣ'},
    'Notes': {'type': 'radio', 'options': {'Ҳа': 'Yes', 'Не': 'No'}, 'default': 'Ҳа', 'label': 'Навиштани матни лексия'},
    'Listening_in_Class': {'type': 'radio', 'options': {'Ҳа': 'Yes', 'Не': 'No'}, 'default': 'Ҳа', 'label': 'Бодиққат гӯш кардан дар дарс'},
    'Project_work': {'type': 'radio', 'options': {'Ҳа': 'Yes', 'Не': 'No'}, 'default': 'Ҳа', 'label': 'Кори лоиҳавӣ'}
}

# --- 2. ИНТЕРФЕЙС STREAMLIT (БА ЗАБОНИ ТОҶИКӢ) ---

st.set_page_config(layout="wide", page_title="Пешгӯии баҳои донишҷӯ")
st.title("🎯 Пешгӯии баҳои донишҷӯ (XGBoost) дар ҷадвали 100-хола")

model_pipeline = load_model()

if model_pipeline is not None:
    
    st.markdown("---")
    st.header("1. Маълумоти донишҷӯро ворид кунед")
    
    # Эҷоди форма барои ворид кардани хусусиятҳо
    with st.form("student_data_form"):
        input_data = {}
        
        # Ҷудокунӣ ба сутунҳо барои беҳтар кардани истифодабарӣ
        col1, col2, col3 = st.columns(3)
        cols = [col1, col2, col3]
        
        for i, (key, definition) in enumerate(FEATURE_DEFS.items()):
            current_col = cols[i % 3]
            
            with current_col:
                label = definition['label']
                default_tg = definition['default']
                
                if definition['type'] == 'slider':
                    # Slider танҳо арзишҳои ададиро талаб мекунад, тарҷума лозим нест
                    input_data[key] = st.slider(
                        label, 
                        min_value=definition['min'], 
                        max_value=definition['max'], 
                        value=definition['default'], 
                        step=definition.get('step', 1)
                    )
                elif definition['type'] == 'selectbox':
                    # Истифодаи калидҳои тоҷикӣ барои намоиш, аммо гирифтани арзиши англисӣ
                    tg_options = list(definition['options'].keys())
                    selected_tg = st.selectbox(label, tg_options, index=tg_options.index(default_tg))
                    input_data[key] = definition['options'][selected_tg] # Арзиши англисиро захира мекунем
                elif definition['type'] == 'radio':
                    # Истифодаи калидҳои тоҷикӣ барои намоиш, аммо гирифтани арзиши англисӣ
                    tg_options = list(definition['options'].keys())
                    selected_tg = st.radio(label, tg_options, index=tg_options.index(default_tg), horizontal=True)
                    input_data[key] = definition['options'][selected_tg] # Арзиши англисиро захира мекунем
                
        submitted = st.form_submit_button("Пешгӯии баҳо")

    if submitted:
        st.markdown("---")
        st.header("2. Натиҷаи пешгӯӣ")
        
        # Табдил додани маълумоти воридшуда ба DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Муносибати махсус барои стипендия (табдил ба ададӣ)
        # Азбаски мо дар 'save_model.py' онро ҳамчун float коркард кардем, 
        # дар ин ҷо он аллакай ададӣ аст, зеро slider истифода шудааст.
        
        # Пешгӯӣ
        try:
            prediction_100 = model_pipeline.predict(input_df)[0]
            prediction_10 = prediction_100 / 10.0
            
            # Мудавваркунӣ барои осонӣ
            pred_100_rounded = round(prediction_100, 2)
            pred_10_rounded = round(prediction_10, 2)
            
            col_pred1, col_pred2 = st.columns(2)
            
            with col_pred1:
                st.metric(label="Баҳои пешгӯишаванда (100 хол)", value=f"{pred_100_rounded} / {MAX_TARGET_GRADE}")
                st.markdown(f"<h3 style='color: green;'>{GRADE_INFO}</h3>", unsafe_allow_html=True)
            
            with col_pred2:
                st.metric(label="Баҳои пешгӯишаванда (10 хол)", value=f"{pred_10_rounded} / 10.0")
            
            # Маълумоти иловагӣ
            st.markdown("---")
            st.subheader("Маълумоти воридшуда:")
            # Барои намоиш, калидҳои тоҷикиро истифода мебарем
            display_data = {}
            for key, value in input_data.items():
                 # Намоиши арзиши аслии интихобшуда (масалан, 'Male'), на калиди англисӣ
                display_label = FEATURE_DEFS[key]['label']
                display_data[display_label] = value
                
            st.dataframe(pd.DataFrame([display_data]).T.rename(columns={0: "Арзиш"}))

        except Exception as e:
            st.error(f"Ҳангоми пешгӯӣ хатогӣ рух дод. Шояд маълумот нодуруст ворид шуда бошад ё модел барномарезӣ нашуда бошад. Хатогӣ: {e}")

else:
    st.warning("⚠️ Барнома бе боргузории модел кор карда наметавонад. Лутфан, мавҷудияти файли 'final_model_pipeline.joblib'-ро дар репозиторий тафтиш кунед.")
