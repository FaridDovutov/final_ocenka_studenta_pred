import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- КОНФИГУРАЦИЯ ---
MODEL_PATH = 'final_model_pipeline.joblib'
MAX_TARGET_GRADE = 100.0
GRADE_INFO = "Оценка предсказывается по 100-балльной шкале."

# --- 1. ЗАГРУЗКА МОДЕЛИ И ПРИЗНАКОВ ---

@st.cache_resource
def load_model():
    """Загрузка сохраненного пайплайна (препроцессор + модель)."""
    try:
        pipeline = joblib.load(MODEL_PATH)
        return pipeline
    except FileNotFoundError:
        st.error(f"Файл модели '{MODEL_PATH}' не найден. Пожалуйста, убедитесь, что он загружен в репозиторий.")
        return None

# Признаки, которые пользователь должен ввести, и их возможные значения
FEATURE_DEFS = {
    'Student_Age': {'type': 'slider', 'min': 18, 'max': 30, 'default': 20, 'label': 'Возраст студента'},
    'Sex': {'type': 'selectbox', 'options': ['Male', 'Female'], 'default': 'Male', 'label': 'Пол'},
    'High_School_Type': {'type': 'selectbox', 'options': ['Private', 'State', 'Other'], 'default': 'State', 'label': 'Тип старшей школы'},
    'Scholarship': {'type': 'slider', 'min': 0, 'max': 100, 'default': 50, 'step': 25, 'label': 'Стипендия (%)'},
    'A6itional_Work': {'type': 'radio', 'options': ['Yes', 'No'], 'default': 'No', 'label': 'Дополнительная работа'},
    'Sports_activity': {'type': 'radio', 'options': ['Yes', 'No'], 'default': 'No', 'label': 'Спортивная активность'},
    'Transportation': {'type': 'selectbox', 'options': ['Bus', 'Private', 'Walk'], 'default': 'Bus', 'label': 'Транспорт'},
    'Weekly_Study_Hours': {'type': 'slider', 'min': 0, 'max': 20, 'default': 4, 'step': 1, 'label': 'Еженедельные часы учебы'},
    'Attendance': {'type': 'selectbox', 'options': ['Always', 'Sometimes', 'Never'], 'default': 'Always', 'label': 'Посещаемость'},
    'Reading': {'type': 'radio', 'options': ['Yes', 'No'], 'default': 'Yes', 'label': 'Чтение вне домашки'},
    'Notes': {'type': 'radio', 'options': ['Yes', 'No'], 'default': 'Yes', 'label': 'Ведение конспектов'},
    'Listening_in_Class': {'type': 'radio', 'options': ['Yes', 'No'], 'default': 'Yes', 'label': 'Внимательность на уроках'},
    'Project_work': {'type': 'radio', 'options': ['Yes', 'No'], 'default': 'Yes', 'label': 'Проектная работа'}
}

# --- 2. ИНТЕРФЕЙС STREAMLIT ---

st.set_page_config(layout="wide", page_title="Прогноз оценки студента")
st.title("🎯 Прогнозирование оценки студента (XGBoost) на 100 баллов")

model_pipeline = load_model()

if model_pipeline is not None:
    
    st.markdown("---")
    st.header("1. Введите данные студента")
    
    # Создание формы для ввода признаков
    with st.form("student_data_form"):
        input_data = {}
        
        # Разделение по колонкам для лучшего UX
        col1, col2, col3 = st.columns(3)
        cols = [col1, col2, col3]
        
        for i, (key, definition) in enumerate(FEATURE_DEFS.items()):
            current_col = cols[i % 3]
            
            with current_col:
                label = definition['label']
                default = definition['default']
                
                if definition['type'] == 'slider':
                    input_data[key] = st.slider(
                        label, 
                        min_value=definition['min'], 
                        max_value=definition['max'], 
                        value=default, 
                        step=definition.get('step', 1)
                    )
                elif definition['type'] == 'selectbox':
                    input_data[key] = st.selectbox(label, definition['options'], index=definition['options'].index(default))
                elif definition['type'] == 'radio':
                    input_data[key] = st.radio(label, definition['options'], index=definition['options'].index(default), horizontal=True)
                
        submitted = st.form_submit_button("Спрогнозировать оценку")

    if submitted:
        st.markdown("---")
        st.header("2. Результат прогнозирования")
        
        # Преобразование введенных данных в DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Специальная обработка для 'Scholarship' (преобразование в строку, чтобы соответствовать пайплайну)
        # Если вы сохранили пайплайн, обученный на float, этот шаг не нужен. 
        # Если вы обучали на исходных данных, где Scholarship была строкой '50%', 
        # то логика внутри preprocessor может быть сложной.
        # Поскольку в 'save_model.py' мы преобразовали ее в float, просто передаем число.
        
        # Прогноз
        try:
            prediction_100 = model_pipeline.predict(input_df)[0]
            prediction_10 = prediction_100 / 10.0
            
            # Округление для удобства
            pred_100_rounded = round(prediction_100, 2)
            pred_10_rounded = round(prediction_10, 2)
            
            col_pred1, col_pred2 = st.columns(2)
            
            with col_pred1:
                st.metric(label="Прогнозная оценка (100 баллов)", value=f"{pred_100_rounded} / {MAX_TARGET_GRADE}")
                st.markdown(f"<h3 style='color: green;'>{GRADE_INFO}</h3>", unsafe_allow_html=True)
            
            with col_pred2:
                st.metric(label="Прогнозная оценка (10 баллов)", value=f"{pred_10_rounded} / 10.0")
            
            # Дополнительная информация
            st.markdown("---")
            st.subheader("Введенные данные:")
            st.dataframe(input_df.T.rename(columns={0: "Значение"}))

        except Exception as e:
            st.error(f"Произошла ошибка при прогнозировании. Возможно, данные были введены некорректно или модель не обучена на всех комбинациях признаков. Ошибка: {e}")

else:
    st.warning("Приложение не может работать без загруженной модели. Пожалуйста, проверьте репозиторий.")
