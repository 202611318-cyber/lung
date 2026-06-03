import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# 데이터 로드
df = pd.read_csv("lung_cancer_examples.csv")

# 모델 및 스케일러 로드
model = joblib.load("lung_model.pkl")
scaler = joblib.load("lung_scaler.pkl")

st.title("폐암 위험군 군집 분석")

# 입력
age = st.slider("나이", 18, 77, 39)
smoke = st.slider("흡연 지수", 0, 34, 15)
area = st.slider("환경지수", 1, 10, 5)

if st.button("군집 예측"):

    # 새 환자 데이터
    new_patient = pd.DataFrame(
        [[age, smoke, area]],
        columns=['나이', '흡연', '환경지수']
    )

    # 스케일링
    new_patient_scaled = scaler.transform(new_patient)

    # 군집 예측
    pred_cluster = model.predict(new_patient_scaled)

    st.success(f"예측 결과: {pred_cluster[0]}번 군집")

    # ===== 시각화 =====
    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        df['흡연'],
        df['환경지수'],
        c=df['cluster'],
        cmap='viridis',
        alpha=0.6
    )

    # 새 환자 표시
    ax.scatter(
        smoke,
        area,
        c='red',
        s=300,
        marker='X',
        label='새 환자'
    )

    ax.set_xlabel('흡연')
    ax.set_ylabel('환경지수')
    ax.set_title('군집 분포 및 새 환자 위치')
    ax.legend()

    plt.colorbar(scatter, ax=ax, label='Cluster')

    st.pyplot(fig)