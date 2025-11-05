from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io, base64
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

app = Flask(__name__)
plt.switch_backend('Agg')

# === LOAD DATA ===
def load_data():
    df = pd.read_csv('dataset/Airplane_Crashes_and_Fatalities_Since_1908.csv')
    df['Aboard'] = pd.to_numeric(df['Aboard'], errors='coerce').fillna(0)
    df['Fatalities'] = pd.to_numeric(df['Fatalities'], errors='coerce').fillna(0)
    df['Ground'] = pd.to_numeric(df['Ground'], errors='coerce').fillna(0)
    df['Year'] = df['Date'].astype(str).str.extract(r'(\d{4})').astype(float).fillna(0).astype(int)
    df = df[df['Aboard'] > 0]
    df['Survived'] = np.where(df['Fatalities'] < df['Aboard'] / 2, 1, 0)
    return df

# === TRAIN MODEL ===
def train_model():
    df = load_data()
    X = df[['Aboard', 'Fatalities', 'Ground', 'Year']]
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - Random Forest')
    plt.xlabel('Prediksi')
    plt.ylabel('Aktual')
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    cm_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}", color='#16a085', linewidth=2)
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.legend(loc='lower right')
    plt.title('ROC Curve - Random Forest')
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    roc_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()

    return model, cm_b64, roc_b64

@app.route('/')
def index():
    df = load_data()
    sample = df.iloc[0]
    return render_template('index.html', sample=sample)

@app.route('/classify', methods=['POST'])
def classify():
    model, cm_b64, roc_b64 = train_model()

    Aboard = int(float(request.form['Aboard']))
    Fatalities = int(float(request.form['Fatalities']))
    Ground = int(float(request.form['Ground']))
    Year = int(float(request.form['Year']))

    input_data = np.array([[Aboard, Fatalities, Ground, Year]])
    prediction = model.predict(input_data)[0]
    label = 'SELAMAT' if prediction == 1 else 'TIDAK SELAMAT'

    if label == 'SELAMAT':
        reason = (
            "Kemungkinan besar penumpang selamat karena jumlah korban lebih sedikit "
            "dibandingkan total penumpang, serta faktor keselamatan di tahun kejadian sudah lebih baik."
        )
    else:
        reason = (
            "Kecelakaan ini diprediksi tidak selamat karena jumlah korban yang tinggi "
            "dibandingkan total penumpang atau kondisi kecelakaan yang parah."
        )

    return render_template('result.html',
                           label=label,
                           reason=reason,
                           Aboard=Aboard, Fatalities=Fatalities, Ground=Ground, Year=Year,
                           cm_b64=cm_b64, roc_b64=roc_b64)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
