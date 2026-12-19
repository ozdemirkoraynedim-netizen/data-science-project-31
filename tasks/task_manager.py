"""
DS-31 — Titanic Survival Prediction (Logistic Regression)
Klasifier akışını uçtan uca uygulayacaksın: yükle → keşfet → temizle → encode
→ böl → pipeline kur → eğit → değerlendir → coef yorumla → threshold tune
→ cross-validate → tahmin yap.

Her fonksiyonun pass kısmını doldur. Testleri çalıştır, hepsi geçene kadar
iterate et: `python watch.py` veya `pytest tests/test_question.py -v`
"""

import seaborn as sns  # Seaborn'u içe aktar / Import seaborn
import pandas as pd  # Pandas'ı içe aktar / Import pandas
from sklearn.model_selection import train_test_split  # Bölme fonksiyonunu al / Import splitting function
from sklearn.pipeline import Pipeline  # Pipeline sınıfı / Pipeline class
from sklearn.preprocessing import StandardScaler  # Ölçekleyici / Scaler
from sklearn.linear_model import LogisticRegression  # Lojistik regresyon / Logistic regression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix  # Metrikleri al / Import metrics
import numpy as np  # NumPy'ı içe aktar / Import NumPy
from sklearn.metrics import precision_recall_curve  # Eğri fonksiyonunu al / Import curve function
from sklearn.model_selection import cross_val_score



# 1. Titanic veri setini yükle
def load_titanic_data():
    """
    seaborn.load_dataset('titanic') ile veri yükle.

    Returns:
        dict: {
            'df': pandas DataFrame (shape (891, 15)),
            'target_col': 'survived' (str)
        }
    """
    df = sns.load_dataset("titanic")  # Veriyi yükle / Load the data
    return {"df": df, "target_col": "survived"}  # Sonucu döndür / Return the result


# 2. Veriyi keşfet
def explore_data(df):
    """
    Temel istatistikleri hesapla.

    Args:
        df: titanic DataFrame

    Returns:
        dict: {
            'shape': (891, 15) tuple,
            'missing': {col: count} dict (sadece missing > 0 olanlar),
            'class_distribution': {0: 549, 1: 342} dict,
            'survival_rate': float (~0.38)
        }

    İpucu: df.isnull().sum() → series, df['survived'].value_counts() → series
    """
    shape = df.shape  # Boyutu al / Get the shape

    missing_counts = df.isnull().sum()  # Eksikleri say / Count missing values
    missing = missing_counts[missing_counts > 0].to_dict()  # Eksikli sütunları tut / Keep columns with missing values

    class_distribution = df["survived"].value_counts().to_dict()  # Sınıfları say / Count the classes
    survival_rate = float(df["survived"].mean())  # Hayatta kalma oranını bul / Find the survival rate

    return {  # Sonuçları döndür / Return the results
        "shape": shape,  # Tablo boyutu / Table shape
        "missing": missing,  # Eksik değerler / Missing values
        "class_distribution": class_distribution,  # Sınıf dağılımı / Class distribution
        "survival_rate": survival_rate,  # Hayatta kalma oranı / Survival rate
    }


# 3. Missing değerleri doldur
def handle_missing(df):
    """
    Eksik değerleri uygun stratejilerle doldur:
    - age → median
    - embarked → mode (en sık görülen)
    - deck → 'Unknown' (çok missing olduğu için constant)

    Önemli: df.copy() ile çalış, orijinal DataFrame'i değiştirme!

    Args:
        df: orijinal DataFrame

    Returns:
        pandas DataFrame: missing değerleri doldurulmuş yeni df
    """
    df_copy = df.copy()  # Tabloyu kopyala / Copy the table

    age_median = df_copy["age"].median()  # Yaş medyanını bul / Find the age median
    df_copy["age"] = df_copy["age"].fillna(age_median)  # Yaşları doldur / Fill ages

    embarked_mode = df_copy["embarked"].mode().iloc[0]  # İlk modu bul / Find the first mode
    df_copy["embarked"] = df_copy["embarked"].fillna(embarked_mode)  # Limanları doldur / Fill ports

    df_copy["deck"] = df_copy["deck"].astype(object)  # Nesne tipine çevir / Convert to object type
    df_copy["deck"] = df_copy["deck"].fillna("Unknown")  # Güverteleri doldur / Fill decks

    return df_copy  # Yeni tabloyu döndür / Return the new table


# 4. Feature ve target ayır
def select_features(df):
    """
    Modelde kullanılacak feature'ları seç ve target'ı ayır.

    Feature'lar: ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
    Target: 'survived'

    Args:
        df: temizlenmiş DataFrame (handle_missing'den sonra)

    Returns:
        tuple: (X, y)
            X: DataFrame (n, 7) seçilen feature'lar
            y: Series (n,) survived
    """
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]  # Özellik adları / Feature names

    X = df[features]  # Özellikleri seç / Select features
    y = df["survived"]  # Hedefi seç / Select target

    return X, y  # İkisini döndür / Return both




# 5. Kategorik feature'ları encode et
def encode_categoricals(X):
    """
    İki dönüşüm:
    - sex: 'male' → 0, 'female' → 1 (manuel map)
    - embarked: one-hot encoding (drop_first=True ile multicollinearity'den kaçın)

    Args:
        X: DataFrame (sex ve embarked str içerir)

    Returns:
        pandas DataFrame: tüm sütunlar numeric

    İpucu: pd.get_dummies(X, columns=['embarked'], drop_first=True)
           ile embarked_Q ve embarked_S kolonları üretilir.
    """
    X_encoded = X.copy()  # Tabloyu kopyala / Copy the table

    X_encoded["sex"] = X_encoded["sex"].map({"male": 0, "female": 1})  # Cinsiyeti eşle / Map sex
    X_encoded = pd.get_dummies(X_encoded, columns=["embarked"], drop_first=True, dtype=int)  # Limanları kodla / Encode ports

    return X_encoded  # Yeni tabloyu döndür / Return the new table


# 6. Train-test split
def split_data(X, y):
    """
    train_test_split kullan:
    - test_size=0.2
    - random_state=42
    - stratify=y (sınıf oranı korunsun)

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(  # Train ve test oluştur / Create train and test sets
        X, y,  # Özellikler ve hedef / Features and target
        test_size=0.2,  # Test oranı / Test proportion
        random_state=42,  # Rastgeleliği sabitle / Fix randomness
        stratify=y  # Sınıf oranlarını koru / Preserve class proportions
    )
    return X_train, X_test, y_train, y_test  # Sonuçları döndür / Return results


# 7. Pipeline kur (Scaler + Logistic Regression)
def build_pipeline():
    """
    sklearn.pipeline.Pipeline kullan:
    - Step 1: ('scaler', StandardScaler())
    - Step 2: ('lr', LogisticRegression(max_iter=1000, random_state=42))

    Returns:
        sklearn.pipeline.Pipeline: henüz fit edilmemiş pipeline
    """
    pipeline = Pipeline([  # Sıralı adımları kur / Define sequential steps
        ("scaler", StandardScaler()),  # Standartlaştır / Standardize
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),  # Modeli oluştur / Create the model
    ])
    return pipeline  # Pipeline'ı döndür / Return the pipeline




# 8. Pipeline'ı eğit
def train_model(pipeline, X_train, y_train):
    """
    pipeline.fit(X_train, y_train) ile eğit.

    Returns:
        sklearn.pipeline.Pipeline: fit edilmiş pipeline
    """
    pipeline.fit(X_train, y_train)  # Pipeline'ı eğit / Fit the pipeline
    return pipeline  # Eğitilmiş pipeline'ı döndür / Return the fitted pipeline


# 9. Modeli değerlendir (default threshold = 0.5)
def evaluate_model(pipeline, X_test, y_test):
    """
    5 metrik hesapla.

    Returns:
        dict: {
            'accuracy': float,
            'precision': float,
            'recall': float,
            'f1': float,
            'confusion_matrix': numpy array shape (2, 2)
        }

    İpucu: sklearn.metrics → accuracy_score, precision_score, recall_score,
           f1_score, confusion_matrix
    """
    y_pred = pipeline.predict(X_test)  # Sınıfları tahmin et / Predict classes

    accuracy = accuracy_score(y_test, y_pred)  # Doğruluğu hesapla / Calculate accuracy
    precision = precision_score(y_test, y_pred)  # Kesinliği hesapla / Calculate precision
    recall = recall_score(y_test, y_pred)  # Duyarlılığı hesapla / Calculate recall
    f1 = f1_score(y_test, y_pred)  # F1 skorunu hesapla / Calculate F1
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])  # Hata matrisini oluştur / Create confusion matrix

    return {  # Sonuçları döndür / Return results
        "accuracy": float(accuracy),  # Doğruluk / Accuracy
        "precision": float(precision),  # Kesinlik / Precision
        "recall": float(recall),  # Duyarlılık / Recall
        "f1": float(f1),  # F1 skoru / F1 score
        "confusion_matrix": matrix,  # Hata matrisi / Confusion matrix
    }


# 10. Coefficient'ları çek ve sırala
def get_coefficients(pipeline, feature_names):
    """
    Pipeline'daki LR step'inden coefficient'ları çek, abs değere göre
    büyükten küçüğe sırala.

    Args:
        pipeline: fit edilmiş pipeline
        feature_names: list of str (X kolonları sırasıyla)

    Returns:
        list of tuples: [(feature_name, coef), ...]
            mutlak değere göre azalan sıralı (en etkili önce).

    İpucu: pipeline.named_steps['lr'].coef_[0] → 1D array
           sorted(..., key=lambda x: abs(x[1]), reverse=True)
    """
    coefficients = pipeline.named_steps["lr"].coef_[0]  # Katsayıları al / Get coefficients
    pairs = list(zip(feature_names, coefficients))  # Adlarla eşleştir / Pair with names
    sorted_pairs = sorted(pairs, key=lambda pair: abs(pair[1]), reverse=True)  # Mutlak değere göre sırala / Sort by absolute value

    return sorted_pairs  # Sıralı listeyi döndür / Return the sorted list




# 11. Yeni yolcu için tahmin
def predict_passenger(pipeline, passenger_dict):
    """
    Encoded feature dict alır, tahmin + olasılık döner.

    Args:
        pipeline: fit edilmiş pipeline
        passenger_dict: dict, tüm encoded feature'ları içerir.
            Örnek: {'pclass': 3, 'sex': 0, 'age': 22.0, 'sibsp': 1,
                    'parch': 0, 'fare': 7.25, 'embarked_Q': 0, 'embarked_S': 1}

    Returns:
        dict: {
            'predicted': 0 veya 1,
            'probability': float (positive class olasılığı, 0-1 arası)
        }

    İpucu: pd.DataFrame([passenger_dict]) → 1 satırlık df.
           pipeline.predict(...)[0] → int.
           pipeline.predict_proba(...)[0, 1] → positive class olasılığı.
    """
    passenger = pd.DataFrame([passenger_dict])  # Tek satırlık tablo oluştur / Create a one-row table
    passenger = passenger[pipeline.feature_names_in_]  # Eğitim sırasına getir / Match training order

    predicted = pipeline.predict(passenger)[0]  # Sınıf tahminini al / Get the predicted class
    probability = pipeline.predict_proba(passenger)[0, 1]  # Hayatta kalma olasılığını al / Get survival probability

    return {  # Sonuçları döndür / Return results
        "predicted": int(predicted),  # Sınıf / Class
        "probability": float(probability),  # Olasılık / Probability
    }


# 12. Hedef recall için threshold bul
def find_threshold_for_recall(pipeline, X_test, y_test, target_recall=0.85):
    """
    precision_recall_curve kullanarak, recall ≥ target_recall'u sağlayan
    en yüksek precision'lı (yani en sıkı) threshold'u bul.

    Args:
        target_recall: float (default 0.85)

    Returns:
        dict: {
            'threshold': float,
            'recall_achieved': float (>= target_recall),
            'precision_at_threshold': float
        }

    İpucu: from sklearn.metrics import precision_recall_curve
           precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
           Not: thresholds array, precisions/recalls'tan 1 kısa.
           Recall ≥ target olan indeksler içinden precision en yüksek olanı seç.
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]  # 1 sınıfının olasılıkları / Class 1 probabilities

    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)  # Metrikleri hesapla / Calculate metrics

    results = pd.DataFrame({  # Sonuç tablosu oluştur / Create results table
        "threshold": thresholds,  # Eşikler / Thresholds
        "precision": precision[:-1],  # Precision değerleri / Precision values
        "recall": recall[:-1],  # Recall değerleri / Recall values
    })

    valid = results[results["recall"] >= target_recall]  # Uygun satırları seç / Select valid rows
    valid = valid.sort_values(["precision", "threshold"], ascending=False)  # Büyükten küçüğe sırala / Sort descending
    best = valid.iloc[0]  # İlk satırı al / Get the first row

    return {  # Sonucu döndür / Return result
        "threshold": float(best["threshold"]),  # Seçilen eşik / Selected threshold
        "recall_achieved": float(best["recall"]),  # Elde edilen recall / Achieved recall
        "precision_at_threshold": float(best["precision"]),  # Elde edilen precision / Achieved precision
    }


# 13. Belirli bir threshold ile değerlendir
def evaluate_at_threshold(pipeline, X_test, y_test, threshold):
    """
    Custom threshold ile predict yap (default 0.5 yerine).

    Args:
        threshold: float (örn 0.3 → daha "iyimser" model, recall yüksek)

    Returns:
        dict: {
            'accuracy': float,
            'precision': float,
            'recall': float,
            'f1': float
        }

    İpucu: y_proba = pipeline.predict_proba(X_test)[:, 1]
           y_pred = (y_proba >= threshold).astype(int)
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]  # 1 sınıfı olasılıkları / Class 1 probabilities
    y_pred = (y_proba >= threshold).astype(int)  # Eşikle sınıflandır / Classify using threshold

    accuracy = accuracy_score(y_test, y_pred)  # Doğruluğu hesapla / Calculate accuracy
    precision = precision_score(y_test, y_pred)  # Precision hesapla / Calculate precision
    recall = recall_score(y_test, y_pred)  # Recall hesapla / Calculate recall
    f1 = f1_score(y_test, y_pred)  # F1 hesapla / Calculate F1

    return {  # Sonuçları döndür / Return results
        "accuracy": float(accuracy),  # Doğruluk / Accuracy
        "precision": float(precision),  # Precision / Precision
        "recall": float(recall),  # Recall / Recall
        "f1": float(f1),  # F1 / F1
    }


# 14. Cross-validation
def cross_validate_model(pipeline, X, y, cv=5):
    """
    5-fold cross-validation çalıştır (accuracy üzerinden).

    Args:
        cv: int (default 5)

    Returns:
        dict: {
            'mean_accuracy': float,
            'std_accuracy': float,
            'scores': list of float (her fold)
        }

    İpucu: from sklearn.model_selection import cross_val_score
           scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
    """
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")  # Skorları hesapla / Calculate scores

    mean_accuracy = scores.mean()  # Ortalamayı bul / Find the mean
    std_accuracy = scores.std()  # Standart sapmayı bul / Find the standard deviation

    return {  # Sonuçları döndür / Return results
        "mean_accuracy": float(mean_accuracy),  # Ortalama doğruluk / Mean accuracy
        "std_accuracy": float(std_accuracy),  # Skorların standart sapması / Score standard deviation
        "scores": scores.tolist(),  # Skorları listeye çevir / Convert scores to a list
    }
 

# 15. Tüm pipeline'ı uçtan uca çalıştır
def run_pipeline():
    """
    Yukarıdaki fonksiyonları kullanarak tam akışı yap:
    1. load_titanic_data
    2. handle_missing
    3. select_features
    4. encode_categoricals
    5. split_data
    6. build_pipeline + train_model
    7. evaluate_model
    8. get_coefficients (top 3 dön)
    9. predict_passenger (örnek bir yolcu)
    10. cross_validate_model

    Returns:
        dict: {
            'test_accuracy': float,
            'test_f1': float,
            'cv_mean_accuracy': float,
            'top_3_features': list of (name, coef),
            'sample_prediction': dict ({'predicted': ..., 'probability': ...})
        }
    """
    data = load_titanic_data()  # Veriyi yükle / Load data
    df = data["df"]  # Tabloyu al / Get the table
    df_clean = handle_missing(df)  # Eksikleri doldur / Fill missing values

    X, y = select_features(df_clean)  # Özellik ve hedefi ayır / Separate features and target
    X_encoded = encode_categoricals(X)  # Kategorileri kodla / Encode categories

    X_train, X_test, y_train, y_test = split_data(X_encoded, y)  # Veriyi böl / Split data

    pipeline = build_pipeline()  # Pipeline oluştur / Build pipeline
    pipeline = train_model(pipeline, X_train, y_train)  # Modeli eğit / Train model

    metrics = evaluate_model(pipeline, X_test, y_test)  # Testte değerlendir / Evaluate on test data

    feature_names = X_train.columns.tolist()  # Sütun adlarını al / Get feature names
    coefficients = get_coefficients(pipeline, feature_names)  # Katsayıları al / Get coefficients
    top_3_features = coefficients[:3]  # İlk üç özelliği seç / Select top three features

    passenger = {  # Örnek yolcu / Sample passenger
        "pclass": 3, "sex": 0, "age": 22.0, "sibsp": 1,  # Yolcu bilgileri / Passenger details
        "parch": 0, "fare": 7.25, "embarked_Q": 0, "embarked_S": 1,  # Diğer bilgiler / Other details
    }
    sample_prediction = predict_passenger(pipeline, passenger)  # Yolcuyu tahmin et / Predict passenger

    cv_results = cross_validate_model(pipeline, X_train, y_train)  # Eğitim verisinde CV yap / Cross-validate on training data

    return {  # Sonuçları döndür / Return results
        "test_accuracy": metrics["accuracy"],  # Test doğruluğu / Test accuracy
        "test_f1": metrics["f1"],  # Test F1 skoru / Test F1 score
        "cv_mean_accuracy": cv_results["mean_accuracy"],  # Ortalama CV doğruluğu / Mean CV accuracy
        "top_3_features": top_3_features,  # İlk üç özellik / Top three features
        "sample_prediction": sample_prediction,  # Yolcu tahmini / Passenger prediction
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("📊 Pipeline Sonuçları:")
    print(f"  Test Accuracy   : {result['test_accuracy']:.2%}")
    print(f"  Test F1         : {result['test_f1']:.3f}")
    print(f"  CV Mean Accuracy: {result['cv_mean_accuracy']:.2%}")
    print(f"  Top 3 Features  : {result['top_3_features']}")
    print(f"  Sample Pred     : {result['sample_prediction']}")
