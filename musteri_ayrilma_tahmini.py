"""
Müşteri Ayrılma (Churn) Tahmini

Amaç:
    Sentetik müşteri verisi üzerinde temel bir sınıflandırma akışını uygulamak;
    veriyi incelemek, eksik değerleri işlemek, kategorik değişkenleri kodlamak,
    öznitelik üretmek, veriyi train-validation-test kümelerine ayırmak ve
    birden fazla modeli karşılaştırarak en iyi modeli test verisinde değerlendirmek.

Kullanılan kütüphaneler:
    - pandas: Veri okuma, inceleme ve tablo işlemleri
    - scikit-learn: Ön işleme, model eğitimi ve değerlendirme metrikleri

Çalıştırma:
    1. pip install -r requirements.txt
    2. python musteri_ayrilma_tahmini.py
"""

from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
VERI_DOSYASI = Path(__file__).with_name("musteri_churn.csv")


def veri_ozetini_yazdir(df: pd.DataFrame) -> None:
    """Veri setinin temel yapısını ve hedef değişken dağılımını yazdırır."""
    print("\n=== VERİ SETİNİN İLK 5 SATIRI ===")
    print(df.head())

    print("\n=== VERİ BOYUTU ===")
    print(f"Satır sayısı: {df.shape[0]}")
    print(f"Sütun sayısı: {df.shape[1]}")

    print("\n=== CHURN DAĞILIMI ===")
    churn_ozeti = pd.DataFrame(
        {
            "adet": df["churn"].value_counts().sort_index(),
            "oran": df["churn"].value_counts(normalize=True).sort_index(),
        }
    )
    print(churn_ozeti)

    print("\n=== EKSİK DEĞER SAYILARI ===")
    print(df.isna().sum())


def oznitelik_uret(X: pd.DataFrame) -> pd.DataFrame:
    """Mevcut sütunlardan iki anlamlı öznitelik üretir."""
    X_yeni = X.copy()

    X_yeni["destek_talebi_var_mi"] = (
        X_yeni["destek_talebi_sayisi"].fillna(0) > 0
    ).astype(int)

    X_yeni["ucret_gelir_orani"] = (
        X_yeni["aylik_ucret"] / X_yeni["aylik_gelir"]
    )

    return X_yeni


def on_isleme_hatti_olustur(X_train: pd.DataFrame) -> ColumnTransformer:
    """Sayısal ve kategorik sütunlar için ön işleme hattını oluşturur."""
    sayisal_sutunlar = X_train.select_dtypes(include="number").columns.tolist()
    kategorik_sutunlar = X_train.select_dtypes(exclude="number").columns.tolist()

    sayisal_donusum = Pipeline(
        steps=[
            ("eksik_deger", SimpleImputer(strategy="median")),
            ("olcekleme", StandardScaler()),
        ]
    )

    kategorik_donusum = Pipeline(
        steps=[
            ("eksik_deger", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("sayisal", sayisal_donusum, sayisal_sutunlar),
            ("kategorik", kategorik_donusum, kategorik_sutunlar),
        ]
    )


def metrikleri_hesapla(y_gercek: pd.Series, y_tahmin) -> dict[str, float]:
    """İkili sınıflandırma metriklerini hesaplar."""
    return {
        "accuracy": accuracy_score(y_gercek, y_tahmin),
        "precision": precision_score(y_gercek, y_tahmin, zero_division=0),
        "recall": recall_score(y_gercek, y_tahmin, zero_division=0),
        "f1": f1_score(y_gercek, y_tahmin, zero_division=0),
    }


def sonuc_yorumunu_yazdir(
    model_adi: str,
    validation_f1: float,
    test_metrikleri: dict[str, float],
) -> None:
    """Seçilen model ve test sonucu için kısa, dinamik bir yorum üretir."""
    model_aciklamalari = {
        "Logistic Regression": (
            "Ölçeklenmiş sayısal değişkenler ve one-hot encoded kategoriler "
            "üzerindeki genel eğilimi iyi yakaladı."
        ),
        "KNN": (
            "Benzer müşteri profillerinin birbirine yakın konumlanmasından "
            "yararlanarak daha başarılı oldu."
        ),
        "Decision Tree": (
            "Müşteri davranışlarındaki doğrusal olmayan eşikleri ve değişken "
            "etkileşimlerini daha iyi yakaladı."
        ),
    }

    fark = test_metrikleri["f1"] - validation_f1
    if abs(fark) <= 0.05:
        genelleme_yorumu = (
            "Validation ve test F1 değerleri birbirine yakın; modelin yeni "
            "veriye genellemesi tutarlı görünüyor."
        )
    elif fark < 0:
        genelleme_yorumu = (
            "Test F1 değeri validation sonucundan daha düşük; modelin yeni "
            "veriye genelleme performansı bir miktar azaldı."
        )
    else:
        genelleme_yorumu = (
            "Test F1 değeri validation sonucundan daha yüksek; test örnekleri "
            "model tarafından daha kolay ayrılmış olabilir."
        )

    print("\n=== KISA SONUÇ YORUMU ===")
    print(f"En iyi model: {model_adi}")
    print(model_aciklamalari[model_adi])
    print(genelleme_yorumu)


def main() -> None:
    """Müşteri ayrılma tahmini akışını baştan sona çalıştırır."""
    df = pd.read_csv(VERI_DOSYASI)
    veri_ozetini_yazdir(df)

    X = df.drop(columns=["musteri_id", "churn"])
    y = df["churn"]

    X = oznitelik_uret(X)
    print("\n=== ÜRETİLEN ÖZNİTELİKLER ===")
    print("destek_talebi_var_mi, ucret_gelir_orani")

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    print("\n=== VERİ KÜMESİ BOYUTLARI ===")
    print(f"Train: {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test: {X_test.shape}")

    on_isleme = on_isleme_hatti_olustur(X_train)

    modeller = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=9,
            weights="distance",
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    model_hatlari = {
        model_adi: Pipeline(
            steps=[
                ("on_isleme", clone(on_isleme)),
                ("model", model),
            ]
        )
        for model_adi, model in modeller.items()
    }

    validation_sonuclari = []

    for model_adi, model_hatti in model_hatlari.items():
        model_hatti.fit(X_train, y_train)
        y_val_tahmin = model_hatti.predict(X_val)
        metrikler = metrikleri_hesapla(y_val, y_val_tahmin)

        validation_sonuclari.append(
            {
                "model": model_adi,
                **metrikler,
            }
        )

    validation_df = (
        pd.DataFrame(validation_sonuclari)
        .sort_values(by=["f1", "accuracy"], ascending=False)
        .reset_index(drop=True)
    )

    print("\n=== VALIDATION MODEL KARŞILAŞTIRMASI ===")
    print(validation_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    en_iyi_model_adi = validation_df.loc[0, "model"]
    en_iyi_validation_f1 = validation_df.loc[0, "f1"]

    X_final_train = pd.concat([X_train, X_val], axis=0)
    y_final_train = pd.concat([y_train, y_val], axis=0)

    final_model = clone(model_hatlari[en_iyi_model_adi])
    final_model.fit(X_final_train, y_final_train)
    y_test_tahmin = final_model.predict(X_test)

    test_metrikleri = metrikleri_hesapla(y_test, y_test_tahmin)
    test_confusion_matrix = confusion_matrix(y_test, y_test_tahmin)

    print("\n=== SEÇİLEN MODEL ===")
    print(en_iyi_model_adi)

    print("\n=== TEST CONFUSION MATRIX ===")
    confusion_df = pd.DataFrame(
        test_confusion_matrix,
        index=["Gerçek 0", "Gerçek 1"],
        columns=["Tahmin 0", "Tahmin 1"],
    )
    print(confusion_df)

    print("\n=== TEST METRİKLERİ ===")
    for metrik_adi, deger in test_metrikleri.items():
        print(f"{metrik_adi.capitalize():<10}: {deger:.4f}")

    sonuc_yorumunu_yazdir(
        en_iyi_model_adi,
        en_iyi_validation_f1,
        test_metrikleri,
    )


if __name__ == "__main__":
    main()
