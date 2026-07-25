# Müşteri Ayrılma Tahmini

Bu proje, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Ara Ödevi için hazırlanmıştır. Amaç, müşterilerin hizmetten ayrılıp ayrılmayacağını (`churn`) tahmin eden sade, anlaşılır ve tekrar üretilebilir bir makine öğrenmesi akışı oluşturmaktır.

## Proje içeriği

- `musteri_ayrilma_tahmini.py`: Veri inceleme, ön işleme, öznitelik üretimi, model karşılaştırma ve test değerlendirmesini içeren tek Python dosyası
- `musteri_churn.csv`: 400 satırlık sentetik müşteri veri seti
- `requirements.txt`: Gerekli Python paketleri

## Veri seti

Veri seti gerçek kişilere ait değildir; eğitim amacıyla sabit bir rastgelelik tohumu kullanılarak sentetik olarak oluşturulmuştur.

| Sütun | Açıklama |
|---|---|
| `musteri_id` | Müşterinin benzersiz kimliği |
| `yas` | Müşterinin yaşı |
| `aylik_gelir` | Aylık gelir |
| `abonelik_suresi_ay` | Müşterinin kaç aydır abone olduğu |
| `destek_talebi_sayisi` | Son dönemdeki destek talebi sayısı |
| `aylik_ucret` | Hizmet için ödenen aylık ücret |
| `sehir` | Müşterinin yaşadığı şehir |
| `uyelik_tipi` | Temel, Standart veya Premium üyelik |
| `churn` | Hedef değişken: `0` kalır, `1` ayrılır |

Veri setindeki bazı `yas`, `aylik_gelir` ve `uyelik_tipi` değerleri, eksik veri işleme adımını göstermek amacıyla bilinçli olarak boş bırakılmıştır.

## Uygulanan makine öğrenmesi akışı

1. Veri setinin okunması ve temel inceleme
2. Hedef değişken dağılımının kontrolü
3. Eksik sayısal değerlerin medyanla, kategorik değerlerin en sık değerle doldurulması
4. Kategorik değişkenlere One-Hot Encoding uygulanması
5. Sayısal değişkenlerin StandardScaler ile ölçeklenmesi
6. `destek_talebi_var_mi` ve `ucret_gelir_orani` özniteliklerinin üretilmesi
7. Verinin stratify kullanılarak `%60 train`, `%20 validation`, `%20 test` şeklinde ayrılması
8. Logistic Regression, KNN ve bonus olarak Decision Tree modellerinin eğitilmesi
9. Validation F1-score değerine göre en iyi modelin seçilmesi
10. Seçilen modelin daha önce kullanılmamış test setinde değerlendirilmesi

Ön işleme adımları yalnızca ilgili eğitim verisi üzerinde öğrenildiği için veri sızıntısı önlenmiştir. Churn sınıfının veri setinin `%36` bölümünü oluşturması nedeniyle Logistic Regression ve Decision Tree modellerinde dengeli sınıf ağırlıkları kullanılmıştır. Model seçiminden sonra seçilen model train ve validation verilerinin birleşimiyle yeniden eğitilmiş, test seti yalnızca nihai değerlendirmede kullanılmıştır.

## Kurulum ve çalıştırma

Python 3.11 veya daha yeni bir sürüm önerilir.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python musteri_ayrilma_tahmini.py
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python musteri_ayrilma_tahmini.py
```

## Sonuç

Validation kümesinde elde edilen sonuçlar:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Decision Tree | 0.7125 | 0.5882 | 0.6897 | 0.6349 |
| Logistic Regression | 0.6875 | 0.5526 | 0.7241 | 0.6269 |
| KNN | 0.7000 | 0.6190 | 0.4483 | 0.5200 |

En yüksek validation F1-score değerini alan **Decision Tree** seçilmiştir. Seçilen model train ve validation kümelerinin birleşimiyle yeniden eğitildikten sonra test kümesinde şu sonuçları vermiştir:

- Accuracy: `0.6500`
- Precision: `0.5200`
- Recall: `0.4483`
- F1-score: `0.4815`

Test confusion matrix:

| | Tahmin 0 | Tahmin 1 |
|---|---:|---:|
| Gerçek 0 | 39 | 12 |
| Gerçek 1 | 16 | 13 |

Decision Tree, validation verisinde müşteri davranışlarındaki doğrusal olmayan eşikleri ve değişken etkileşimlerini diğer modellerden biraz daha iyi yakalamıştır. Test F1-score değerinin validation sonucundan düşük olması, sentetik veride de olsa modelin görülmemiş müşterilere genelleme performansının sınırlı kaldığını göstermektedir. Daha fazla veri, çapraz doğrulama ve kontrollü hiperparametre ayarlamasıyla sonuçlar geliştirilebilir.

## Teslim

Repository GitHub'a yüklendikten sonra bağlantı, aşağıdaki formatta e-posta ile gönderilmelidir:

- Alıcı: `info@turkiyeyapayzekaakademisi.com`
- Konu: `Makine Öğrenmesi Ara Ödev – Ad Soyad`
