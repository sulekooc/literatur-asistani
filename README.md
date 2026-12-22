# Migren ve Dijital Sağlık Literatür Asistanı

**Ders:** Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği
**Konu:** 4.1 Hibrit Arama ve RAG Entegrasyonu
**Hazırlayan:** [Ad Soyad], [Öğrenci No]

Bu proje, migren ve dijital sağlık alanındaki bilimsel makaleler üzerinde çalışan bir literatür asistanıdır. Kullanıcı İngilizce bir soru sorar. Sistem önce **hibrit arama** (BM25 + embedding) ile en ilgili makale parçalarını bulur, sonra **RAG** ile bu parçalara dayanan ve kaynak gösteren bir cevap üretir.

Örnek:

```
Soru : How accurate was the machine learning model for forecasting headache?
Cevap: The top performing model, based on random forest classification, achieved an area
       under the receiver operating characteristics curve of 0.62 in a hold-out partition
       of the dataset.
Kaynaklar:
  [1] Forecasting migraine with machine learning based on mobile phone diary and wearable data
  ...
```

---

## Hızlı başlangıç

Gereksinimler: **Python 3.10 veya üstü**, internet bağlantısı (ilk çalıştırmada modeller indirilir) ve yaklaşık **3 GB** boş disk alanı.

```bash
git clone https://github.com/sulekooc/literatur-asistani.git
cd literatur-asistani
python -m venv .venv
```

Sanal ortamı açın:

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

PowerShell "running scripts is disabled" hatası verirse önce `Set-ExecutionPolicy -Scope Process Bypass` çalıştırın. Bu ayar yalnızca açık olan pencere için geçerlidir.

Kütüphaneleri kurun ve asistanı çalıştırın:

```bash
pip install -r requirements.txt
python rag_cevap.py "Can wearable data predict migraine attacks?"
```

İlk çalıştırmada iki model indirilir: `all-MiniLM-L6-v2` (yaklaşık 90 MB) ve `flan-t5-base` (yaklaşık 1 GB). Sonraki çalıştırmalar hızlıdır. API anahtarı ya da ücretli bir hizmet gerekmez, tüm modeller bilgisayarda çalışır.

> Makale PDF'leri telif hakkı nedeniyle depoda yoktur. PDF'lerden çıkarılan başlık ve özetler `data/makaleler.json` dosyasında bulunduğu için Adım 2–5 doğrudan çalışır. Adım 1'i denemek için kendi PDF'lerinizi `data/pdfs/` klasörüne koyabilirsiniz.

---

## Sistem mimarisi

```
 PDF makaleler
      │  makale_oku.py        (Adım 1: başlık + özet çıkarma)
      ▼
 data/makaleler.json
      │  bm25_arama.py        (Adım 2: cümle tabanlı chunking)
      ▼
 data/parcalar.json ──────────────┐
      │                           │
      ▼                           ▼
 BM25 (kelime eşleşmesi)    Embedding (anlam benzerliği)
 bm25_arama.py              embedding_arama.py
      │                           │
      └────────────┬──────────────┘
                   ▼
        RRF ile birleştirme   (Adım 4: hibrit_arama.py)
                   │  en iyi 3 parça
                   ▼
        flan-t5-base ile cevap üretimi   (Adım 5: rag_cevap.py)
                   ▼
           Cevap + kaynak listesi
```

Her adım ayrı bir dosyada ve tek başına da çalıştırılabilir:

| Adım | Dosya | Ne yapar | Komut örneği |
|---|---|---|---|
| 1 | `makale_oku.py` | PDF'lerden başlık ve özet çıkarır | `python makale_oku.py` |
| 2 | `bm25_arama.py` | Özetleri parçalara böler, BM25 ile arar | `python bm25_arama.py "migraine forecasting with wearables"` |
| 3 | `embedding_arama.py` | Anlam benzerliğiyle arar | `python embedding_arama.py "predicting headache attacks with phone data"` |
| 4 | `hibrit_arama.py` | BM25 ve embedding sıralamalarını RRF ile birleştirir | `python hibrit_arama.py "predicting headache attacks with phone data"` |
| 5 | `rag_cevap.py` | Hibrit aramayla bulunan parçalardan kaynaklı cevap üretir | `python rag_cevap.py "Can wearable data predict migraine attacks?"` |

---

## Yöntemler

### 1. Metin çıkarma ve chunking
`pypdf` ile her PDF'in ilk iki sayfası okunur. Başlık PDF metadata'sından, özet "Abstract" ile "Keywords" arasındaki metinden alınır. Satır sonu tireleri ve PDF'ten kaynaklanan harf aralığı hataları ("T o" → "To") temizlenir. Özetler cümlelere bölünür ve en fazla 60 kelimelik parçalarda (chunk) birleştirilir. Cümleler ortadan bölünmez.

### 2. BM25 (sözcüksel arama)
BM25, harici bir kütüphane kullanılmadan `bm25_arama.py` içinde yazılmıştır. Bir parçanın puanı, sorudaki her kelime için şu toplamdır:

```
IDF(t) · f(t) · (k1 + 1) / ( f(t) + k1 · (1 − b + b · |d| / avgdl) )
```

Burada `f(t)` kelimenin parçada geçme sayısı, `|d|` parça uzunluğu, `avgdl` ortalama parça uzunluğudur. Parametreler: `k1 = 1.5`, `b = 0.75`. İngilizce stopword'ler çıkarılır.

### 3. Embedding araması (anlamsal arama)
`sentence-transformers/all-MiniLM-L6-v2` modeli her parçayı ve soruyu 384 boyutlu bir vektöre çevirir. Vektörler normalize edildiği için benzerlik, nokta çarpımı ile hesaplanan **cosine similarity**'dir.

### 4. Hibrit arama: Reciprocal Rank Fusion
İki yöntemin puanları farklı ölçeklerde olduğu için puanlar değil sıralar birleştirilir:

```
RRF(d) = 1 / (k + rank_BM25(d)) + 1 / (k + rank_embedding(d)),   k = 60
```

BM25'te hiç eşleşmeyen parça yalnızca embedding'den puan alır. `k = 60` değeri Cormack, Clarke ve Buettcher (2009) çalışmasından alınmıştır.

### 5. RAG (Retrieval-Augmented Generation)
1. **Retrieval:** hibrit arama ile en ilgili 3 parça bulunur.
2. **Augmentation:** parçalar, "yalnızca bu bağlamı kullan, cevap yoksa bilmiyorum de" talimatıyla birlikte isteme (prompt) eklenir.
3. **Generation:** `google/flan-t5-base` cevabı üretir (beam search, 4 aday; en az 25, en fazla 150 token). Cevabın altında kullanılan parçalar kaynak olarak listelenir.

---

## Örnek sonuçlar

**BM25 ve embedding farkı.** "predicting headache attacks with phone data" sorusunda "forecast" kelimesi geçmez. BM25 bu kelimeyi eşleştiremez, embedding araması ise Stubberud ve ark. (2023) makalesini 0.678 benzerlikle ilk sıraya koyar.

**Hibrit arama.** Aynı soruda hibrit sıralama:

| Sıra | Parça | BM25 sırası | Embedding sırası |
|---|---|---|---|
| 1 | Stubberud 2023, parça 1 | 1 | 1 |
| 2 | Stubberud 2023, parça 4 | 2 | 5 |
| 3 | Stubberud 2023, parça 3 | 3 | 6 |

Embedding tek başına ikinci sıraya başka bir makaleyi koymuştu. Bu parça BM25'te alt sıralarda kaldığı için RRF sonrası geriye düştü. İki yöntemin birlikte desteklediği parçalar öne çıktı.

**RAG.** "Can wearable data predict migraine attacks?" sorusuna sistem, makaledeki kanıta dayanan bir cevap verdi: random forest modelinin AUC değeri 0.62.

---

## Veri

Koleksiyonda şu üç makalenin başlık ve özetleri bulunur (14 parça):

1. Stubberud A. ve ark. (2023). *Forecasting migraine with machine learning based on mobile phone diary and wearable data.* Cephalalgia. https://doi.org/10.1177/03331024231169244
2. van Casteren D. S. ve ark. (2021). *E-diary use in clinical headache practice: A prospective observational study.*
3. Vandenbussche N. ve ark. (2025). *Tracking Migraine Symptoms: A Longitudinal Comparison of Smartphone-Based Headache Diaries and Clinical Interviews.* Neurology International.

---

## Sınırlılıklar

- Koleksiyon küçüktür (3 makale) ve yalnızca özetleri kapsar. Tam metin kullanılmaz.
- Sorular İngilizce olmalıdır, çünkü makaleler ve modeller İngilizcedir.
- BM25'te kök bulma (stemming) yoktur. "forecasting" ve "forecast" farklı kelime sayılır.
- `flan-t5-base` küçük bir modeldir. Cevaplar kısadır ve çoğunlukla kaynak metinden cümleler alır.
- PDF'ten metin çıkarma kurallara (regex) dayanır. Farklı dergi düzenlerinde başlık ya da özet eksik çıkabilir.

---

## Klasör yapısı

```
literatur-asistani/
├── makale_oku.py        # Adım 1: PDF'ten başlık ve özet
├── bm25_arama.py        # Adım 2: chunking ve BM25
├── embedding_arama.py   # Adım 3: embedding araması
├── hibrit_arama.py      # Adım 4: RRF ile hibrit arama
├── rag_cevap.py         # Adım 5: RAG cevabı
├── requirements.txt     # Python kütüphaneleri
└── data/
    ├── makaleler.json   # başlık ve özetler (Adım 1 çıktısı)
    └── parcalar.json    # parçalar (Adım 2 çıktısı)
```

## Kullanılan kütüphaneler

- `pypdf`: PDF'ten metin çıkarma
- `sentence-transformers`: embedding modeli (`torch` ve `transformers` ile birlikte kurulur)
- `transformers`: `flan-t5-base` cevap modeli
