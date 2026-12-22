# Migren ve Dijital Sağlık Literatür Asistanı

Ders projesi, konu 4.1: Hibrit Arama ve RAG Entegrasyonu.

Şu anki durum:

- **Adım 1** (`makale_oku.py`): PDF makalelerin başlığını (title) ve özetini (abstract) okur, `data/makaleler.json` dosyasına kaydeder.
- **Adım 2** (`bm25_arama.py`): özetleri parçalara (chunk) böler, `data/parcalar.json` dosyasına kaydeder ve bir soruya en uygun parçaları BM25 ile bulur.
- **Adım 3** (`embedding_arama.py`): parçaları ve soruyu bir embedding modeliyle vektöre çevirir, anlamca en yakın parçaları bulur.
- **Adım 4** (`hibrit_arama.py`): BM25 ve embedding sıralamalarını Reciprocal Rank Fusion (RRF) ile birleştirir.
- **Adım 5** (`rag_cevap.py`): hibrit aramayla bulunan parçaları bir dil modeline (flan-t5-base) verir ve kaynak gösteren bir cevap üretir (RAG).

PDF'ler telif nedeniyle depoda yok. `data/makaleler.json` depoda olduğu için Adım 2 PDF'siz de çalışır.

## Klasör yapısı

```
literatur-asistani/
├── makale_oku.py      # Adım 1: başlık ve özet okuma
├── bm25_arama.py      # Adım 2: parçalara bölme ve BM25 araması
├── embedding_arama.py # Adım 3: embedding (anlam) araması
├── hibrit_arama.py    # Adım 4: hibrit arama (BM25 + embedding, RRF)
├── rag_cevap.py       # Adım 5: RAG ile kaynaklı cevap
├── requirements.txt   # gereken Python kütüphaneleri
├── README.md          # bu dosya
└── data/
    ├── pdfs/          # makale PDF'leri buraya (program ilk çalışmada oluşturur)
    ├── makaleler.json # Adım 1'in çıktısı
    └── parcalar.json  # Adım 2'nin çıktısı
```

## Windows'ta çalıştırma (PowerShell)

Komutları proje klasörünün içinde çalıştır. PowerShell'i açıp klasöre geç:

```powershell
cd $HOME\Documents\literatur-asistani
```

**1. Python sürümünü kontrol et** (3.10 veya üstü olmalı):

```powershell
python --version
```

"Python bulunamadı" dersen python.org'dan Python'u kur. Kurulumun ilk ekranında **Add python.exe to PATH** kutusunu işaretle, sonra PowerShell'i kapatıp yeniden aç.

**2. Sanal ortam (virtual environment) oluştur:** projenin kütüphaneleri bilgisayarın geri kalanından ayrı durur.

```powershell
python -m venv .venv
```

**3. Sanal ortamı aç:**

```powershell
.\.venv\Scripts\Activate.ps1
```

Satırın başında `(.venv)` görürsen tamam. Bu komut "running scripts is disabled" hatası verirse 3. adımı atla ve aşağıdaki komutlarda `python` yerine `.\.venv\Scripts\python.exe` yaz.

**4. Kütüphaneyi kur:**

```powershell
python -m pip install -r requirements.txt
```

**5. Programı çalıştır:**

```powershell
python makale_oku.py
```

İlk çalıştırmada `data\pdfs` klasörünü oluşturur. Makale PDF'lerini bu klasöre kopyala ve 5. adımı tekrarla.

**6. BM25 aramasını çalıştır** (Adım 2):

```powershell
python bm25_arama.py "migraine forecasting with wearables"
```

**7. Embedding aramasını çalıştır** (Adım 3). İlk seferde model indirilir (yaklaşık 90 MB):

```powershell
python embedding_arama.py "predicting headache attacks with phone data"
```

**8. Hibrit aramayı çalıştır** (Adım 4):

```powershell
python hibrit_arama.py "predicting headache attacks with phone data"
```

**9. RAG ile cevap al** (Adım 5). İlk seferde cevap modeli indirilir (yaklaşık 1 GB):

```powershell
python rag_cevap.py "Can wearable data predict migraine attacks?"
```

## Kod ne yapıyor?

1. `data/pdfs` içindeki her PDF'i `pypdf` ile açar.
2. **Başlık:** önce PDF'in metadata'sındaki "Title" alanına bakar. Orada anlamlı bir başlık yoksa ilk sayfanın ilk uzun satırını alır.
3. **Özet:** ilk iki sayfanın metninde bir regex (düzenli ifade) ile "Abstract" kelimesini arar. Ondan sonra gelen metni "Keywords" ya da "Introduction" kelimesine kadar alır.
4. **Temizlik:** satır sonunda bölünmüş kelimeleri birleştirir ("tempera-ture" → "temperature"), fazla boşlukları siler. Bazı dergilerin kenar notlarını ("Received:", "Academic Editor:") özetin içinden çıkarır.
5. Her makaleyi ekrana yazar ve hepsini `data/makaleler.json` dosyasına kaydeder. Sonraki adımlar (BM25, embedding araması, RAG) bu dosyayı kullanacak.

## Adım 2: BM25 nasıl çalışıyor?

1. **Chunking:** her özet cümlelere bölünür, cümleler en fazla 60 kelimelik parçalarda birleştirilir. Cümleler ortadan bölünmez.
2. **Tokenization:** metin küçük harfe çevrilir, kelimelere ayrılır, "the", "of" gibi anlamsız kelimeler (stopwords) atılır.
3. **BM25 puanı:** sorudaki her kelime için bakılır:
   - kelime parçada kaç kez geçiyor (**TF**, term frequency),
   - kelime kaç parçada geçiyor, az geçen kelime daha değerli (**IDF**, inverse document frequency),
   - parça ortalamadan uzunsa puan biraz düşürülür (`b` ayarı).
4. En yüksek puanlı 3 parça gösterilir.

BM25 kelimeleri birebir eşleştirir. Örneğin "diaries" ile "diary" kelimelerini farklı sayar. Adım 3'teki embedding araması anlam benzerliğine baktığı için bu eksikliği kapatacak. İkisini birleştirmek de hibrit aramadır.

## Adım 3: Embedding araması nasıl çalışıyor?

1. **Embedding:** `all-MiniLM-L6-v2` modeli her metni 384 sayılık bir vektöre çevirir. Anlamca yakın metinlerin vektörleri de birbirine yakın olur.
2. **Cosine similarity:** soru vektörü ile her parça vektörü arasındaki açıya bakılır. 1'e yakın olması aynı anlam, 0'a yakın olması ilgisiz demektir.
3. En benzer 3 parça gösterilir.

Bu yöntem kelimeler farklı olsa da anlamı yakalar ("predict" ile "forecast" gibi). Buna karşılık, nadir geçen teknik bir terimi BM25 kadar keskin bulamayabilir. Hibrit arama iki yöntemin güçlü yanlarını birleştirir.

## Adım 4: Hibrit arama (RRF) nasıl çalışıyor?

BM25 puanı (ör. 3.25) ile cosine benzerliği (ör. 0.67) farklı ölçeklerde olduğu için doğrudan toplanamaz. Reciprocal Rank Fusion puanlara değil sıralara bakar:

```
RRF puanı = 1 / (60 + BM25 sırası) + 1 / (60 + embedding sırası)
```

İki listede de üst sıralarda olan parça en yüksek puanı alır. BM25'te hiç eşleşmeyen parça yalnızca embedding'den puan alır. `k = 60` değeri RRF'yi öneren çalışmadan (Cormack, Clarke ve Buettcher, 2009) gelir. Çıktıda her parçanın iki yöntemdeki sırası da gösterilir, böylece birleştirmenin etkisi görülebilir.

## Adım 5: RAG nasıl çalışıyor?

RAG (Retrieval-Augmented Generation) üç aşamadan oluşur:

1. **Retrieval:** soruya en uygun 3 parça hibrit aramayla (Adım 4) bulunur.
2. **Augmentation:** bu parçalar soruyla birlikte bir isteme (prompt) yerleştirilir. Modele "yalnızca bu bağlamı kullan, cevap yoksa bilmiyorum de" denir.
3. **Generation:** `google/flan-t5-base` modeli cevabı yazar. Cevabın altında kullanılan parçalar kaynak olarak listelenir.

Model bilgisayarda çalışır, API anahtarı ya da ücret gerekmez. Küçük bir model olduğu için cevaplar kısa ve basit olur. Projenin amacı, cevabın makalelerden alınan kaynaklara dayanmasını göstermek.

## Not

Makale PDF'leri telif hakkı taşıyabilir. Public GitHub deposuna PDF'leri değil, yalnızca kodu ve gerekirse başlık ile özet bilgisini koyacağız. Bunu `.gitignore` ile GitHub adımında ayarlayacağız.
