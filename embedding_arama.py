"""
embedding_arama.py  (Adım 3)

Ne yapar?
    1. data/parcalar.json dosyasını okur (Adım 2'nin çıktısı).
    2. Her parçayı ve soruyu bir embedding modeliyle sayı vektörüne çevirir.
    3. Soruya anlamca en yakın parçaları cosine similarity ile bulur.

BM25'ten farkı:
    BM25 kelimeleri birebir eşleştirir ("forecasting" ile "forecast" farklıdır).
    Embedding araması anlama bakar: "predict headache" sorusu, içinde
    "forecast migraine" geçen parçayı da bulabilir.

Çalıştırma (PowerShell):
    python embedding_arama.py "predicting headache attacks with phone data"

İlk çalıştırmada model internetten indirilir (yaklaşık 90 MB), sonra bilgisayarda kalır.
"""

import json
import os
import sys
from pathlib import Path

# Hugging Face'in Windows'taki "symlink" uyarısını gizler (zararsız bir uyarı).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402  (vektör hesapları için)
from sentence_transformers import SentenceTransformer  # noqa: E402

PROJE_KLASORU = Path(__file__).parent
PARCA_DOSYASI = PROJE_KLASORU / "data" / "parcalar.json"

# Küçük, hızlı ve yaygın kullanılan İngilizce embedding modeli.
# Her metni 384 sayılık bir vektöre çevirir.
MODEL_ADI = "sentence-transformers/all-MiniLM-L6-v2"

SONUC_SAYISI = 3


def parca_metinleri(parcalar: list[dict]) -> list[str]:
    """Her parçanın başlığını ve metnini tek bir metinde birleştirir."""
    return [f"{p['baslik']}. {p['metin']}" for p in parcalar]


def benzerlikleri_hesapla(model, soru: str, parcalar: list[dict]) -> np.ndarray:
    """Sorunun her parçaya ne kadar benzediğini döndürür (-1 ile 1 arası).

    normalize_embeddings=True ile her vektörün uzunluğu 1 olur.
    O zaman iki vektörün nokta çarpımı (dot product) doğrudan
    cosine similarity'ye eşit olur: 1 = aynı anlam, 0 = ilgisiz.
    """
    parca_vektorleri = model.encode(parca_metinleri(parcalar), normalize_embeddings=True)
    soru_vektoru = model.encode([soru], normalize_embeddings=True)[0]
    return parca_vektorleri @ soru_vektoru   # @ = matris çarpımı


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not PARCA_DOSYASI.exists():
        print("data/parcalar.json bulunamadı. Önce 'python bm25_arama.py' çalıştır.")
        return

    with open(PARCA_DOSYASI, encoding="utf-8") as f:
        parcalar = json.load(f)

    print(f"Model yükleniyor: {MODEL_ADI} (ilk seferde indirilir, biraz sürebilir)")
    model = SentenceTransformer(MODEL_ADI)

    soru = " ".join(sys.argv[1:]) or input("Sorunu yaz (İngilizce): ")
    benzerlikler = benzerlikleri_hesapla(model, soru, parcalar)

    # np.argsort küçükten büyüğe sıralar; [::-1] ile ters çevirip en benzerleri alırız.
    en_iyiler = np.argsort(benzerlikler)[::-1][:SONUC_SAYISI]

    print("=" * 70)
    for sira, i in enumerate(en_iyiler, start=1):
        p = parcalar[i]
        print(f"[{sira}] Benzerlik: {benzerlikler[i]:.3f}   Parça: {p['id']}")
        print(f"    Makale: {p['baslik']}")
        print(f"    Metin : {p['metin']}")
        print("-" * 70)


if __name__ == "__main__":
    main()
