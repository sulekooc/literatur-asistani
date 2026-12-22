"""
hibrit_arama.py  (Adım 4)

Ne yapar?
    Aynı soruyu iki yöntemle arar ve sonuçları birleştirir:
      - BM25 (bm25_arama.py): kelimeler birebir eşleşiyor mu?
      - Embedding (embedding_arama.py): anlam olarak yakın mı?
    Birleştirme için Reciprocal Rank Fusion (RRF) kullanır.

Neden RRF?
    BM25 puanı (ör. 3.25) ile cosine benzerliği (ör. 0.67) farklı ölçeklerde,
    doğrudan toplanamaz. RRF puanlara değil SIRALARA bakar:

        RRF puanı = 1 / (k + BM25 sırası) + 1 / (k + embedding sırası)

    İki listede de üst sıralarda olan parça en yüksek puanı alır.
    k = 60, RRF'yi öneren makaledeki (Cormack ve ark., 2009) değerdir.

Çalıştırma (PowerShell):
    python hibrit_arama.py "predicting headache attacks with phone data"
"""

import json
import sys

# Önceki adımlarda yazdığımız fonksiyonları yeniden kullanıyoruz.
from bm25_arama import BM25, PARCA_DOSYASI, tokenlara_ayir
from embedding_arama import MODEL_ADI, SentenceTransformer, benzerlikleri_hesapla

RRF_K = 60
SONUC_SAYISI = 3


def siralamaya_cevir(puanlar, sadece_pozitif: bool = False) -> dict[int, int]:
    """Puan listesini {parça_no: sıra} sözlüğüne çevirir. En yüksek puan = sıra 1.

    sadece_pozitif=True ise puanı 0 olan parçalar listeye girmez.
    (BM25'te 0 puan, sorunun hiçbir kelimesinin parçada geçmediği anlamına gelir.)
    """
    numaralar = sorted(range(len(puanlar)), key=lambda i: puanlar[i], reverse=True)
    if sadece_pozitif:
        numaralar = [i for i in numaralar if puanlar[i] > 0]
    return {parca_no: sira for sira, parca_no in enumerate(numaralar, start=1)}


def rrf_birlestir(siralamalar: list[dict[int, int]], k: int = RRF_K) -> dict[int, float]:
    """Birden fazla sıralamayı Reciprocal Rank Fusion ile tek puana çevirir."""
    toplam = {}
    for siralama in siralamalar:
        for parca_no, sira in siralama.items():
            toplam[parca_no] = toplam.get(parca_no, 0.0) + 1 / (k + sira)
    return toplam


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not PARCA_DOSYASI.exists():
        print("data/parcalar.json bulunamadı. Önce 'python bm25_arama.py' çalıştır.")
        return
    with open(PARCA_DOSYASI, encoding="utf-8") as f:
        parcalar = json.load(f)

    soru = " ".join(sys.argv[1:]) or input("Sorunu yaz (İngilizce): ")

    # 1) BM25 sıralaması
    belgeler = [tokenlara_ayir(p["baslik"] + " " + p["metin"]) for p in parcalar]
    bm25_puanlari = BM25(belgeler).puanla(tokenlara_ayir(soru))
    bm25_sira = siralamaya_cevir(bm25_puanlari, sadece_pozitif=True)

    # 2) Embedding sıralaması
    print(f"Model yükleniyor: {MODEL_ADI}")
    model = SentenceTransformer(MODEL_ADI)
    benzerlikler = benzerlikleri_hesapla(model, soru, parcalar)
    embedding_sira = siralamaya_cevir(benzerlikler)

    # 3) RRF ile birleştir
    rrf_puanlari = rrf_birlestir([bm25_sira, embedding_sira])
    en_iyiler = sorted(rrf_puanlari, key=rrf_puanlari.get, reverse=True)[:SONUC_SAYISI]

    print("=" * 70)
    for sira, i in enumerate(en_iyiler, start=1):
        p = parcalar[i]
        bm25_yazi = bm25_sira.get(i, "-")   # "-" = BM25'te hiç eşleşme yok
        print(f"[{sira}] RRF: {rrf_puanlari[i]:.4f}   "
              f"(BM25 sırası: {bm25_yazi}, embedding sırası: {embedding_sira[i]})")
        print(f"    Parça : {p['id']}")
        print(f"    Makale: {p['baslik']}")
        print(f"    Metin : {p['metin']}")
        print("-" * 70)


if __name__ == "__main__":
    main()
