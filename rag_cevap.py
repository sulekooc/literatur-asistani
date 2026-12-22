"""
rag_cevap.py  (Adım 5: RAG)

RAG = Retrieval-Augmented Generation (erişimle desteklenmiş metin üretimi).

Ne yapar?
    1. Retrieval: soruya en uygun 3 parçayı hibrit aramayla (BM25 + embedding, RRF) bulur.
    2. Augmentation: bu parçaları soruyla birlikte bir istem (prompt) içine koyar.
    3. Generation: küçük bir dil modeli (flan-t5-base) yalnızca bu parçalara
       dayanarak cevap yazar. Cevabın altında kaynak parçalar listelenir.

Model bilgisayarda çalışır: API anahtarı ya da ücret gerekmez.
İlk çalıştırmada model indirilir (yaklaşık 1 GB), sonra bilgisayarda kalır.

Çalıştırma (PowerShell):
    python rag_cevap.py "Can wearable data predict migraine attacks?"
"""

import json
import os
import sys

# Windows'taki zararsız Hugging Face uyarılarını gizler. Bu satır,
# transformers import edilmeden ÖNCE gelmeli; yoksa etkisi olmaz.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()  # transformers'ın bilgi/uyarı mesajlarını gizler

# Önceki adımların fonksiyonlarını yeniden kullanıyoruz.
from bm25_arama import BM25, PARCA_DOSYASI, tokenlara_ayir  # noqa: E402
from embedding_arama import MODEL_ADI as EMBEDDING_MODELI  # noqa: E402
from embedding_arama import SentenceTransformer, benzerlikleri_hesapla  # noqa: E402
from hibrit_arama import rrf_birlestir, siralamaya_cevir  # noqa: E402

# Cevabı yazacak model: Google'ın talimatlarla eğitilmiş küçük T5 modeli.
CEVAP_MODELI = "google/flan-t5-base"

KAYNAK_SAYISI = 3        # cevaba kaç parça verelim?
EN_FAZLA_YENI_TOKEN = 150  # cevap en fazla kaç token uzunluğunda olsun?
EN_AZ_YENI_TOKEN = 25      # küçük model "Yes" deyip durmasın diye en az bu kadar yazsın


def hibrit_ara(soru: str, parcalar: list[dict], embedding_modeli) -> list[int]:
    """Adım 4'teki hibrit aramayı yapar, en iyi parçaların sıra numaralarını döndürür."""
    belgeler = [tokenlara_ayir(p["baslik"] + " " + p["metin"]) for p in parcalar]
    bm25_sira = siralamaya_cevir(BM25(belgeler).puanla(tokenlara_ayir(soru)), sadece_pozitif=True)
    embedding_sira = siralamaya_cevir(benzerlikleri_hesapla(embedding_modeli, soru, parcalar))
    rrf = rrf_birlestir([bm25_sira, embedding_sira])
    return sorted(rrf, key=rrf.get, reverse=True)[:KAYNAK_SAYISI]


def istem_olustur(soru: str, kaynaklar: list[dict]) -> str:
    """Modele verilecek metni (prompt) hazırlar.

    Modele açıkça 'yalnızca bu bağlamı kullan' diyoruz. RAG'in amacı bu:
    model kendi ezberinden değil, bizim bulduğumuz makale parçalarından cevap verir.
    """
    baglam = "\n".join(f"[{i}] {k['metin']}" for i, k in enumerate(kaynaklar, start=1))
    return (
        "Answer the question using only the context below. "
        "Give a detailed answer in two sentences and mention the evidence from the context. "
        "If the context does not contain the answer, say \"I don't know\".\n\n"
        f"Context:\n{baglam}\n\n"
        f"Question: {soru}\n"
        "Detailed answer:"
    )


def cevap_uret(istem: str, tokenizer, model) -> str:
    """İstemi modele verir ve üretilen cevabı metin olarak döndürür."""
    # truncation=True: istem modelin sınırını (512 token) aşarsa sondan kesilir.
    girdi = tokenizer(istem, return_tensors="pt", truncation=True, max_length=512)
    cikti = model.generate(
        **girdi,
        max_new_tokens=EN_FAZLA_YENI_TOKEN,
        min_new_tokens=EN_AZ_YENI_TOKEN,   # en az bu kadar token üret
        num_beams=4,                        # 4 farklı cevap adayı dener, en iyisini seçer
        no_repeat_ngram_size=3,             # aynı 3 kelimelik grubu tekrar etmesin
    )
    return tokenizer.decode(cikti[0], skip_special_tokens=True).strip()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not PARCA_DOSYASI.exists():
        print("data/parcalar.json bulunamadı. Önce 'python bm25_arama.py' çalıştır.")
        return
    with open(PARCA_DOSYASI, encoding="utf-8") as f:
        parcalar = json.load(f)

    soru = " ".join(sys.argv[1:]) or input("Sorunu yaz (İngilizce): ")

    # 1) Retrieval
    print(f"Arama modeli yükleniyor: {EMBEDDING_MODELI}")
    embedding_modeli = SentenceTransformer(EMBEDDING_MODELI)
    kaynaklar = [parcalar[i] for i in hibrit_ara(soru, parcalar, embedding_modeli)]

    # 2) Augmentation
    istem = istem_olustur(soru, kaynaklar)

    # 3) Generation
    print(f"Cevap modeli yükleniyor: {CEVAP_MODELI} (ilk seferde indirilir, biraz sürebilir)")
    tokenizer = AutoTokenizer.from_pretrained(CEVAP_MODELI)
    model = AutoModelForSeq2SeqLM.from_pretrained(CEVAP_MODELI)
    cevap = cevap_uret(istem, tokenizer, model)

    print("=" * 70)
    print(f"Soru : {soru}")
    print(f"Cevap: {cevap}")
    print("-" * 70)
    print("Kaynaklar:")
    for i, k in enumerate(kaynaklar, start=1):
        print(f"  [{i}] {k['baslik']}  ({k['id']})")
    print("=" * 70)


if __name__ == "__main__":
    main()
