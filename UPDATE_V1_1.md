# Asset Factory V1.1 - stil, referans ve uzun prompt

## Mevcut projeye uygula

Sunucu terminalinde Ctrl+C ile once sunucuyu durdur. Guncelleme ZIP'ini
requirements-ai.txt dosyasinin bulundugu ana proje klasorune koy.

```powershell
Expand-Archive -Path .\asset_factory_v1_1_update.zip -DestinationPath .\_v1_1_update -Force
.\.venv\Scripts\python.exe .\_v1_1_update\APPLY_UPDATE.py --project .
```

Kurucu sadece degisen kaynak dosyalarini kopyalar. Eski dosyalari
`_code_backups/before_v1_1_.../` altina yedekler. Yerel kaynak degisikligi
bulursa varsayilan olarak durur; dosyalari payload/ ile karsilastir.
Mevcut `models/`, `.venv/`, SQLite kayitlari ve uretilmis assetler silinmez.
Bu guncelleme ek Python paketi gerektirmez; mevcut requirements-ai.txt kullanilir.

Yeniden baslat:

```powershell
.\.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload model
```

http://127.0.0.1:7860 adresinde Ctrl+F5 ile yenile.

## Uretim secenekleri

- `comic_bold_2d`: kalin koyu kontur, doygun renk, iki tonlu cel shading,
  okunabilir buyuk siluetler. Bu bir prompt profili; yeni egitilmis LoRA degil.
- `transparent_prop`: tek obje / duz zemin; arka plan ayirma ve kenar boslugu.
- `framed_icon`: cerceve ve renkli zemin korunur. Alpha testi uygulanmaz.
- `illustration`: tam kare illustrasyon; arka plan korunur. V1.1 ciktilari
  halen kare 768 veya 1024'tur, genis afis boyutu bu yamada yoktur.

Oyun ID'sini belirle, stil/tema/palet/referansi ayarla ve `Oyun stil profilini
kaydet` dugmesine bas. Profil diskte `data/art_profiles/<game_id>.json` icinde
kalir. `Bu oyunun profilini yukle` ile tekrar uygula. Otomatik gizli bir job
override yok; kuyruga gonderilen her isin spec'i ayarlarin bir anlik kopyasidir.
Color Sorting planlayicisi tema/paleti tasir ancak referanssiz seffaf prop isleri uretir.

## Referans modlari

### Stil referansi - IP-Adapter

Renk/hat/gorsel dili yonlendirmek icindir. Adaptoru sadece stil ile iliskili
UNet up-block katmaninda etkinlestirir. Nesne/kompozisyon sizintisini tamamen
onleme garantisi yoktur. Uretimden once bir defalik ek indirme gerekir:

```powershell
.\.venv\Scripts\python.exe -m asset_factory prepare-reference-model --accept-model-license
.\.venv\Scripts\python.exe -m asset_factory verify-reference-model
```

Yaklasik 3.4 GB: `ip-adapter-plus_sdxl_vit-h.safetensors` ve ViT-H goruntu
encoder'i. Ana SDXL modeli tekrar indirilmez. Hedef: `models/ip-adapter-sdxl/`.
Ozel `--model-dir` kullaniyorsan adaptoru SDXL klasorunun kardesi olan
`ip-adapter-sdxl/` altina indir; prepare komutunun `--reference-model-dir`
secenegini kullan. Hash/lisans/model karti kayitlari birlikte saklanir.

Baslangic denemesi: stil etkisi 0.65; 1024px; 30 adim; guidance 6.0; LoRA yok.
Bunlar test edilecek baslangic ayarlaridir, garantili optimum degerler degil.

### Taslak / kompozisyon - img2img

Ek model indirmeden mevcut SDXL kullanilir. Referanstaki sekil/kadraj baslangic
alinir. `img2img degisim miktari` dusukse referans daha cok korunur; yuksekse
sonuc daha fazla degisir. Bu mod stil-only transfer degildir.
`pad` oranlari korur ve bosluk ekler; `crop` merkezden kare keser.

Tek pipeline tutulur. Metin, stil ve img2img modlari arasinda geciste model
GPU'ya ikinci kez paralel yuklenmez; onceki pipeline kapatilir ve yerel diskten
yenisi kurulur. Bu mod gecislerinde bekleme yaratabilir.

### Yukleme ve kaynak kaydi

Arayuz: dosyayi sec, kaynak/lisans notunu gir, referans kullanma hakki onayini
isaretle ve `Referansi yerel kutuphaneye yukle` dugmesine bas. Sonra modu sec.
PNG/JPEG/WebP; tek kare; en fazla 8 MiB, 16 megapiksel, kenarlar 64-8192px.
EXIF yonu duzeltilir, metadatalar atilir, goruntu en fazla 2048px'e indirilerek
kanonik PNG saklanir. Orijinal ve saklanan dosya hash'leri kaydedilir.

Tum ikon tablosu veya tarayici ekran goruntusu yerine tek, temiz ve kullanim
hakki olan bir ornek sec. V1.1'de serbest kirpma editoru yok; gerekirse gorseli
onceden kirp. Referanslar egitim setine aktarilmaz ve model egitilmez.
Gonderdigin ornek ekran goruntuleri bu pakete/model datasetine eklenmedi.

## Uzun prompt

Obje promptu: 6000 karakter. Ek negatif prompt: 2500 karakter. Tema ve palet
ayri alanlardir; olusan tam metne eklenir. Yalnizca HTML limiti degistirilmedi:
SDXL'nin iki CLIP encoder'i de bagimsiz 75 icerik token'lik parcalarla calisir.
BOS/EOS ile her parca 77 konumludur. Penultimate hidden state'ler birlestirilir;
encoder-2 pooled ciktilari icerik uzunluguna gore agirlikli ortalanir.

Varsayilan limit 8 parca / encoder basina 600 icerik token'i. En fazla
16 parca / 1200 token secilebilir. Limit olumlu/olumsuz promptlar ve iki encoder
arasindaki en uzun diziye uygulanir. Otomatik stil metni de bu limite dahildir.
Karakter siniri ve token siniri ayni sey degildir. `Promptu / tokenlari kontrol et`
dugmesi GPU yuklemeden yerel tokenizer'larla gercek sayilari gosterir.
Limit asilinca acik hata verilir; metin sessizce kesilmez.

Bu, CLIP'nin dogal baglam uzunlugunu degistirmez. Parcalar birbirlerini encoder
icinde gormez. Cok uzun/celiskili promptlar kaliteyi dusurebilir ve VRAM/sureyi
artirabilir. A1111/Compel `(word:1.2)` agirliklandirmasi uygulanmaz; duz metin
kullan. Buradaki token'lar yerel modelin metin parcalaridir, ucretli API token'i degildir.

## Lisans ve degerlendirme

IP-Adapter model karti Apache-2.0, kaynak OpenCLIP-ViT-H karti MIT etiketi tasir.
Model kartlari ayrica arastirma amaci ve sinanmamis deployment hakkinda uyarilar
icerir. Etiketleri ticari urun/asset icin bir hak veya kalite garantisi sayma.
SDXL OpenRAIL++ kosullari devam eder. Referans haklari ve cikti benzerligi
icin insan kontrolu devam eder. `--accept-model-license` bu kosullari kaldirmaz.

Resmi kaynaklar:

- https://huggingface.co/docs/diffusers/v0.36.0/en/using-diffusers/ip_adapter
- https://huggingface.co/docs/diffusers/v0.36.0/en/using-diffusers/sdxl
- https://huggingface.co/docs/diffusers/v0.36.0/en/using-diffusers/weighted_prompts
- https://github.com/damian0815/compel/blob/main/doc/compel.md
- https://huggingface.co/h94/IP-Adapter
- https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K
- https://github.com/tencent-ailab/IP-Adapter/blob/main/LICENSE
- https://github.com/mlfoundations/open_clip/blob/main/LICENSE

## Test siniri

`TEST_REPORT_V1_1.md` dosyasini oku. Gercek SDXL/IP-Adapter GPU forward ve
RTX 3060 VRAM/kalite testi bu ortamda yapilmadi. Ilk denemede tek is gonder.
Bellek hatasinda yeniden kurulum yerine hata blogunu incele; prompt limitini
azaltmak veya `--offload sequential` kullanmak degerlendirilebilir.
