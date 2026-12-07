# V1.3 - gercek yerel stil egitimi

Once [TRAINING_V1_3.md](TRAINING_V1_3.md) dosyasini okuyun. Bu kaynak guncellemesinde egitilmis LoRA veya egitim gorseli yoktur. GPU egitiminden once uretim sunucusunu durdurun.

Asagidaki metin V1.2 uretim ozelliklerinin onceki kilavuzudur; V1.3 egitim islevlerinin guncel kilavuzu yukaridaki dosyadadir.

---

# V1.2 update

Mobile Casual Prop, combined style + canvas and native short-prompt routing: [UPDATE_V1_2.md](UPDATE_V1_2.md).
Current test scope: [TEST_REPORT_V1_2.md](TEST_REPORT_V1_2.md).

# V1.1 update

For style references, long prompts and output kinds, see [UPDATE_V1_1.md](UPDATE_V1_1.md).
The instructions below document the original V1 baseline.

# Local Asset Factory V1

RTX 3060 12 GB hedefli, yerel SDXL prop/icon uretim hatti.
Ucretli AI API, OpenAI entegrasyonu, LLM veya otomatik yayinlama yoktur.
Model indirme ve Python kurulumu internete ihtiyac duyar; uretim asamasi yerel dosyalardan calisir.

## Bu pakette ne var?

- SDXL Base 1.0 yerel inference; fp16, safetensors, CPU offload.
- SQLite kalici kuyruk, bir data dizini icin tek worker, kesinti sonrasi kurtarma.
- En fazla 2 toplam deneme; kalici model/yapilandirma hatasi tekrar denenmez.
- HTML/CSS/JavaScript dashboard; CDN, Node kurulumu veya frontend build gerekmez.
- Basit Color Sorting asset plani: jelly master, bowl, gift, lock.
- Duz arka plan ayirma, teknik QA, 64/128/256/512 RGBA PNG.
- Ayni oyunun son 1000 uygun adayi arasinda dHash + renk benzerligi kontrolu.
- Insan onayi, kontrol listesi, olay kaydi, sadece onayli asset icin ZIP export.
- Onayli tek renkli objeden programatik renk varyanti.
- Var olan bir SDXL LoRA'sini kaynak/lisans/dataset manifestiyle kaydetme ve yukleme.
- Model dosya hash'leri, immutable model revision, seed, prompt ve runtime metadata.

**LoRA egitimi, karakter animasyonu, ControlNet, learned segmentation, OCR/marka tanima,
market verisi toplama, sprite atlas ve store'a yayinlama bu V1'e dahil degildir.**

## 1. Windows / PowerShell: kurulum

Python 3.11 64-bit kurulu olmalidir. ZIP'i ac, `asset_factory_v1` klasorunde PowerShell ac.
Bu komutlar sanal ortami aktive etmez; PowerShell execution policy degisikligi gerekmez.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
.\.venv\Scripts\python.exe -m asset_factory doctor
```

`cuda_available: true` ve NVIDIA ekran karti bilgisi gorunmelidir.
NVIDIA surucusu CUDA wheel'i ile uyumlu olmalidir. Doctor false donduruyorsa model indirmeye gecmeden GPU kurulumunu duzelt.
Kurulumdan sonra tum cozulmus paket surumlerini ayrica saklamak icin:

```powershell
.\.venv\Scripts\python.exe -m pip freeze > environment.lock.txt
```

`requirements-*.txt` dogrudan bagimliliklari sabitler; tum transitif bagimliliklar icin
platformlar arasi, hash'li bir lockfile degildir. CUDA/Windows kurulumu bu ortamda test edilmedi.

## 2. Modeli bir kez indir

Model agirliklari bu ZIP'te bulunmaz. Indirmeden once SDXL model lisansini oku.
`--accept-model-license` senin acik kabul beyanindir; komut lisansi atlamaz veya degistirmez.
Lisansin resmi adresi `SOURCES.md` icindedir.

```powershell
.\.venv\Scripts\python.exe -m asset_factory prepare-model --accept-model-license
```

Bu komut yalnizca resmi SDXL Base deposundaki gerekli fp16/safetensors dosyalarini,
tokenizer/config dosyalarini ve lisans/model kartini indirir. `main` once tek bir commit'e
cozulur. Dosyalar SHA-256 ile kaydedilir. Ucretli inference servisi kullanilmaz.
Mevcut gecerli modelin ustune sessizce yeni surum kurulmaz.

```powershell
.\.venv\Scripts\python.exe -m asset_factory verify-model
```

Modeli elle tasirsan `serve`, `verify-model` ve `register-lora` komutlarina
ayni `--model-dir` degerini ver. Cache ve model dizinlerini Git'e koyma.

## 3. Gercek SDXL uretimini baslat

```powershell
.\.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload model
```

Tarayicida ac:

```text
http://127.0.0.1:7860
```

Ilk isi gonderince model hash'leri dogrulanir ve pipeline yuklenir. Sonraki islerde
pipeline bellekte yeniden kullanilir. CPU offload VRAM/RAM hiz takasidir;
12 GB'da tum ayarlarin kesin sigacagi veya belirli bir hiz garantisi verilmez.

Daha dusuk VRAM kullanimi icin once servisi durdur, sonra:

```powershell
.\.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload sequential
```

Dashboard'da 768 cozunurlugu de denenebilir. Bu ayarlarin kalite/hiz etkisini kendi GPU'nda olc.
Ayni GPU'da baska model veya LoRA egitimi calistirma. V1 kilidi sadece ayni data dizinindeki
ikinci factory worker'ini engeller; baska programlarin GPU kullanmasini engellemez.

## 4. Ilk asset

Formdaki ornek:

```json
{
  "game_id": "candy_factory",
  "asset_id": "jelly_master",
  "subject": "one red opaque jelly candy cube",
  "style": "casual_2d",
  "seed": 12345,
  "resolution": 1024,
  "steps": 25,
  "guidance": 6.0,
  "background": "white"
}
```

`Kuyruga ekle` dugmesine bas. Alternatif olarak, servis acikken ikinci terminalden:

```powershell
.\.venv\Scripts\python.exe -m asset_factory submit --file examples/first_asset.json
```

Uretilen isi sec. Ham gorsel ve seffaf ciktinin kenarlarini incele.
QA gecerse insan onayi bekler. Kontrol eden adini yazip iki kontrolu de tamamladiktan
sonra onayla. Onaylanan assetin ZIP paketi indirilebilir. Otomatik store yayinlama yoktur.

`Color Sorting: 4 temel obje planla` LLM kullanmadan dort is olusturur.
Jelly master onaylandiktan sonra secili isin altindaki renk varyanti araci acilir.
Recolor, objenin tamamini luminance korunarak boyar; cok renkli karakterler icin uygun degildir.

## 5. Model indirmeden kuyruk testi (acik DEMO modu)

Bu yol SDXL CALISTIRMAZ. Yalnizca geometrik bir test gorseli ureterek kuyrugu,
PNG dosyalarini ve API'yi denetler. Demo assetleri production onayi alamaz ve export edilemez.
SDXL hata verirse sistem otomatik olarak demo moduna gecmez.

Temiz bir ortamda sadece bu test modu icin:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe -m asset_factory serve --backend demo --data-dir data_demo
```

Gercek uretim ve demo icin farkli data dizinleri kullan. Hazir `.cmd` dosyalari da bu ayrimi yapar.

## Linux / WSL2

Ayni Python kaynak kodu kullanilir. Python 3.11 ve venv destegi kurulu olduktan sonra:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r requirements-ai.txt
.venv/bin/python -m asset_factory doctor
.venv/bin/python -m asset_factory prepare-model --accept-model-license
.venv/bin/python -m asset_factory serve --backend sdxl --offload model
```

WSL2'de GPU'nun o ortama aktarilmis olmasi gerekir. Doctor sonucu bunu kontrol etmek icindir.
Buradaki test ortami Linux CPU'dur; WSL2 veya RTX 3060 uzerinde olcum yapilmadi.

## Dosyalar

```text
asset_factory/
  __main__.py          Komut satiri ve baslatma
  api.py               Yerel API, guvenlik basliklari, onay ve export
  backends.py          Gercek SDXL / acik demo ayirimi
  worker.py            Isleri sirayla isleme
  store.py             SQLite kuyrugu ve durum gecisleri
  imaging.py           Arka plan ayirma, QA, resize ve renk varyanti
  model_registry.py    Model ve LoRA kaynak/lisans/hash yonetimi
  schema.py            JSON sozlesmesi, prompt ve kuralli asset planner
  locking.py           Windows / POSIX worker dosya kilidi
  common.py            Hash, atomik JSON, guvenli dosya yollari
  config.py            Ayarlar
  static/              Tamamen yerel arayuz
examples/              Ilk asset ve dataset manifest sablonu
tests/                 CPU testleri
```

Veriler:

```text
data/
  factory.sqlite3
  jobs/<job_uuid>/attempt_1/
    raw.png
    rgba.png
    master.png
    64.png
    128.png
    256.png
    512.png
    manifest.json
    licenses/
models/sdxl-base-1.0/
  factory-model.json
  LICENSE.md
  ...model dosyalari...
```

Ham/maskeleme sonrasi gorsel orijinal cozunurlugundedir. `master.png` ve export varyantlari
512 tabanli, ortalanmis ve padding uygulanmis RGBA gorsellerdir. PNG alpha duzdur (straight).
Manifest, kirpma kutusunu ve merkez pivotu kaydeder. Unity/Godot ozel importer kodu yoktur.

Bir is tekrar denendiginde onceki denemenin klasoru silinmez. Ret edilen dosyalar da otomatik
silinmez. Disk kullanimini izle. Servisi durdurup data dizininin tamamini yedekle;
canli SQLite WAL dosyasini tek basina kopyalayarak yedek alma.

## LoRA kaydetme (egitim DEGIL)

Servisi durdur. Elinde zaten egitilmis, SDXL uyumlu bir `.safetensors` LoRA olmali.
Ayrica model/LoRA dagitim haklarini ve gercek dataset kaynaklarini belgele.
Ornek dataset JSON'u bilerek gecersiz placeholder ve `rights_to_train: false` icerir.
Bu degerleri belgeye dayanmadan true'ya cevirme.

```powershell
.\.venv\Scripts\python.exe -m asset_factory register-lora --id casual_props_v1 --file D:/my_lora/weights.safetensors --license-file D:/my_lora/LICENSE.txt --dataset-manifest D:/my_lora/dataset.json --license-label "My LoRA license plus SDXL base obligations" --rights-confirmed
```

Servisi yeniden baslatinca kayitli LoRA formdaki listede gorunur.
Bir isin uzerine en fazla bir LoRA uygulanir; rastgele coklu adapter birlestirme yoktur.
Base-model hash'i eslesmeyen veya dosyasi degismis LoRA yuklenmez.
Kendi verinle egitmis olmak taban modelin kosullarini kaldirmaz.

## API baglantisi

Merkezi factory UI, `GET /api/session` yanitindaki session token'i alir.
Yazma isteklerinde `X-Factory-Token` basligini ve JSON body gonderir.
Session token servis tekrar acildiginda degisir.

```text
GET  /api/health
GET  /api/config
GET  /api/session
GET  /api/jobs?limit=100&offset=0
POST /api/jobs
POST /api/plans/color-sorting
GET  /api/jobs/{id}
POST /api/jobs/{id}/cancel
POST /api/jobs/{id}/review
GET  /api/jobs/{id}/image/raw
GET  /api/jobs/{id}/image/512
GET  /api/jobs/{id}/export
GET  /openapi.json
```

JSON semasi `schema.py` icindedir. Onay icin `decision`, `reviewer`,
`technical_checked`, `rights_checked`, `notes` alanlari kullanilir.
`rights_checked` kullanicinin beyanidir; hukuki dogrulama veya kimlik dogrulama degildir.
V1 yalnizca tek kullanicili localhost icindir. Internete veya yerel aga acma;
uzak erisim icin kimlik dogrulama, yetkilendirme ve deployment guvenligi ayrica gerekir.

## QA sinirlari

Arka plan ayirma **border-connected color keying** kullanir; segmentasyon AI modeli yoktur.
Sac, cam, yumusak golge, dokulu zemin ve arka planla ayni renkli obje guvenilir kapsam disidir.
Kapali ic beyaz detaylari korur; dis arka plana bagli olmayan delikleri kacirabilir.
Uygun olmayan cikti onaylanmadan once yeniden uretilmeli veya baska bir isleme hattinda duzeltilmelidir.

DHash kontrolu benzerlik tahminidir, tum arsive veya rakip oyunlara karsi tarama degildir.
Prompt yasakli ad listesi ornektir, kapsamli bir marka/sanatci veritabani degildir.
Keskinlik metrigi kaydedilir ancak flat art'i yanlis elememek icin tek basina red nedeni degildir.
QA_FAILED otomatik tekrar uretilmez: ham gorseli incele, ayar/seed degistir, yeni is olustur.
Insan onayi hukuki garanti degildir. Uretime uygunluk flag'i sadece workflow kapisidir.

## Test

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Testler SDXL agirligi indirmez ve gercek GPU inference yapmaz.
Onay/export testinde kullanilan uygunluk isaretli geometrik fixture sadece test kodundadir.
SDXL call-contract testi sahte pipeline ile argumanlari denetler; gorsel kalite testi degildir.
Gercek ortamdaki test kapsami ve eksikler `TEST_REPORT.md` icindedir.
