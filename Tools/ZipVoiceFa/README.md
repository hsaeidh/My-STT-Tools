# راه‌اندازی پژوهشی ZipVoiceFa روی CPU

**وضعیت:** اجرای واقعی وزن فارسی روی Linux CPU موفق بوده، ولی نخستین صدای آزمایشی به دلیل تلفظ غیرطبیعی/غیرفارسی توسط بازبین فارسی‌زبان رد شد. ابزار برای پژوهش و ارزیابی است، نه مدل تجاری یا کیفیت تأییدشده. هیچ تغییری در Darya ایجاد نمی‌کند.

## نصب
پیش‌نیاز Python 3.12، اینترنت، دست‌کم ۴GB RAM آزاد و چند گیگابایت فضای دیسک. کد منبع upstream با نسخه ثابت و سه فایل آموزش فارسی از Kaggle v7 دریافت می‌شوند؛ SHA256 همه وزن‌ها و فایل‌های G2P و Vocos بررسی می‌شود. کل دیتاست ۱۴GB دانلود نمی‌شود.

ویندوز CMD:
```bat
cd Tools\ZipVoiceFa
setup.cmd
.venv\Scripts\python.exe bootstrap.py --verify-only
.venv\Scripts\python.exe infer_fa.py --text "سلام، من دستیار صوتی شرکت هستم." --prompt-wav reference.wav --prompt-text "متن دقیق صدای مرجع" --out outputs\result.wav
```

لینوکس:
```bash
cd Tools/ZipVoiceFa
bash setup.sh
.venv/bin/python bootstrap.py --verify-only
.venv/bin/python infer_fa.py --text "سلام، من دستیار صوتی شرکت هستم." --prompt-wav reference.wav --prompt-text "متن دقیق صدای مرجع" --out outputs/result.wav
```

فایل reference.wav باید گفتار مجاز با متن دقیق و حدود ۱ تا ۴ ثانیه باشد، ترجیحاً مرجع مصنوعی یا ضبط خودتان با رضایت. از این ابزار برای جعل هویت استفاده نکنید. خروجی مونو 24kHz PCM16 است. پارامترهای `--steps` (پیش‌فرض 16)، `--threads` (4)، `--speed` (1) و `--seed` (36) قابل تنظیم‌اند. امکان ورود واج دقیق با `--phones` و `--prompt-phones` نیز وجود دارد. G2P پایه مستقل از آزمایش اصلاح هم‌نویسهٔ R367 است؛ دقت هر کلمه تضمین نشده. برای مقایسه کنترل‌شده می‌توان واج‌های واقعی هر آزمایش را صریحاً وارد کرد.

## معماری و محدودیت
Checkpoint آموزش واقعی از `best-valid-loss.pt`، epoch 1، batch 1237، tokenizer=SimpleTokenizer و vocab=39 استخراج شده است؛ برخلاف توضیح قدیمی مخزن، مدل ورودی خط فارسی مستقیم یا eSpeak IPA ندارد. تبدیل G2P فارسی به الفبای ASCII لازم است. کدک خروجی log-Mel صدبانده 24kHz/hop256 و Vocos است، نه latent اختصاصی 52بعدی Darya/Dune؛ تعویض مستقیم DiT نیست.
بارگذاری فقط weights_only=True و بررسی SHA256. گزارش زمان شامل frontend و prompt، آکوستیک، vocoder و RTF کل است.
آزمون Linux با PyTorch CPU و ۴ thread انجام شده است؛ اجرای Windows هنوز مستقلاً آزموده نشده است.

## منابع و مجوز
- کد [FAIM-TTS/ZipVoiceFa](https://github.com/FAIM-TTS/ZipVoiceFa/tree/62dcb2cffa087a40c3b240bde38ca5b4229b591b): Apache-2.0.
- وزن فارسی [Kaggle newsinglespk نسخه 7](https://www.kaggle.com/datasets/mrdeepdoctor/newsinglespk): License = Unknown. پیش از هر استفاده، شرایط مالک و حقوق داده را بررسی کنید؛ وزن‌ها در این ریپازیتوری بازنشر نشده‌اند.
- G2P [Nimaone/pocket-tts-farsi-v2-onnx](https://huggingface.co/Nimaone/pocket-tts-farsi-v2-onnx/tree/c9ab49b418c551b003b8711fad9545f9518b9607) و [سورس](https://github.com/nimaone/persian_tts/tree/2dddd4d82acfcdb4ab86d059e24128b1f0933e77)، [Vocos](https://huggingface.co/charactr/vocos-mel-24khz/tree/0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21) جداگانه از مراجع اصلی دریافت می‌شوند.
- فایل‌های داده، مدل، صوت و محیط اجرا در .gitignore قرار دارند.

## وزن اختیاری Epoch 6
هر checkpoint مستقل است. اگر می‌خواهید آخرین epoch موجود را آزمایش کنید، نیازی به دانلود پنج وزن قبلی نیست؛ ابتدا bootstrap را با `--checkpoint epoch-6.pt` و سپس infer_fa را با همان آرگومان اجرا کنید. فایل Epoch 6 (981839832 bytes) از همان Kaggle v7 با SHA256 ثبت شده است. برتری شنیداری آن پیش از آزمون مشخص نیست.
