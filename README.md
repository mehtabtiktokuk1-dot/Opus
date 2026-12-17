# OpenCode Opus Clipper Pro (v2 — Zero API Key Default)

GitHub Actions par chalne wala automated short-form video clipper jo **OpenCode AI (v2)** ko default **`auto-free`** mode me bina kisi API key ke install aur run karta hai.

## v2 Pro Upgrades
- **Smart Auto-Reframing (`auto_smart`)**: Smooth EMA face-tracking (zero jitter), 2-speaker podcast **split-screen** stacking, aur non-face videos (screen recordings/gameplay) ke liye **blur-background fit** fallback.
- **Opus Pro Captions (`opus_pro`)**: Montserrat / Anton bold font, pop-in zoom animation active word par, keyword color highlights (money/numbers neon green, urgency/alert coral-red, active word yellow), aur Urdu RTL ke liye `Noto Nastaliq Urdu`.
- **Auto Silence Trimming (`remove_silence`)**: Dead pauses automatically cut ho jate hain aur word-level caption timestamps exact sync me remap ho jate hain.
- **Top Hook Banner + Retention Progress Bar**: Opening 3.5 seconds me bold hook headline bar aur top edge par animated progress bar.
- **Strict JSON Retry**: Agar OpenCode free model pehli dafa plain text de to automatically retry karta hai.

## Setup (2 Steps)
1. Zip unzip kar ke sari files (including hidden `.github/workflows/clipper.yml`) apne GitHub repo me push karein.
2. **Actions → OpenCode Opus Clipper Pro → Run workflow** click kar ke video URL aur settings dalein (`opencode_model` default `auto-free` hai — koi API key secret lazmi nahi).

*(Optional)* Rate-limit ya custom model ke liye `OPENCODE_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` add kar sakte hain. YouTube bot check ke liye `YTDLP_COOKIES` secret optional hai.
