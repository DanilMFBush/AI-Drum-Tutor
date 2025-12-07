🎓 AI Tutor s ChromaDB, Ollama, OCR a Audio spracovaním
Tento projekt kombinuje AI chatového tutora (na učenie z nahraných dokumentov) s modulom na spracovanie audio a video súborov (napr. extrakcia, izolácia bicích alebo zlepšenie kvality zvuku).

Vďaka integrácii Ollama, ChromaDB, Tesseract OCR, Whisper.cpp a Demucs dokáže tento systém:

učiť sa z PDF, TXT a obrázkov,
odpovedať len na základe dokumentov (bez halucinácií),
vytvárať kvízy,
analyzovať audio/video a spracovať zvukové stopy.
🚀 Funkcie
🧠 1. AI Tutor
Učí sa z dokumentov (.pdf, .txt, .png, .jpg)
Odpovedá iba na základe nahraných dát
Vie vysvetľovať alebo testovať (2 režimy)
Využíva Ollama + Mistral lokálny LLM model
Podporuje OCR extrakciu textu z obrázkov
🎧 2. Audio / Video spracovanie
Extrahuje zvuk z videa (.mp4, .mkv, .mov, .avi)
Oddelí bicie z nahrávky pomocou Demucs
Zlepší kvalitu zvuku pomocou NoiseReduce
(Voliteľne) vie transkribovať zvuk do textu pomocou Whisper.cpp
💬 3. Chatové rozhranie
Postavené na Gradio (web UI)
Chat s históriou
Režimy prepínania: Výklad / Testovanie
Nahrávanie a spracovanie súborov priamo v prehliadači
🖥️ 4. Konzolový režim
Alternatíva pre prácu bez webového rozhrania
Menu so všetkými funkciami (chat, spracovanie, databáza)
⚙️ Inštalácia
1️⃣ Požiadavky
Python 3.10+
Nainštalovaný Ollama
→ Model Mistral (automaticky sa stiahne pri prvom spustení)
FFmpeg (pre extrakciu zvuku)
Tesseract OCR
Whisper.cpp (ak chceš používať audio transkripciu)
CUDA (voliteľné, ak chceš akceleráciu Demucs na GPU)
2️⃣ Inštalácia závislostí
pip install -r requirements.txt
