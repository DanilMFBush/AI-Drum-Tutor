import os
os.environ["OLLAMA_NO_CUDA"] = "1"   # vypni GPU použitie
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # pre istotu fallback
import subprocess
import shutil
import ollama
import chromadb
from PIL import Image
import pytesseract
import tempfile
import torch
import librosa
from demucs.apply import apply_model
import soundfile as sf
import noisereduce as nr


from PyPDF2 import PdfReader
from transformers import pipeline
from demucs import pretrained


# ---------- Pomocné funkcie ----------

def reset_database():
    """Úplne odstráni priečinok s lokálnou databázou."""
    shutil.rmtree("local_db", ignore_errors=True)
    print("🧹 Databáza bola úplne odstránená. Nové dáta sa vytvoria pri ďalšom spustení.")


def load_pdf_text(file_path):
    """Načíta text z PDF súboru."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text.strip()


def load_txt_text(file_path):
    """Načíta text z .txt súboru."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def chunk_text(text, max_length=800, overlap=100):
    """Rozdelí text na menšie časti (chunky) pre lepšie vyhľadávanie."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + max_length
        chunks.append(" ".join(words[start:end]))
        start += max_length - overlap
    return chunks


# ---------- Hlavné funkcie ----------

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def add_document_to_memory(collection, file_path):
    """Načíta PDF alebo TXT, rozdelí ho na chunky a uloží do ChromaDB."""
    if not os.path.exists(file_path):
        print(f"❌ Súbor {file_path} neexistuje.")
        return

    if file_path.endswith(".pdf"):
        text = load_pdf_text(file_path)
    elif file_path.endswith(".txt"):
        text = load_txt_text(file_path)
    elif file_path.lower().endswith((".png", ".jpg", ".jpeg")):
        print("🖼️ Spracovávam obrázok pomocou OCR...")
        try:
            img = Image.open(file_path)
            text = pytesseract.image_to_string(img, lang="eng+slk")  # slovenčina + angličtina
            if not text.strip():
                print("⚠️ OCR nenašlo žiadny text v obrázku.")
                # aj bez textu musíme uložiť obrázok do databázy!
                text = ""
        except Exception as e:
            print(f"❌ Chyba pri OCR spracovaní: {e}")
            return
    elif file_path.endswith((".mp3", ".wav", ".m4a")):
        text = transcribe_audio(file_path)
        if not text:
            print("⚠️ Audio súbor neobsahuje žiadny rozpoznateľný text.")
            text = "[AUDIO_NO_TEXT]"

    elif file_path.lower().endswith((".mp4", ".mov", ".mkv", ".avi")):
        print("🎥 Video súbor uložený do databázy.")
        text = "[VIDEO_FILE]"  # videá nemajú text → placeholder


    else:
        print(f"⚠️ Neznámy typ súboru: {file_path}")
        text = ""

    chunks = chunk_text(text)
    doc_id_base = os.path.basename(file_path)

    for i, chunk in enumerate(chunks):
        chunk_id = f"{doc_id_base}_chunk_{i}"

        ext = os.path.splitext(file_path)[1].lower()

        metadata = {
            "source": file_path,
            "chunk_index": i,

            # rozpoznanie typov súborov
            "file_type": ext,
            "is_image": ext in [".png", ".jpg", ".jpeg"],
            "is_audio": ext in [".mp3", ".wav", ".m4a"],
            "is_video": ext in [".mp4", ".mov", ".mkv", ".avi"],

            # pre obrázky nechávame pôvodný systém
            "image_path": file_path if ext in [".png", ".jpg", ".jpeg"] else None
        }

        collection.upsert(
            documents=[chunk],
            metadatas=[metadata],
            ids=[chunk_id]
        )

    print(f"✅ Súbor {file_path} bol pridaný do znalostnej databázy ({len(chunks)} častí).")



from datetime import datetime

# ---------- Automatický preklad SK -> EN ----------

# Inicializácia prekladača (model z HuggingFace, funguje lokálne)
translator = pipeline("translation", model="Helsinki-NLP/opus-mt-sk-en")

def translate_to_en(text):
    """Preloží slovenský text do angličtiny pre presnejšie vyhľadávanie."""
    try:
        result = translator(text, max_length=400)
        return result[0]["translation_text"]
    except Exception as e:
        print(f"⚠️ Chyba pri preklade otázky: {e}")
        return text


def find_related_images(results):
    """
    Vráti iba jeden NAJRELEVANTNEJŠÍ obrázok.
    Nie všetky obrázky.
    """
    best_img = None
    best_score = float("inf")

    # iterate results
    for metadatas, distances in zip(results["metadatas"], results["distances"]):
        for meta, score in zip(metadatas, distances):

            # musí to byť obrázok
            if not meta.get("is_image", False):
                continue

            img_path = meta.get("image_path")
            if not img_path or not os.path.exists(img_path):
                continue

            # vyber iba NAJLEPŠÍ obrázok (najnižšia vzdialenosť = najlepší match)
            if score < best_score:
                best_score = score
                best_img = img_path

    # výsledok musí byť list
    return [best_img] if best_img else []


def get_last_uploaded_media(collection, kind="audio"):
    data = collection.get()
    media = []

    for meta in data["metadatas"]:
        if kind == "audio" and meta.get("is_audio"):
            media.append(meta["source"])
        elif kind == "video" and meta.get("is_video"):
            media.append(meta["source"])

    if not media:
        return None

    return media[-1]  # posledný nahraný


def audio_action_from_message(message):

    msg = message.lower()

    if "extrahuj" in msg and "zvuk" in msg:
        return "extract"

    if ("oddeli" in msg or "oddelit" in msg) and "bicie" in msg:
        return "drums"

    if "zlepši" in msg or "zlepsit" in msg:
        return "enhance"

    if "prepis" in msg or "transkrib" in msg:
        return "transcribe"

    return None


def make_public_audio(path):
    import gradio as gr
    return gr.make_temp_url(path)







def query_knowledge(collection, question=None, mode="explain", reasoning_mode="synthesis"):
    # --- NORMALIZÁCIA REŽIMU ---
    # Gradio posiela "Výklad" alebo "Testovanie"
    # Interné režimy sú "explain" a "quiz"
    if mode == "Výklad":
        mode = "explain"
    elif mode == "Testovanie":
        mode = "quiz"

    # Neznámy režim → fallback na explain
    if mode not in ["explain", "quiz"]:
        print("❌ Neznámy režim, prepínam na 'explain'.")
        mode = "explain"

    query_text = question if question else "generuj otázky z obsahu"

    # --- Normalizácia otázky pre lepšie vyhľadávanie ---
    normalized_queries = [query_text]

    q_lower = query_text.lower()
    if q_lower.startswith("čo je") or q_lower.startswith("co je"):
        term = q_lower.replace("čo je", "").replace("co je", "").strip(" ?")
        normalized_queries.append(f"definícia {term}")
        normalized_queries.append(f"význam {term}")
        normalized_queries.append(f"vysvetlenie {term}")
    elif "to je" in q_lower:
        term = q_lower.replace("to je", "").strip(" ?")
        normalized_queries.append(f"čo je {term}")

    query_text = " | ".join(normalized_queries)

    translated_query = translate_to_en(query_text)
    print(f"🌐 Preložená otázka pre vyhľadávanie: {translated_query}")

    # --- Vyhľadanie relevantných častí v databáze ---
    results = collection.query(query_texts=[translated_query], n_results=5)

    if not results["documents"] or not results["documents"][0]:
        print("⚠️ Nenašli sa žiadne informácie.")
        return "Neviem.", []

    # --- Verifikácia podľa kľúčových slov ---
    all_text = " ".join(results["documents"][0]).lower()
    key_terms = [w for w in query_text.lower().split() if len(w) > 3]
    found = any(term in all_text for term in key_terms)

    if not found:
        print("⚠️ Žiadne kľúčové slovo z otázky sa nenachádza v textoch.")
        return "Neviem.", []

    # --- Zhromaždenie kontextu ---
    print("\n🔍 Najrelevantnejšie časti textu:")
    context_parts, used_sources = [], set()

    for i, (doc, meta, score) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
    ):
        source = meta.get("source", "neznáme")
        used_sources.add(source)
        print(f" {i+1}. {source} (relevantnosť: {score:.4f})")
        context_parts.append(f"[{source}]\n{doc}")

    context = "\n\n".join(context_parts)

    # --- Reasoning mode ---
    if reasoning_mode == "strict":
        reasoning_instruction = """
Answer only if the answer is explicitly written in the text.
If it cannot be found directly, reply exactly: "I don't know."
"""
    else:
        reasoning_instruction = """
You may combine information, but do NOT add anything outside the text.
"""

    # --- Príprava promptu ---
    if mode == "explain":
        system_prompt = f"""
Si AI Tutor, ktorý odpovedá iba na základe uvedených textov.
{reasoning_instruction}

Ak odpoveď nemožno vyvodiť z textu, napíš presne: "Neviem."
---
{context}
---
Otázka: {question}
Odpoveď:
"""
    elif mode == "quiz":
        system_prompt = f"""
Vytvor kvíz iba z nasledujúcich textov:
---
{context}
"""
    else:
        return "Neviem.", []

    # --- Zavolaj model ---
    def safe_ollama_chat(messages):
        try:
            return ollama.chat(model="mistral:7b", messages=messages)
        except:
            try:
                return ollama.chat(model="mistral", messages=messages)
            except:
                return ollama.chat(model="llama2", messages=messages)

    response = safe_ollama_chat([
        {"role": "system", "content": "Si AI Tutor. Odpovedaj iba z textu."},
        {"role": "user", "content": system_prompt}
    ])

    answer = response["message"]["content"].strip()

    print(f"\n🧠 Režim: {mode.upper()} ({reasoning_mode})")
    print(answer)

    # --- LOG ---
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("results.txt", "a", encoding="utf-8") as log:
        log.write(f"\n\n==== {timestamp} ====\n")
        log.write(f"Otázka: {question}\n")
        for src in used_sources:
            log.write(f"- {src}\n")
        log.write("\nOdpoveď:\n")
        log.write(answer + "\n")
        log.write("=" * 60 + "\n")

    print("💾 Výsledok uložený do 'results.txt'.")

    # --- OBRÁZKY ---
    images = find_related_images(results)
    # ——— FILTER NA OBRÁZKY ———

    question_lower = question.lower()

    # ak otázka sa nepýta na obrázok, tak obrázky nezobrazuj
    image_keywords = ["obrázok", "obrazok", "obraz", "foto", "fotka", "ukáž", "ukaž", "pozri"]

    if not any(k in question_lower for k in image_keywords):
        print("🛑 Otázka nie je o obrázku → obrázky skryté.")
        images = []  # ignorujeme obrázky

    return answer, images









def transcribe_audio(file_path):
    """
    Prevedie audio súbor na text pomocou whisper-cli.exe (lokálne, offline).
    """
    import subprocess

    whisper_path = r"C:\Users\Danil Bushuev\whisper\Release\whisper-cli.exe"  # <- cesta k whisper-cli
    model_path = r"C:\Users\Danil Bushuev\whisper\Release\ggml-base.bin"

    if not os.path.exists(file_path):
        print("❌ Audio súbor neexistuje.")
        return None

    if not os.path.exists(whisper_path):
        print("❌ Whisper CLI nebol nájdený. Skontroluj cestu.")
        return None

    print("🎧 Spracovávam audio súbor pomocou Whisper.cpp...")

    # výstupný textový súbor
    output_txt = "transcript.txt"

    cmd = [
        whisper_path,
        "-m", model_path,
        "-f", file_path,
        "-otxt"
    ]

    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if not os.path.exists(output_txt):
        print("⚠️ Nepodarilo sa vygenerovať prepis.")
        return None

    with open(output_txt, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        print("⚠️ Whisper.cpp nerozpoznal žiadny text.")
        return None

    print("✅ Prepis audia bol úspešne dokončený.")
    return text



def show_documents(collection):
    """Zobrazí všetky uložené dokumenty."""
    data = collection.get()
    print(f"🗂️ Počet uložených dokumentov: {len(data['ids'])}")
    for i, (doc_id, meta) in enumerate(zip(data["ids"], data["metadatas"])):
        print(f"{i + 1}. ID: {doc_id}, zdroj: {meta.get('source', 'neznáme')}")




def extract_audio(input_path):
    """Extrahuje audio z videa do WAV súboru."""
    if not os.path.exists(input_path):
        print("❌ Súbor neexistuje.")
        return None

    tmpdir = tempfile.mkdtemp()
    output_path = os.path.join(tmpdir, "extracted_audio.wav")

    print("🎧 Extrahujem zvuk pomocou FFmpeg...")
    cmd = ["ffmpeg", "-y", "-i", input_path, "-vn", "-ac", "2", "-ar", "44100", output_path]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if os.path.exists(output_path):
        print(f"✅ Zvuk bol extrahovaný: {output_path}")
        return output_path
    else:
        print("⚠️ Nepodarilo sa extrahovať audio.")
        return None


def separate_drums(audio_path):
    """Oddelí bicie pomocou Demucs."""
    if not os.path.exists(audio_path):
        print("❌ Audio súbor neexistuje.")
        return None

    print("🥁 Oddelujem bicie pomocou Demucs...")
    model = pretrained.get_model('htdemucs')
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    wav, sr = librosa.load(audio_path, sr=44100, mono=False)
    ref = torch.tensor(wav).unsqueeze(0).to(device)
    out = apply_model(model, ref, split=True, overlap=0.25, progress=False)
    drum_index = model.sources.index("drums")
    drums = out[0, drum_index].cpu().numpy()

    tmpdir = tempfile.mkdtemp()
    output_path = os.path.join(tmpdir, "isolated_drums.wav")
    sf.write(output_path, drums.T, sr)
    print(f"✅ Oddelené bicie boli uložené do: {output_path}")
    return output_path


def enhance_audio(audio_path):
    """Zníži šum a normalizuje hlasitosť."""
    if not os.path.exists(audio_path):
        print("❌ Audio súbor neexistuje.")
        return None

    print("✨ Zlepšujem kvalitu zvuku...")
    y, sr = librosa.load(audio_path, sr=None)
    reduced = nr.reduce_noise(y=y, sr=sr)
    normalized = reduced / max(abs(reduced)) * 0.95

    tmpdir = tempfile.mkdtemp()
    output_path = os.path.join(tmpdir, "enhanced_audio.wav")
    sf.write(output_path, normalized, sr)
    print(f"✅ Vylepšený zvuk uložený do: {output_path}")
    return output_path


# ---------- INTERAKTÍVNY REŽIM ----------

import gradio as gr

import shutil, uuid

def make_public_image(path):
    os.makedirs("static", exist_ok=True)
    new_path = os.path.join("static", f"{uuid.uuid4().hex}{os.path.splitext(path)[1]}")
    shutil.copy(path, new_path)
    return new_path




def chat_with_tutor(message, history, mode):
    if not message.strip():
        history.append(["⚠️", "Zadaj otázku prosím."])
        return history, None

    action = audio_action_from_message(message)

    if action:

        # ------- EXTRACT AUDIO -------
        if action == "extract":
            video = get_last_uploaded_media(collection, "video")
            if not video:
                history.append([message, "❌ Nenašiel som žiadne video v databáze."])
                return history, None

            audio_result = extract_audio(video)
            if audio_result:
                history.append([message, "🎧 Zvuk extrahovaný!"])
                return history, audio_result

        # ------- DRUMS -------
        if action == "drums":
            audio = get_last_uploaded_media(collection, "audio")
            if not audio:
                history.append([message, "❌ Nenašiel som žiadne audio."])
                return history, None

            drum_res = separate_drums(audio)
            history.append([message, "🥁 Oddelené bicie!"])
            return history, drum_res

        # ------- ENHANCE -------
        if action == "enhance":
            audio = get_last_uploaded_media(collection, "audio")
            if not audio:
                history.append([message, "❌ Nenašiel som žiadne audio."])
                return history, None

            enh = enhance_audio(audio)
            history.append([message, "✨ Vylepšený zvuk!"])
            return history, enh

        # ------- TRANSCRIBE -------
        if action == "transcribe":
            audio = get_last_uploaded_media(collection, "audio")
            if not audio:
                history.append([message, "❌ Nenašiel som žiadne audio."])
                return history, None

            text = transcribe_audio(audio)
            history.append([message, "📝 Prepis audia:\n" + text])
            return history, None

    # ------------- NORMAL TUTOR MODE -------------


    answer, images = query_knowledge(collection, question=message, mode=mode)
    # Odstránenie textových ciest
    import re
    answer = re.sub(r"[A-Z]:\\\\[^\\n\\r]+", "", answer).strip()

    # Najprv textová odpoveď
    history.append((message, answer))

    # pridaj obrázky jeden po druhom do chatbota
    for p in images:
        public_p = make_public_image(p)
        history.append((None, (public_p,)))


    for p in images:
        public_p = make_public_image(p)
        history.append([None, public_p])

    return history, None





def handle_file_upload(files):
    if not files:
        return "⚠️ Nahraj súbory prosím."

    responses = []
    for file in files:
        file_path = file.name
        add_document_to_memory(collection, file_path)
        responses.append(f"📄 {os.path.basename(file_path)}")

    return "✅ Pridané súbory:\n" + "\n".join(responses)



# ---------- SPÚŠŤACIA ČASŤ ----------
if __name__ == "__main__":
    print("📘 AI Tutor s ChromaDB, Ollama, OCR a Audio spracovaním\n")
    print("Vyber režim spustenia:")
    print("1️⃣  Konzolový režim (textové menu)")
    print("2️⃣  Chatový režim (web rozhranie Gradio)")
    mode_choice = input("👉 Tvoja voľba: ").strip()

    # Inicializácia databázy
    from chromadb.utils import embedding_functions
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    chroma_client = chromadb.PersistentClient(path="./local_db")
    collection = chroma_client.get_or_create_collection(
        name="knowledge_base",
        embedding_function=embedding_fn
    )

    if mode_choice == "1":
        print("🖥️ Spúšťam konzolový režim...")
        if input("Chceš vymazať starú databázu? (y/n): ").lower() == "y":
            reset_database()

        file_path = input("📂 Zadaj cestu k súboru (.pdf, .txt, .png, .jpg alebo .jpeg): ").strip()
        add_document_to_memory(collection, file_path)

        while True:
            print("\nVyber možnosť:")
            print("1️⃣  Polož otázku (explain mode)")
            print("2️⃣  Generuj kvíz (quiz mode)")
            print("3️⃣  Zobraz uložené dokumenty")
            print("4️⃣  Extrahuj zvuk z videa")
            print("5️⃣  Oddel bicie z audia")
            print("6️⃣  Zlepši kvalitu zvuku")
            print("7️⃣  Koniec")

            choice = input("👉 Tvoja voľba: ").strip()

            if choice == "1":
                question = input("✏️ Zadaj otázku: ")
                query_knowledge(collection, question, mode="explain")

            elif choice == "2":
                query_knowledge(collection, mode="quiz")

            elif choice == "3":
                show_documents(collection)

            elif choice == "4":
                file = input("🎬 Zadaj cestu k videu (MP4, MOV, MKV, AVI): ").strip()
                extract_audio(file)

            elif choice == "5":
                file = input("🎧 Zadaj cestu k audio súboru (WAV, MP3): ").strip()
                separate_drums(file)

            elif choice == "6":
                file = input("🎧 Zadaj cestu k audio súboru: ").strip()
                enhance_audio(file)

            elif choice == "7":
                print("👋 Ukončujem program.")
                break

            else:
                print("❌ Neplatná voľba, skús znova.")

    elif mode_choice == "2":
        print("🌐 Spúšťam chatové rozhranie (Gradio)...")

        import gradio as gr

        # Trošku "umelecký bordel" 😎
        custom_css = """
        body {
            background: radial-gradient(circle at top left, #2b2b52 0, #111 40%, #050509 100%);
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        .ai-wrapper {
            max-width: 1180px;
            margin: 0 auto;
            padding: 1.5rem 1rem 3rem 1rem;
        }

        .ai-header {
            margin-bottom: 1rem;
            padding: 1rem 1.5rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.06);
            box-shadow: 0 18px 40px rgba(0,0,0,0.5);
            backdrop-filter: blur(12px);
        }

        .ai-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #f4f4ff;
            letter-spacing: 0.03em;
        }

        .ai-subtitle {
            font-size: 0.9rem;
            color: #c5c5ff;
            opacity: 0.9;
        }

        .ai-pill {
            display: inline-block;
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            border: 1px solid rgba(255,255,255,0.26);
            color: #fefefe;
            background: linear-gradient(120deg, rgba(255,151,151,0.32), rgba(151,196,255,0.16));
            margin-bottom: 0.4rem;
        }

        .ai-card {
            border-radius: 18px;
            background: rgba(9,9,18,0.94);
            border: 1px solid rgba(255,255,255,0.06);
            box-shadow: 0 22px 50px rgba(0,0,0,0.65);
            padding: 1.2rem 1.4rem;
            position: relative;
            overflow: hidden;
        }

        .ai-card::before {
            content: "";
            position: absolute;
            inset: -40%;
            background:
              radial-gradient(circle at 0% 0%, rgba(255,255,255,0.09), transparent 55%),
              radial-gradient(circle at 100% 0%, rgba(255,0,128,0.12), transparent 55%),
              radial-gradient(circle at 0% 100%, rgba(0,255,200,0.08), transparent 60%);
            opacity: 0.45;
            mix-blend-mode: screen;
            pointer-events: none;
        }

        .ai-card-inner {
            position: relative;
            z-index: 2;
        }

        .ai-section-title {
            font-size: 1rem;
            font-weight: 600;
            color: #f7f7ff;
            margin-bottom: 0.4rem;
            display: flex;
            gap: 0.35rem;
            align-items: center;
        }

        .ai-section-title span {
            font-size: 1.1rem;
        }

        .ai-note {
            font-size: 0.8rem;
            color: #cfd0ff;
            opacity: 0.9;
            margin-bottom: 0.6rem;
        }

        .gradio-radio input[type="radio"] {
            cursor: pointer;
        }

        .gradio-radio label {
            cursor: pointer;
        }

        /* nech je chat vyšší */
        .gradio-chatbot {
            max-height: 520px;
        }
        """

        with gr.Blocks(title="🎓 AI Drum Tutor", css=custom_css, theme=gr.themes.Soft()) as iface:
            with gr.Column(elem_classes="ai-wrapper"):
                # ---------------- HEADER ----------------
                with gr.Column(elem_classes="ai-header"):
                    gr.Markdown(
                        """
    <div class="ai-pill">AI Drum Tutor · beta</div>
    <div class="ai-title">🎓 AI Tutor – výklad / testovanie & 🥁 Drum Lab</div>
    <div class="ai-subtitle">
    Tutor odpovedá <b>iba</b> z dokumentov, ktoré nahráš. 
    Na spodku nájdeš sekciu pre experimenty s bicími nahrávkami (extrakcia zvuku, oddelenie bicích, zlepšenie kvality).
    </div>
                        """,
                        elem_id="ai-header-md"
                    )

                # ---------------- TABS ----------------
                with gr.Tabs():
                    # ===== TAB 1 – Tutor =====
                    with gr.TabItem("📚 AI Tutor"):
                        with gr.Row():
                            # LEFT CARD – režim + upload
                            with gr.Column(scale=1, min_width=320, elem_classes="ai-card"):
                                with gr.Column(elem_classes="ai-card-inner"):
                                    gr.Markdown(
                                        '<div class="ai-section-title"><span>🧠</span>Režim & zdroje</div>'
                                        '<div class="ai-note">Vyber, či chceš vysvetľovanie alebo testovanie, a nahraj študijné materiály.</div>'
                                    )
                                    chat_mode = gr.Radio(
                                        ["Výklad", "Testovanie"],
                                        label="Režim",
                                        value="Výklad"
                                    )
                                    upload = gr.Files(
                                        label="📂 Nahraj súbor (.pdf, .txt, .png, .jpg)",
                                        file_types=[".pdf", ".txt", ".png", ".jpg", ".jpeg"],
                                    )
                                    upload_output = gr.Textbox(
                                        label="🗂️ Stav nahrávania",
                                        lines=3
                                    )
                            upload.upload(handle_file_upload, upload, upload_output)

                            # RIGHT CARD – chat
                            with gr.Column(scale=2, elem_classes="ai-card"):
                                with gr.Column(elem_classes="ai-card-inner"):
                                    gr.Markdown(
                                        '<div class="ai-section-title"><span>💬</span>Rozhovor s AI Tutorom</div>'
                                        '<div class="ai-note">Pýtaj sa na čokoľvek zo svojich materiálov. '
                                        'Ak odpoveď v súboroch nie je, Tutor musí napísať presne <b>"Neviem."</b></div>'
                                    )
                                    chatbot = gr.Chatbot(label="Chat")
                                    msg = gr.Textbox(label="✏️ Napíš otázku a stlač Enter")
                                    clear = gr.Button("🧹 Vyčisti konverzáciu")
                                    download_audio = gr.File(label="⬇️ Stiahnuť zvuk", interactive=False)

                        # upload handler
                        upload.upload(handle_file_upload, upload, upload_output)


                        # odpoveď tutora – všimni si, že chat_mode ide ako vstup
                        def respond(message, history, mode):
                            new_history, audio_file = chat_with_tutor(message, history, mode)
                            return new_history, audio_file


                        msg.submit(
                            respond,
                            [msg, chatbot, chat_mode],
                            [chatbot, download_audio]  # <-- veľmi dôležité!
                        )
                        clear.click(lambda: None, None, chatbot, queue=False)

                    # ===== TAB 2 – Drum Lab =====
                    with gr.TabItem("🥁 Drum Lab"):
                        with gr.Column(elem_classes="ai-card"):
                            with gr.Column(elem_classes="ai-card-inner"):
                                gr.Markdown(
                                    '<div class="ai-section-title"><span>🎛️</span>Spracovanie audio / video nahrávok</div>'
                                    '<div class="ai-note">Nahraj krátke video alebo audio s bicími. '
                                    'Môžeš extrahovať zvuk, oddeliť bicie alebo zlepšiť kvalitu nahrávky.</div>'
                                )

                                with gr.Row():
                                    media_file = gr.File(
                                        label="🎧 Nahraj audio / video",
                                        file_types=[".mp3", ".wav", ".m4a", ".mp4", ".mov", ".mkv", ".avi"]
                                    )
                                    action = gr.Radio(
                                        ["Extrahovať zvuk", "Oddeliť bicie", "Zlepšiť kvalitu zvuku"],
                                        label="🔧 Akcia",
                                        value="Extrahovať zvuk"
                                    )

                                process_button = gr.Button("🚀 Spusti spracovanie")
                                process_output_text = gr.Textbox(label="📜 Stav operácie", lines=3)
                                process_output_audio = gr.Audio(label="🎧 Výsledný zvuk", interactive=False)


                                def process_media(file, action):
                                    if file is None:
                                        return "⚠️ Nahraj súbor prosím.", None

                                    path = file.name
                                    if action == "Extrahovať zvuk":
                                        result = extract_audio(path)
                                    elif action == "Oddeliť bicie":
                                        result = separate_drums(path)
                                    elif action == "Zlepšiť kvalitu zvuku":
                                        result = enhance_audio(path)
                                    else:
                                        return "❌ Neznáma akcia.", None

                                    if result and os.path.exists(result):
                                        return f"✅ Hotovo! Výstup uložený v: {result}", result
                                    else:
                                        return "⚠️ Spracovanie zlyhalo.", None


                                process_button.click(
                                    process_media,
                                    inputs=[media_file, action],
                                    outputs=[process_output_text, process_output_audio]
                                )

            iface.launch(share=True)









