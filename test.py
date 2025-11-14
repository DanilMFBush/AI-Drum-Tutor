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
                return
        except Exception as e:
            print(f"❌ Chyba pri OCR spracovaní: {e}")
            return
    elif file_path.endswith((".mp3", ".wav", ".m4a")):
        text = transcribe_audio(file_path)
        if not text:
            print("⚠️ Audio súbor neobsahuje žiadny rozpoznateľný text.")
            return

    else:
        print("❌ Nepodporovaný typ súboru. Použi .pdf, .txt, .png, .jpg alebo .jpeg.")
        return

    chunks = chunk_text(text)
    doc_id_base = os.path.basename(file_path)

    for i, chunk in enumerate(chunks):
        chunk_id = f"{doc_id_base}_chunk_{i}"
        metadata = {"source": file_path, "chunk_index": i}
        collection.upsert(documents=[chunk], metadatas=[metadata], ids=[chunk_id])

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


def query_knowledge(collection, question=None, mode="explain", reasoning_mode="synthesis"):
    """
    Získa odpoveď alebo vytvorí kvíz na základe znalostnej bázy.
    reasoning_mode = "strict" alebo "synthesis"
    """
    query_text = question if question else "generuj otázky z obsahu"

    # --- Normalizácia otázky pre lepšie vyhľadávanie ---
    normalized_queries = [query_text]

    # Ak otázka začína na "čo je" alebo "čo znamená", pridaj synonymá
    q_lower = query_text.lower()
    if q_lower.startswith("čo je") or q_lower.startswith("co je"):
        term = q_lower.replace("čo je", "").replace("co je", "").strip(" ?")
        normalized_queries.append(f"definícia {term}")
        normalized_queries.append(f"význam {term}")
        normalized_queries.append(f"vysvetlenie {term}")
    elif "to je" in q_lower:
        term = q_lower.replace("to je", "").strip(" ?")
        normalized_queries.append(f"čo je {term}")

    # Spojíme ich do jedného textu pre vyhľadávanie
    query_text = " | ".join(normalized_queries)

    # --- Automatický preklad otázky do angličtiny pre lepšie vyhľadávanie ---
    translated_query = translate_to_en(query_text)
    print(f"🌐 Preložená otázka pre vyhľadávanie: {translated_query}")

    # --- Vyhľadanie relevantných častí v databáze ---
    results = collection.query(query_texts=[translated_query], n_results=5)

    if not results["documents"] or not results["documents"][0]:
        print("⚠️ Nenašli sa žiadne informácie k tejto téme.")
        print("Odpoveď: Neviem.")
        return

    # --- Zhromaždenie textu a kontrola kľúčových slov ---
    all_text = " ".join(results["documents"][0]).lower()
    key_terms = [w for w in query_text.lower().split() if len(w) > 3]  # ignoruj krátke slová
    found = any(term in all_text for term in key_terms)

    if not found:
        print("⚠️ Žiadne kľúčové slovo z otázky sa v textoch nenachádza.")
        print("Odpoveď: Neviem.")
        return

    # --- Zhromaždenie kontextu ---
    print("\n🔍 Najrelevantnejšie časti textu:")
    context_parts, used_sources = [], set()
    for i, (doc, meta, score) in enumerate(zip(results["documents"][0], results["metadatas"][0], results["distances"][0])):
        source = meta.get("source", "neznáme")
        used_sources.add(source)
        print(f" {i+1}. {source} (relevantnosť: {score:.4f})")
        context_parts.append(f"[{source}]\n{doc}")
    context = "\n\n".join(context_parts)

    # --- Nastavenie štýlu odpovede podľa reasoning_mode ---
    if reasoning_mode == "strict":
        reasoning_instruction = """
Odpovedaj iba ak je odpoveď výslovne napísaná v texte.
Ak ju nemožno priamo nájsť, napíš presne: "Neviem. Neopovedaj na temy ktore nesuvisia s dadatamy v kontexte ako napriklad recepty, navody, pocasie, matematicke alebo suctove vypocty a pod."
"""
    elif reasoning_mode == "synthesis":
        reasoning_instruction = """
Môžeš spájať informácie z viacerých viet alebo dokumentov a logicky odvodiť odpoveď.
Musíš však zostať verný textu – nič nepridávaj mimo toho, čo sa dá vyvodiť.
"""
    else:
        reasoning_instruction = ""

    # --- Príprava promptu pre model ---
    if mode == "explain":
        system_prompt = f"""
Si AI Tutor, ktorý odpovedá iba na základe nižšie uvedených textov.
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
Vytvor kvíz iba z textu uvedeného nižšie.
Generuj 3 otázky s výberom (A–D) a 2 otvorené otázky.
Ak text neobsahuje dostatok informácií, napíš presne "Neviem."
---
{context}
"""
    else:
        print("❌ Neznámy režim. Použi 'explain' alebo 'quiz'.")
        return

    # --- Zavolaj model ---
    def safe_ollama_chat(messages):
        """Bezpečné volanie Ollama — automaticky vyberie dostupný model."""
        try:
            return ollama.chat(model="mistral:7b", messages=messages)
        except Exception as e:
            if "not found" in str(e).lower():
                print("⚠️ Model 'mistral:7b' nebol nájdený, skúšam 'mistral'...")
                try:
                    return ollama.chat(model="mistral", messages=messages)
                except Exception as e2:
                    if "not found" in str(e2).lower():
                        print("⚠️ Model 'mistral' tiež chýba, prechádzam na 'llama2'...")
                        return ollama.chat(model="llama2", messages=messages)
                    else:
                        raise e2
            else:
                raise e

    response = safe_ollama_chat([
        {"role": "system",
         "content": "Si AI Tutor, ktorý odpovedá iba na základe textov. Ak informácia chýba, odpovedz 'Neviem.'"},
        {"role": "user", "content": system_prompt}
    ])
    answer = response["message"]["content"].strip()

    # --- Výpis odpovede ---
    print(f"\n🧠 Režim: {mode.upper()} ({reasoning_mode})")
    print(answer)

    # --- Logovanie ---
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("results.txt", "a", encoding="utf-8") as log:
        log.write(f"\n\n==== {timestamp} | Režim: {mode.upper()} ({reasoning_mode}) ====\n")
        if question:
            log.write(f"Otázka: {question}\n")
        log.write("Použité zdroje:\n")
        for src in used_sources:
            log.write(f" - {src}\n")
        log.write("\nOdpoveď:\n")
        log.write(answer)
        log.write("\n" + "=" * 60 + "\n")

    print("💾 Výsledok bol uložený do 'results.txt'.")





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

def chat_with_tutor(message, history, mode):
    """Chatová funkcia s históriou – Tutor reaguje plynulo ako ChatGPT."""
    if not message.strip():
        history.append(("⚠️", "Zadaj otázku, prosím."))
        return history

    if mode == "Výklad":
        query_knowledge(collection, question=message, mode="explain")
    elif mode == "Testovanie":
        query_knowledge(collection, question=message, mode="quiz")
    else:
        history.append(("❌", "Neznámy režim."))
        return history

    # Prečítanie poslednej odpovede
    try:
        with open("results.txt", "r", encoding="utf-8") as f:
            lines = f.readlines()
            for i in reversed(range(len(lines))):
                if lines[i].strip().startswith("Odpoveď:"):
                    answer = "".join(lines[i + 1:]).strip().split("=" * 60)[0]
                    break
            else:
                answer = "Neviem."
    except FileNotFoundError:
        answer = "⚠️ Nepodarilo sa načítať výsledok."

    history.append((message, answer))
    return history


def handle_file_upload(file):
    """Nahrá súbor do znalostnej databázy po pridaní používateľom."""
    if file is None:
        return "⚠️ Nahraj súbor prosím."
    file_path = file.name
    add_document_to_memory(collection, file_path)
    return f"✅ Súbor '{os.path.basename(file_path)}' bol pridaný do databázy!"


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

        with gr.Blocks(title="🎓 AI Tutor s históriou a spracovaním médií") as iface:
            gr.Markdown("## 🎓 AI Tutor – výklad / testovanie")
            gr.Markdown("AI Tutor odpovedá iba z dokumentov, ktoré nahráš. Vyber režim, nahraj súbory a začni sa pýtať otázky.")

            # --- Sekcia: Výklad / Testovanie ---
            with gr.Row():
                chat_mode = gr.Radio(["Výklad", "Testovanie"], label="Režim", value="Výklad")
                upload = gr.File(
                    label="📂 Nahraj súbor (.pdf, .txt, .png, .jpg)",
                    file_types=[".pdf", ".txt", ".png", ".jpg", ".jpeg"]
                )
                upload_output = gr.Textbox(label="🗂️ Stav nahrávania")

            upload.upload(handle_file_upload, upload, upload_output)

            chatbot = gr.Chatbot(label="💬 Rozhovor s AI Tutorom")
            msg = gr.Textbox(label="✏️ Napíš otázku")
            clear = gr.Button("🧹 Vyčisti konverzáciu")

            def respond(message, history):
                return chat_with_tutor(message, history, chat_mode.value)

            msg.submit(respond, [msg, chatbot], [chatbot])
            clear.click(lambda: None, None, chatbot, queue=False)

            # --- Oddelovač ---
            gr.Markdown("---")
            gr.Markdown("## 🥁 Spracovanie audio/video nahrávok")

            # --- Sekcia: Media spracovanie ---
            with gr.Row():
                media_file = gr.File(
                    label="🎧 Nahraj video alebo audio súbor",
                    file_types=[".mp3", ".wav", ".m4a", ".mp4", ".mov", ".mkv", ".avi"]
                )
                action = gr.Radio(
                    ["Extrahovať zvuk", "Oddeliť bicie", "Zlepšiť kvalitu zvuku"],
                    label="🔧 Vyber akciu",
                    value="Extrahovať zvuk"
                )

            process_button = gr.Button("🚀 Spusti spracovanie")
            process_output_text = gr.Textbox(label="📜 Stav operácie")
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

        iface.launch()




