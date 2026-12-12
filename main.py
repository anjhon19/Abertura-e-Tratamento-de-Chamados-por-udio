import sqlite3
from datetime import datetime
import nltk
import numpy as np
import pyttsx3
import sounddevice as sd
import streamlit as st
from faster_whisper import WhisperModel
from nltk.tokenize import word_tokenize

SAMPLE_RATE = 16000


def init_nltk() -> None:
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def init_db(db_path: str = "chamados.db") -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chamados (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            criado_em TEXT NOT NULL,
            transcricao TEXT NOT NULL,
            categoria TEXT NOT NULL,
            solucao TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


@st.cache_resource
def load_whisper_model() -> WhisperModel:
    # Configuração leve para CPU comum
    return WhisperModel("base", device="cpu", compute_type="int8")


def speak_text(text: str) -> None:
    engine = pyttsx3.init()
    for voice in engine.getProperty("voices"):
        if "pt" in voice.id.lower() or "portuguese" in voice.name.lower():
            engine.setProperty("voice", voice.id)
            break
    engine.setProperty("rate", 175)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def init_recording_state() -> None:
    st.session_state.setdefault("is_recording", False)
    st.session_state.setdefault("audio_chunks", [])
    st.session_state.setdefault("stream", None)


def start_recording() -> None:
    if st.session_state.is_recording:
        return
    st.session_state.audio_chunks = []

    def audio_callback(indata: np.ndarray, frames: int, time_info: dict, status: sd.CallbackFlags) -> None:
        if status:
            pass
        st.session_state.audio_chunks.append(indata.copy())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
    )
    stream.start()
    st.session_state.stream = stream
    st.session_state.is_recording = True


def stop_recording() -> np.ndarray | None:
    stream = st.session_state.stream
    if stream is not None:
        stream.stop()
        stream.close()
        st.session_state.stream = None

    st.session_state.is_recording = False
    chunks = st.session_state.audio_chunks
    st.session_state.audio_chunks = []

    if not chunks:
        return None
    return np.squeeze(np.concatenate(chunks, axis=0))


def classify_and_solve(text: str) -> tuple[str, str]:
    tokens = {t.lower() for t in word_tokenize(text, language="portuguese") if t.isalnum()}

    rules = {
        "Erro no servidor": (
            {"servidor", "server", "500", "502", "503", "504", "instabilidade", "queda", "timeout", "servico", "serviço"},
            "Verifique o status do serviço/backend, reinicie o worker ou aplicação afetada e confira os logs de erro (5xx) e uso de CPU/memória.",
        ),
        "Erro na rede": (
            {"rede", "internet", "conexao", "conexão", "dns", "vpn", "firewall", "pacote", "latencia", "latência", "wifi", "wi-fi"},
            "Teste a conectividade (ping/DNS), valide VPN, proxy e regras de firewall e reinicie a interface de rede ou o roteador.",
        ),
        "Erro na requisição": (
            {"requisicao", "requisição", "request", "400", "401", "403", "404", "422", "json", "payload", "token", "endpoint", "parametro", "parâmetro"},
            "Revise o método HTTP, URL/endpoint, cabeçalhos (como token de autenticação) e o formato/campos do payload enviado.",
        ),
    }

    best_category = "Erro na requisição"
    best_score = 0
    best_solution = rules[best_category][1]

    for category, (keywords, solution) in rules.items():
        score = len(tokens.intersection(keywords))
        if score > best_score:
            best_score = score
            best_category = category
            best_solution = solution

    return best_category, best_solution


def save_ticket(conn: sqlite3.Connection, transcript: str, category: str, solution: str) -> int:
    cursor = conn.execute(
        "INSERT INTO chamados (criado_em, transcricao, categoria, solucao) VALUES (?, ?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), transcript, category, solution),
    )
    conn.commit()
    return int(cursor.lastrowid)


def main() -> None:
    st.set_page_config(page_title="Abertura de Chamados por Voz", layout="wide")
    st.title("Abertura e Tratamento de Chamados por Áudio")

    init_nltk()
    init_recording_state()
    conn = init_db()
    model = load_whisper_model()

    st.subheader("Falar Texto Digitado nos Alto-Falantes")
    tts_text = st.text_area(
        "Digite o texto para reproduzir por áudio",
        placeholder="Ex.: Chamado registrado. Verifique o serviço no servidor.",
    )
    if st.button("Reproduzir por Áudio"):
        if tts_text.strip():
            with st.spinner("Reproduzindo áudio nos alto-falantes..."):
                speak_text(tts_text.strip())
            st.success("Áudio reproduzido.")
        else:
            st.warning("Digite algum texto antes de reproduzir.")

    st.divider()
    st.subheader("Abrir Chamado via Microfone")

    col1, col2 = st.columns([1, 3])
    with col1:
        if not st.session_state.is_recording:
            if st.button("Iniciar Gravação", type="primary"):
                start_recording()
                st.rerun()
        else:
            if st.button("Parar e Processar", type="secondary"):
                with st.spinner("Finalizando gravação, transcrevendo e analisando com PLN..."):
                    audio_data = stop_recording()

                    if audio_data is None or audio_data.size == 0:
                        st.warning("Nenhum áudio foi capturado.")
                    else:
                        segments, _ = model.transcribe(audio_data, language="pt", beam_size=1)
                        transcript = " ".join(seg.text.strip() for seg in segments).strip()

                        if not transcript:
                            st.warning("Nenhuma fala foi detectada. Tente falar mais próximo ao microfone.")
                        else:
                            category, solution = classify_and_solve(transcript)
                            ticket_id = save_ticket(conn, transcript, category, solution)

                            st.success(f"Chamado #{ticket_id} registrado com sucesso.")
                            st.markdown(f"**Transcrição:** {transcript}")
                            st.markdown(f"**Categoria identificada:** {category}")
                            st.info(f"**Possível solução:** {solution}")

    with col2:
        if st.session_state.is_recording:
            st.error("Gravando áudio pelo microfone... Clique em **Parar e Processar** quando terminar.")
        else:
            st.caption("Clique em **Iniciar Gravação** para falar e em **Parar e Processar** para enviar.")

    st.divider()
    st.subheader("Histórico de Chamados (SQLite)")
    rows = conn.execute(
        "SELECT id, criado_em, categoria, transcricao, solucao FROM chamados ORDER BY id DESC"
    ).fetchall()

    if rows:
        st.dataframe(
            [
                {
                    "ID": r[0],
                    "Data/Hora": r[1],
                    "Categoria": r[2],
                    "Transcrição": r[3],
                    "Solução Sugerida": r[4],
                }
                for r in rows
            ],
            use_container_width=True,
        )
    else:
        st.caption("Nenhum chamado registrado ainda.")


if __name__ == "__main__":
    main()