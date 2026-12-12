import sqlite3
from datetime import datetime
import nltk
import numpy as np
import sounddevice as sd
import streamlit as st
from faster_whisper import WhisperModel
from nltk.tokenize import word_tokenize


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
    # Configuração leve para execução em CPU comum
    return WhisperModel("base", device="cpu", compute_type="int8")


def record_audio(duration_sec: int, sample_rate: int = 16000) -> np.ndarray:
    audio = sd.rec(
        int(duration_sec * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return np.squeeze(audio)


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
    conn = init_db()
    model = load_whisper_model()

    duration = st.slider("Duração da gravação (segundos)", min_value=3, max_value=20, value=6)

    if st.button("Gravar pelo Microfone e Processar", type="primary"):
        with st.spinner("Gravando áudio pelo microfone..."):
            audio_data = record_audio(duration)

        with st.spinner("Transcrevendo áudio e analisando com PLN..."):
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