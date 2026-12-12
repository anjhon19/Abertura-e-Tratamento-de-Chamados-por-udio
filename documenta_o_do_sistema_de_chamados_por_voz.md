# Sistema de Abertura e Tratamento de Chamados por Voz

## 1. Visão Geral do Projeto
Aplicação web local desenvolvida em **Python** e **Streamlit** para automatizar o registro, a triagem e o atendimento inicial de chamados de suporte técnico por meio de comandos de voz e síntese de fala.

O sistema captura a solicitação do cliente pelo microfone, transcreve o áudio localmente utilizando o modelo **Faster-Whisper** (otimizado para execução em CPU), classifica o problema por meio de **Processamento de Linguagem Natural (NLTK)**, armazena o registro em um banco de dados **SQLite** e oferece resposta sonora pelos alto-falantes da máquina.

---

## 2. Arquitetura e Stack Tecnológica

| Componente | Tecnologia | Função no Sistema |
| :--- | :--- | :--- |
| **Interface Web** | `Streamlit` | Painel interativo para gravação, visualização de resultados, síntese de voz e consulta de histórico. |
| **Captura de Áudio** | `sounddevice` & `numpy` | Gravação de áudio mono (`16 kHz`, `float32`) diretamente do microfone local. |
| **Transcrição (STT)** | `faster-whisper` (`av<19`) | Conversão de fala em texto utilizando o modelo `base` quantizado em `int8` para baixo consumo de CPU. |
| **PLN / Classificação** | `NLTK` | Tokenização em português e correspondência por palavras-chave para triagem do problema. |
| **Síntese de Voz (TTS)** | `pyttsx3` | Leitura em voz alta de textos digitados diretamente nos alto-falantes do computador (offline). |
| **Banco de Dados** | `sqlite3` | Persistência local dos chamados (`chamados.db`) com data/hora, transcrição, categoria e solução. |

---

## 3. Fluxo de Funcionamento

1. **Entrada de Áudio:** O usuário define o tempo de gravação (3 a 20 segundos) e aciona a captura pelo microfone.
2. **Transcrição Local:** O array de áudio capturado é processado pelo `WhisperModel("base", device="cpu", compute_type="int8")`, gerando o texto em português.
3. **Classificação via PLN:** O texto é tokenizado com `word_tokenize(..., language="portuguese")` e comparado com dicionários de palavras-chave para classificar o chamado em uma das 3 categorias:
   * **Erro no servidor:** Falhas de backend, timeouts e códigos HTTP `5xx` (`500`, `502`, `503`, `504`).
   * **Erro na rede:** Problemas de conectividade, DNS, VPN, firewall, proxy ou latência.
   * **Erro na requisição:** Falhas de cliente, payload JSON inválido, autenticação ou códigos HTTP `4xx` (`400`, `401`, `403`, `404`, `422`).
4. **Persistência e Resposta:** O chamado é salvo no arquivo `chamados.db`, exibido na interface com a solução recomendada e pode ser acompanhado na tabela de histórico.
5. **Retorno Sonoro (TTS):** Na seção de reprodução de áudio, qualquer texto digitado é convertido em fala offline pelo motor nativo do sistema operacional.

---

## 4. Estrutura de Arquivos

```text
projeto-chamados-voz/
├── app.py               # Código principal da aplicação Streamlit
├── requirements.txt     # Dependências do projeto
├── chamados.db          # Banco de dados SQLite (gerado automaticamente na 1ª execução)
└── README.md            # Documentação técnica do sistema
```

---

## 5. Instalação e Execução Local

### Pré-requisitos
* **Python 3.9 a 3.11** instalado.
* Microfone e alto-falantes ativos no computador local.
* Em sistemas **Linux**, certifique-se de ter as bibliotecas de áudio do sistema instaladas (`portaudio19-dev` e `espeak` ou `libespeak1`).

### Passo a Passo

1. **Crie e ative um ambiente virtual (recomendado):**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

2. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Execute a aplicação:**
   ```bash
   streamlit run app.py
   ```

4. **Acesse no navegador:**
   O Streamlit abrirá automaticamente em `http://localhost:8501`.

---

## 6. Estrutura do Banco de Dados (`chamados.db`)

A tabela `chamados` é criada automaticamente na inicialização do sistema:

| Coluna | Tipo | Descrição |
| :--- | :--- | :--- |
| `id` | `INTEGER` | Chave primária autoincrementada do chamado. |
| `criado_em` | `TEXT` | Data e hora do registro (`YYYY-MM-DD HH:MM:SS`). |
| `transcricao` | `TEXT` | Texto completo transcrito a partir do áudio do cliente. |
| `categoria` | `TEXT` | Classificação atribuída (`Erro no servidor`, `Erro na rede` ou `Erro na requisição`). |
| `solucao` | `TEXT` | Orientação técnica sugerida automaticamente para o problema. |

---

## 7. Otimizações para Ambiente CPU-Only
* **Quantização `int8`:** Reduz significativamente o uso de memória RAM e acelera a inferência do Whisper em processadores comuns sem GPU dedicada.
* **`beam_size=1`:** Prioriza velocidade de resposta na decodificação da fala.
* **Cache de Modelo (`@st.cache_resource`):** Evita recarregar os pesos do modelo na memória a cada interação na interface do Streamlit.