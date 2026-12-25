# 專案開發規格書：`Video_Craftsman`

## 1. 專案目標與架構原則

建立一個輕量級、本機執行的影音輔助工具 Web UI（使用 **Streamlit**），針對徒手整復課程影片（單檔 2～10 分鐘，20Mbps 原片）提供三大獨立功能模組：

1. **FFmpeg 簡易轉檔介面**：產生低碼率代理檔（Proxy）與單聲道音訊（WAV）。
2. **地端 Whisper STT 與字幕校對**：產生毫秒級逐字稿與 `.srt`，預留 Ollama（`Qwen` / `Gemma 4`）校對介面。
3. **Gemini API 影音辨識剪輯輔助**：分析手部動作與口吃區間，輸出 Adobe Premiere Pro 可讀取的 Final Cut Pro XML（含彩色 Marker 標籤）。

**環境與約束條件：**

* **作業系統 / 硬體**：Windows，已安裝 `ffmpeg` 執行檔（需支援 `C:\ffmpeg\bin` 或系統 `PATH`）。
* **安全與版控**：API Key 透過 `.env` 管理（使用 `python-dotenv`）；影片素材、快取與輸出檔皆須列入 `.gitignore`。
* **設計原則**：低耦合、高內聚。三個模組皆可透過 CLI 獨立測試執行，UI 層（`app.py`）只負責參數收集、任務調度、A/B 結果檢視與匯出。

---

## 2. 專案目錄結構

```text
Video_Craftsman/
├── .env.example              # 環境變數範本 (GEMINI_API_KEY, OLLAMA_BASE_URL)
├── .gitignore                # 忽略 .env, workspace/, *.mp4, *.wav, *.xml, *.srt
├── requirements.txt          # Python 依賴套件 (輕量化，不含模型權重)
├── app.py                    # 共用 Streamlit UI 入口 (三大分頁/側邊欄導覽)
├── core/
│   ├── __init__.py
│   ├── config.py             # 讀取 .env、路徑管理、預設參數與專有名詞字典
│   ├── ffmpeg_tools.py       # 模組 1：FFmpeg 轉檔 / 壓縮代理檔 / 抽音訊
│   ├── whisper_engine.py     # 模組 2：faster-whisper 轉錄 + LLM 校正 + SRT 生成
│   ├── gemini_analyzer.py    # 模組 3：Gemini File API 上傳、Agentic/Static 分析、JSON 解析
│   └── xml_exporter.py       # 將 JSON 剪輯決策轉換為 Premiere Pro FCP XML (含 Markers)
└── workspace/                # 執行期暫存目錄 (自動建立，不進 Git)
    ├── proxies/              # 480p/720p 代理影片
    ├── audio/                # 16kHz 單聲道 WAV
    └── outputs/              # 最終輸出的 .json, .srt, .xml

```

---

## 3. `requirements.txt` 建議內容

```text
streamlit>=1.38.0
google-genai>=1.0.0
python-dotenv>=1.0.0
pydantic>=2.7.0
faster-whisper>=1.0.3
requests>=2.32.0

```

*(註：`ffmpeg` 與 `Ollama` 為獨立本機執行檔／服務，不寫入 `requirements.txt`。)*

---

## 4. 三大核心模組詳細規格

### 模組 1：`core/ffmpeg_tools.py`（FFmpeg 簡易轉檔介面）

* **輸入**：本機原始影片絕對路徑（UI 支援輸入路徑或從指定資料夾選取，以保留 PR `.xml` 對應所需的真實絕對路徑）。
* **功能與預設參數**：
* **產生 Gemini 代理檔（Proxy）**：MP4（H.264 `libx264` + AAC 單聲道），解析度可選 `480p`（預設）或 `720p`，碼率 `1 Mbps`（可調 `0.5～3 Mbps`）。
* **抽取 Whisper 音訊檔**：`16kHz`、單聲道（`-ac 1`）、`pcm_s16le` 的 `.wav` 檔。
* **通用簡易轉檔**：提供自訂解析度、編碼格式（H.264 / H.265）與碼率（或 CRF 模式）的輸出選項。


* **UI 要求**：顯示檔案基本資訊（時長、解析度、位元率、檔案大小），執行時顯示進度提示與完成後輸出路徑。

### 模組 2：`core/whisper_engine.py`（地端 Whisper STT 與字幕校對）

* **輸入**：`.wav` 音訊檔（或直接選影片自動呼叫模組 1 抽音訊）、**專有名詞提示清單**（文字框輸入，供 `initial_prompt` 使用）。
* **轉錄核心**：
* 使用 `faster-whisper`（預設模型：`large-v3-turbo`；裝置選項：`cuda` / `cpu`；精度：`float16` / `int8`）。
* 強制開啟 `word_timestamps=True`，輸出包含字詞級時間戳的 JSON 中繼檔，同時提供「精簡時間戳文字格式」（如 `[00:12.4 - 00:14.8] 文字`）給模組 3 使用。


* **選擇性校對層（可開關）**：
* **無校對**：直接依時間軸與字數上限輸出 `.srt`。
* **地端 Ollama 校對**：透過 HTTP 呼叫 `http://localhost:11434/api/chat`，模型下拉選單預設預留 `qwen2.5:7b`、`gemma4:e4b`（或其他已下載模型），執行：修正專有名詞錯別字、標記/刪除口吃重複字、每行不超過 15 字的斷句整理。


* **輸出**：標準 `.srt` 字幕檔 + 精簡時間戳逐字稿（`.txt` / `.json`）。

### 模組 3：`core/gemini_analyzer.py` & `core/xml_exporter.py`（Gemini API 影音辨識剪輯輔助）

* **輸入**：
* 代理影片檔（`480p/720p` MP4）＋ 對應的**本機原始高畫質影片絕對路徑**（寫入 XML 用）。
* *（選填）* 模組 2 產出的精簡時間戳逐字稿文字。
* *（選填）* 剪輯重點 Prompt 範本（例如「1 分鐘內、手部特寫手法為主、標記口吃停頓」）。
* **A/B 測試設定**：可選擇模型（如 Flash / Flash-Lite 系列）、影片處理模式（`Static 1 FPS` / `Agentic`）、以及是否開啟多組設定對照。


* **Structured Output Schema（使用 Pydantic 強制約束 Gemini 回傳格式）**：
```python
class EditSegment(BaseModel):
    start_sec: float
    end_sec: float
    label: Literal["keep_key_technique", "cut_stutter_repeat", "review_uncertain"]
    reason: str  # 簡短說明為何保留、刪除或待人工確認

```


* **Premiere Pro XML 匯出（`xml_exporter.py`）**：
* 產出 **Final Cut Pro XML (`.xml`, xmeml version 4 或 5)**。
* **策略**：預設於同一份 XML 內保留 **100% 原始完整影片**（不硬剪），將所有 `EditSegment` 寫入對應時間的彩色 `<marker>`：
* **綠色**：`keep_key_technique`（核心手法重點）
* **紅色**：`cut_stutter_repeat`（口吃／重複／可刪除區間）
* **黃色**：`review_uncertain`（建議人工確認）


* **進階選項（Checkbox）**：同時生成第二條 Sequence（`AI_Auto_Cut_Preview`），僅串接 `keep_key_technique` 片段，供剪輯師直接對照。



---

## 5. 共用 UI（`app.py`）介面規劃

使用 **Streamlit** 側邊欄（Sidebar）管理全域設定，主畫面分為 **4 個分頁（Tabs）**：

* **Sidebar（全域設定）**：
* `.env` 狀態燈號（Gemini API Key 是否載入、FFmpeg 是否就緒、Ollama 服務是否連線）。
* 工作目錄（Workspace）路徑顯示。


* **Tab 1：FFmpeg 轉檔工具**：檔案選取、預設「一鍵產生 Proxy + WAV」、自訂轉檔參數。
* **Tab 2：Whisper 地端字幕**：模型/裝置選擇、專有名詞 `initial_prompt` 輸入、Ollama 校對開關、`.srt` 預覽與下載。
* **Tab 3：Gemini 剪輯分析**：選擇代理影片與原片絕對路徑、附加逐字稿、選擇分析模式（Static / Agentic）與 Prompt、執行分析並顯示結構化片段表格。
* **Tab 4：A/B 比對與匯出管理**：並列檢視不同分析結果的 JSON/片段差異、一鍵重新生成 Premiere `.xml`、列出 `workspace/outputs/` 內所有產出檔案。

---

## 6. Antigravity 開發步驟建議（分階段提示）

建議依序完成，避免一次生成過多檔案難以除錯：

1. **Phase 1（骨架與 FFmpeg）**：建立目錄結構、`.env.example`、`config.py`、`ffmpeg_tools.py` 與 `app.py` 的 Tab 1，先跑通代理檔壓縮與音訊抽取。
2. **Phase 2（Whisper STT）**：實作 `whisper_engine.py` 與 Tab 2，確認本機 RTX 4060 CUDA 轉錄正常並能輸出精準 `.srt` 與精簡時間戳逐字稿；接著接通 Ollama 本地 HTTP API 測試 `Gemma 4 E4B` 與 `Qwen` 的校對效果。
3. **Phase 3（Gemini 分析與 PR XML）**：實作 `gemini_analyzer.py`、`xml_exporter.py` 與 Tab 3/Tab 4，拿 1 支 2 分鐘的手工藝短片實測匯入 Adobe Premiere Pro，確認彩色 Marker 時間對齊無誤。