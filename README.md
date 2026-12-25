# 🎬 Video_Craftsman

**輕量級、本機優先的影音前製與 AI 剪輯輔助 Web UI（Streamlit）**

`Video_Craftsman` 專為教學實作影片（如徒手整復課程、工藝示範等單檔 2～10 分鐘高碼率原片）設計，將 **FFmpeg 轉檔**、**地端 GPU 語音轉錄／字幕校對** 與 **Gemini 多模態剪輯分析 → Adobe Premiere Pro XML 匯出** 整合至單一視覺化本機介面。

---

## ✨ 為什麼需要這個介面（核心價值）

1. **零記憶指令列，一站式完成前製管線**：不必反覆手敲複雜的 FFmpeg、Whisper 與 XML 轉換指令；透過側邊欄環境狀態燈號（FFmpeg / Gemini API / Ollama）與即時進度條，視覺化掌握每個步驟的檔案體積、耗時與產出路徑。
2. **本機優先與素材隱私保護**：高碼率原片與音訊轉錄全程保留在本機處理；僅在需要多模態分析時，上傳體積縮減 90% 以上的低碼率 Proxy 影片至 Gemini API，所有素材、暫存與金鑰（`.env`）均由 `.gitignore` 隔離不進版控。
3. **無損銜接 Adobe Premiere Pro**：所有模組皆保留原片本機真實絕對路徑，匯出的 Final Cut Pro XML（`xmeml v4`）預設**保留 100% 原始完整影片**並寫入彩色區間 Marker（非破壞性剪輯），亦可一鍵加選粗剪預覽軌供剪輯師直接對照。
4. **高內聚、低耦合架構**：UI 層（`app.py`）僅負責參數調度與檢視，三大核心模組皆可獨立透過 Python CLI 執行，方便自動化腳本或單獨測試。

---

## 🧩 四大分頁與模組特色

### 1. 🎬 Tab 1：FFmpeg 轉檔工具（`core/ffmpeg_tools.py`）
* **媒體資訊即時檢測**：透過 `ffprobe` 顯示時長、解析度、FPS、位元率、音視訊編碼與檔案大小。
* **一鍵標準工作流（Proxy + WAV）**：同時產出 `480p / 720p` 低碼率 MP4 代理檔（H.264 + AAC 單聲道）與 `16kHz` 單聲道 `pcm_s16le` WAV，供後續模組無縫接軌。
* **軟硬體加速與多元編碼器**：
  * **CPU 軟體編碼**：`libx264`（H.264）、`libx265`（H.265 / HEVC）、`libvpx-vp9`（WebM + Opus，自動帶入 `-b:v 0` 與 `-row-mt 1` 多核優化）。
  * **NVIDIA GPU 加速**：`h264_nvenc` / `hevc_nvenc`，支援 `-hwaccel cuda` + `scale_cuda` 全 GPU 解碼縮放與自動相容回退。
  * **碼率控制**：支援 **CRF / CQ 畫質優先** 與 **目標碼率（Mbps）** 雙模式，並內建各編碼器建議範圍提示。

### 2. 📝 Tab 2：Whisper 地端字幕與校對（`core/whisper_engine.py`）
* **地端高速轉錄**：基於 `faster-whisper`（預設 `large-v3-turbo`），支援 NVIDIA CUDA（`float16` / `int8`）與 CPU 切換，並可自動從影片抽取音訊。
* **字詞級毫秒時間戳**：強制開啟 `word_timestamps=True` 與 Silero VAD 靜音過濾，可自訂領域專有名詞 `initial_prompt` 提升辨識精準度。
* **多格式同步匯出**：一次產出標準 `.srt` 字幕（支援字數上限斷行）、精簡時間戳逐字稿 `_compact.txt`（供模組 3 輔助分析）與字詞級 `_transcript.json`。
* **地端 Ollama 語意校對層（選用開關）**：預留本地 `http://localhost:11434/api/chat` 介面（預設支援 `qwen2.5:7b`、`gemma4:e4b` 等模型），進行專有名詞糾錯、口吃贅詞清理與語意完整斷句，並支援與原始 SRT 並列檢視。

### 3. 🤖 Tab 3：Gemini API 影音剪輯輔助（`core/gemini_analyzer.py`）
* **多模態聯合判斷**：透過 Gemini File API 上傳低碼率 Proxy，搭配選填的模組 2 精簡逐字稿與可自訂的剪輯 Prompt 範本。
* **雙分析模式 & A/B 雙組對照**：支援 `Static 1 FPS`（快速省 Token）與 `Agentic`（高視覺細節＋推理思考）模式，可勾選 A/B 雙組共用單次影片上傳，一次完成多模型對照測試。
* **Pydantic Structured Output**：強制約束回傳結構化 `EditSegment` JSON，明確標記三類區間：
  * 🟢 `keep_key_technique`：核心手法重點與關鍵特寫
  * 🔴 `cut_stutter_repeat`：口吃、重複語句或冗長停頓
  * 🟡 `review_uncertain`：建議剪輯師人工複查區間

### 4. ⚖️ Tab 4：A/B 比對與 Premiere Pro XML 匯出（`core/xml_exporter.py`）
* **並列結果比較**：直接讀取 `workspace/outputs/` 內的分析 JSON，左右並列比較兩組模型／模式的摘要、各類片段數、總保留秒數、耗時與 Token 用量。
* **Premiere Pro Final Cut Pro XML（`xmeml v4`）匯出**：
  * **預設主軌（`*_AI_Markers`）**：保留 100% 原始高畫質完整影片與連結音軌，依精準幀率寫入綠／紅／黃彩色區間 Marker。
  * **進階選項（`AI_Auto_Cut_Preview`）**：勾選後同步生成第二條粗剪 Sequence，僅串接綠色核心保留片段供快速審片。
* **輸出檔案管理**：集中瀏覽並一鍵下載 `workspace/outputs/` 內所有 `.srt`、`.txt`、`.json` 與 `.xml` 檔案。

---

## 📁 專案目錄結構

```text
Video_Craftsman/
├── .env.example              # 環境變數範本（GEMINI_API_KEY, OLLAMA_BASE_URL 等）
├── .gitignore                # 排除 .env, .venv/, workspace/ 與所有影音輸出素材
├── requirements.txt          # Python 依賴套件（輕量化，不含模型權重）
├── app.py                    # Streamlit 共用 Web UI 入口（四大分頁）
├── core/
│   ├── __init__.py
│   ├── config.py             # 環境變數載入、路徑管理、狀態檢測與預設名詞庫
│   ├── ffmpeg_tools.py       # 模組 1：FFmpeg 媒體檢測、Proxy、WAV 與自訂轉檔
│   ├── whisper_engine.py     # 模組 2：faster-whisper 轉錄、SRT/TXT 匯出與 Ollama 校對
│   ├── gemini_analyzer.py    # 模組 3A：Gemini File API 上傳、結構化分析與 A/B 批次執行
│   └── xml_exporter.py       # 模組 3B：Premiere Pro FCP XML (xmeml v4) 匯出器
└── workspace/                # 執行期自動建立（不進 Git）
    ├── samples/              # 測試／來源影片資料夾
    ├── proxies/              # 低碼率代理與轉檔輸出
    ├── audio/                # 16kHz 單聲道 WAV 音訊
    └── outputs/              # 最終產出 .srt, .txt, .json, .xml
```

---

## 🚀 快速開始（Windows）

### 1. 前置需求
* **Python 3.10+**
* **FFmpeg / FFprobe**（已加入系統 `PATH`，或放置於 `C:\ffmpeg\bin\`）
* *（選用）* **NVIDIA GPU**：搭配 CUDA 12 執行期函式庫可啟用 `faster-whisper` GPU 加速與 NVENC 轉檔
* *（選用）* **Ollama**：本地啟動於 `http://localhost:11434` 以使用字幕語意校對

### 2. 安裝依賴
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
> 若本機有 NVIDIA GPU 但未安裝系統級 CUDA Toolkit 12，可於虛擬環境補裝執行期 DLL：
> ```powershell
> .\.venv\Scripts\python.exe -m pip install "nvidia-cublas-cu12==12.9.2.10" "nvidia-cudnn-cu12>=9.0,<10"
> ```

### 3. 設定環境變數（使用 Gemini API 時）
將 `.env.example` 複製為 `.env` 並填入你的 API Key：
```powershell
Copy-Item .env.example .env
```

### 4. 啟動 Web UI
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 🛠️ 獨立 CLI 測試指令

各核心模組皆可脫離 Web UI 單獨執行：

```powershell
# 模組 1：一鍵產生 480p Proxy + 16kHz WAV（加 --nvenc 啟用 GPU 加速）
.\.venv\Scripts\python.exe -m core.ffmpeg_tools both "workspace\samples\lesson.mp4" --resolution 480p --bitrate 1.0

# 模組 1：自訂轉檔（例如 VP9 CRF 31 WebM）
.\.venv\Scripts\python.exe -m core.ffmpeg_tools transcode "workspace\samples\lesson.mp4" --codec libvpx-vp9 --resolution 720p --crf 31

# 模組 2：地端 Whisper CUDA 轉錄（加 --ollama-model qwen2.5:7b 可接續校對）
.\.venv\Scripts\python.exe -m core.whisper_engine transcribe "workspace\audio\lesson_16k_mono.wav" --model large-v3-turbo --device cuda

# 模組 3：Gemini 影音分析並直接匯出 Premiere Pro XML（含粗剪預覽軌）
.\.venv\Scripts\python.exe -m core.gemini_analyzer analyze "workspace\proxies\lesson_proxy_480p.mp4" --original "D:\Videos\lesson.mp4" --export-xml --auto-cut

# 模組 3：由既有分析 JSON 重新匯出 Premiere Pro XML
.\.venv\Scripts\python.exe -m core.xml_exporter "workspace\outputs\lesson_analysis.json" --auto-cut
```
