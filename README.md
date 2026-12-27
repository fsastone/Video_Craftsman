# 🎬 Video_Craftsman

**輕量級、本機優先的影音前製與 AI 剪輯輔助 Web UI（Streamlit）**

`Video_Craftsman` 專為高碼率實作教學影片（單檔 2～10 分鐘原片）設計，將 **FFmpeg 轉檔**、**地端 GPU 語音轉錄／本地模型校對** 與 **Gemini 原生 Agentic 剪輯分析 → Adobe Premiere Pro XML 匯出** 整合至單一視覺化本機介面。

---

## ✨ 介面設計價值

1. **無黑窗雙擊啟動、關分頁自動關閉**：透過 [launch_video_craftsman.vbs](launch_video_craftsman.vbs) 零黑窗啟動本機網頁，關閉瀏覽器分頁後 6 秒自動結束背景伺服器，不留殘留程序。
2. **本機優先與嚴格隱私隔離**：原片、音訊轉錄、本地模型校對與個人專有名詞辭庫（`workspace/glossary.json`）全程留存本機，所有素材、輸出、辭庫與金鑰（`.env`）均列入 `.gitignore`，與程式碼版控完全分離。
3. **本機直開、免重複下載**：所有產出檔（Proxy、WAV、SRT、XML）皆直接提供「📂 開啟」與「📁 位置」，不重複複製至瀏覽器下載資料夾；重開分頁時亦自動載入上次完成的轉錄與分析成果。
4. **單檔精細調校 ＋ 多檔批次處理**：三大作業分頁均支援「單一檔案」與「多檔批次」工作流，並提供呼叫前 Token 與花費預估（含 Flex 半價模式）。

---

## 🧩 四大分頁與核心模組特色

### 1. 🎬 FFmpeg 轉檔器（`core/ffmpeg_tools.py`）
* **媒體資訊即時檢測**：`ffprobe` 顯示時長、解析度、FPS、位元率、音視訊編碼與檔案大小。
* **一鍵標準工作流（單檔／多檔批次）**：同時產出 `480p / 720p` 低碼率 MP4 代理檔（H.264 + AAC 單聲道）與 `16kHz` 單聲道 `pcm_s16le` WAV。
* **多元編碼器與軟硬體加速**：
  * **CPU 軟體編碼**：`libx264`、`libx265`、`libsvtav1`（AV1）、`libvpx-vp9`（WebM + Opus，支援 `-b:v 0`、`-row-mt 1`、`deadline` 與 `cpu-used`）。
  * **NVIDIA GPU 加速**：`h264_nvenc`、`hevc_nvenc`、`av1_nvenc`，支援 `-hwaccel cuda` + `scale_cuda` 全 GPU 管線與自動相容回退。
  * 支援 **CRF / CQ 畫質優先** 與 **目標碼率（Mbps）**，附精簡參數速查指南。

### 2. 📝 Whisper 轉錄器（`core/whisper_engine.py`）
* **地端 CUDA 高速轉錄**：採用 `faster-whisper`（預設 `large-v3-turbo`），強制開啟 `word_timestamps=True` 字詞級毫秒時間戳、Silero VAD 靜音過濾。
* **抗幻覺與低音量補強**：預設關閉跨段上文污染（`condition_on_previous_text=False`）、啟用重複懲罰與無削波自動音量正規化，穩定處理低音量或反覆口令段落。
* **本機分類辭庫與智慧檢索**：專有名詞辭庫獨立存於本機 `workspace/glossary.json`（不進 Git），支援多領域分類、Enter 快速匯入／自動去重與 IDF 拼音模糊檢索。
* **本地模型字幕校對（Ollama）＋ 選配雙耳交叉輔助**：自動依可用顯存動態調整 `num_ctx` 避免溢出，預設去除句尾語助詞與合併破碎短句；若額外安裝 `SenseVoiceSmall`（選配），校對時將自動啟用「雙耳交叉輔助」（Whisper 毫秒時間軸＋SenseVoice 中文聲學參照 → 本地模型裁決），顯著拉升專有名詞精準度。

### 3. 🤖 Gemini 剪輯助手（`core/gemini_analyzer.py`）
* **多模態聯合分析**：透過 Gemini File API 分析低碼率 Proxy，自動配對原片絕對路徑與模組 2 精簡時間戳逐字稿。
* **原生 Agentic ＋ Flex 省錢模式**：
  * 支援 **原生 Agentic 動態按需讀取**（`MediaProcessing.AGENTIC`）、`Static 1 FPS` 與 `Static 2 FPS＋深度推理` 三種模式。
  * 支援 **Flex 計費層（50% off）**，搭配呼叫前單檔／批次 **Token 與美金／台幣預估卡片**。
  * 單檔支援 **A/B 雙組共用上傳對照**；多檔批次支援分析完自動匯出 Premiere Pro XML。
* **Pydantic Structured Output**：嚴格約束輸出三類剪輯標記（🟢 保留重點／🔴 口吃可刪／🟡 待確認）。

### 4. ⚖️ A/B 分析與風格萃取（`core/style_distiller.py`、`core/xml_exporter.py`）
* **等高並列比對**：左右對照不同模型／模式的摘要、各類片段統計、耗時、Token 與費用，表格水平對齊清晰易讀。
* **個人剪輯風格萃取器（原片 vs. 成片）**：支援階段 A（單組對照反推剪輯規則）與階段 B（多組樣本整合蒸餾），產出的結構化自然語言規則自動同步至「Gemini 剪輯助手」。
* **Adobe Premiere Pro XML 匯出（`xmeml v4`）**：
  * 預設保留 **100% 原始高畫質完整影片**與連結音軌，依精準幀率寫入綠／紅／黃彩色區間 Marker。
  * 可勾選「附帶綠色保留片段粗剪軌」，同步生成第二條粗剪 Sequence 供快速審片。

---

## 📁 專案目錄結構

```text
Video_Craftsman/
├── .env.example                # 環境變數範本（GEMINI_API_KEY, OLLAMA_BASE_URL 等）
├── .gitignore                  # 排除 .env, .venv/, workspace/ 與個人參考文件
├── requirements.txt            # Python 依賴套件（輕量化，不含模型權重）
├── launch_video_craftsman.vbs  # Windows 無黑窗一鍵啟動器（關分頁自動關閉伺服器）
├── app.py                      # Streamlit 共用 Web UI 入口（四大分頁）
├── core/
│   ├── __init__.py
│   ├── config.py               # 環境載入、路徑管理、狀態檢測與本機辭庫讀寫
│   ├── ffmpeg_tools.py         # 模組 1：FFmpeg 檢測、Proxy、WAV 與自訂轉檔
│   ├── whisper_engine.py       # 模組 2：faster-whisper 轉錄、SRT 匯出與 Ollama 校對
│   ├── gemini_analyzer.py      # 模組 3A：Gemini File API、Agentic/Flex 分析與費用預估
│   └── xml_exporter.py         # 模組 3B：Premiere Pro FCP XML (xmeml v4) 匯出器
└── workspace/                  # 執行期本機資料夾（自動建立，不進 Git）
    ├── glossary.json           # 個人專有名詞辭庫（僅存本機）
    ├── samples/                # 來源影片
    ├── proxies/                # 低碼率代理與轉檔輸出
    ├── audio/                  # 16kHz 單聲道 WAV
    └── outputs/                # 產出 .srt, .txt, .json, .xml
```

---

## 🚀 快速開始（Windows）

### 1. 前置需求
* **Python 3.10+**
* **FFmpeg / FFprobe**（已加入系統 `PATH`，或放置於 `C:\ffmpeg\bin\`）
* *（選用）* **NVIDIA GPU**：搭配 CUDA 12 執行期函式庫可啟用 `faster-whisper` GPU 加速與 NVENC 轉檔
* *（選用）* **Ollama**：本地啟動於 `http://localhost:11434` 並下載模型（如 `ollama pull gemma4:e4b`）

### 2. 安裝依賴
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
> 若本機有 NVIDIA GPU 但未安裝系統級 CUDA Toolkit 12，可於虛擬環境補裝執行期 DLL：
> ```powershell
> .\.venv\Scripts\python.exe -m pip install "nvidia-cublas-cu12==12.9.2.10" "nvidia-cudnn-cu12>=9.0,<10"
> ```
>
> *（選配）* 若希望啟用 **SenseVoiceSmall 雙耳交叉輔助** 以大幅提升中文專業術語轉錄精準度，可額外安裝以下套件（未安裝時系統預設僅使用 Whisper，完全不影響正常運作；模型強制由 Hugging Face 下載並關閉自動更新）：
> ```powershell
> .\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
> .\.venv\Scripts\python.exe -m pip install funasr opencc-python-reimplemented huggingface_hub
> ```

### 3. 設定環境變數（使用 Gemini API 時）
```powershell
Copy-Item .env.example .env
```
開啟 `.env` 填入你的 `GEMINI_API_KEY` 即可。

### 4. 啟動介面
* **推薦（無黑窗、關分頁自動關閉）**：直接雙擊 `launch_video_craftsman.vbs`（可建立桌面捷徑）。
* **開發模式（保留終端機日誌）**：
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py
  ```

---

## 🛠️ 獨立 CLI 指令範例

```powershell
# 模組 1：一鍵產生 480p Proxy + 16kHz WAV（加 --nvenc 啟用 GPU 加速）
.\.venv\Scripts\python.exe -m core.ffmpeg_tools both "workspace\samples\lesson.mp4" --resolution 480p --bitrate 1.0

# 模組 1：自訂轉檔（支援 libx264 / libx265 / libsvtav1 / h264_nvenc / hevc_nvenc / av1_nvenc / libvpx-vp9）
.\.venv\Scripts\python.exe -m core.ffmpeg_tools transcode "workspace\samples\lesson.mp4" --codec av1_nvenc --resolution 720p --crf 28

# 模組 2：地端 Whisper CUDA 轉錄（加 --ollama-model 可接續校對）
.\.venv\Scripts\python.exe -m core.whisper_engine transcribe "workspace\audio\lesson_16k_mono.wav" --model large-v3-turbo --device cuda

# 模組 3：Gemini 原生 Agentic 分析（加 --tier flex 享半價，--export-xml 直接匯出 Premiere XML）
.\.venv\Scripts\python.exe -m core.gemini_analyzer analyze "workspace\proxies\lesson_proxy_480p.mp4" --original "D:\Videos\lesson.mp4" --mode agentic --tier flex --export-xml
```
