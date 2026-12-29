# 🎬 Video_Craftsman

**本機優先的教學影片前製與 AI 輔助剪輯工具（Windows / Streamlit）**

專為高碼率實作教學影片設計，整合 **FFmpeg Proxy 轉檔**、**高精度地端語音轉錄校對**、**Gemini 剪輯標記** 與 **Adobe Premiere Pro XML 自動化匯出**，將繁瑣的前置粗剪與上字幕工作大幅自動化，同時把所有素材、辭庫與個人風格檔完整留在本地端。

---

## 🔄 核心工作流

`Video_Craftsman` 依實際製作情境分為**兩條主線工作流**，以及用來持續校準 AI 準確度的**一條支線調校迴圈**：

```mermaid
flowchart TD
    subgraph MainA["主線 A：原片到全成片（完整前製管線）"]
        A1["高碼率原片"] --> A2["🎬 FFmpeg 轉檔器<br/>壓出輕量 Proxy + 16kHz WAV"]
        A2 --> A3["📝 Whisper 轉錄器<br/>高精度逐字稿 + 本地校對"]
        A3 --> A4["🤖 Gemini 剪輯助手<br/>標記粗剪 + 音量正規化 XML"]
        A4 --> A5["Premiere Pro 精修輸出成片"]
        A5 --> A6["📝 Whisper 轉錄器<br/>成片精準上字幕"]
        A6 --> A7["全成片"]
    end

    subgraph MainB["主線 B：既有成片快速上字幕"]
        B1["已剪輯成片（外部資料夾）"] --> B2["📝 Whisper 轉錄器<br/>套用辭庫 + 雙耳校對"]
        B2 --> B3["精準繁中 .srt（可直存原片旁）"]
    end

    subgraph SideLoop["支線調校迴圈：風格萃取 ＆ A/B 比對"]
        S1["既有原片 + 成片配對"] --> S2["⚖️ 風格萃取器<br/>批次反推規則與 Few-Shot 示範"]
        S2 --> S3["整合平均化為個人風格檔"]
        S4["同片多模型／模式 A/B 並列比對"] --> S5["鎖定高 CP 值模型與參數"]
    end

    S3 -. "自動同步剪輯準則" .-> A4
    S5 -. "確認參數後啟動大量並行批次" .-> A4
```

* **主線 A（原片 → 全成片）**：處理未剪輯原片時，先壓縮 Proxy 降低上傳體積，再透過地端轉錄產出高精度逐字稿輔助 Gemini 精準切點，匯出含直幅尺寸與音量正規化的 Premiere XML；人工在 Premiere 完成精修後，再把成片丟回轉錄器補上最終字幕。
* **主線 B（既有成片 → 上字幕）**：針對先前已剪好的成片，無須搬移檔案，直接在「Whisper 轉錄器」指定外部資料夾即可批次產出高精度 `.srt`，並可勾選同步寫回原片旁資料夾。
* **支線調校迴圈（風格萃取 ＋ A/B 比對）**：在大批量投入前，先拿 2～5 組「原片＋成片」跑風格萃取並平均化為個人風格檔，再針對 1～2 支樣本做多模型 A/B 並列比對，確認準度與花費達標後即可安心放手跑大量並行批次。

---

## 🧩 四大模組核心特色

### 1. 🎬 FFmpeg 轉檔器（`core/ffmpeg_tools.py`）
* **解決痛點**：高碼率原片動輒數百 MB，直接送雲端 AI 分析既拖慢上傳又消耗流量；日常製作前後也常需要快速轉檔。
* **核心價值**：一鍵壓出專供 Gemini API 分析用的輕量 Proxy（**體積縮減 90%+**）與 16kHz 單聲道 WAV，同時內建 GPU 加速與 AV1／H.265／VP9 等主流編碼，兼作日常快速本機轉檔工具。

### 2. 📝 Whisper 轉錄器（`core/whisper_engine.py`）
* **解決痛點**：通用語音辨識面對高度專業術語、偏低收音或重複示範時極易聽錯名詞與產生幻覺，人工逐字校對耗時巨大。
* **核心價值**：整合 **Whisper 毫秒時間軸 ＋ 選配 SenseVoice 中文聲學雙耳輔助 ＋ 本機分類辭庫（IDF 拼音模糊檢索）＋ Ollama 本地校對**四重管線，實測將專業領域字幕精準度拉升至 **93%～98%**，並自動完成 15 字斷句與去語助詞（個人辭庫僅存本機，不上傳 Git）。

### 3. 🤖 Gemini 剪輯助手 ＆ 📦 背景批次管線（`core/gemini_analyzer.py`、`core/pipeline_runner.py`）
* **解決痛點**：面對數十支長原片，逐支重看、找重點、挑口吃是剪輯流程中最枯燥且最消耗專注力的瓶頸。
* **核心價值**：讓 AI 扮演「**剪輯助理**」，自動完成整批原片的重點判讀與預剪輯（搭配風格檔即可用輕量主力模型達到 **80%+ 預剪準度**，單支成本壓至 **約 NT$1～2**），直接輸出已預切刀口、三色標記並附帶判斷理由與音量正規化的 Premiere Pro XML，讓剪輯師打開時間軸就能直接進入精修與節奏微調；另提供跨資料夾一鍵背景批次管線，一次消化大量課程原片。

### 4. ⚖️ A/B 分析與風格萃取（`core/style_distiller.py`）
* **解決痛點**：想讓 AI 貼合個人剪輯節奏，往往得反覆手調冗長又難以收斂的 Prompt（Prompt Fine-tuning），費時且不易維持一致手感。
* **核心價值**：把繁瑣的 Prompt 調校直接交給 AI 自己學習——只需提供既有的「原片 vs. 成片」配對，即可自動反推保留／刪除準則與專屬 Few-Shot 範例，並支援多組樣本平均化為個人風格檔；搭配同片多模型 A/B 並列比對，快速鎖定準度與成本的最佳甜蜜點。

---

## 📁 專案目錄結構

```text
Video_Craftsman/
├── .env.example                # 環境變數範本（GEMINI_API_KEY, OLLAMA_BASE_URL 等）
├── .gitignore                  # 排除 .env, .venv/, workspace/ 與個人參考文件
├── requirements.txt            # Python 依賴套件（輕量化，不含模型權重）
├── launch_video_craftsman.vbs  # Windows 無黑窗一鍵啟動器（關分頁自動關閉伺服器）
├── app.py                      # Streamlit 共用 Web UI 入口（五大分頁）
├── core/
│   ├── __init__.py
│   ├── config.py               # 環境載入、批次隔離路徑、狀態檢測與本機辭庫讀寫
│   ├── ffmpeg_tools.py         # 模組 1：FFmpeg Proxy、WAV 與多編碼轉檔
│   ├── whisper_engine.py       # 模組 2：Whisper 轉錄、SenseVoice 雙耳輔助與 Ollama 校對
│   ├── gemini_analyzer.py      # 模組 3A：Gemini File API、Agentic/Flex 分析與費用預估
│   ├── batch_runner.py         # 模組 3B：Flex 並行背景排程器（防休眠、防誤關、免重傳重試）
│   ├── gemini_batch_api.py     # 模組 3C：Gemini 雲端 Batch API（半價、抗 503、關機續接）
│   ├── pipeline_runner.py      # 模組 3D：跨資料夾一鍵背景管線（含本機 100% 完成安全閘門）
│   ├── style_distiller.py      # 模組 4A：原片 vs. 成片風格萃取與多樣本平均化
│   └── xml_exporter.py         # 模組 4B：Premiere Pro 預切刀口 XML、旋轉補償與 LUFS 壓峰
└── workspace/                  # 執行期本機資料夾（自動建立，不進 Git）
    ├── glossary.json           # 個人專有名詞辭庫（僅存本機）
    ├── style_profiles.json     # 個人剪輯風格樣本與風格檔（僅存本機）
    ├── samples/                # 單檔來源影片
    ├── proxies/                # 單檔代理檔與轉檔輸出
    ├── audio/                  # 單檔 16kHz 單聲道 WAV
    ├── outputs/                # 單檔產出 .srt, .json, .xml
    └── batches/                # 外部批次自動隔離區（依來源資料夾名分 proxies/transcripts/xml）
```

---

## 🚀 快速開始（Windows）

### 1. 前置需求
* **Python 3.10+** 與 **FFmpeg / FFprobe**（已加入系統 `PATH`，或放置於 `C:\ffmpeg\bin\`）
* *（選用）* **NVIDIA GPU**（CUDA 12）與本機 **Ollama**（如 `ollama pull gemma4:e4b` 或 `qwen3.5:9b`）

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
> *（選配）* 若要啟用 **SenseVoiceSmall 雙耳交叉輔助**（強制由 Hugging Face 下載並關閉自動更新），可額外安裝：
> ```powershell
> .\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
> .\.venv\Scripts\python.exe -m pip install funasr opencc-python-reimplemented huggingface_hub
> ```

### 3. 設定金鑰並啟動
```powershell
Copy-Item .env.example .env   # 填入 GEMINI_API_KEY
```
* **日常使用**：雙擊 `launch_video_craftsman.vbs` 無黑窗啟動（背景批次進行中會自動鎖定防關閉，閒置關分頁後 6 秒自動結束伺服器）。
* **開發除錯**：`.\.venv\Scripts\streamlit.exe run app.py`

---

## 🛠️ 獨立 CLI 指令範例

```powershell
# 模組 1：一鍵產生 480p Proxy + 16kHz WAV（加 --nvenc 啟用 GPU 加速）
.\.venv\Scripts\python.exe -m core.ffmpeg_tools both "workspace\samples\lesson.mp4" --resolution 480p --bitrate 1.0

# 模組 2：地端 Whisper CUDA 轉錄（加 --ollama-model 接續校對）
.\.venv\Scripts\python.exe -m core.whisper_engine transcribe "workspace\audio\lesson_16k_mono.wav" --model large-v3-turbo --device cuda

# 模組 3：Gemini 原生 Agentic 分析（加 --tier flex 享半價，--export-xml 直接匯出 Premiere XML）
.\.venv\Scripts\python.exe -m core.gemini_analyzer analyze "workspace\proxies\lesson_proxy_480p.mp4" --original "D:\Videos\lesson.mp4" --mode agentic --tier flex --export-xml
```
