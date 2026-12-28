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
* **一鍵前製瘦身**：批次壓出 480p／720p 低碼率 Proxy（**體積縮減 90%+**，大幅加速雲端上傳）與 16kHz 單聲道 WAV。
* **多元編碼與全 GPU 加速**：支援 NVIDIA NVENC 全 GPU 轉碼管線，以及 AV1、H.265、VP9 等進階編碼，可同時作為日常輕量轉檔工具。

### 2. 📝 Whisper 轉錄器（`core/whisper_engine.py`）
* **四重混合精準校對管線**：結合 **Whisper 毫秒字詞時間軸 ＋ 選配 SenseVoice 中文聲學雙耳交叉輔助 ＋ 本機分類辭庫（IDF 拼音模糊檢索）＋ Ollama 動態顯存校對**，實測將專業領域課程影片的字幕精準度拉升至 **93%～98%**。
* **抗幻覺與零顯存溢出**：內建低音量無削波正規化、去除句尾語助詞與破碎短句重組，並依 RTX 顯卡剩餘 VRAM 自動調整 `num_ctx` 確保全速 GPU 運算；所有個人專有名詞辭庫僅存於本機 `workspace/glossary.json`（不進 Git）。

### 3. 🤖 Gemini 剪輯助手（`core/gemini_analyzer.py`、`core/batch_runner.py`）
* **高 CP 值跳剪級分析**：結合原生 Agentic 動態按需讀取與綁定風格檔的 Few-Shot 切分示範，讓輕量主力模型（`gemini-3.8-flash`）即可達到接近高階模型的細粒度跳剪表現，搭 Flex 半價單支花費可壓至 **約 NT$1～2**。
* **防呆並行背景排程（1～5 支同時排隊）**：Flex 模式一律啟用（Standard 模式達 3 支或超過 10 分鐘自動啟用），支援多支影片同時在雲端排隊、**縮短約 3 倍總等待時間**；全程附帶付費二次確認視窗、防誤關分頁／重整中斷、防 Windows 休眠與免重傳 503／斷網自動重試。

### 4. ⚖️ A/B 分析與風格萃取（`core/style_distiller.py`、`core/xml_exporter.py`）
* **風格萃取與多樣本平均化**：自動配對多組「原片＋成片」反推個人保留／刪除標準、量化切分粒度與專屬 Few-Shot 示範，並支援多組樣本整合蒸餾，結果自動同步至剪輯助手。
* **開箱即剪的 Premiere Pro XML（`xmeml v4`）**：
  * 自動解析手機直幅旋轉中繼資料（Display Matrix ±90°）對應正確直／橫幅序列尺寸，並以 `{檔名}_{模型簡稱}` 命名序列避免批次匯入撞名。
  * 支援三段式粗剪軌（`無` / `🟢 僅保留` / `🟢+🟡`），並內建 **EBU R128（-16 LUFS）音量正規化 ＋ 數學防爆音前瞻壓峰關鍵幀（-1.5 dBFS 上限）**，解決單點爆音限制整軌拉大音量的痛點。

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
│   ├── ffmpeg_tools.py         # 模組 1：FFmpeg Proxy、WAV 與多編碼轉檔
│   ├── whisper_engine.py       # 模組 2：Whisper 轉錄、SenseVoice 雙耳輔助與 Ollama 校對
│   ├── gemini_analyzer.py      # 模組 3A：Gemini File API、Agentic/Flex 分析與費用預估
│   ├── batch_runner.py         # 模組 3B：背景並行批次排程器（防休眠、防誤關、免重傳重試）
│   ├── style_distiller.py      # 模組 4A：原片 vs. 成片風格萃取與多樣本平均化
│   └── xml_exporter.py         # 模組 4B：Premiere Pro XML 匯出與 LUFS 音量壓峰
└── workspace/                  # 執行期本機資料夾（自動建立，不進 Git）
    ├── glossary.json           # 個人專有名詞辭庫（僅存本機）
    ├── style_profiles.json     # 個人剪輯風格樣本與風格檔（僅存本機）
    ├── samples/                # 來源影片
    ├── proxies/                # 代理檔與轉檔輸出
    ├── audio/                  # 16kHz 單聲道 WAV
    └── outputs/                # 產出 .srt, .json, .xml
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
