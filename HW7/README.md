# DL HW7：多領域摘要

## 作業限制與評估

目前專案內的作業說明位於 `Lab7_text_summarization.ipynb`；修改前 README 為空白，未找到其他正式規範文件或 AGENTS.md。

- 只用提供的 `dataset/train.jsonl` 更新參數；`val.jsonl` 用於驗證及設定選擇；Test 僅在最後產生預測。
- 唯一預訓練資源維持 `answerdotai/ModernBERT-base` encoder 及其 tokenizer。Decoder 自行建構，不引入其他預訓練權重、外部資料或模型 API。
- 評估維持 `rouge_score.RougeScorer(["rougeL"], use_stemmer=True)`：逐篇計算完整摘要的 ROUGE-L F1，先在各領域平均，再以 `0.4 × Multi-News + 0.4 × PubMed + 0.2 × SummScreen` 加權；不是 rougeLsum。
- `best.pt` 仍依最低 Validation token loss 選取；訓練後在完整 Validation 上報告上述加權 ROUGE-L。兩個指標並不保證同步改善。

## 可確認的 baseline（修改前）

來源：初次讀取的 `checkpoints/history.csv`、`checkpoints/status.json`、Notebook 已儲存的訓練與 Validation 輸出，以及原始 `src/`。Notebook 設定讀取 config，未發現覆寫；其訓練輸出與 history 相符。Notebook 記錄 Train 19,700、Validation 1,500 筆；模型總參數 216,062,208，可訓練參數 67,047,936。

| Epoch | Train loss | Validation loss |
| --- | ---: | ---: |
| 1 | 7.429762702456533 | 6.211417685981755 |
| 2 | 6.000380988299539 | 5.563154079580958 |
| 3 | 5.491433719126659 | 5.207241818170166 |
| 4 | 5.171691757516473 | 4.973803743330246 |
| 5 | 4.948009892785121 | 4.812633417987544 |
| 6 | 4.782437390293182 | 4.699472479315569 |
| 7 | 4.656990958089378 | 4.60933571868846 |
| 8 | 4.563506636551603 | 4.5496166162378735 |
| 9 | 4.494596314475746 | 4.510625607174301 |
| 10 | 4.4502164569525755 | 4.493198917897264 |

| Baseline Validation whole-summary ROUGE-L F1 | 值（0–1） |
| --- | ---: |
| Multi-News | 0.16148848969611843 |
| PubMed | 0.1734313666436192 |
| SummScreen | 0.1746072538724093 |
| **加權** | **0.1688893933103769** |

以上是 Notebook 已存的 baseline 紀錄，不是本次重新評估。既有 `result.csv` 是預測輸出，不能用來推斷 Test 成績。本次沒有刪除或覆寫既有訓練／預測結果；但後續唯讀複查時，初次存在的 `checkpoints/` 目錄已不在，故未能進一步讀取舊 checkpoint 內部 metadata。上表保留已成功讀到的數據，Notebook 原有 outputs 也保留並標示為舊 baseline。

## 2026-12-11 改良設定（新結果：待執行）

GPU 查詢：單張 Tesla V100-PCIE-32GB，32,768 MiB，查詢時使用量 0 MiB，沒有 GPU process。依此保留完整文章長度，以小 microbatch 搭配 encoder／decoder activation checkpointing 控制微調記憶體；未進行 GPU 容量試跑，故沒有宣稱已驗證峰值顯存。

### 設定變更：原本值 → 修改後值

| 設定名稱 | 原本值 → 修改後值 | 目的／對應檔案 |
| --- | --- | --- |
| Decoder 層數 | 4 → 6 | 增加摘要建模與跨文章注意力的容量；`src/config.py`、`src/transformer/Models.py` |
| Decoder FFN 維度 | `2 × d_model`，ModernBERT-base 實際 1536 → 3072 | 增加每層非線性容量，hidden size 仍為 encoder 的 768；同上 |
| Encoder 凍結 | True → False（全 encoder 微調） | 讓 source 表示配合摘要任務；同上 |
| Encoder LR | 無（凍結，無 optimizer 更新）→ `1e-5` | 小步調整預訓練 encoder，避免與新 decoder 同速更新；`src/config.py`、`src/train.py`、Notebook |
| Decoder／輸出投影 LR | `1e-4` → `2e-4` | 配合新增隨機初始化 decoder 層及較長訓練；同上 |
| Epochs | 10 → 16 | baseline 最後仍在下降，延長收斂時間；`src/config.py`、Notebook |
| Microbatch size | 4 → 1 | 為全 encoder 微調及更大 decoder 保留顯存；同上 |
| Gradient accumulation | 8 → 32 | microbatch 降低後維持有效 batch；同上 |
| Weight decay | 0.001 → 0.01 | 對較大且全部可訓練的模型加強正則化；`src/config.py`、`src/train.py` |
| Encoder gradient checkpointing | 未啟用（encoder 原本凍結）→ 啟用，`use_reentrant=False` | 減少 encoder activation 儲存，decoder checkpointing 繼續啟用；`src/transformer/Models.py` |
| Sampling | True（top-k=50、top-p=0.9）→ False（greedy） | 選最高機率 token，降低評估抽樣波動；`src/config.py`、`src/transformer/Models.py`、Notebook |
| Warmup ratio 的設定來源 | `fit()` 內寫死 0.1 → `config.WARMUP_RATIO=0.1`，Notebook 明確傳入 | 比例不變；可追蹤並同時作用於兩組 LR；`src/config.py`、`src/train.py`、Notebook |
| Warmup 更新數（推導值） | 616 → 985 | Train 19,700 筆、每 epoch 616 次 optimizer 更新；總排程 6,160 → 9,856 次，取 `int(total × 0.1)` |

維持：source 上限 5120、target 上限 512（含特殊 token）、生成至多 511 個新 token、12 heads、dropout 0.1、seed 2026、FP16 AMP、線性 LR decay、gradient clipping 1.0。文章長度已涵蓋作業列出的上限，沒有額外延長。Top-k／top-p 數值保留，但 greedy 時不生效。`LOSS_CHUNK_SIZE=64` 原程式沒有實際用於 loss 分塊，本次也不把它視為已生效的記憶體優化。

此次同時修改多項因素，後續成績不能單獨歸因於任一項。新設定的 loss、ROUGE-L 與顯存峰值均為 **待執行**，不保證優於 baseline。

### 程式與執行行為：原本值 → 修改後值

- Optimizer 參數分組：單一 trainable parameter group → encoder／decoder 兩組 LR，以 parameter identity 分類與去重。Decoder embedding 與 output projection 仍共享同一 Parameter，encoder embedding 維持獨立；共享權重只加入一次。對應 `src/train.py`。
- `fit()` 預設值：epochs=10、learning_rate=1e-4、weight_decay=0.001、accumulation_steps=8 → 跟隨 config 的 16、2e-4、0.01、32；新增 encoder LR 與 warmup ratio 參數。Notebook 明確傳入。對應 `src/train.py`、Notebook。
- `resume=False` 且有舊輸出：拋出 FileExistsError → 手動執行 `fit()` 時才重設同一 `checkpoints/` 的 `best.pt`、`latest.pt`、`history.csv`、`status.json`，best loss 重設為 infinity、history 清空、epoch 從 1 開始，optimizer／scheduler／scaler 全新建立。先移除舊 best/latest，避免新訓練中斷後誤評估舊權重；不讀入舊狀態。`result.csv` 到最後手動 Test 推論成功才覆寫。對應 `src/train.py`。
- History LR 紀錄：只有 `learning_rate` → 原欄位記 decoder LR，新增 `encoder_learning_rate`；續訓時可補齊舊 history 缺少的欄位。對應 `src/train.py`。
- Checkpoint model config：未記錄 FFN 寬度／生成模式 → 儲存 `decoder_ffn_dim` 與 `generation_sampling`。重建舊格式時缺欄位回退到舊的 `2 × hidden_size` 與 sampling=True，避免用新預設硬載舊架構；新 checkpoint 重建使用儲存值。Mask、KV cache 與 hidden/head 維度邏輯不變。對應 `src/transformer/Models.py`、`src/train.py`。
- Dataset 長度來源：constructor 的 config 預設值 → Notebook 明確傳入 `config.MAX_SOURCE_LENGTH` 與 `config.MAX_TARGET_LENGTH`。實際長度不變，減少執行順序造成的設定歧義。對應 Notebook。
- Notebook 設定顯示：只顯示 device → 同時顯示有效 batch 及 encoder／decoder LR；既有結果未標記版本 → 標為舊 baseline，新設定待執行。對應 Notebook。

輸出位置維持 `checkpoints/best.pt`、`checkpoints/latest.pt`、`checkpoints/history.csv`、`checkpoints/status.json`、`result.csv`；未新增實驗目錄。`resume=False` 維持原值，本次不使用舊 checkpoint 或 optimizer。若日後自行續訓，只能對同一新架構與 optimizer 分組使用 `resume=True`；舊 baseline checkpoint 的模型重建相容，不代表舊 optimizer 能跨分組續訓。

## 已完成檢查

- 所有 `src/*.py`（含 transformer 子目錄）與 Notebook code cells 的 Python AST 語法檢查通過；未執行 Notebook。
- 以 CPU 上隨機初始化、極小 ModernBERT 設定和假 tokenizer 離線檢查：encoder checkpointing 啟用、hidden／FFN 維度、共享權重及 optimizer 參數覆蓋與去重通過。
- 小模型的 causal mask、source padding mask、逐步 KV cache 與完整 decoder 輸出一致性，以及 greedy cache 開關結果一致性通過。
- `/tmp` 的小模型 checkpoint 儲存／重建通過，包括新設定 round trip 及缺少新欄位的舊格式回退；沒有載入或下載預訓練模型。
- `/tmp` 模擬舊輸出，以阻擋 `run_epoch` 的方式檢查 fresh-run 清除舊權重、清空 history 與 epoch=0 status；沒有執行訓練或 backward。
- 合成文字檢查 ROUGE-L stemming 與 0.4／0.4／0.2 權重通過。
- 未執行訓練、完整評估、Test 推論、套件安裝或模型下載；沒有驗證實際收斂與 GPU 峰值容量。

## 手動執行 Notebook 順序

1. **重新啟動 kernel**，從 Import Packages 開始依序執行。避免 Python module cache、舊 constructor 預設值、舊 model／optimizer 或 GPU 物件殘留。使用既有環境即可，本次不需要新增套件。
2. 執行 Hyperparameters、Path & Config；確認有效 batch=32、decoder LR=0.0002、encoder LR=0.00001，output 仍為 `checkpoints/`。
3. 執行 Dataset & DataLoader，**重建 Train／Validation Dataset 和 DataLoader**。本次長度未改，但 batch 已改且需乾淨執行；不建立 Test Dataset 供訓練使用。
4. 執行 Load Model 建立全新模型，再執行 Training Loop（`resume=False`）。這時才重設舊訓練產物。若要再次從頭跑，請重新啟動 kernel 並重做前面步驟，不能直接對已訓練 model 重跑 fit。
5. 訓練結束後執行 Validation ROUGE-L；會釋放訓練模型、重建新 `best.pt`，使用完整 Validation 計算固定評估指標。保留其結果再比較 baseline。
6. 最終設定確定後才執行 Kaggle Submission，從新 `best.pt` 產生 Test 預測並覆寫原 `result.csv`。不要先執行最後的 Test cell，也不要在新訓練未完成時把舊 outputs 當成新結果。
