# DL HW7：多領域摘要

目前程式設定為**第四次實驗（待執行）**；現有 Notebook outputs、checkpoints 與 result.csv 仍屬**第三次已完成實驗**。第四次設定與手動執行順序見文末。

## 作業限制與評估

作業說明位於 `Lab7_text_summarization.ipynb`；本次亦遵守使用者提供的 AGENTS.md 協作與交付規範。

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

以上是 Notebook 已存的 baseline 紀錄，不是本次重新評估。既有 `result.csv` 是預測輸出，不能用來推斷 Test 成績。本次沒有刪除或覆寫既有訓練／預測結果；但後續唯讀複查時，初次存在的 `checkpoints/` 目錄已不在，故未能進一步讀取舊 checkpoint 內部 metadata。上表保留首次讀取時成功取得的數據。原 baseline checkpoint 目前未保留；現有 checkpoints 與 Notebook outputs 已更新為第三次實驗，前兩次的可確認數據保存在本 README。

## 第二次實驗：實際設定與結果（已完成 16 epochs）

來源：準備第三次實驗前，從 Notebook 儲存的 Hyperparameters、模型參數統計、16 個 epoch 的輸出及 Validation ROUGE-L 摘錄。本節保存第二次實際紀錄，不是重新訓練或評估。目前 Notebook outputs 與 checkpoints 已更新為第三次；第二次的 checkpoint／精確 history 未保留，因此下表 loss 只能保留原 stdout 的四位小數。

| 設定 | 第一次 baseline | 第二次實際執行 |
| --- | --- | --- |
| Encoder | ModernBERT-base，完全凍結、eval、no_grad | 同一 encoder，全參數微調，LR `1e-5` |
| Decoder 層數／hidden／FFN／heads | 4／768／1536／12 | 6／768／3072／12 |
| Decoder dropout | 0.1 | 0.1 |
| Epochs | 10 | 16（跑滿） |
| Decoder LR／weight decay | `1e-4`／0.001 | `2e-4`／0.01 |
| Batch／累積／有效 batch | 4／8／32 | **4／8／32** |
| 生成 | sampling，top-k=50、top-p=0.9 | greedy |
| Early stopping | 無 | 無 |
| Gradient checkpointing | Decoder 啟用；encoder 凍結不啟用 | Encoder 與 decoder 均啟用，`use_reentrant=False` |
| 初始化 | 預訓練 encoder；decoder embedding 複製 encoder，其他 decoder 層新初始化 | 同 baseline 的初始化方式；`resume=False` |
| 總參數／可訓練參數 | 216,062,208／67,047,936 | 244,409,088／244,409,088 |

第二次原規劃的 microbatch=1、accumulation=32，與實際執行不同；Notebook 顯示有效 batch=32、每 epoch 4,925 個 batches，修改前 config 是 4／8，因此實際設定記為 4／8。保留這項差異，不能把原規劃當作實際執行設定。原先 GPU 查詢是 Tesla V100-PCIE-32GB；未保有此次執行的時間或峰值顯存量測。

| Epoch | Train loss | Validation loss |
| --- | ---: | ---: |
| 1 | 7.1074 | 5.8701 |
| 2 | 5.5607 | 4.9281 |
| 3 | 4.5129 | 3.9557 |
| 4 | 3.7081 | 3.4719 |
| 5 | 3.3258 | 3.2711 |
| 6 | 3.0927 | 3.1576 |
| 7 | 2.9149 | 3.0725 |
| 8 | 2.7677 | 3.0261 |
| 9 | 2.6369 | 2.9914 |
| 10 | 2.5226 | 2.9793 |
| 11 | 2.4208 | **2.9729** |
| 12 | 2.3302 | 2.9735 |
| 13 | 2.2474 | 2.9789 |
| 14 | 2.1771 | 2.9799 |
| 15 | 2.1185 | 2.9876 |
| 16 | 2.0741 | 2.9865 |

| Validation whole-summary ROUGE-L F1 | 第一次 baseline | 第二次 |
| --- | ---: | ---: |
| Multi-News | 0.16148848969611843 | 0.21182063817977775 |
| PubMed | 0.1734313666436192 | 0.23347576121430874 |
| SummScreen | 0.1746072538724093 | 0.16549333501933902 |
| **加權** | **0.1688893933103769** | **0.2112172267615024** |

第二次加權結果較高，但 SummScreen 下降；同時更動模型、encoder 訓練與生成等因素，不能將差異歸因於單一設定。第 11 epoch 後 train loss 持續下降而 val loss 上升，支持加入停止準則；不能據此預測第三次的最佳 epoch。

兩次均維持 source=5120、target=512（含特殊 token）、最多生成 511 個新 token、seed=2026、FP16 AMP、線性 scheduler、warmup ratio=0.1、gradient clipping=1.0。第二次將 warmup 移至 config、optimizer 改為 encoder／decoder 分組並依 identity 去重，checkpoint 加入 FFN／生成模式 metadata；舊 checkpoint 缺欄位時仍回退到 FFN=`2×hidden`、sampling=True。這些行為保留。

## 第三次實驗：2026-12-16（已跑滿 20 epochs；2026-12-17 補記結果）

以第一次的小型 decoder 與凍結 encoder 為基礎，使用較第二次便宜的單 epoch 訓練設定，將 epoch 上限延長，觀察較長學習及適度 dropout 的效果。相較第一次每 epoch 成本不保證降低；本次實測的 epoch 耗時見下方，前兩次缺少同口徑時間，不能量化加速比例。

### 相對第一次 baseline：原本值 → 新值

| 項目 | 原本值 → 新值 |
| --- | --- |
| Encoder／tokenizer | `answerdotai/ModernBERT-base` → 同一指定預訓練資源 |
| Encoder 凍結／模式／encode | 完全凍結／eval／no_grad → 全部維持 |
| Encoder 內建 dropout | 預訓練設定 → 不修改 |
| Decoder 層數／hidden／FFN／heads | 4／768／1536／12 → 全部維持 |
| Embedding＋位置編碼後 dropout | 0.1 → **0.15** |
| Self-attention／cross-attention 內部 dropout | 0.1 → **0.15** |
| 兩種 attention 輸出 dropout | 0.1 → **0.15** |
| FFN dropout | 0.1 → **0.15**（位置不變） |
| Epochs 上限 | 10 → **20** |
| Decoder LR | `1e-4` → 維持 `1e-4` |
| Weight decay | 0.001 → 維持 0.001 |
| Batch／gradient accumulation／有效 batch | 4／8／32 → 全部維持 |
| 生成方式 | sampling（top-k=50、top-p=0.9）→ **第二次的 greedy** |
| Beam／重複限制 | 無 → 維持無；top-k／top-p 保留數值但 greedy 不使用 |
| Early stopping | 無 → **Validation token loss，patience=3，嚴格改善** |
| Best checkpoint | 最低 Validation token loss → 相同；相等不覆寫 best |
| Scheduler | 10 epochs 線性 warmup/decay → **按 20 epochs 上限建立** |
| 更新數／warmup 數（推導值） | 6,160／616 → **12,320／1,232**（Train=19,700，drop_last=False，每 epoch 616 updates） |
| Source／target／生成新 token 上限 | 5120／512／511 → 全部維持 |
| Seed／AMP／warmup ratio／gradient clipping | 2026／FP16／0.1／1.0 → 全部維持 |
| Decoder gradient checkpointing | 啟用 → 維持啟用；encoder 凍結不啟用 |
| Decoder 初始化 | 複製原預訓練 encoder embedding，其他層隨機初始化 → **維持 baseline 初始化方式**，建立全新 decoder，不讀入前次 decoder 權重；decoder embedding 與輸出投影仍共享 |
| Resume／輸出路徑 | False／原路徑 → 全部維持，**不載入第二次 checkpoint** |

目的與假設：延長排程讓 baseline 有更多學習機會；dropout 0.15 增加正則化，可能減少過擬合，也可能延緩收斂；greedy 降低生成抽樣波動；early stopping 在連續無改善時節省剩餘成本。以上是待驗證假設，不保證 loss 或 ROUGE-L 提升。本次同時改變排程、dropout、生成與停止方式，因此整體比較不能單獨量化 dropout 的因果效果。

### 完成紀錄（Notebook 訓練 cell 成功返回後自動更新）

<!-- EXPERIMENT_3_STATUS_START -->
執行狀態：完整跑滿 20 epochs。

最佳 Validation token loss：4.058345046667033（epoch 20）；Validation 加權 ROUGE-L F1：**0.16188415947239052**。
<!-- EXPERIMENT_3_STATUS_END -->

`val_loss < best_val_loss` 才算改善，等於也累計一次未改善；連續 3 個 epoch 未改善即停止，任何新的最低值會把計數歸零。每個 epoch 都先保存 `latest.pt`、必要時更新 `best.pt`、寫出完整 history 與 status，再判斷離開迴圈。

完成時 `status.json` 的 `state="trained"`、`completed=true`；另記 `early_stopped`、`stop_reason`、實際 `epoch`、上限 `epochs=20`、`best_epoch`、`best_val_loss`、patience 計數與 scheduler 步數。只有實際完成第 20 epoch 才寫「完整跑滿 20 epochs」，否則 README 記實際停止 epoch。若直接呼叫 `fit()` 而未執行 Notebook 的紀錄片段，需依 status 同步此處。目前 Notebook 完成紀錄目標已切到第四次區塊；本節保留第三次已取得的 loss 與評估數值，不由第四次覆寫。

### 實際結果與三次比較（2026-12-17 記錄）

證據來源：`checkpoints/history.csv`（20 列、完整精度 loss 與耗時）、`checkpoints/status.json`（完成狀態及最佳 epoch）、Notebook 的設定／參數統計、Training Loop、Validation ROUGE-L 與 Test 儲存訊息。本次只讀取既有紀錄並更新 README，沒有重新載入大型 checkpoint、訓練、評估或 Test 推論。

實際設定與上表一致：原 ModernBERT-base encoder 凍結，decoder 4／768／1536／12、dropout=0.15、LR=1e-4、weight decay=0.001、batch=4／accumulation=8、seed=2026、greedy、resume=False。Notebook 顯示 CUDA、Train=19,700、Validation=1,500；總參數 **216,062,208**、可訓練 **67,047,936**，與第一次相同。這是較少參數參與訓練，並沒有減少模型總參數量。

| 項目 | 實際紀錄 |
| --- | --- |
| 完成狀態 | `state=trained`、`completed=true` |
| 停止原因 | `max_epochs`；**完整跑滿 20 epochs**，`early_stopped=false` |
| 最佳 epoch | **20**（Validation loss 每個 epoch 都下降） |
| 最佳／最終 Validation loss | **4.058345046667033** |
| 最終 Train loss | **3.83276712414915** |
| Early stopping | patience=3；最後未改善計數=0，本次沒有省下 epoch |
| Scheduler 上限／warmup | 12,320／1,232 updates，維持 20 epochs 的排程 |
| Optimizer 的 encoder LR | history 每列皆為 0，與凍結設定一致 |
| 訓練產物 | best.pt、latest.pt、history.csv、status.json 均存在；未另讀兩個 .pt 的內部 metadata |
| Test 產物 | Notebook 已顯示 `Saved: result.csv`；沒有 Test 標籤或成績，不拿此檔選設定 |

逐 epoch 紀錄如下；顯示至小數 6 位，原始精度仍在 history.csv：

| Epoch | Train loss | Validation loss | 秒數（Train＋Validation token loss） |
| --- | ---: | ---: | ---: |
| 1 | 7.770964 | 6.684533 | 1290.53 |
| 2 | 6.378340 | 5.849893 | 1303.10 |
| 3 | 5.770537 | 5.396698 | 1299.14 |
| 4 | 5.374789 | 5.100727 | 1298.03 |
| 5 | 5.092665 | 4.879708 | 1300.21 |
| 6 | 4.878941 | 4.742735 | 1304.01 |
| 7 | 4.705870 | 4.598161 | 1291.71 |
| 8 | 4.562628 | 4.496707 | 1297.60 |
| 9 | 4.441712 | 4.416561 | 1294.72 |
| 10 | 4.338060 | 4.344078 | 1293.93 |
| 11 | 4.246120 | 4.281147 | 1294.99 |
| 12 | 4.166234 | 4.234813 | 1317.46 |
| 13 | 4.097003 | 4.195418 | 1308.22 |
| 14 | 4.036853 | 4.157217 | 1306.62 |
| 15 | 3.985721 | 4.127311 | 1302.78 |
| 16 | 3.940970 | 4.104655 | 1300.36 |
| 17 | 3.903759 | 4.090986 | 1298.70 |
| 18 | 3.873333 | 4.075256 | 1303.75 |
| 19 | 3.849560 | 4.063074 | 1297.76 |
| 20 | 3.832767 | 4.058345 | 1292.88 |

`seconds` 合計 **25,996.50 秒 ≈ 7 小時 13 分 16.5 秒**；平均 **1,299.83 秒 ≈ 21 分 39.8 秒／epoch**，範圍 1,290.53–1,317.46 秒。依 `src/train.py` 的計時位置，這包含 Train 與 Validation token loss，**不包含各 epoch 的 checkpoint／history／status 寫入、資料與模型載入、訓練後生成式 Validation 或 Test 推論**；因此不是整個 Notebook 的總牆鐘時間。先前口頭粗估 10–24 小時，現以這份實測取代；峰值顯存及獨立 ROUGE-L 評估耗時未記錄。先前查詢 GPU 為 Tesla V100-PCIE-32GB，Notebook 本身只記 device=cuda:0，未保存該次執行的完整硬體快照。

| Validation whole-summary ROUGE-L F1 | 第一次 | 第二次 | 第三次 | 第三次 − 第一次 | 第三次 − 第二次 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multi-News | 0.1614884897 | 0.2118206382 | 0.1705950408 | +0.0091065511 | -0.0412255974 |
| PubMed | 0.1734313666 | 0.2334757612 | 0.1539666135 | -0.0194647531 | -0.0795091477 |
| SummScreen | 0.1746072539 | 0.1654933350 | 0.1602974887 | -0.0143097652 | -0.0051958463 |
| **加權** | 0.1688893933 | 0.2112172268 | 0.1618841595 | -0.0070052338 | -0.0493330673 |

第三次完整精度：Multi-News=`0.17059504081460886`、PubMed=`0.15396661353008295`、SummScreen=`0.160297488672569`、加權=`0.16188415947239052`。依固定 0.4／0.4／0.2 權重重算，與 Notebook 的加權總分一致。

### 結果判讀：已確認與尚未確認

- **已確認**：相對第一次，最低 Validation token loss 由 4.493199 降至 4.058345（下降約 0.434854），但加權 ROUGE-L 由 0.168889 降至 0.161884（下降約 0.007005，約相對下降 4.15%）。Multi-News 小幅提升，PubMed 與 SummScreen 下降；本次沒有改善主要評估指標。
- **已確認**：第二次的加權 ROUGE-L 仍最高（0.211217）；第三次三個領域皆低於第二次，加權低約 0.049333。第二次權重目前未保留，README 的最佳歷史成績不代表可直接從現有 best.pt 恢復它。
- **已確認**：第三次 Train 與 Validation loss 全程下降，最後 19→20 epoch 的 val loss 只下降約 0.004729。沒有觀察到第二次那樣的 val loss 回升；early stopping 未觸發，不能宣稱它這次節省訓練成本。
- **解釋**：token loss 在正確摘要前文下計算；ROUGE-L 衡量模型使用自身前文生成的整篇摘要。兩者評估條件不同，所以較低 token loss 不保證較高 ROUGE-L。
- **尚未驗證**：不能斷言是 dropout=0.15 導致下降，也不能斷言繼續延長訓練就會改善。相對第一次還同時更動 scheduler、生成方式與 epoch 上限；尚未逐筆比較生成長度、重複或錯誤，也未比較多個 seed。本次沒有保存各 epoch 的生成式 ROUGE-L，因此無法判定 epoch 20 是否也是 ROUGE-L 最佳點。

### 補記第三次時的候選方向（歷史討論；後續已改採第四次方案）

| 優先順序 | 候選方向 | 動機／預期效益 | 成本與限制 |
| --- | --- | --- | --- |
| 1 | 固定第三次其餘設定，只將 decoder dropout **0.15 → 0.1**，從頭訓練 | 建立相同 20-epoch scheduler、greedy 與停止規則下的 dropout 對照，釐清增加 dropout 的效果 | 以本次實測估，20 epochs 的 Train＋val loss 約 7.2 小時，另加 I/O、載入與生成評估；可能提早停止，不保證分數提升 |
| 2 | 若希望折衷第二次的效果與成本，討論僅解凍 encoder 後段少量層，保留 4 層 decoder | 第二次全量微調組合的分數較高，但成本較大；局部微調值得作為另一個獨立實驗假設 | 層數、encoder LR 與運算預算需另行決定；成本待量測，不能把第二次提升全歸因於解凍 encoder |
| 3 | 在再次訓練前，先檢查固定少量 Validation 的生成內容與長度／重複情況 | 先找出 PubMed／SummScreen 的失分特徵，再決定是否值得訓練下一輪 | 不更新參數，成本較低；只用 Validation，不根據 Test 調整。本階段未執行此分析 |

以上保留補記第三次時提出的候選方案；後續使用者選擇以第二次架構為基礎，指定 20 epochs 與 dropout=0.2，第四次實際設定見文末，沒有採用此處 dropout=0.1 的對照方案。

本階段驗證：確認 history 有連續 1–20 epochs、逐 epoch Notebook loss 與 history 四位小數一致、最低 loss／best epoch／完成狀態一致，以及三領域加權計算正確；只修改 README。保留前兩次紀錄與本次全部產物，不新增作業無關檢查檔案。重現本次訓練可依下方手動順序及上方完整設定，但重新執行會覆蓋現有 checkpoints；本階段不重跑。

理解檢查：① 本次是否真的觸發 early stopping？② 為何 val loss 改善而 ROUGE-L 下降並不矛盾？③ 要比較 dropout，為何不能只拿第一次 10 epochs 的分數當唯一對照？

### 修改與自主決策

- `src/config.py`：還原 baseline 架構、凍結、LR、weight decay、batch，設定 dropout=0.15、epochs=20、patience=3。`ENCODER_LEARNING_RATE=1e-5` 僅保留介面相容，完全凍結時沒有 encoder optimizer group，不會更新。
- `src/transformer/Models.py`：註解明確說明保留 baseline 的 decoder 初始化方式；embedding 從原預訓練 encoder 複製到獨立參數，其餘層新初始化，不讀入前次 decoder，decoder embedding／output projection 仍共享。既有 frozen `train()` override、`encode()` 的 no_grad 已符合需求，因此沿用。沒有改 encoder dropout、mask、生成策略或預訓練來源。
- `src/transformer/Layers.py`、`SubLayers.py`：子層預設 dropout 也跟隨 config，避免直接初始化時殘留 0.1；模型建構一路明確傳入同一值。Eval 時所有 dropout 關閉，cache step 維持既有 eval 語意。
- `src/train.py`：新增嚴格比較的 patience、完成狀態與停止原因。每 epoch 先寫完產物才 break；scheduler 仍按上限建立。Optimizer 沿用 requires_grad 過濾及 identity 去重，這次僅有 decoder group。續訓分支可從 history 重建 patience，但本次明確 `resume=False`。
- `Lab7_text_summarization.ipynb`：模型參數明確讀 config、確認 hidden=768 及 encoder 凍結／eval，訓練明確傳入 patience、resume=False；成功返回後自動更新上方完成紀錄。準備階段保留第二次 outputs；本次手動執行已更新為第三次實際 outputs。Notebook 的 Hyperparameters Markdown 仍有「待執行／第二次」舊標記，與實際輸出不符；此次依要求只更新 README，應以本節來源及執行數值判讀。

本次不採用第二次的更大 decoder／encoder 微調，以符合成本與架構要求；也不做參數搜尋或測試集調參。曾考慮把 decoder embedding 也隨機初始化；核對「未指定項目沿用 baseline」後，保留原本的 embedding 初始化流程，避免增加額外比較因素。`LOSS_CHUNK_SIZE=64` 原程式未使用，不能視為已生效的優化。使用原輸出路徑，只有使用者之後手動呼叫 `fit(resume=False)` 才重設舊 best/latest/history/status；`result.csv` 直到手動執行 Test cell 成功才覆寫。這次沒有刪除任何既有產物。

### 準備階段的輕量驗證與限制（歷史紀錄）

實際檢查環境：`/root/venvs/torch-cu121/bin/python`，PyTorch `2.6.0+cu124`、Transformers `4.57.1`，CPU、單執行緒、離線。系統 `/usr/bin/python` 缺少 transformers，因此改用既有環境，沒有安裝套件。

輕量檢查腳本已依使用者要求移除，不屬於作業必要檔案；以下保留移除前已完成的驗證紀錄。動態檢查目前無法直接以原腳本重跑，訓練重現方式見下方 Notebook 手動執行順序。

已通過：

- 所有 src Python、當時的輕量檢查腳本與 Notebook code cells 的 AST 語法檢查；config／Notebook／fit 預設值的一致性，以及實際 4 層、768 hidden、1536 FFN、12 heads 的 decoder 建構。
- 小模型的 encoder requires_grad=False、train() 後仍 eval、encode 內梯度關閉且輸出無梯度、encoder checkpointing 關閉、encoder 內建 dropout 保持原值。
- Decoder 各 dropout=0.15、attention 內部 dropout=0.15、新 embedding 與 encoder 初值相同但 Parameter 獨立、共享 decoder 輸出權重、optimizer 僅完整涵蓋 trainable parameters 且不重複；greedy 的 cache／非 cache 結果相同，禁止 multinomial 時仍可生成。
- 合成 loss `[3,3,3,3]`：第 4 epoch 停止、best=1；`[5,6,5,4,4,4.1,4]`：改善歸零後第 7 epoch 停止、best=4；嚴格逐次下降序列：完整 20 epochs、best=20。每個 case 均核對 best/latest 實際儲存的 epoch 與權重、history 長度、status、上限 scheduler，以及 Notebook 更新 README 的實際停止文字。所有模擬產物只寫在 `/tmp` 暫存目錄。
- `result.csv` hash 未變；Notebook outputs 與修改前完全一致，沒有建立專案 `checkpoints/`。

失敗與修正：檢查腳本初次擷取 Notebook 紀錄片段時，分隔字串不完整造成 IndentationError；修正分隔字串後三組情境全部通過，屬檢查腳本問題，沒有啟動實際訓練。

以上是準備程式時的檢查：當時未執行訓練、完整評估、Test 推論、預訓練模型下載或套件安裝。其後使用者已手動完成第三次訓練、Validation ROUGE-L 與 Test 輸出，真實結果見上方；峰值顯存等未記錄資訊仍不能從合成檢查推斷。本次補記階段沒有重新執行這些工作。

### 重現本次實驗的手動執行順序（已完成，非要求立即重跑）

1. 使用既有 `torch-cu121` 環境的 Notebook kernel，**重新啟動 kernel**，從 Import Packages cell 開始依序執行。不需要重跑套件安裝；手動模型載入需要原 ModernBERT-base／tokenizer 可用。
2. 執行 Hyperparameters、Path & Config：確認 frozen=True、4／1536／12、dropout=0.15、epoch cap=20、patience=3、decoder LR=0.0001、有效 batch=32、sampling=False、output=`checkpoints/`。
3. 執行 Dataset & DataLoader，重建 Train／Validation dataset 與 loader（batch=4）。不要先執行 Test cell。
4. 執行 Load Model，建立原預訓練 encoder＋新 decoder；hidden 檢查必須為 768，encoder 全部凍結且 eval。不要載入第二次模型。
5. 執行 Training Loop（`resume=False`）。**此時才會覆寫原 checkpoints 輸出**。結束後確認 history、best/latest、status 與 README 的實際 epoch。若要再從頭跑，需重新啟動 kernel 並重建模型，不能直接重跑已訓練的 model。
6. 訓練完成後，才手動執行 Validation ROUGE-L cell，載入第三次 best.pt，以相同固定評估方式比較前兩次，將真實結果追加 README。
7. 最終設定確定後，才執行 Kaggle Submission cell，從 best.pt 產生 Test 預測並覆寫 `result.csv`。不利用 Test 結果反覆調參。

### 知識交付與下一步

優先讀：`config.py` → Notebook 的模型／訓練 cell → `Seq2SeqModel.train/encode` → `optimizer_parameter_groups` → `fit`。凍結權重、eval 及 no_grad 分別控制參數更新、dropout 行為與計算圖；三者各有用途。Patience 管理是否繼續訓練，best.pt 管理最後採用哪組權重，兩者不可混為一談。延長 scheduler 上限也會延長 warmup，前 10 epochs 的 LR 路徑並非 baseline 的直接延續。

理解檢查：

1. 為何 encoder 設 requires_grad=False 後仍要維持 eval 並在 encode 使用 no_grad？
2. 若 val loss 是 4.0、3.8、3.8、3.9、3.8，會在哪個 epoch 停止，best 來自哪個 epoch？
3. Early stopping 在第 8 epoch 結束時，為何 scheduler 仍須按 20 epochs 建立？
4. 為何 dropout 變大、val token loss 變低，都不能保證加權 ROUGE-L 上升？
5. Decoder embedding 與 output projection 共享權重，optimizer 為何只應加入一次？

第三次實驗與 Validation 已完成，無需重跑；第四次已依後續需求準備設定，結果仍待手動執行。

## 第四次實驗：2026-12-17（第二次架構＋加強正則化，待執行）

以目前最佳的第二次實驗（加權 Validation ROUGE-L **0.2112172267615024**）為基礎，不再以第三次凍結 encoder 的架構為起點。使用者指定 epoch 上限 **20**、decoder dropout **0.2**，允許合理調整其他參數。目標優先改善 Multi-News／PubMed 對加權總分的貢獻，不要求三領域各自都超越歷史最佳；但仍須記錄全部領域，依原評估權重決定整體是否改善。

### 相對第二次：原本值 → 第四次值

| 項目 | 第二次 → 第四次 | 理由 |
| --- | --- | --- |
| Encoder | ModernBERT-base 全量微調 → 維持 | 保留歷史最佳組合的表達能力；不從第三次 checkpoint 續接 |
| Decoder 層數／hidden／FFN／heads | 6／768／3072／12 → 維持 | 不再擴大架構，以第二次為基礎 |
| Decoder dropout | **0.1 → 0.2** | 依使用者指定，測試減輕後期過擬合；涵蓋 embedding＋位置編碼後、self/cross attention 內部與輸出、FFN |
| Encoder 內建 dropout | 原預訓練設定 → 不修改 | 分開控制自訂 decoder 的正則化 |
| Epoch 上限 | **16 → 20** | 依使用者指定，允許較強 dropout 的模型有更多學習時間 |
| Early stopping | 無 → **Validation token loss，patience=3** | 嚴格低於歷史最低值才歸零；連續 3 個 epoch 未改善就停止 |
| Encoder LR | **1e-5 → 5e-6** | 自主選擇較小的更新幅度，測試是否改善泛化；效益尚未驗證 |
| Decoder／output projection LR | 2e-4 → 維持 | 保留新 decoder 的第二次學習設定，不同時降低兩組 LR |
| Weight decay | 0.01 → 維持 | 第二次已較 baseline 強，這輪不再疊加更高 weight decay |
| Batch／accumulation／有效 batch | 4／8／32 → 維持 | 與第二次實際執行一致 |
| Warmup／scheduler | ratio=0.1、16-epoch 線性排程 → ratio 維持，按 **20-epoch 上限**建立 | Train=19,700 時總 updates **9,856 → 12,320**，warmup **985 → 1,232**；不是把原 16-epoch 模型接著跑 |
| Gradient checkpointing | Encoder＋decoder 啟用 → 維持 | 全量微調時控制 activation 記憶體；`use_reentrant=False` |
| 生成方式 | Greedy → 維持 | 不用 sampling、beam search 或重複限制；生成上限仍 511 新 token |
| Source／target 上限 | 5120／512 → 維持 | 不額外截短 SummScreen，也不更改資料或評估標準 |
| Seed／AMP／gradient clipping | 2026／FP16／1.0 → 維持 | 使用既有設定 |
| 初始化／resume | 原預訓練 encoder＋新 decoder／False → 維持 | Decoder embedding 沿用 baseline 的原 encoder embedding 複製初始化，其他 decoder 層重新初始化；不載入第二或第三次權重 |
| 輸出 | 原 checkpoints/、result.csv → 維持 | 現在保留第三次產物；之後手動執行新訓練時才重設 best/latest/history/status |

從目前第三次 config 切換的實際差異：decoder **4→6 層**、FFN **1536→3072**、dropout **0.15→0.2**、encoder **凍結→全量微調**、encoder LR **未啟用→5e-6**、decoder LR **1e-4→2e-4**、weight decay **0.001→0.01**；20-epoch 上限與 patience=3 不變。Notebook 已移除「encoder 必須凍結／eval」的第三次專用斷言，改為核對 config 指定的可訓練狀態與模式。

### 領域取捨與自主決策

作業評估權重固定 **0.4×Multi-News＋0.4×PubMed＋0.2×SummScreen**，沒有修改。相同的分數變化量下，前兩個領域各自的總分影響是 SummScreen 的兩倍。例如 SummScreen 下降 0.01，需要 Multi-News 或 PubMed 其中一個上升 0.005 才剛好抵銷；仍須看實際加權總分，不能完全忽略 SummScreen。

Train 原本已有 Multi-News 9,000、PubMed 9,000、SummScreen 1,700，前兩者合占 **約 91.4% 的樣本數**。本輪維持全部 Train 與原本 shuffle，不額外過採樣、移除領域或改寫 loss 權重。注意現有 loss 是按有效 target token 數正規化，不等同按領域樣本數或評估權重直接加權。這組正則化／LR 修改也不會自動只提升前兩個領域。

選擇保留第二次的大 decoder 與全量微調，因為第二次是已觀察到的最佳整體組合；這不代表已證明某個單一元件造成提升。考慮過再提高 weight decay、縮短輸入、改抽樣比例或繼續加大 decoder，這輪先不採用，避免缺乏依據地增加成本或改變資料分布。使用者允許多參數變動，因此增加 encoder LR 調整；本次是整組改良嘗試，**不能單獨歸因 dropout 的因果效果**。

### 第四次完成紀錄（待手動執行）

<!-- EXPERIMENT_4_STATUS_START -->
執行狀態：Early stopping：實際停止於 epoch 19 / 20（未跑滿）。

最佳 Validation token loss：2.9881647424（epoch 16）；Validation ROUGE-L：待執行。
<!-- EXPERIMENT_4_STATUS_END -->

沿用最低 Validation token loss 保存 best.pt；即使提早停止，也先保存最新 checkpoint、完整 history 與完成 status，再結束。Scheduler 依 20 epochs 建立；只有實際完成 20 才稱跑滿，否則 README 記實際停止 epoch。Early stopping 可能節省第二次那種後期無改善的成本，但不保證本輪會觸發，也不保證選出的 token-loss 最佳點就是 ROUGE-L 最佳點。

### 修改、檢查與限制

- `src/config.py`：第四次的架構、全量微調、dropout、LR、weight decay。模型 constructor 與 fit 預設值讀取同一 config；optimizer 仍只收 requires_grad=True 的參數，encoder／decoder 兩組 LR 且依 identity 去重。
- `Lab7_text_summarization.ipynb`：顯示兩組 LR、明確傳入 config 模型參數、核對 encoder 可訓練狀態與 decoder 維度；訓練仍明確 `resume=False`。完成後改寫 **第四次** README status 標記，不會覆寫第三次紀錄。原有第三次 outputs 全部保留並明確標記為舊結果。
- `src/train.py`、模型實作、dataset、evaluate 與 predict_test 未修改；沿用既有全量微調路徑、early stopping、mask、KV cache、checkpoint 重建與固定評估方式。沒有新增專案 checks/ 或其他實驗檔案。

離線輕量檢查已通過（既有 `/root/venvs/torch-cu121/bin/python`，PyTorch 2.6.0+cu124、Transformers 4.57.1，CPU，單執行緒；檢查腳本僅放 `/tmp`）：

- 所有 src 與 Notebook code cells AST 語法；config、模型／fit 預設值、Notebook 明確參數一致。使用 meta device 核對實際 **6 層／768 hidden／3072 FFN／12 heads** decoder，未配置完整預訓練權重。
- 極小、隨機初始化的離線 ModernBERT＋假 tokenizer：encoder train 模式、所有參數可訓練、encode 內梯度開啟、輸出需要梯度，encoder／decoder checkpointing 啟用；encoder 內建 dropout 不變，自訂 decoder 各處 dropout=0.2。
- Optimizer 兩組 LR 分別為 decoder=2e-4、encoder=5e-6，完整涵蓋可訓練參數且不重複，decoder embedding／output projection 共享，encoder embedding 為獨立參數；greedy 的 cache／非 cache 小輸入結果一致。
- 將 Notebook 的 fit 完全替換為 stub，分別模擬第 14 epoch 提早停止與跑滿 20 的完成紀錄，確認只更新第四次 README 區塊。沒有執行真實 fit/run_epoch 或 backward；early stopping 訓練邏輯沿用第三次已通過的合成序列檢查。
- 既有第三次 Notebook outputs 未變，history/status/result.csv hash 未變，兩個 checkpoint 的大小及修改時間未變；訓練／評估實作檔 hash 未變。暫存檢查初次因小模型 FFN 縮為 48 而不符 Notebook 的 3072 斷言，改用本輪 FFN 後全部通過，沒有修改正式程式以繞過斷言。

本輪未訓練、未完整評估、未做 Test 推論、未下載模型或安裝套件。尚未驗證整組設定的實際泛化、AMP／GPU 顯存峰值或耗時；全量微調與大 decoder 的成本預期高於第三次，**不能套用第三次 7.2 小時的總時間估計**，也不能在缺少第二次計時的情況下給出可靠總時數。先以實際第一個 epoch 的 seconds 更新估計。

### 第四次手動執行順序

1. 使用既有 torch-cu121 kernel，**重新啟動 kernel**，由 Import Packages 開始，避免舊 config／model cache。
2. Hyperparameters、Path & Config：確認 **freeze=False、6／3072／12、dropout=0.2、cap=20、patience=3、decoder LR=0.0002、encoder LR=0.000005、weight decay=0.01、batch=4×8、sampling=False**。
3. 重建 Train／Validation dataset 和 DataLoader，再執行 Load Model。Encoder 使用原 ModernBERT-base 預訓練權重，decoder 重新初始化。此時只建立模型，不載入第二或第三次 checkpoint。
4. 執行 Training Loop（resume=False）；**此時才覆寫原 checkpoints 產物**。README 已保存第三次 loss、分數與時間；若還需要其權重，執行前自行保留，這次沒有刪除或搬移任何權重。每 epoch history 記兩組 LR 與耗時；結束確認 best/latest/history/status 和第四次實際停止 epoch。
5. 訓練完成後手動執行完整 Validation ROUGE-L，將三領域與加權結果追加本節，主要比較第二次的 0.2112172268；對 PubMed／Multi-News 分別檢查改善與加權淨效益。
6. 最終設定確定後才執行 Test Submission。不要用 Test 輸出或成績選擇訓練參數。

知識重點：提高 dropout 在訓練時增加正則化、eval 時關閉；較低 encoder LR 控制預訓練表示的更新幅度；20-epoch scheduler 與 early stopping 分別控制 LR 路徑與何時停止。下一階段先執行這組既定設定，再依 Validation 結果決定後續，不進行無目的搜尋。

理解檢查：① 為何本輪全量微調 encoder 不能沿用第三次的 eval／no_grad？② 為何固定評估權重下，不能完全忽略 SummScreen 的退步？③ 同時改 dropout、encoder LR 與 scheduler 後，能否把結果全歸因於 dropout？


### 第四次 Load Model cell 修正（2026-12-17）

使用者執行 Load Model cell 時回報錯誤。檢查發現新增的模式斷言順序有問題：Transformers 的 `from_pretrained()` 預設返回 eval 模式的 encoder，但原 cell 在沒有先呼叫 `model.train()` 時，就斷言全量微調的 encoder 已是 train 模式。requires_grad=True 與 train/eval 是不同狀態，不能互相推論。使用者尚未提供 traceback，以下是已確定、且能重現的該 cell 問題。

修改位置：Notebook 的 Load Model cell，在 `Seq2SeqModel(...).to(device)` 後、模式斷言前新增 **`model.train()`**。訓練迴圈原本也會呼叫 train；這次將初始化檢查前的模式設定補齊。未修改架構、dropout、兩組 LR、epochs 或其他第四次設定，也未訓練或執行完整評估。

驗證：在 `/tmp` 暫存腳本中，以本地隨機的 1 層、hidden=768 encoder、假 tokenizer，mock `AutoModel.from_pretrained()` 返回 eval 狀態，不讀取或下載預訓練權重；decoder 使用第四次實際 6 層／FFN 3072／dropout 0.2。舊 cell 的 AssertionError 成功重現；修正後完整 Load Model cell 與各斷言通過，train/eval 切換、凍結 encoder 時 train() override 仍保持 eval，src 與所有 Notebook code cells 的 AST 語法通過。無 backward、資料讀取、Test 推論或套件安裝，未新增專案檢查檔案。

原先輕量檢查使用 from_config 建立的小 encoder，其初始模式與 from_pretrained 不同，因此漏測了此路徑；這次補上預訓練載入模式的模擬。修正只涉及 Notebook 與本紀錄，不需要重建 Dataset；確認 Hyperparameters 已顯示第四次設定後，重跑修正後 Load Model，再進入 Training Loop。若仍報錯，需保留錯誤類型與指向的行以核對是否另有問題。

理解檢查：① requires_grad=True 是否代表模組一定處於 train 模式？② 為何從預訓練權重載入後要明確設定模式？③ 為何全量微調時應啟用 train，而凍結 encoder 的 train() override 仍要維持 eval？
