# 📘 Homework 3: DQN 及其變體完全解析與實作手冊

本資料夾 (`hw3`) 包含了 **Deep Reinforcement Learning in Action** 第 3 章 Deep Q-Learning (DQN) 演算法的基礎重現、理解分析、與進階強化變體的完整作業程式碼與報告。

---

## 📂 專案檔案清單與功能說明

| 檔案名稱 | 核心功能與實作內容 | 目標模式 (Mode) |
| :--- | :--- | :--- |
| `GridBoard.py` | 網格環境基底組件，負責處理物件定義與底層矩陣渲染。 | 通用 |
| `Gridworld.py` | Gridworld 遊戲主邏輯，支援靜態、玩家隨機、與全隨機等配置。 | 通用 |
| `hw3_1_naive_dqn.py` | 實作原生 DQN (即時線上學習) 與引入**經驗回放緩衝區 (Experience Replay)** 的基礎 DQN。 | `static` (靜態模式) |
| `hw3_2_enhanced_dqn.py` | 實作與比較 **Double DQN** (解耦目標估計) 與 **Dueling DQN** (拆分價值/優勢架構)。 | `player` (玩家隨機) |
| `hw3_3_lightning_dqn.py` | 使用 **PyTorch Lightning** 重構，並整合梯度裁剪、排程器與軟更新穩定技巧。 | `random` (隨機模式) |
| `hw3_4_rainbow_dqn.py` | 加分題：結合 PER、NoisyNets、Dueling 與 Double 核心機制的 **Rainbow DQN** 實作。 | `random` (隨機模式) |
| `README.md` | 本文件，包含完整對話紀錄、理解報告、演算法對比分析與實作細節說明。 | 說明文件 |

---

## 💬 ChatGPT 深度對話紀錄與概念釐清

為了深入理解 DQN 的核心運作機制，以下記錄了與 AI (ChatGPT) 針對關鍵技術細節的釐清問答：

### ❓ Q1: 為什麼標準的 Q-Learning 或原生 DQN 在面對複雜或非平穩環境時容易不穩定甚至發散？
**💡 AI 解答：**
原生 DQN 面臨兩個主要理論挑戰：
1. **樣本高度時間相關性 (Highly Correlated Samples)：** 強化學習的軌跡是由序列狀態組成的 $(S_t, A_t, R_{t+1}, S_{t+1})$。若直接使用連續收集的樣本進行梯度下降，網路容易對局部軌跡過擬合，破壞獨立同分佈 (i.i.d.) 假設。
2. **移動的目標 (Moving Targets)：** 在標準更新中，損失函數基於目前的 $Q(s, a; \theta)$ 與目標 $Y = R + \gamma \max_{a'} Q(s', a'; \theta)$。由於目標值本身也依賴相同的參數 $\theta$，每次更新參數時，目標會跟著劇烈變動，導致訓練如同「追逐自己的尾巴」般震盪。

### ❓ Q2: 經驗回放緩衝區 (Experience Replay Buffer) 具體如何解決上述問題？
**💡 AI 解答：**
經驗回放緩衝區透過儲存過去的轉移經驗，並在訓練時隨機抽取**小批次 (Mini-batch)** 進行學習，帶來三大優勢：
- **打破時間相關性：** 隨機取樣讓相鄰時間點的轉移被打散，使輸入訓練網路的資料更接近獨立同分佈。
- **提升樣本效率 (Sample Efficiency)：** 每個轉移經驗都能被重複抽樣學習多次，而不是用過即丟。
- **平滑資料分佈：** 混和多種策略收集到的歷史經驗，防止網路因單一近期的次優策略而陷入崩潰。

### ❓ Q3: 在 PyTorch 程式碼中，計算 $Q$ 目標值時加上 `detach()` 或宣告 `torch.no_grad()` 的核心作用為何？
**💡 AI 解答：**
在計算目標值 $Y = R + \gamma \max Q(S_{t+1})$ 時，目標 $Y$ 在優化過程中應被視為一個**純量常數 (Constant Scalar Target)**。
- 使用 `torch.no_grad()` 能告知 PyTorch 計算圖引擎不要追蹤這段運算的梯度，大幅節省記憶體並加速前向傳播。
- 呼叫 `.detach()` 則是從現有的計算圖中截斷該張量，確保呼叫 `loss.backward()` 時，梯度只會回傳並更新當前評估動作的 $Q$ 網路參數，而絕對不會錯誤地流向計算下一個狀態目標值的網路。

---

## 🧠 HW3-1 理解報告：原生 DQN 與經驗回放

### 1. 靜態模式 (`static`) 的特性
在 `static` 模式中，Gridworld 的起始狀態完全固定：玩家始終在 $(0,3)$，目標在 $(0,0)$，陷阱在 $(0,1)$，牆壁在 $(1,1)$。這是一個極度平穩且決定性的短步數環境。

### 2. 原生 DQN (Naive DQN) 實作機制
原生 DQN 每次在環境中走一步，便立刻拿當前的轉移 $(s, a, r, s')$ 更新一次權重。
- **優點：** 在靜態且簡單的環境中，由於軌跡固定，模型能迅速記住通往目標的最短路徑。
- **缺點：** 缺乏回放機制，權重更新極易受單一步驟回報的干擾。

### 3. 經驗回放緩衝區實作
使用 Python 內建的 `collections.deque(maxlen=1000)` 作為定長隊列：
```python
# 核心取樣邏輯範例
if len(replay) > batch_size:
    minibatch = random.sample(replay, batch_size)
    # 拆解 state, action, reward, next_state 並組合為 Tensor 進行平行運算
```
- **結論：** 雖然在靜態環境下原生 DQN 即可收斂，但引入經驗回放後的損失下降曲線明顯更加平滑穩定，並為後續動態環境奠定了成功的基礎。

---

## ⚖️ HW3-2 強化 DQN 變體深度對比 (`player` 模式)

在 `mode='player'` 配置下，玩家的初始位置在每次重置時都會隨機出現在網格的任一合法空白處，這要求網路學習全局的空間泛化能力。

### 1. Double DQN (雙重 Q 學習)
**改進痛點：** 原創 DQN 的目標值使用 $\max_{a'} Q(s', a'; \theta)$，由於評估和選擇使用相同的網路，常因為隨機雜訊導致**過度估計偏差 (Overestimation Bias)**。
**解法機制：** 將動作選擇與動作評估完全解耦。
- **線上網路 ($\theta$)** 負責選出下個狀態的最佳動作：$a^* = \arg\max_a Q(s', a; \theta)$
- **目標網路 ($\theta^-$)** 負責給出該動作的客觀價值估計：$Y = R + \gamma Q(s', a^*; \theta^-)$
- **效果：** 避免價值函數盲目膨脹，在初始位置多變的環境下策略更加精準。

### 2. Dueling DQN (競爭網路架構)
**改進痛點：** 在許多狀態下，無論採取何種動作，狀態本身的基礎價值都是低(或高)的。標準網路必須針對每個 $(s,a)$ 對獨立學習。
**解法機制：** 在網路架構末端拆分為兩個獨立流：
- **狀態價值流估計 $V(s)$：** 衡量身處該狀態的好壞程度。
- **優勢函數流估計 $A(s, a)$：** 衡量在該狀態下執行特定動作相比於平均動作的額外優勢。
兩者透過聚合模組結合，並強制減去平均優勢以保證**可識別性 (Identifiability)**：
$$Q(s, a) = V(s) + \left( A(s, a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s, a') \right)$$
- **綜合比較：** 在 `player` 模式中，Dueling DQN 能夠極快學習到接近目標或陷阱的通用狀態價值，收斂速度與最終勝率表現均優於或高度匹敵 Double DQN。

---

## 🔁 HW3-3 PyTorch Lightning 實作與隨機模式訓練技巧

當環境升級為全隨機配置 (`mode='random'`) 時，目標、陷阱、牆壁與玩家每次均隨機散佈，探索與收斂難度劇增。我們將模型重構為乾淨的 **PyTorch Lightning Module**，並整合以下關鍵優化技巧：

### 1. 架構重構優勢
定義 `DQNLightning` 類別繼承自 `pl.LightningModule`，將資料流 (`RLDataset` 封裝緩衝區)、模型定義、環境互動 (`on_train_batch_start`) 與訓練邏輯高度解耦，程式碼極具擴展性。

### 2. 訓練穩定化技巧 (Training Stabilization Tips)
- **梯度裁剪 (Gradient Clipping)：** 透過設定 `trainer = pl.Trainer(gradient_clip_val=1.0)`，自動將過大的梯度截斷，防止因極端隨機佈局產生高額 TD Error 導致權重爆炸。
- **學習率排程器 (LR Scheduling)：** 在 `configure_optimizers` 中回傳 `StepLR` 排程器，使訓練前期的較大學習率促進快速探索，後期學習率衰減以幫助策略細緻微調。
- **目標網路軟更新 (Soft Target Updates)：** 捨棄每隔固定步數覆蓋目標網路的硬更新，改採每步微量混合的軟更新：
  $$\theta^- \leftarrow \tau \theta + (1-\tau)\theta^- \quad (\text{設定 } \tau=0.005)$$
  這能讓目標價值變化極為平滑，大幅抑制了隨機模式下的策略崩潰。

---

## 🌈 HW3-4 (加分題) Rainbow DQN 拆解與全隨機解法

**Rainbow DQN** 是 DQN 家族技術大成之作。為了在高難度的隨機模式中展現最強表現，我們在 `hw3_4_rainbow_dqn.py` 中整合了以下核心組件：

### 1. 整合核心模組拆解
1. **Double Q-Learning 機制：** 消除目標過估計偏差。
2. **Dueling 競爭架構：** 加速狀態通用價值推導。
3. **NoisyNets (參數化噪聲探索)：** 實作自訂的 `NoisyLinear` 層替換標準的 `nn.Linear` 隱藏層。透過將權重建模為 $\mu + \sigma \odot \epsilon$，網路在每次前向傳播時自帶隨機擾動，完美取代傳統手動調參且缺乏方向性的 $\epsilon$-greedy 隨機亂走策略。
4. **優先級經驗回放 (Prioritized Experience Replay, PER)：**
   - 轉移經驗存入時附帶初始最高優先度。
   - 採樣機率正比於絕對 TD Error：$P(i) \propto |\delta_i|^\alpha$。
   - 透過乘上**重要性採樣權重 (Importance Sampling weights)** $w_i \propto (N \cdot P(i))^{-\beta}$ 來消除非均勻採樣對梯度方向造成的統計偏差。

### 2. 執行與分析結論
Rainbow DQN 透過多方強化相輔相成，在面對完全隨機迷宮時，展現出極致的探索效率與卓越的穩健收斂能力，是 DQN 體系中應對動態離散動作環境的最佳典範。

---

## 🚀 執行方式指引

確認環境安裝妥 PyTorch 相關套件後，請於命令列進入 `hw3` 目錄直接執行各獨立程式碼：

```bash
# 執行 HW3-1 原生與回放測試
python hw3_1_naive_dqn.py

# 執行 HW3-2 強化 DQN 變體對比
python hw3_2_enhanced_dqn.py

# 執行 HW3-3 PyTorch Lightning 模組化訓練
python hw3_3_lightning_dqn.py

# 執行 HW3-4 Rainbow DQN 終極整合實作
python hw3_4_rainbow_dqn.py
```
