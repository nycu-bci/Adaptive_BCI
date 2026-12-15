# 偏誤回饋實驗：Unity Editor 設定步驟

適用分支：`biased-feedback`。程式碼已經寫好（`MITaskController.cs`、`BrainVote.cs`、
`SongSelectMenu.StartTask()`、`SceneLoaderManager.LoadTaskStage()`），這份文件只列出要在 Unity Editor 裡手動做的事。
做完之後，請把新增和改動的 `.unity` / `.meta` 檔 commit 到 `biased-feedback`。

## 1. 建立 MI_Task 場景

1. 用 Unity Hub 開 `unity_noVR`（確認 git 在 `biased-feedback` 分支）。
2. 在 Project 視窗打開 `Assets/Scenes/MI_v2.unity`。
3. `File > Save As...`，存成 `Assets/Scenes/MI_Task.unity`（名稱要完全一樣，`Config.task_scene = "MI_Task"`）。
4. 在 MI_Task 的 Hierarchy 裡，把下面四個物件的勾勾取消（停用，不要刪）：
   - `Audio_cube_spawner`（不產生方塊、不播歌）
   - `Score_Canvas`（不顯示分數）
   - `Speaker`
   - `env` ▸ `fixation`（原本的 3D 白色十字；它的左右臂由 TCP 上的 ScaleRangeController 用 BeatSaber 的
     未加權、平滑計算充電，會和 MITask 的藍色充電矛盾。`env` 其他部分是背景，保留）
5. 下面這些物件保持啟用，不要動：
   - `GameManager`（上面有 TimeLogger 和 SceneLoaderManager）
   - `TCP`（TCP_Client）
   - `auto_saber`（TimeLogger 啟動時需要 AutoSaber.instance；沒有方塊時光劍不會揮）
   - `UnDestroyData`、`Manager`、`Player` / 相機
   - 隱藏光劍：在 Hierarchy 展開 `auto_saber` ▸ `SaberL`，點選 `LeftSaber`，
     在 Inspector 最上方取消名稱左邊的勾勾；`SaberR` ▸ `RightSaber` 做同樣的事。
     刀身 mesh 和拖尾都在這兩個物件底下，沒有腳本直接引用它們。
     不要停用 `auto_saber`、`SaberL`、`SaberR`：AutoSaber 的 Saber L / Saber R
     欄位指向 `SaberL` / `SaberR`，程式會移動它們。按 Play 確認看不到光劍、Console 沒有紅字。
6. GameManager 的 `Now Stage` 不用改。
7. `GameObject > Create Empty`，命名為 `MITask`，在 Inspector 按 `Add Component`，加入 `MITaskController`。
   - 預設值就是實驗設定：每手 24 個 trial、同手最多連續 3 次、cue 1 s、MI 4 s、結果 1 s、休息 2–3 s。
   - `Auto Return To Lobby` 保持勾選：最後一個 trial 後顯示「Done」，3 秒（`End Delay`）後自動回 Lobby。
   - 建立畫面物件：在 `MITaskController` 元件標題列右邊的 ⋮（或在元件標題上按右鍵）選「建立畫面物件」。
     `MITask` 底下會多出這些一般的場景物件：
     `MITaskCanvas` ▸ `Glow`、`Stimulus` ▸ `Bar` / `RightTriangle` ▸ `Fill` / `LeftTriangle` ▸ `Fill`、`Info`。
     第一次按的時候會建立三角形圖檔 `Assets/Material/UI/MITaskTriangle.png`（之後重複使用）。
   - 調整位置和大小：在 Hierarchy 選 `Stimulus`，滑鼠移到 Scene 視窗按 F，畫面就會跳到刺激那裡
     （Overlay 畫布在 Scene 裡很大，開 2D 模式比較好操作）。用 Rect Tool（快捷鍵 T）拖 `Bar`、`RightTriangle`、
     `LeftTriangle`，或拖 `Stimulus` 整組移動。`LeftTriangle` 的 Scale X 是 -1（鏡像），不要改成正的；
     `Fill` 會跟著三角形，不用動。光暈會自動跟著形狀重算。
   - 顏色、光暈、時間都改 `MITaskController` 的欄位。物件自己的顏色和勾選狀態會被程式覆蓋，所以不要在物件上改顏色。
     `Glow` 底下的光暈是程式產生的，不會存進場景，Hierarchy 也看不到，不要在 `Glow` 底下放東西。
   - `MITaskCanvas` 的 Canvas `Sort Order` 是 -1：畫在暫停選單（0）和淡入淡出畫布（1）下面，ESC 暫停時選單不會被直條蓋住。
   - 再按一次「建立畫面物件」會刪掉舊的 `MITaskCanvas` 重建，位置和大小回到預設值（可以 Ctrl + Z 復原）。
   - 沒有畫面物件就按 Play：Console 會出現紅字提醒，任務不會開始。
   - 編輯模式預覽：不用按 Play，Game 視窗就會顯示 `Preview Screen` 選的畫面（Rest / Cue / MI / Success / Fail），
     直接畫在上面這些物件上。`Preview Left` 選左或右，`Preview Charge` 是 MI 預覽的充電量。
     改顏色或光暈時畫面會即時更新；按 Play 後才是真正的任務畫面。
   - 光暈（光劍質感）：`Glow` 開關、`Glow Radius`（光暈寬度，預設 10 px）、`Glow Strength`（濃度，預設 0.35）。
   - 背景就是場景原本的樣子；只畫中間的直條和三角形，全部是實心、沒有外框，三角形貼著直條。
     白色直條（取代原本的白色十字）和兩側深灰色三角形一直都在；cue 時提示那一側的三角形變白；
     cue 變回灰色就是開始想像，MI 期間藍色從直條往外填（只算 START 之後收到的判決：一開始是空的，隨判決累積長大，收滿 100 個後就等於投票的加權領先幅度）；結果畫面直條和解碼那一側的三角形變綠或紅。
     顏色可在 `Bar Color` / `Cue Color` / `Idle Color` 等欄位調整。
   - `Result Show Other Side` 預設勾選：結果畫面另一側保留灰色三角形。
     取消勾選就只顯示解碼那一側（和草圖一樣）。
8. 存檔（Ctrl + S）。

## 2. Build Settings

1. `File > Build Settings...`
2. 把 `Assets/Scenes/MI_Task.unity` 拖進 `Scenes In Build`，確認有勾選。
3. 現有的 `Lobby`、`MI_v2` 保持勾選。`MI_Cross` 之後會刪，現在不用管。

## 3. 大廳（Lobby）加「MI 任務」按鈕、移除 Adaptive / Static

1. 打開 `Assets/Scenes/Lobby.unity`。
2. 在 Hierarchy 找到現有的開始按鈕。它的物件名稱是 `Start`（`startButton` 是程式裡的欄位名稱），路徑是
   `Song Select UI` ▸ `Canvas` ▸ `Image` ▸ `Horizontal` ▸ `infoR` ▸ `Song` ▸ `Content` ▸ `Back` ▸ `Elements` ▸ `Start`。
   大廳裡還有好幾個也叫 `Start` 的物件，最穩的找法：選 `Song Select UI`，在 SongSelectMenu 元件的
   `Start Button` 欄位單擊欄位裡的值，Hierarchy 會標出正確的按鈕。選它後按 Ctrl + D 複製一個。
3. 新按鈕會出現在 `Start` 正下方（`Elements` 有 Vertical Layout Group，會自動排位置，不用移動）。
   把它改名為 `MI Task`，文字（子物件 `Text (TMP)`）改成「MI 任務」，並把 Font Asset 換成
   `Assets/Fonts/chinese/I`：原本的 Roboto-Light SDF 沒有中文字，「任務」會變成方框。
4. 新按鈕 Inspector 的 `Button > On Click ()`：
   - 刪掉複製過來的事件（如果有）。
   - 按 `+`，從 **Hierarchy** 把啟用中的 `Song Select UI`（有 `Song Select Menu (Script)` 的那個；另一個同名的是停用的）
     拖進欄位，函式選 `SongSelectMenu > StartTask ()`。不要從 Project 視窗拖 `SongSelectMenu.cs`：
     那樣選單裡只有 MonoScript，找不到 StartTask。
   - 注意：原本的開始按鈕是在程式裡用 `AddListener(StartGame)` 綁定的，複製出來的按鈕不會自動帶這個綁定，
     所以只要在 On Click 加 `StartTask` 就好。
5. 停用顯示 Adaptive / Static 的物件：`Song Select UI` ▸ `Canvas` ▸ `Condition`（文字在它底下的 `Text (TMP)`，
   也就是 `condition_text` 欄位指向的那個），以及切換它的按鈕 `Song Select UI` ▸ `Canvas` ▸ `ChangeCondition`。
   在 Inspector 取消名稱左邊的勾勾即可。
   受試者看不到組別名稱（盲化）；組別由 Python 的 `--group` 決定。
6. 存檔。

## 4. 測試（請截圖給我）

1. 開 Python：
   `python python/main_start.py --subject 99 --session 1 --group adaptive --bias left`
2. Unity 按 Play，在大廳按「MI 任務」。
   - 這時排程是輔助校正，Python 會警告「場景和排程不符」，這個 run 會標記為無效：這是預期的，用來確認判斷有效。
3. 跑 2–3 個 trial 後按 ESC，在暫停選單按回大廳（Python 會記錄這個 run 結束）。
4. 請截圖：Cue、MI（藍色充電）、成功、失敗各一張，以及 Python 終端機上 `CUE / START / CUT / RESULT / END` 的訊息。
5. 測完把 `real_time_data/sub99` 刪掉，免得和正式資料混在一起。

## 5. Commit

`biased-feedback` 分支上，commit 這些檔案：

- `unity_noVR/Assets/Scenes/MI_Task.unity`、`MI_Task.unity.meta`
- `unity_noVR/Assets/Scenes/Lobby.unity`
- `unity_noVR/ProjectSettings/EditorBuildSettings.asset`
