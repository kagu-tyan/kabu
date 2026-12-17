# BOSS 研究知識搭載 AI — 試験版
既存の自律型トレーダー（run_mt5_demo_trader.py）やBOTHの保存物は変更しない。新しいスクリプトはMT5のデモ口座を読み取るだけで、注文送信・既存口座の決済・既存学習DBへの書き込みを一切実装していない。

## Windows PowerShell（株プロジェクトのルート）
過去の相場研究で使用したデータが元の相対パスに存在すること。研究コードのV61ローダー由来のデータ読み込みを利用する。2026年の未完了の年間データは学習に入れず、2016–2025年の過去データで係数を作る例：

```powershell
.\.venv\Scripts\python.exe -u scripts\train_boss_physics.py --through-year 2025
```

既存モデルを上書きしない。必要なら --output で別パスを指定する。
研究データに欠損・欠落ファイルがあれば停止して調査する。元の学習コードと同じM1終値、15分アンカー、先行60分、年境界の成熟条件、リッジ罰則10（切片除外）を利用。学習係数や元の相場データはGitHubに置かない。

デモMT5を起動済みの状態でまず、APIなしの診断を行う（現在のブローカー時差が+2の場合）：

```powershell
.\.venv\Scripts\python.exe -u scripts\run_boss_ai_paper.py --login 400109406 --offset 2 --physics-only
```

activity_status=available を確認。MT5の時差・tick取得を検証する。MID確定足だけを回帰モデルに入れる。時刻が合わない、データがない、予測が古い、モデルが未学習なら明示的な状態を返す。長期BID足は別名の参考情報であり、MID予測モデルに代入しない。

単発AI（注文なし、API費用あり）：
```powershell
.\.venv\Scripts\python.exe -u scripts\run_boss_ai_paper.py --login 400109406 --offset 2 --once
```

継続AI（各20呼び出し、仮想資金10万円）：
```powershell
.\.venv\Scripts\python.exe -u scripts\run_boss_ai_paper.py --login 400109406 --offset 2 --max-calls 20
```

同時比較には --compare を追加。BOSSなしの対照AIも別の仮想口座と判断履歴で動作するためAPI呼び出しは最大2倍。モデルなしの観測テストは --allow-untrained を明示する。モデル名・キーは既存環境変数（OPENAI_MODEL/OPENAI_API_KEY等）を継承。

## 設計と限界
- 正式BOTH v2.03のReach・ForecastTravelと時刻基準を計算、V1は短期運動と長期環境の記述統計を渡す。V58の固定候補・21分/90分スケジュールや全ゲートを再現した売買エンジンではない。
- v2.04〜06の低活動除外、V118のローソク足モデルは未採用。研究済みデータ上の既存約定選別成績と不確実性をプロンプトに記述。AIをBOTHの判定に従わせない。
- 決済・ストップ・次回起床価格はAIの判断。仮想口座は1万通貨、最低10pipsストップ、片側0.2pipスリップ、確定＋観測評価損の1万円DD制限、スプレッド・証拠金・価格変動の近似制限。保護ストップの拡大は禁止。BOTHのフィルターは強制しない。
- 5秒ポーリング（AIやデータ取得中は停止）、実際の約定は存在せず、ストップ飛び・呼び出し中の値動き・スワップの精密再現はなし。保有中に再起動しても仮想ポジションは引き継がない。完了時に残った建玉は記録するが強制決済しない。双方が同時に起床した場合は同じ観測時刻を使うが順次API呼び出しなので約定時刻・起床タイミングは異なりうる。厳密なA/Bバックテストではない。
- 結果は research/boss_ai_paper/<UTC開始時刻>/events.jsonl に分離保存。既存AIの取引データは変更しない。市場データとWindows/MT5の実機検証はユーザーPCで必要。

## ローカルテスト
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_boss_physics.py -v
```
