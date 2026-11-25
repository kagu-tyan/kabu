# AUD/JPY FX Analysis AI

AUD/JPYを対象にしたFX相場分析・売買シグナル検証プロジェクトです。

最初の目的はAIモデルではなく、将来のバックテストと機械学習評価が嘘にならないデータ基盤を作ることです。

## AIトレーダーの設計方針

このプロジェクトでは、GPT自体を主な相場分析器として扱います。

コード側の役割は、相場を細かく決めつける認識器を増やすことではなく、GPTが苦手な部分を補うことです。

- AUD/JPYのBID/ASK過去データを正確に保存する
- GPTが見た情報、判断、理由、予測を記録する
- 未来情報を混ぜずに、その判断結果を後から採点する
- WAIT、BUY、SELL、EXITの結果を月別損益、DD、コスト込みで検証する
- 似た過去局面と過去の失敗/成功を、次回判断時に思い出せるようにする

RSI、ADX、スイング構造などは補助材料や検証用の物差しとして扱い、売買判断を固定ルールに閉じ込めないことを重視します。

## 全体アーキテクチャ

```text
Data Source
  Dukascopy historical data
      |
      v
Data Ingestion
  AUDJPY M1 BID/ASK candles
      |
      v
Storage
  data/raw      downloaded .bi5 files
  data/processed Parquet OHLCV datasets
      |
      v
Validation
  gaps, duplicates, price sanity, spread statistics
      |
      v
Later Phases
  features -> LightGBM -> walk-forward backtest -> paper trading -> Streamlit UI
```

## なぜDukascopyから始めるか

- 無料で過去データを取得しやすい
- AUD/JPYのBID/ASKデータを扱える
- 1分足から15分足を再構成できる
- ローカル保存できるため、同じデータでバックテストを再現しやすい

注意点として、Dukascopyの月指定は0始まりです。1月は`00`、12月は`11`です。

## フォルダ構成

```text
.
  pyproject.toml
  requirements.txt
  README.md
  scripts/
    download_audjpy.py
    download_yfinance_audjpy.py
    build_dataset.py
    analyze_results.py
    backtest_bracket_from_predictions.py
    evaluate_profit_target.py
    evaluate_signals.py
    run_backtest.py
    retry_failed_days.py
    train_lightgbm.py
    walk_forward_lightgbm.py
    walk_forward_two_stage.py
    walk_forward_decision_engine.py
    make_decision.py
  src/
    fxai/
      backtest/
        engine.py
        strategies.py
      decision/
        engine.py
      config.py
      data/
        dukascopy.py
        quality.py
        resample.py
      ml/
        dataset.py
```

## 必要ライブラリ

- pandas
- numpy
- pyarrow
- requests
- tqdm
- scikit-learn
- LightGBM
- joblib
- yfinance

Streamlitは監視画面の段階で追加します。

## 第1段階の実装範囲

現在の実装はAUD/JPY専用のデータ基盤です。

1. DukascopyからAUDJPYの1分足BID/ASKデータを取得
2. 1分足を15分足に変換
3. Mid価格とスプレッドを計算
4. 土日の市場休止時間を除外
5. Parquet形式で保存
6. 欠損、重複、価格異常、スプレッド統計を出力

## セットアップ

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## 実行例

まずは短い期間で確認します。

```powershell
python scripts/download_audjpy.py --start 2026-11-16 --end 2026-11-18
```

長めの期間を取る場合は、進捗表示とエラースキップを使います。

```powershell
python scripts/download_audjpy.py --start 2026-11-09 --end 2026-11-21 --timeout-seconds 10 --skip-errors
```

標準では土日は取得しません。必要な場合だけ`--include-weekends`を付けます。
長めのタイムアウトで試す場合は、待ちすぎないようにリトライ回数を下げます。

```powershell
python scripts/download_audjpy.py --start 2026-09-21 --end 2026-09-22 --timeout-seconds 30 --retry-attempts 1 --skip-errors
```

出力先:

```text
data/processed/AUDJPY/M15/
```

## 失敗日の再取得

品質レポートに記録された失敗日だけを再取得します。

```powershell
python scripts/retry_failed_days.py --report data/processed/AUDJPY/M15/<quality-report>.json
```

日付を直接指定することもできます。

```powershell
python scripts/retry_failed_days.py --dates 2026-09-21,2026-09-22 --timeout-seconds 60 --no-rebuild
```

長期取得でDukascopyの応答が重い場合:

```powershell
python scripts/retry_failed_days.py --dates 2026-09-21 --timeout-seconds 30 --retry-attempts 1 --no-rebuild
```

## 補助データ源 yfinance

Dukascopyの長期取得が不安定な場合、方向性の補助検証としてyfinanceを使えます。

```powershell
python scripts/download_yfinance_audjpy.py --period 60d --interval 15m
```

注意: yfinanceにはBid/Askがないため、このプロジェクトでは固定スプレッドを仮置きして既存パイプラインへ流します。最終的な取引コスト検証には使わず、長め期間で戦略が大きく崩れないかを見る補助用です。

取引コストで負けているのか、方向性自体が当たっていないのかを切り分ける場合は、参考値としてスプレッド0でも確認します。

```powershell
python scripts/download_yfinance_audjpy.py --period 60d --interval 15m --synthetic-spread-pips 0
```

## バックテスト実行

現在はAIではなく、比較用の単純な移動平均ルールを使います。

```powershell
python scripts/run_backtest.py
```

このバックテストでは、シグナルが出た次の15分足始値で売買します。BUYはASKで入りBIDで抜け、SELLはBIDで入りASKで抜けるため、スプレッドは損益に反映されます。

主な出力:

- 総損益
- 勝率
- プロフィットファクター
- 最大ドローダウン
- 取引履歴
- 資産曲線

出力先:

```text
data/processed/AUDJPY/backtests/
```

## 学習用データセット作成

15分足から、判断時点で確定している情報だけを使って特徴量を作ります。未来の価格は正解ラベル作成にだけ使います。

```powershell
python scripts/build_dataset.py
```

初期設定では、4本後の15分足、つまり1時間後の変化を見ます。+3 pips以上ならBUY、-3 pips以下ならSELL、それ以外はWAITです。

特徴量には短期のローソク足情報だけでなく、1日・4日・10日程度のトレンド、長期移動平均との位置、トレンド傾き、上昇/下降レジームも含めます。

出力先:

```text
data/processed/AUDJPY/datasets/
```

## 初期LightGBM学習

```powershell
python scripts/train_lightgbm.py
```

これは学習パイプライン確認用です。データ量が少ない状態の精度は売買判断に使いません。

出力先:

```text
models/AUDJPY/
```

## ウォークフォワード検証

過去区間で学習し、次の未知区間を予測する処理を繰り返します。予測結果はBUY/SELL/WAITシグナルとしてバックテストに接続します。

```powershell
python scripts/walk_forward_lightgbm.py
```

時間帯フィルターを試す場合:

```powershell
python scripts/walk_forward_lightgbm.py --blocked-hours-utc 17
```

出力先:

```text
data/processed/AUDJPY/walk_forward/
```

短い期間の結果は、売買判断ではなくパイプライン確認として扱います。実用判断には3か月から1年分以上のデータで、ウォークフォワード検証とペーパートレード検証が必要です。

現時点の補助検証ベースの暫定候補:

```text
horizon-bars: 4
threshold-pips: 5
min-confidence: 0.65
```

これはyfinance 60日補助検証ではプラスでしたが、Bid/Askが合成値なので最終判断ではありません。

## 2段階モデル実験

「動く局面か」を先に判定し、動くと判断した時だけ方向を予測する実験です。

```powershell
python scripts/walk_forward_two_stage.py --dataset data/processed/AUDJPY/datasets/<dataset>.parquet --candles data/processed/AUDJPY/M15/<candles>.parquet
```

現時点では、取引回数が増えすぎて損益が悪化したため不採用です。Opportunity Detectorの考え方は残しますが、実装は改善が必要です。

## 成績分析

最新のウォークフォワード取引履歴から、方向別・時間帯別・日別/週別・連敗などを集計します。

```powershell
python scripts/analyze_results.py
```

出力先:

```text
data/processed/AUDJPY/reports/
```

## 勝ち判定

10万円運用で月5,000円以上を最低ラインとして評価します。プラスでも、この基準を下回る場合は不合格です。

```powershell
python scripts/evaluate_profit_target.py --monthly-target-yen 5000 --max-drawdown-yen 5000
```

判定:

```text
月5,000円未満: 不合格
月5,000円以上: 候補
月10,000円以上: 強候補
ただし最大ドローダウン超過なら不合格
```

## WAIT評価

WAITを逃げにしないため、見送った後にBUY/SELL相当の値動きが起きたかを評価します。

```powershell
python scripts/evaluate_signals.py --predictions data/processed/AUDJPY/walk_forward/<predictions>.csv
```

主に見る項目:

- WAIT率
- 正しいWAIT
- 見逃したBUY/SELL機会
- WAIT中の機会損失率
- 実際に取引したシグナルの正解率

WAITはさらに分類します。

- Strategic WAIT: フィルター前AIは動きたがったが、見送って正解だった
- Escape WAIT: フィルター前AIは正しく見えていたのに、最終的に見送って機会損失になった
- Blind WAIT: AI自体が動きを見えておらず、見送って機会損失になった
- Neutral WAIT: AIもWAITで、実際に大きく動かなかった

## 最終判断エンジン

モデル確率だけでなく、相場環境、テクニカル根拠、矛盾、勝ち筋、負け筋、損切り/利確目安をまとめてBUY/SELL/WAITを判断します。

最終判断は Opportunity Detector を別物にしません。AI自身が一体で判断します。

```text
1. 動く局面か
2. 勝てる形か
3. 方向は一致しているか
4. コストとリスクリワードは足りるか
5. 矛盾を超える勝ち筋があるか
```

WAITも分類します。

```text
CORRECT_WAIT
STRATEGIC_WAIT
ESCAPE_WAIT
CONFLICT_WAIT
BLIND_WAIT
```

```powershell
python scripts/make_decision.py --dataset data/processed/AUDJPY/datasets/<dataset>.parquet
```

出力先:

```text
data/processed/AUDJPY/decisions/
```

この判断エンジンはプロトタイプです。バックテストとペーパートレードで検証するまでは実売買に使いません。

### 最終判断エンジンのウォークフォワード検証

```powershell
python scripts/walk_forward_decision_engine.py --dataset data/processed/AUDJPY/datasets/<dataset>.parquet --candles data/processed/AUDJPY/M15/<candles>.parquet
```

現時点では、取引回数を減らしてドローダウンは改善しましたが、損益はまだマイナスです。閾値を緩めると取引回数は増えましたが損益が悪化したため、単純に入る回数を増やす方向は不採用です。

### 損切り/利確つき検証

decision_engineの予測に含まれるrisk/rewardを使い、損切り・利確・時間切れで決済します。

```powershell
python scripts/backtest_bracket_from_predictions.py --predictions data/processed/AUDJPY/walk_forward/<predictions>.csv --candles data/processed/AUDJPY/M15/<candles>.parquet --max-hold-bars 12
```

現時点では、最大12本、つまり15分足で約3時間まで保有した検証が最も良く、ほぼ損益ゼロまで改善しました。まだ採用できる優位性ではありません。

その後、相場環境ごとにrisk/rewardと最大保有時間を変える動的exit plannerを追加しました。

```text
強いトレンド: 損切り広め / 利確広め / 保有長め
フィボ押し目・戻り: バランス型
レンジ・方向感弱め: 損切り狭め / 利確短め / 保有短め
```

yfinance 60日補助検証では、動的exit plannerによりブラケット検証がほぼ損益ゼロまで改善しました。まだ優位性としては不足です。

## 次の段階

ここからは、評価できるだけの期間を増やします。

- 3か月から1年分のデータ取得
- AIシグナルを使ったバックテスト
- 単純ルールとの比較
- Streamlit監視画面
