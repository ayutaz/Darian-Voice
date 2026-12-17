# ロードマップと進捗

凡例: [x] 実装済み・検証済み / [~] 実装済み・未検証（主に CUDA） / [ ] 未実装

## マイルストーン 1: vast.ai で Clear-JP の本学習を開始できる（P0）

- [x] オリジナル英語版の Python 推論（Pico / Nano / Clear）
- [x] オリジナル英語版の C++ 推論（公式ビルド `python -m darian.native`）
- [x] 英語版回帰テスト（`tests/regression/test_english_regression.py`）と英語ベンチマーク
- [x] 日本語テキスト → 音素列（pyopenjtalk-plus → 韻律記号列）
- [x] アクセント情報（H/L、アクセント核、モーラ、アクセント句）、36 次元特徴量、4 種のアブレーション
- [x] 日本語データセット前処理（JSUT / 汎用リスト、並列特徴量抽出、キャッシュ、異常データ除外、統計）
- [x] Aligner / Reader / Vocoder / 蒸留 / 混合 / balance / 5bit エクスポートの学習処理（CPU スモーク）
- [x] CPU 小規模スモークテスト（Mac、全 24 段、`configs/ja/smoke_local.yaml`）と統合テスト
- [x] チェックポイントの保存・復元（resume のビット一致を CPU で検証）
- [x] テスト用チェックポイントから WAV 生成（`darian_jp.infer`、`samples_*` 段）
- [x] vast.ai 環境構築・学習スクリプト（`scripts/vast/`、shellcheck 済み・実機未実行）
- [x] Mac からのリモート操作（`scripts/remote/`、偽 ssh で検証・実機未接続）
- [x] 学習再開（パイプラインが自動で `--resume`）
- [x] 学習監視（`metrics.jsonl`、`progress.json`、`darian_jp.status`、tmux、GPU モニタ）
- [x] 評価スクリプト（`darian_jp.evaluate`、指標、ASR CER、実験 A/B/F）
- [x] 音声比較ページ（静的 HTML、ブラインド・A/B・JSON/CSV 出力）
- [x] GitHub Actions（ci / native / regression / benchmark / release。GitHub 上では未実行）
- [x] セットアップ手順の文書化
- [x] CUDA 学習（`--device cuda`。avg_pool1d の勾配不具合を修正、EXP-004。`--amp` は未検証）

## マイルストーン 2: Clear-JP（P1）

- [x] GPU スモークテストと `darian_jp.speed` による GPU / CPU 速度比較
- [x] 学習速度と費用の実測（`docs/training-cost.md` に記録）
- [x] Clear-JP 本学習（Open JTalk 版と人手ラベル版。EXP-006）
- [x] Clear-JP の推論・評価（CER・比較ページ・利用者の聴取）
- [x] JA-A Vocoder 単体再構成（Clear 2 本で MCD-mel 0.86 dB）、JA-F 帯域分析（EXP-008）
- [x] JA-B 量子化の劣化検証（EXP-008。配布 5bit は MCD 0.5〜0.8 dB）
- [x] Nano-JP / Pico-JP 蒸留（EXP-007。利用者の聴取で問題なし）
- [x] ベンチマーク（Python / C++）（Mac の実測。[benchmarks-ja.md](benchmarks-ja.md)）
- [x] 日本語 C++ ネイティブ推論（音素列入力、C ABI。Python と一致を確認。[native-japanese.md](native-japanese.md)）
- [x] 日本語 C++ の WASM ビルド（記号列入力。Node・ヘッドレス Chrome でネイティブと一致。[web-japanese.md](web-japanese.md)）
- [ ] 日本語 C++ の device（ストリーミング・窓分割）ビルド（ESP32 の前提。[native-japanese.md](native-japanese.md) §9）

## マイルストーン 3: 品質改善（P2）

- [x] 濁りの原因分析（EXP-008: 主因は Reader の予測、量子化と Vocoder は小さい。EXP-009: 学習設定の対策では聞き分けられる改善なし）
- [ ] Vocoder 改善（チャネル数・深さ・信号処理の比較、代替 Vocoder）
- [ ] サイズと品質の最適化
- [ ] アクセント制御の改善（jsut-label の人手アクセントとの比較）
- [ ] 感情制御（ラベル付きデータが必要。JSUT は neutral のみ）

## マイルストーン 4: 展開（P3）

- [~] WebAssembly（エンジン全体を wasm32 に。記号列入力のデモページあり。ブラウザでの G2P は未対応、候補は [web-japanese.md](web-japanese.md)）
- [ ] ESP32-S3（音素列入力で辞書不要、PSRAM、ストリーミング）
- [~] Unity 向け C ABI（`bindings/unity`、[unity.md](unity.md)。macOS arm64 で .NET・Unity 同梱 Mono・Unity 2022.3 バッチで CLI とビット一致。Windows・iOS・Android 実機、IL2CPP は未確認）
- [ ] Hugging Face Model Card・公開準備（**JSUT 由来の重みは公開条件の確認が先**）
- [ ] Web デモ、OSS リリース

## 優先順位の原則

P2・P3 で P0・P1 を遅らせない。設計判断は `docs/japanese-design.md`、実験は `docs/experiments.md`、
引き継ぎは `docs/handoff.md` に残す。
