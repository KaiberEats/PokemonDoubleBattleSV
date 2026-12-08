# ターンごとの補助報酬を使う追加学習

`train_turn_reward.py` は、勝利 **+1**・敗北 **−1** を保ち、ターンが完了したときの実際の出来事に小さな補助報酬を加えます。`train_max.py`、`train_reward1.py` とその既存の報酬方式は変更しません。新しいモデルは別ファイルへ保存します。

## 実行

Showdownを起動した状態で、プロジェクトの `doublebattle` ディレクトリから実行します。SSH先では仮想環境も有効にしてください。

```bash
cd /scratch/kaitobaba/PokemonDoubleBattleSV
source .venv/bin/activate
python train_turn_reward.py --load-model models/tactical_39000.pt --save-model models/turn_reward.pt --battles 5000 --parallel-battles 20 --checkpoint-every 1000 --seed 42
```

既定値も上記と同じです。対戦数は **全ワーカー合計5,000戦** です。学習内容の比較をしやすくするため、最初は5,000戦程度を勧めます。

対戦相手はMaxDamageのみです。自分・相手のチームを `team1`～`team5` からそれぞれ独立・一様に選ぶ従来の `train_max.py` の方式を使い、同チーム対戦も含む25通りを対象にします。敗北対面の重点抽出や、ねこだましの行動制限は入れません。並列で対戦データを集め、50戦ごとに一つの共有PPOモデルを更新します。

開始モデルと保存先を同じにすると停止します。また、保存先のモデル、同名の `.run.json` または `.rewards.jsonl` が既にある場合も停止します。再実行時は新しい保存名を使ってください。

```bash
python train_turn_reward.py --load-model models/turn_reward.pt --save-model models/turn_reward_next.pt --battles 5000 --parallel-battles 20 --seed 42
```

これは重みからの追加学習です。PPOのオプティマイザー状態などを含む厳密な中断点再開ではありません。

## 数値の尺度

HPは対象の最大HPに対する割合で計算し、実際に減った分・回復した分を用います。オーバーキルは加点しません。技を選んだだけでは加点せず、サーバーから届いた結果に基づいて評価します。

| 出来事 | 初期係数 |
|---|---:|
| 相手へのダメージ | HP割合 × +0.04 |
| 相手のひんし | 1匹につき +0.08 |
| 味方攻撃以外の自分側HP減少（反動・天候なども含む） | HP割合 × −0.02 |
| 自分の攻撃による味方へのダメージ | HP割合 × −0.12 |
| 自分側のひんし | 1匹につき −0.08 |
| 味方への有効な回復 | HP割合 × +0.02 |
| 明確な技の失敗 | 1技につき −0.01 |
| まもる等で攻撃が防がれ、他の相手にも成果がない | 1技につき −0.003 |
| 有利になる追い風・トリックルームの初回成功 | 最大 +0.02 |
| 有効な壁の初回成功 | 最大 +0.01 |
| 有効な状態異常の初回付与 | +0.005～+0.01 |
| 有効な能力ランク変化 | 1段階 +0.003、上限あり |
| まもるで実際に相手の攻撃を防ぐ | 1攻撃 +0.005、上限あり |

例えば、満タンの味方を自分の攻撃で倒せば、HP損失 −0.12 とひんし −0.08 で **−0.20** です。残りHP5%の相手を倒せば、ダメージ +0.002 とひんし +0.08 で **+0.082** です。勝敗報酬はこれらとは別に加わります。

交代後に生じた無効、命中外れ、眠り・麻痺・ひるみによる行動不能、味方が先に対象を倒したために実行できなかった技は、明確な失敗と区別します。ダメージがないだけで変化技を失敗と扱うこともありません。

追い風やトリックルームは、同じ優先度なら味方が先手を取りやすくなるかを、公開された種族を元に0/252努力値の速度予測で確認します。自分側の既知の技構成・性格・個体値も使用し、相手の非公開情報は読みません。トリックルームの不利な解除や、相手に有利な発動を一律に加点しません。壁は公開された相手の攻撃区分から有効性を判断できる場合に加点します。技の全条件や将来の最善行動を厳密に解く報酬ではなく、盤面の価値の近似です。天候・フィールドの張り替えそのものには、初版では加点しません。

## 報酬だけを稼ぐ行動への制限

- **相手のHPの最低到達点を進めた分を評価**します。相手が回復して同じHPを削り直しても、同じ分の与ダメージ報酬は繰り返し得られません。交代しても個体の履歴を引き継ぎます。
- 味方回復の加点は、**相手に減らされたHPのうち、まだ回復報酬に使っていない分**が上限です。味方攻撃で減らして回復する行動では加点できません。
- 同じ個体のひんしや同じ状態変化を重複計上しません。追い風・トリックルームなどの初回成功ボーナスは1試合につき一度です。
- 状態異常・ランク変化なども新しい到達点や回数枠で制限し、交代や解除を挟んだ反復では稼げないようにします。場に効果が残っているだけで毎ターン固定点を与えません。
- 1ターンの補助報酬の合計は **−0.20～+0.20**、1試合の正の累計・負の累計はそれぞれ最大 **0.50** です。正負の枠を別々に消費し、逆向きの報酬が生じても消費した枠は戻しません。
- 効果の種類ごとにも試合内の枠を持ちます。壁は合計0.02、状態異常は合計0.04かつ1匹0.02、能力ランクは合計0.03かつ1ターン0.01、まもるによる防御は合計0.02です。
- 勝敗報酬はこの上限の対象にせず、勝敗の重要性を残します。

これらは報酬の反復取得を抑える制限です。補助報酬を追加しただけで勝率が上がる保証はないため、通常報酬を使ったモデルとの比較を行ってください。

## 保存物と中断時の扱い

| 保存物 | 内容 |
|---|---|
| `models/turn_reward.pt` | 最後に完了したPPO更新後のモデル |
| `models/turn_reward_01000.pt` など | 指定した対戦数ごとの番号付きチェックポイント |
| `models/turn_reward.run.json` | 開始モデル・SHA256・設定・報酬係数・出力SHA256・完了状態 |
| `models/turn_reward.rewards.jsonl` | 対戦ごとの記録に、各ターンの項目別補助報酬・制限前後の値などを保存 |
| `logs/training_errors_*.jsonl` | 既存の対戦・通信エラー記録 |

`.run.json` は一時ファイルを書き終えてから置き換えます。異常終了時は `completed: false` を残し、その時点で保存済みのモデルがあればそのSHA256も記録します。未更新の収集中データを学習済みと表示しません。電源断や強制終了では停止理由の追記までは保証できませんが、開始時点から `completed: false` が保存されています。

報酬ログを見て、勝敗と補助報酬の関連、味方攻撃の減少、失敗の減少、報酬上限への到達頻度を確認してください。上限に毎回達する場合は制限前の項目も見て、係数や挙動を調整します。

## 評価

ローカルにモデルを取得後、必ずモデル名を指定します。

```bash
python evaluate.py --model models/turn_reward.pt --battles 100 --seed 42
```

通常の評価は2,000戦です。MaxDamage・Selfplay各1,000戦で、同チーム対戦を除く20通りの向き付き対面を各50戦実施します。Selfplayで同じモデル同士がほぼ50%でも、MaxDamageに対して改善したことにはならないので、MaxDamageのチーム別・対面別勝率と悪手の回数を比較します。

## Gitでの共有

ソースを更新してSSH先へ送る場合、ローカルのプロジェクト内で新しい実装ファイルを明示して登録します。

```bash
git add -- turn_reward.py turn_reward_events.py turn_reward_effects.py train_turn_reward.py test_turn_reward.py test_turn_reward_events.py test_turn_reward_effects.py test_train_turn_reward.py TURN_REWARDS.md README.md
git --no-pager diff --cached --stat
git commit -m "Add bounded turn rewards for MaxDamage training"
git push origin main
```

SSH先で、実行中の学習を終了してから更新します。

```bash
cd /scratch/kaitobaba/PokemonDoubleBattleSV
git pull --ff-only origin main
source .venv/bin/activate
```

学習結果をSSH先からローカルへ持ってくる場合は、SSH先で次を実行します。

```bash
git add -- models/turn_reward.pt models/turn_reward.run.json
git commit --only -m "Save turn reward model" -- models/turn_reward.pt models/turn_reward.run.json
git push origin main
sha256sum models/turn_reward.pt
```

ローカルのPowerShellで取得し、ハッシュを比較します。

```powershell
git pull --ff-only origin main
Get-FileHash -Algorithm SHA256 .\models\turn_reward.pt
```

大きな報酬ログは通常のGit共有対象に含めず、必要な実験だけ別途保管します。上記の登録対象には学習モデルの旧ファイル、ログ一式、仮想環境、`__pycache__` を含めていません。
