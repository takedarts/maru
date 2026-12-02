# Maru
[English](./README.md) | [Japanese](./README_JP.md)

## 概要
Maruはランダム着手の棋譜からの深層強化学習で作成されたコンピュータ囲碁プログラムです。
深層学習モデルはBottleneck構造のMulti-Head Attentionを使用し、
強化学習手順はKataGoやGumbel AlphaZeroを参考にしています。

Maruはコンピュータ将棋プログラム[Gokaku](https://github.com/takedarts/gokaku)の兄弟プログラムです。
モデル構造・探索アルゴリズム・強化学習手順に同じ手法を使っています。
棋力向上の経過は[こちらのページ](https://takeda-lab.jp/maru/)で確認できます。

Maruを実行するためにはモデルファイルが必要です。
MaruはExportedProgram形式のモデル（`.ep`）か、`src/compile.py`を使ってExportedProgramからコンパイルしたPT2パッケージ（`.pt2`）を使用します。
モデルファイルは[v8.3のリリースページ](https://github.com/takedarts/maru/releases/tag/v8.3)からダウンロードしてください。

**注意** Maru version 8.3では、出力の形式を含めたモデルの仕様が変更されたため、Maru version 8.2以前のモデルは使用できません。
また、TorchScriptモデルは使用できなくなりました。ExportedProgramのモデルかPT2パッケージを使用してください。

## 実行方法

- [ソースファイルからの実行](#ソースファイルからの実行)
- [Dockerを使用した実行](#dockerを使用した実行)

ソースファイルから実行する場合はネイティブ拡張のビルドが必要です。
TensorRTを使用する場合は、Torch-TensorRTをインストールした環境でソースからビルドしてください。

## ソースファイルからの実行

### ビルド方法
このプログラムの大部分はCythonとC++によって記述されています。
Maruを実行するためにはプログラムをビルドして、探索や盤面評価を実行するモジュールを作成する必要があります。

まず、ビルドと実行のために必要となるモジュールをインストールします。
```
pip install numpy cython cmake
```

上記のモジュールに加えて、ビルドと実行のためにPyTorchが必要となります。
環境にインストールされているCUDAのバージョンなどを確認し、実行環境に応じたPyTorchをインストールしてください。
ROCmがインストールされている環境でも、ROCm対応のPyTorchをインストールすることでMaruを実行できるはずです（ROCm環境での動作検証は行っていません・ROCm環境ではTensorRTを使用できません）。
```
pip install torch
```

ExportedProgramをAOTInductorでコンパイルするため、モデルの読み込み時やコンパイル時にはC++コンパイラ（`g++`や`clang++`など）も必要となります。

TensorRTを使用してMaruを実行する場合は、Torch-TensorRTもインストールしてください。
Torch-TensorRTがインストールされていない場合は、TensorRTをサポートしないモジュールがビルドされます。
```
pip install torch-tensorrt
```

次に、`src/build.py`を実行してCythonとC++のコードをビルドします。
Linux環境やMacOS環境では`make`が必要となります。
Windows環境では`MSBuild`が必要となります（`MSBuild`はVisual Studioに含まれています）。
```
python src/build.py
```

コンパイルに成功すると`src/deepgo/native`にコンパイルされたCythonモジュールが生成されます。

なお、オプション`--clean`を指定して`src/build.py`を実行すると生成されたファイルを削除します。
```
python src/build.py --clean
```

### 実行方法
起動スクリプト`src/run.py`を実行することでMaruを起動できます。
引数にはExportedProgram形式のモデル（`.ep`）か、`src/compile.py`で作成したPT2パッケージ（`.pt2`）を指定します（ExportedProgram形式のモデルは[v8.3のリリースページ](https://github.com/takedarts/maru/releases/tag/v8.3)からダウンロードできます）。
```
python src/run.py <model_file>
```

モデルはMaruの起動時に読み込まれます。
ExportedProgramを指定した場合は、`--gpus`で指定した先頭のデバイスで、`--batch-size`と`--fp16`の指定に従ってAOTInductorでコンパイルするため、C++コンパイラが必要となり、時間もかかります。
コンパイルしたPT2パッケージは`~/.cache/deepgo/compiled`（または`$XDG_CACHE_HOME`以下）に保存され、同じモデルと条件では再利用されるため、時間がかかるのは初回の起動だけです。
キャッシュの保存先は環境変数`DEEPGO_COMPILE_CACHE`で変更でき、空文字を設定するとキャッシュを使用しません。
キャッシュを使わずに起動のたびのコンパイルを避ける場合は、`src/compile.py`で事前にコンパイルしてください（[PT2パッケージのコンパイル](#pt2パッケージのコンパイル)を参照）。

MaruはGTP（Go Text Protocol）を介して操作します。
以下に簡単な操作例を示します。
```
% python src/run.py model.ep
boardsize 9
= 

genmove b
= F6

genmove w
= D4

showboard
= 
   A B C D E F G H J
 9 . . . . . . . . . 9 
 8 . . . . . . . . . 8 
 7 . . . . . . . . . 7 
 6 . . . + . X . . . 6 
 5 . . . . . . . . . 5 
 4 . . . O . . . . . 4 
 3 . . . . . . . . . 3 
 2 . . . . . . . . . 2     WHITE (O) has captured 0 stones
 1 . . . . . . . . . 1     BLACK (X) has captured 0 stones
   A B C D E F G H J
```

MaruはGTPに準拠しているため、[Gogui](https://github.com/Remi-Coulom/gogui)や[Lizzie](https://github.com/featurecat/lizzie)などのGTPに対応したGUIを使用することもできます。

起動スクリプトに`--help`オプションを指定すると、指定可能なオプションの一覧が表示されます。
```
python src/run.py --help
```

### PT2パッケージのコンパイル
`src/compile.py`を実行すると、ExportedProgramを事前にPT2パッケージへコンパイルできます。
```
python src/compile.py <ep-file> <pt2-file>
```

`<ep-file>`にはExportedProgramを指定してください。
上記のコマンドを実行すると、`<pt2-file>`にPT2パッケージが生成されます（既存のファイルは上書きしません）。
コンパイルにはC++コンパイラが必要です。
指定できるオプションは以下のとおりです。

| オプション | 説明 | デフォルト値 |
|---|---|---|
| `--backend <S>` | コンパイルのバックエンド（`auto`・`aoti`・`tensorrt`）。`auto`はAOTInductor（`aoti`）を選択 | `auto` |
| `--attention <S>` | 注意機構の実装（`auto`・`sdpa`・`flex`）。`auto`はNVIDIA CUDAのGPUでAOTInductorを使用する場合に`flex`、それ以外では`sdpa`を選択 | `auto` |
| `--batch-size <N>` | PT2パッケージの固定バッチサイズ | 32 |
| `--gpu <N>` | コンパイル対象のGPU番号（CPUは`-1`） | CUDA/ROCmのGPU 0、MPSのGPU 0、CPUの順 |
| `--fp16` | FP32の代わりにFP16を使用する | False |
| `--no-require-full-compilation` | TensorRT用：TensorRTが対応しない演算をPyTorchで実行することを許可する | False |
| `--truncate-long-and-double` | TensorRT用：long型とdouble型を切り詰める | False |
| `--verbose` | デバッグ情報を出力する | False |

デバイスの種類・GPUランタイム・精度・バッチサイズはPT2パッケージに保存され、`src/run.py`はモデルの読み込み時にそれらを使用するため、`--batch-size`や`--fp16`を起動時に指定する必要はありません。
PT2パッケージは、コンパイルしたときと同じ種類のデバイスとランタイムでのみ使用できます（CUDAの場合はGPUのcompute capabilityも一致する必要があります）。

バッチ次元を動的にしてexportしたExportedProgramであれば、コンパイル時に任意の精度（`--fp16`）とバッチサイズ（`--batch-size`）を指定できます。
バッチサイズを固定してexportしたExportedProgramの場合は、ExportedProgramに保存された精度とバッチサイズに一致させてください。

Torch-TensorRTがインストールされた環境でビルドした場合、TensorRTを使用してMaruを実行できます（LinuxとNVIDIA CUDAのGPUのみ）。
以下はTensorRTのPT2パッケージを半精度浮動小数点数（FP16）でバッチサイズ16に設定してコンパイルし、そのパッケージを使用してMaruを起動する例です（パッケージのコンパイルは1度だけで行います）。
```
python src/compile.py --backend tensorrt --fp16 --batch-size 16 model.ep model.trt.pt2
python src/run.py model.trt.pt2
```

## Dockerを使用した実行

### CUDAを使用できる環境での実行
Maruを実行できるDockerイメージが用意されており、これを使用することで簡単にMaruを実行できます（TensorRTはサポートしていません）。

GPUを使用してDocker版のMaruを実行するためには、Version 13.2以降のCUDAに対応したNVIDIAドライバとNVIDIA Container Toolkitがインストールされている必要があります。

最初に実行する際にはDockerイメージをダウンロードする必要があります。
CUDAを使用することを想定したDockerイメージ`takedarts/maru:v8.3-cuda13.2`はサイズが大きいため、ダウンロードに時間がかかる場合があります。
以下のコマンドを実行して、あらかじめDockerイメージをダウンロードしておくことをおすすめします。
```
docker pull takedarts/maru:v8.3-cuda13.2
```

ダウンロードしたDockerイメージで以下のコマンドを実行し、DockerからGPUにアクセスできることを確認してください。
GPUの情報が表示されれば、GPUを使用してDocker版のMaruを実行できます。
```
docker run --rm --gpus all takedarts/maru:v8.3-cuda13.2 nvidia-smi
```

CUDAを使用できる環境で以下のコマンドを実行することで、MaruのDockerイメージを実行できます。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/run.sh <model_file>
```

オプション`--gpus`で使用するGPUを指定し、`-v .:/workspace`でカレントディレクトリをコンテナ内の`/workspace`にマウントします。
モデルファイルをカレントディレクトリ以下に置き、`<model_file>`にそのファイルパスを指定してください。

実行コマンドに続けてオプションを指定することもできます。
実行コマンドに`--help`を指定すると、指定可能なオプションの一覧が表示されます。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/run.sh --help
```

### CPUでの実行
CPU（AMD64）での実行を想定したDockerイメージ`takedarts/maru:v8.3-cpu`も用意されています（イメージサイズはCUDA版よりも小さくなっています）。
CPUで計算を実行する場合は以下のコマンドを実行してください。
```
docker run -iq --rm -v .:/workspace takedarts/maru:v8.3-cpu /opt/run.sh <model_file>
```

ARM64アーキテクチャのCPUで実行する場合は`takedarts/maru:v8.3-arm`のDockerイメージを使用してください。
```
docker run -iq --rm -v .:/workspace takedarts/maru:v8.3-arm /opt/run.sh <model_file>
```

### Dockerイメージでのモデルのコンパイル
ExportedProgram形式のモデル（`.ep`）を指定した場合は、起動するたびにモデルのコンパイルが行われます（コンパイル結果のキャッシュはコンテナの終了とともに削除されます）。
起動のたびにコンパイルしないようにするには、`/opt/compile.sh`を使用して、事前にモデルをPT2パッケージ（`.pt2`）にコンパイルしてください。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/compile.sh <ep-file> <pt2-file>
```

作成したPT2パッケージを引数に指定して、Maruを起動できます。
```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/run.sh <pt2-file>
```

CPU版とARM版のDockerイメージでも、同様に`/opt/compile.sh`を使用できます（その場合は`--gpus all`を指定する必要はありません）。
`/opt/compile.sh`は`src/compile.py`を実行するスクリプトで、`--fp16`や`--batch-size`などのオプションも指定できます（[PT2パッケージのコンパイル](#pt2パッケージのコンパイル)を参照）。
ただし、DockerイメージにはTorch-TensorRTが含まれていないため、コンパイルには常にAOTInductorが使用されます。

PT2パッケージは、コンパイルしたときと同じ種類のデバイスでのみ使用できます。
CUDA版のDockerイメージで作成したPT2パッケージはCUDA版で、CPU版やARM版のDockerイメージで作成したPT2パッケージはコンパイルしたときと同じ環境で使用してください。
作成されたPT2パッケージのファイルの所有者は、カレントディレクトリの所有者となります。

## 実行オプション

| オプション | 説明 | デフォルト値 |
|---|---|---|
| `--help` | 利用可能なオプション一覧を表示 |  |
| `--visits <N>` | 探索の目標訪問数 | 50 |
| `--extends <N>` | 再探索回数の上限 | 0 |
| `--max-visits <N>` | 探索の最大訪問数 | 1,000,000 |
| `--criterion <S>` | 候補手の優先基準：`value`または`visits` | `value` |
| `--temperature <R>` | 探索の温度パラメータ | 1.0 |
| `--randomness <R>` | 目標訪問数の変動幅 | 0.0 |
| `--rule <R>` | 対局ルール：`ch`、`jp`、`com` | `ch` |
| `--boardsize <N>` | 盤面サイズ | 19 |
| `--komi <K>` | コミ | 6.5 |
| `--superko` | スーパーコウを有効にする | False |
| `--pucb-constant-init <R>` | PUCB定数の初期値 | 0.6 |
| `--pucb-constant-base <R>` | PUCB定数の基数 | 1600.0 |
| `--pucb-min-visits-rate <R>` | PUCBで優先する子ノードの最低訪問率 | 0.0 |
| `--timelimit <N>` | 思考時間の上限（秒） | 120 |
| `--ponder` | 相手の手番でも探索を継続する | False |
| `--resign <R>` | 投了する予想勝率の閾値 | 0.02 |
| `--min-score <R>` | 投了する最小目数差 | 0.0 |
| `--min-turn <N>` | 投了する最小ターン数 | 100 |
| `--pass-threshold <R>` | 日本ルールで相手のパス直後にパスを選ぶ勝率差の上限 | 0.05 |
| `--initial-turn <N>` | ランダム着手する初期ターン数 | 4 |
| `--client-name <S>` | 表示するエンジン名 | `Maru` |
| `--client-version <S>` | 表示するバージョン | `8.3` |
| `--threads <N>` | 探索スレッド数 | 16 |
| `--display <S>` | GTP盤面表示コマンド |  |
| `--sgf <S>` | 初期局面として読み込むSGFファイル（[SGFファイルの読み込み](#sgfファイルの読み込み)を参照） |  |
| `--batch-size <N>` | ExportedProgramをコンパイルするときの推論バッチサイズ | 32 |
| `--gpus <N,...>` | 使用するGPUのID（複数指定する場合はコンマ区切り・CPUは`-1`）。`.ep`は先頭のデバイスでコンパイル（[使用するデバイス](#使用するデバイス)を参照） | 利用可能なすべてのGPU、なければCPU |
| `--fp16` | ExportedProgramをFP16の推論用にコンパイルする | False |
| `--threads-per-gpu <N>` | GPUごとの推論スレッド数 | 2 |
| `--cache-size <N>` | 推論キャッシュの最大件数 | visits |
| `--verbose` | 標準エラー出力へデバッグログを出力 | False |

### 訪問回数・思考時間
- 以下の条件のいずれかを満たした場合に探索は終了します。
  - 訪問数が`--visits`で指定された目標に達した場合
  - 訪問数が`--max-visits`で指定された最大訪問数に達した場合
  - `--timelimit`で指定された制限時間に達した場合
- 最も多く訪問された子ノードの訪問数が`--visits`で指定された目標の60%を超えた場合は、探索を早期に終了します。
- `--extends N`を指定すると、選択手の勝率が5%より大きく95%未満で、別候補の訪問数が選択手の2/3以上の場合に、最大N回再探索します。再探索ごとに目標訪問数を最初の指定値の半分ずつ増やします。制限時間が残り1秒未満となった場合は再探索を行いません。
- 探索木は着手後も再利用されます。

### 温度パラメータ
`--temperature`オプションにはPolicyNetworkから出力される確率分布を調整するための温度パラメータを指定します。
温度パラメータを大きくすると探索幅が広がり、小さくすると狭まります。

### 勝敗決定ルール
`--rule`オプションには`ch`、`jp`、`com`のいずれかを指定できます。`ch`を指定すると中国ルール、`jp`を指定すると日本ルールを想定した着手を行います。
`com`を指定すると中国ルールを基本とした着手を行いますが、死に石を打ち上げるまで打ち続ける点が異なります（CGOSなどのコンピュータ同士の対局で使用されることを想定しています）。

### 使用するデバイス
`--gpus`には推論に使用するデバイスを指定します。複数のGPUを指定すると、それぞれのGPUで推論を実行します。
ExportedProgram（`.ep`）を指定した場合は先頭のデバイスでコンパイルし、作成したPT2パッケージを指定したすべてのデバイスで使用します。
PT2パッケージ（`.pt2`）は、パッケージを作成したときと同じ種類のデバイスでのみ使用できるため、指定するデバイスはすべてパッケージと同じ種類にしてください。
例えば、CPU向けのPT2パッケージをGPUのある環境で使用する場合は`--gpus -1`を指定してください。
CPU（`-1`）を含む場合は`--fp16`は無効になります。

### 盤面を表示するコマンド
`--display`オプションにgogui-displayなどの盤面を表示するプログラムを指定することで盤面を表示できます。
表示用のプログラムには、起動時や盤面の初期化・置き石の設定・取り消し・SGFの読み込みの際にGTPの`boardsize`・`clear_board`コマンドと、初期配置と着手履歴を再現する`play`コマンドが送信されます。
対局中の着手は、着手ごとに`play`コマンドで送信されます。
表示用のプログラムとの通信に失敗した場合は、盤面の表示を停止して対局を継続します。

### SGFファイルの読み込み
`--sgf`オプションにSGFファイルを指定すると、起動時に棋譜を読み込み、最後の着手の後の局面から対局を開始します。
盤サイズ（`SZ`）とコミ（`KM`）は棋譜の値が使用され、初期配置（`AB`・`AW`・`AE`）と手番（`PL`）にも対応しています。
変化図を含む棋譜では、各分岐の最初の手順を本譜として読み込みます。
置き碁（`HA`）の棋譜では、置き石を`AB`で明示する必要があります（`HA`の値から置き石の位置は補完しません）。
棋譜の構文や着手が不正な場合は、エラーとなります。

## 実行例
モデルファイル`model.ep`を使用してMaruを起動する場合、以下のコマンドを実行します。
```
python src/run.py model.ep
```

訪問回数を1000回に設定し、思考時間の上限を5秒に設定してMaruを起動する場合、以下のコマンドを実行します。
```
python src/run.py model.ep --visits 1000 --timelimit 5
```

日本ルールでの対局を想定してMaruを起動する場合、以下のコマンドを実行します。
```
python src/run.py model.ep --rule jp
```

[CGOSサーバ](http://yss-aya.com/cgos/)で対局する場合、[CGOS-Client](https://github.com/zakki/cgos)などのクライアントに対して以下のコマンドを設定します。
```
python src/run.py model.ep --rule com
```

[Lizzie](https://github.com/featurecat/lizzie)でMaruを使用する場合、Lizzieから実行されるGTPエンジンとして以下のコマンドを設定します。
クライアント名を`KataGo`に設定することでLizzieの評価表示機能を使用できます。
```
python src/run.py model.ep --client-name KataGo
```

## テスト
ビルド後にCPUの盤面・推論・探索・GTP・SGFテストと型チェックを実行します。
```
pip install mypy
PYTHONPATH=src python -m unittest discover -s src/tests -p '*_test.py' -v
MYPYPATH=src python -m mypy --explicit-package-bases src
```

テストは小さなモデルを生成・コンパイルして使用するため、学習済みモデルやGPUは不要です（C++コンパイラは必要です）。
詳しくは[src/tests/README.md](src/tests/README.md)を参照してください。

## ライセンス
MaruはMIT Licenseで提供しています。
一部のCMake補助スクリプトはApache License 2.0で提供されています。
