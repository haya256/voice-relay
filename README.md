# voice_relay — PCの音声をAIボイスで読み直す

PCで再生中の音声 → 文字起こし（faster-whisper）→ AIボイス（edge-tts）で再生

## インストール（Windowsを汚さない方法）

Python本体もライブラリもモデルも、すべてこのフォルダ内に入ります。

1. このフォルダ（`voice_relay.py`・`run.bat` を置いた場所）を作る
2. [uvのリリースページ](https://github.com/astral-sh/uv/releases/latest) から `uv-x86_64-pc-windows-msvc.zip` をダウンロードし、中の `uv.exe` をこのフォルダに置く
3. このフォルダでコマンドプロンプトを開いて実行：
   ```
   run.bat --list
   run.bat --output "ヘッドホン"
   ```
   初回はPython・ライブラリ・モデルの自動ダウンロードがあり、数分かかります。

**アンインストール**：フォルダごと削除するだけです（レジストリ・PATH・ユーザーフォルダには何も残りません）。

フォルダの中身は次のようになります。
```
voice_relay\
  uv.exe
  run.bat
  voice_relay.py
  .local\        ← Python本体・ライブラリ・Whisperモデル（自動生成）
```

> WSL2やLinuxで動かす場合は `pip install soundcard numpy faster-whisper edge-tts miniaudio` でOKです。

## やまびこ対策：拾う先と鳴らす先を分ける

AIボイスを、元の音を拾っているのと同じデバイスで鳴らすと、それをまた拾ってしまいループします。分け方は次の2パターンです。

### パターンA：仮想ケーブルを使う（おすすめ・元の音は聞こえない）

1. [VB-CABLE](https://vb-audio.com/Cable/)（無料）をインストール
2. Windowsの「設定 → システム → サウンド → 音量ミキサー」で、元の音を出すアプリ（ブラウザ等）の出力先を **CABLE Input** にする
3. 実行：
   ```
   python voice_relay.py --capture "CABLE Output" --output "スピーカー"
   ```
   → 元の音は CABLE に流れ込むだけなので聞こえず、AIボイスだけがスピーカーから出ます。

### パターンB：デバイスを2つ使う（元の音も聞こえる）

元の音は既定のスピーカー、AIボイスはヘッドホン（またはその逆）にします。

```
python voice_relay.py --output "ヘッドホン"
```

デバイス名は `python voice_relay.py --list` で確認できます。名前の一部だけ書けばOKです。

## WSL2で動かす場合

WSL2（WSLg）では、Windowsの音が次のように見えます。

- **RDPSink**：鳴らすとWindowsの既定スピーカーから音が出ます
- **RDPSource**：Windowsの「既定の録音デバイス」から録音できます

一方、**Windowsで再生中の音そのものは直接拾えません。** そこでVB-CABLEを経由させます。

1. パターンAと同じように、元のアプリの出力先を **CABLE Input** にする
2. Windowsの「サウンド設定 → 入力」で、既定の録音デバイスを **CABLE Output** にする
   （他のアプリのマイクもCABLEになるので、使い終わったら元に戻してください）
3. WSL側で準備して実行：
   ```
   sudo apt install -y libpulse0
   pip install soundcard numpy faster-whisper edge-tts miniaudio
   python voice_relay.py --capture RDPSource --output RDPSink
   ```

流れはこうなります。元のアプリ → CABLE → (RDPSource) → WSLで文字起こし・合成 → (RDPSink) → Windowsのスピーカー。拾う経路と鳴らす経路が別なので、やまびこにはなりません。

**GPUを使う場合**：WSL2でもCUDAは使えますが、faster-whisperには追加ライブラリが必要です。
```
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
export LD_LIBRARY_PATH=$(python -c 'import nvidia.cublas.lib, nvidia.cudnn.lib, os; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))')
```

## オプション

| オプション | 説明 | 既定 |
|---|---|---|
| `--capture` | 拾うデバイス | 既定スピーカーの音 |
| `--output` | AIボイスを鳴らすデバイス | 既定スピーカー |
| `--model` | Whisperモデル（tiny/base/small/medium/large-v3）。大きいほど正確で遅い | small |
| `--voice` | 声。`ja-JP-NanamiNeural`（女性）/ `ja-JP-KeitaNeural`（男性） | Nanami |
| `--lang` | 言語 | ja |
| `--keep-fillers` | 「えー」「あのー」等のつなぎ語もそのまま読む | 除去する |
| `--beam-size` | 大きいほど正確で遅い。速度優先なら1 | 5 |
| `--no-prompt` | `config/prompt.txt` の語彙ヒントを使わない | 使う |
| `--volume` | 読み上げの音量（0〜100）。100が元の音量で、それより大きくはできません | 100 |

実行中は **↑↓キー** で音量を5ずつ変えられます（読み上げ中でもすぐ反映されます）。`--volume` は起動時の音量です。

## 誤認識を減らす

固有名詞や専門語の誤認識には、2つの手があります。

### 1. 語彙を教えておく（`config/prompt.txt`）

よく出てくる語をファイルに書いておくと、Whisperがその語に寄せて書き起こしてくれます。

```
# config/prompt.txt
ラジオ、短波、BCL、ゲルマニウムラジオ、真空管、エジソン、NHK
```

1行1語でも読点区切りでも構いません。`#` で始まる行と空行は無視されます。ファイルが
なければ何も渡さないので、使わないならそのままで大丈夫です。
ファイルはそのままで一時的にオフにしたいときは `--no-prompt` を付けてください。

起動時に使用量が出ます。

```
📖 語彙ヒント: ラジオ、短波、BCL、ゲルマニウムラジオ、真空管… (34/223トークン)
```

**枠は223トークンです。** 日本語の目安は、漢字・カタカナ混じりの語彙リストで**約210文字**、
ひらがな中心なら**約240文字**（実測値。1文字あたり1.0〜1.4トークンで、漢字の固有名詞が
一番高くつきます）。英単語なら数百文字入ります。

枠を超えた分は**先頭から捨てられる**ので、**重要な語はファイルの後ろに書いてください**。
超過時は起動時に警告が出て、末尾だけが使われます。

語を並べすぎたり、文脈から外れた語を入れると、逆にその語を無理に当てはめた幻聴が増える
ことがあります。効果が出ないときは語を減らして切り分けてください。

### 2. モデルを大きくする

`--model medium` にすると精度が上がります。つなぎ語も書き起こし段階で落ちやすくなります。
ただしCPU動作ではかなり遅くなるので、GPUがある環境向けです。

あわせて `--beam-size` も効きます。既定は5で、`--beam-size 1` にすると速くなる代わりに
精度が落ちます（以前の既定はこちらでした）。

## フィラースキップ

「えー」「あのー」といったつなぎ語は、読み上げから自動で落とします。

画面には**聞こえたまま**が出て、落とした場合だけ `✂` の行が続きます。文字起こしの精度や、
落としすぎていないかを目で確かめられます。

```
📝 えー、明日は雨です
   ✂ 明日は雨です

📝 えーと
   ✂ （フィラーのみ・読み上げスキップ）

📝 明日は雨です
```

つなぎ語だけの区切りは読み上げません。また「なんかある？」「あの人です」のように
本文の一部になっている場合は落としません（句読点か文頭・文末で区切られているときだけ対象）。

元のしゃべり方をそのまま読ませたいときは `--keep-fillers` を付けてください。

## 調整ポイント（voice_relay.py 冒頭の定数）

- `SILENCE_END`：無音が何秒続いたら区切るか。短くするとレスポンスが速くなり、文が細切れになります
- `MAX_SEGMENT`：しゃべり続けていても区切る長さ（BGMが鳴りっぱなしの動画で効きます）
- `SILENCE_LEVEL`：無音とみなす音量。BGMで区切れないときは上げてください
- `FILLERS`：読み上げから落とすつなぎ語。落としたい語を足す／落としたくない語を外す

## 遅延の目安

区切り待ち（約0.6秒）+ 文字起こし + 音声合成で、**だいたい1〜3秒遅れ**になります。NVIDIA GPUがあれば自動的に使われ、`--model medium` 以上でも実用的な速さで動きます。

## トラブル

- **`CoInitialize` 関連のエラー** → 管理者権限なしの通常のターミナルで実行してみてください
- **`fromstring` 関連のエラー**（soundcardとnumpy 2の相性問題） → `pip install "numpy<2"`
- **GPUについて** → NVIDIA GPUがあれば自動で使い、使えなければCPUに切り替えます（起動時に「⚡ GPUで動かします」と出ればGPUが使われています）。Windowsでは初回にGPU用ライブラリ（約1GB）もフォルダ内にダウンロードされます
- **音楽部分で変な文が出る** → Whisperの癖です。`HALLUCINATIONS` に除外したい文を足してください
- **固有名詞がうまく聞き取れない** → `config/prompt.txt` にその語を書いておくと寄せられます（「誤認識を減らす」参照）
- **読み上げにはネット接続が必要**（edge-tts）。完全オフラインにしたい場合は `synthesize()` を VOICEVOX 呼び出しに差し替えれば対応できます
