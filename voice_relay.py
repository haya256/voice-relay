# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "soundcard", "numpy", "faster-whisper", "edge-tts", "miniaudio",
#   "nvidia-cublas-cu12; sys_platform == 'win32'",
#   "nvidia-cudnn-cu12; sys_platform == 'win32'",
#   "comtypes; sys_platform == 'win32'",
# ]
# ///
# 翻訳用のライブラリ (TRANSLATE_DEPS) は重いので、ここには書かず、翻訳を使うときだけ入れる
"""
PCで再生中の音声 → リアルタイム文字起こし → AIボイスで読み上げ

  拾う:   soundcard (WASAPIループバック)
  文字化: faster-whisper (ローカル)
  翻訳:   PLaMo 3 Translate 0.8B (ローカル) … --lang が ja 以外のとき日本語に訳す
  読上げ: edge-tts (Microsoftのニューラル音声・クラウド)
          または Windows標準音声 (SAPI・オフライン) … --engine windows

使い方:
  python voice_relay.py --list                          # デバイス一覧
  python voice_relay.py --capture "CABLE" --output "スピーカー"
  python voice_relay.py --engine windows --voice Ayumi  # ネットなしで読み上げ
  python voice_relay.py --lang en                       # 英語を日本語に訳して読む
"""
import argparse
import asyncio
import ctypes
import os
import queue
import re
import subprocess
import sys
import threading
import unicodedata
import warnings


def add_cuda_dlls():
    # pipで入れたNVIDIAのGPU用ライブラリ(cuBLAS/cuDNN)を見つけられるようにする
    if sys.platform != "win32":
        return
    try:
        import nvidia
    except ImportError:
        return
    for base in nvidia.__path__:
        for name in ("cublas", "cudnn"):
            d = os.path.join(base, name, "bin")
            if os.path.isdir(d):
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


add_cuda_dlls()

import edge_tts
import miniaudio
import numpy as np
import soundcard as sc
from faster_whisper import WhisperModel

# 録音の小さな途切れの警告は無害なので表示しない。
# soundcardはimport時に自前の"always"をフィルタ列の先頭へ入れるので、その後で上書きする
warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning,
                        message="data discontinuity")

SR = 16000            # 文字起こし用サンプリングレート
BLOCK = 0.1           # 何秒ずつ録音するか
SILENCE_LEVEL = 0.01  # これより小さい音量は「無音」とみなす
SILENCE_END = 0.6     # 無音がこの秒数続いたら1区切り
MAX_SEGMENT = 8.0     # 話し続けていてもこの秒数で区切る
MIN_SEGMENT = 0.5     # これより短い区切りは捨てる
TTS_SR = 24000
PLAY_CHUNK = 0.05     # 読み上げを何秒ずつ流すか。音量の変更はこの単位で効く
VOLUME_STEP = 5       # 矢印キー1回で変わる音量
SPACE_REPEAT = 0.3    # この秒数以内に続けて届いたスペースは同じ1回とみなす

# Whisperが無音や音楽でよく出す決まり文句
HALLUCINATIONS = {"ご視聴ありがとうございました", "ご視聴ありがとうございました。"}

# 読み上げから落とすつなぎ語。句読点か文頭・文末で区切られているときだけ落とす
FILLERS = [
    "うぅぅぅ", "ええ", "ええええええ", "えー", "えぇ",
    "あのー", "あー", "ああ",
    "そのー", "うぅ", "なんか", "へー",
    "ふむ", "ふぅ", "ん",
]


def com_init():
    # Windowsでは別スレッドから音声デバイスを使う前に必要
    if sys.platform == "win32":
        ctypes.windll.ole32.CoInitializeEx(None, 0)


def list_devices():
    print("■ 拾う側 (--capture) の候補")
    for m in sc.all_microphones(include_loopback=True):
        kind = "スピーカーの音" if m.isloopback else "マイク"
        print(f"  [{kind}] {m.name}")
    print("\n■ 鳴らす側 (--output) の候補")
    for s in sc.all_speakers():
        print(f"  {s.name}")
    print(f"\n既定のスピーカー: {sc.default_speaker().name}")
    if sys.platform == "win32":
        print("\n■ Windows標準音声 (--engine windows --voice) の候補")
        for name, _, lang in windows_voices():
            print(f"  {name}" + ("" if lang == JAPANESE else "  (日本語以外)"))


# ---------- 対話式でオプションを聞く (run.bat をオプションなしで起動したとき) ----------
MODELS = ["tiny", "base", "small", "medium", "large-v3"]
ENGINES = [("edge", "Edge (Microsoftのクラウド音声。自然だがネット接続が必要)"),
           ("windows", "Windows標準音声 (オフラインで動く。少し機械っぽい)")]
VOICES = [("ja-JP-NanamiNeural", "Nanami (女性)"), ("ja-JP-KeitaNeural", "Keita (男性)")]
LANGS = [("ja", "日本語 (翻訳なし)"), ("en", "英語 → 日本語に訳して読む"),
         ("zh", "中国語 → 日本語に訳して読む"), ("ko", "韓国語 → 日本語に訳して読む")]


INVALID = object()  # 入力が正しくないときの印 (None は「既定デバイス」の意味で使うので別にする)


def ask(question, parse):
    # parse が INVALID 以外を返すまで聞き直す。Enterだけなら parse("") に任せる
    while True:
        try:
            value = parse(input(question).strip())
        except ValueError:
            value = INVALID
        if value is not INVALID:
            return value
        print("  入力が正しくありません。もう一度どうぞ。")


def ask_choice(title, items, default_index):
    # items: [(値, 表示名)]。番号で選ぶ。Enterなら default_index
    print(f"\n■ {title}")
    for i, (_, label) in enumerate(items, 1):
        mark = " (既定)" if i - 1 == default_index else ""
        print(f"  {i}. {label}{mark}")

    def parse(s):
        if s == "":
            return items[default_index][0]
        n = int(s)
        return items[n - 1][0] if 1 <= n <= len(items) else INVALID
    return ask(f"番号を入力 [Enter={default_index + 1}]: ", parse)


def ask_yes_no(question, default):
    hint = "Y/n" if default else "y/N"

    def parse(s):
        if s == "":
            return default
        return {"y": True, "yes": True, "n": False, "no": False}.get(s.lower(), INVALID)
    return ask(f"\n{question} [{hint}]: ", parse)


def ask_int(question, default, lo, hi):
    def parse(s):
        if s == "":
            return default
        n = int(s)
        return n if lo <= n <= hi else INVALID
    return ask(f"\n{question} ({lo}〜{hi}) [Enter={default}]: ", parse)


def ask_options(args):
    print("オプションを順に聞きます。Enterだけで既定値になります。")

    # デバイスは名前の一部だと別のデバイスに当たることがあるので、IDで渡す
    default_out = sc.default_speaker()
    mics = sc.all_microphones(include_loopback=True)
    capture_items = [(None, f"既定スピーカーの音 ({default_out.name})")]
    capture_items += [(m.id, f"[{'スピーカーの音' if m.isloopback else 'マイク'}] {m.name}")
                      for m in mics]
    args.capture = ask_choice("拾う側 (--capture)", capture_items, 0)

    speakers = sc.all_speakers()
    output_items = [(None, f"既定スピーカー ({default_out.name})")]
    output_items += [(s.id, s.name) for s in speakers]
    while True:
        args.output = ask_choice("鳴らす側 (--output)", output_items, 0)
        mic, out = get_capture(args.capture), get_output(args.output)
        if not (mic.isloopback and mic.name == out.name):
            break
        print("⚠ 拾う側と同じデバイスです。AIボイスを拾ってやまびこになるので、別のものを選んでください。")

    lang_default = next((i for i, (l, _) in enumerate(LANGS) if l == args.lang), 0)
    print("\n(ほかの言語は --lang で指定できます。例: --lang fr)", end="")
    args.lang = ask_choice("聞き取る言語 (--lang)", LANGS, lang_default)

    if sys.platform == "win32":
        engine_default = next((i for i, (e, _) in enumerate(ENGINES) if e == args.engine), 0)
        args.engine = ask_choice("読み上げエンジン (--engine)", ENGINES, engine_default)
    if args.engine == "windows":
        voices = [(name, name) for name, _, lang in windows_voices() if lang == JAPANESE]
        if not voices:
            print("⚠ 日本語のWindows標準音声が見つかりません。Edgeを使います。")
            print("  (設定 → 時刻と言語 → 音声 → 音声の管理 で追加できます)")
            args.engine = "edge"
    if args.engine == "edge":
        voices = VOICES
    voice_default = next((i for i, (v, _) in enumerate(voices) if v == args.voice), 0)
    args.voice = ask_choice("声 (--voice)", voices, voice_default)
    args.volume = ask_int("読み上げの音量 (--volume)", args.volume, 0, 100)

    model_items = [(m, m) for m in MODELS]
    model_default = MODELS.index(args.model) if args.model in MODELS else 0
    print("\n(モデルは大きいほど正確で遅くなります)", end="")
    args.model = ask_choice("Whisperモデル (--model)", model_items, model_default)
    args.beam_size = ask_int("beam-size: 大きいほど正確で遅い。速度優先なら1 (--beam-size)",
                             args.beam_size, 1, 10)

    if args.lang == "ja":  # 翻訳するときはつなぎ語の処理をしないので聞かない
        args.keep_fillers = not ask_yes_no("「えー」「あのー」などのつなぎ語を読み上げから外しますか？",
                                           not args.keep_fillers)
    args.no_prompt = not ask_yes_no("config/prompt.txt の語彙ヒントを使いますか？",
                                    not args.no_prompt)

    start = ask_choice("このあとどうしますか？", [
        (True, "この設定で起動する"),
        (False, "この設定のコマンドを表示して終了する (コピペで次から同じ設定で起動できます)"),
    ], 0)
    print()
    return args, start


def device_arg(device_id, mic):
    # コマンドに書くデバイス指定。名前で同じデバイスに当たるなら読みやすい名前を、
    # 別のデバイスに当たってしまうならIDを使う
    find = get_capture if mic else get_output
    device = find(device_id)
    try:
        if find(device.name).id == device.id:
            return device.name
    except IndexError:
        pass
    return device.id


def build_command(args, p):
    # 既定値と違うオプションだけを付けたコマンド
    parts = [r".\run.bat"] + command_args(args, p)
    if len(parts) == 1:
        # オプションなしだと対話が始まってしまうので、既定値の音量を明示する
        parts += ["--volume", str(args.volume)]
    # 英数字と . _ - \ 以外を含むものは引用符で囲む (デバイスIDの { } は PowerShell で特別な意味になる)
    return " ".join(x if re.fullmatch(r"[A-Za-z0-9._\\-]+", x) else f'"{x}"' for x in parts)


def command_args(args, p):
    # 既定値と違うオプションだけを並べたもの
    parts = []
    if args.capture is not None:
        parts += ["--capture", device_arg(args.capture, mic=True)]
    if args.output is not None:
        parts += ["--output", device_arg(args.output, mic=False)]
    if args.engine != p.get_default("engine"):
        parts += ["--engine", args.engine]
    if args.voice != default_voice(args.engine):
        parts += ["--voice", args.voice]
    for dest in ("lang", "volume", "model", "beam_size"):
        if getattr(args, dest) != p.get_default(dest):
            parts += ["--" + dest.replace("_", "-"), str(getattr(args, dest))]
    for dest in ("keep_fillers", "no_prompt"):
        if getattr(args, dest):
            parts.append("--" + dest.replace("_", "-"))
    return parts


def get_capture(name):
    if name is None:
        # 既定スピーカーで鳴っている音を拾う
        return sc.get_microphone(sc.default_speaker().id, include_loopback=True)
    return sc.get_microphone(name, include_loopback=True)


def get_output(name):
    return sc.default_speaker() if name is None else sc.get_speaker(name)


# ---------- 1. 録音して、しゃべりの区切りごとに切り出す ----------
def capture_loop(mic, seg_q, pause):
    buf = []
    speaking = False
    silent = 0.0
    with mic.recorder(samplerate=SR) as rec:
        while True:
            data = rec.record(numframes=int(SR * BLOCK)).mean(axis=1)
            # 一時停止中も録音は読み続けて捨てる (閉じると再開時に待ちや古い音の流れ込みが出る)
            if pause.paused:
                buf = []
                speaking = False
                silent = 0.0
                continue
            loud = np.sqrt(np.mean(data ** 2)) > SILENCE_LEVEL

            if loud:
                speaking = True
                silent = 0.0
            elif speaking:
                silent += BLOCK

            if speaking:
                buf.append(data)

            length = len(buf) * BLOCK
            if speaking and (silent >= SILENCE_END or length >= MAX_SEGMENT):
                if length >= MIN_SEGMENT:
                    seg_q.put(np.concatenate(buf).astype(np.float32))
                buf = []
                speaking = False
                silent = 0.0


# ---------- 2. 文字起こし ----------
PROMPT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "prompt.txt")
PROMPT_TOKENS = 223   # Whisperのプロンプト枠。max_length(448)の半分-1
MUTE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "mute.txt")


def abbrev(text, width=34):
    return text if len(text) <= width else text[:width] + "…"


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(" " + text, add_special_tokens=False).ids)


def load_prompt(model, path=PROMPT_FILE):
    # よく出てくる語を教えておくと、Whisperはその語に寄せて書き起こしてくれる
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f]
    except OSError:
        return None
    text = " ".join(ln for ln in lines if ln and not ln.startswith("#"))
    if not text:
        return None

    tokenizer = getattr(model, "hf_tokenizer", None)
    if tokenizer is None:
        # 数えられないときはそのまま渡す（枠を超えた分は先頭から捨てられる）
        print(f"📖 語彙ヒント: {abbrev(text)}")
        return text

    trimmed = False
    while text and count_tokens(tokenizer, text) > PROMPT_TOKENS:
        # 枠外は先頭から捨てられるので、こちらで後ろを残して削る
        text = text[20:]
        trimmed = True
    if not text:
        return None
    if trimmed:
        print("⚠ 語彙ヒントが枠を超えたので末尾だけ使います（重要な語は後ろに書いてください）")
    print(f"📖 語彙ヒント: {abbrev(text)} "
          f"({count_tokens(tokenizer, text)}/{PROMPT_TOKENS}トークン)")
    return text


def normalize(text):
    # 全角/半角・大文字/小文字・空白の違いを無視して比べるため
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def load_mute(path=MUTE_FILE):
    # この語を含む文は読み上げない。1行1語、#で始まる行と空行は無視
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f]
    except OSError:
        return []
    words = [ln for ln in lines if ln and not ln.startswith("#")]
    if words:
        print(f"🔇 読み上げない語: {abbrev('、'.join(words))} ({len(words)}語)")
    return [(w, normalize(w)) for w in words]


def find_muted(text, mute):
    t = normalize(text)
    return next((w for w, nw in mute if nw in t), None)


def load_model(name):
    # まずGPUで試し、だめならCPUで動かす
    try:
        model = WhisperModel(name, device="cuda", compute_type="float16")
        segments, _ = model.transcribe(np.zeros(SR, dtype=np.float32))
        list(segments)  # 実際に1回動かして確認
        print("⚡ GPUで動かします")
        return model
    except Exception as e:
        print(f"GPUが使えないのでCPUで動かします ({e})")
        return WhisperModel(name, device="cpu", compute_type="int8")


def build_filler_re(words):
    # 長い語から試す（「えーと」の前に「えー」が当たると「と」が残る）
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    bound = r"[、。，．,.!?！？\s]"
    return re.compile(rf"(?:^|(?<={bound}))(?:{alts})(?={bound}|$)")


def strip_fillers(text, pattern):
    t = pattern.sub("", text)
    t = re.sub(r"(?:[、，]\s*){2,}", "、", t)    # 消した跡の連続読点をまとめる
    t = re.sub(r"(?:,\s*){2,}", ", ", t)
    t = re.sub(r"^[、。，．,.\s]+", "", t)       # 前後に残った句読点を落とす
    t = re.sub(r"[、，,\s]+$", "", t)
    return t.strip()


def stt_loop(model, seg_q, text_q, filler_re, stt_opts, pause, translator=None, mute=()):
    while True:
        audio = seg_q.get()
        turn = pause.turn
        segments, _ = model.transcribe(audio, **stt_opts)
        text = "".join(s.text for s in segments).strip()
        if pause.stale(turn):  # 文字起こし中に一時停止された分は捨てる
            continue
        if not text or text in HALLUCINATIONS:
            continue

        # 頭の印は読み上げの速さの見込み (> ふつう, -> 約1.25倍, --> 約1.5倍)。
        # 速さは読み上げ待ちの数で決まるので、いま待っている数から予想する
        if translator:
            # 原文を先に出してから訳す (訳すあいだも何が聞こえたかわかるように)
            print(f"{'-' * speed_level(text_q.qsize())}> {text}", flush=True)
            try:
                spoken = translator.translate(text)
            except Exception as e:
                print(f"   ⚠ 翻訳失敗: {e}", flush=True)
                continue
            if pause.stale(turn):
                continue
            print(f"   🌐 {spoken or '（訳が空・読み上げスキップ）'}", flush=True)
            muted = spoken and find_muted(spoken, mute)
            if muted:
                print(f"   🔇 （「{muted}」を含むので読み上げスキップ）", flush=True)
                continue
            if spoken:
                text_q.put(spoken)
            continue

        muted = find_muted(text, mute)
        if muted:
            print(f"> {text}", flush=True)
            print(f"   🔇 （「{muted}」を含むので読み上げスキップ）", flush=True)
            continue
        # 画面は聞こえたまま出し、読み上げだけフィラーを落とす
        spoken = strip_fillers(text, filler_re) if filler_re else text
        level = speed_level(text_q.qsize()) if spoken else 0
        print(f"{'-' * level}> {text}", flush=True)
        if spoken != text:
            print(f"   ✂ {spoken or '（フィラーのみ・読み上げスキップ）'}", flush=True)
        if spoken:
            text_q.put(spoken)


# ---------- 2.5 翻訳 (--lang が ja 以外のとき) ----------
TRANSLATE_MODEL = "pfnet/plamo-3-translate-0.8b"
TRANSLATE_MAX_TOKENS = 256
# 翻訳用のライブラリ。transformers はモデルの config.json の版に合わせる (v5 は非対応)
TRANSLATE_DEPS = ["torch", "transformers==4.57.1", "accelerate", "numba"]
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu126"  # GPUのないPCでもCPUで動く
LOCAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".local")
TRANSLATE_OK_FILE = os.path.join(LOCAL_DIR, "translate-download-ok")  # ダウンロードに同意した印
RELAUNCHED = "VOICE_RELAY_TRANSLATE"  # 翻訳用ライブラリ付きで起動し直したときの印


def has_translate_deps():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def relaunch_with_translate_deps(args, p):
    # 翻訳用のライブラリを足して、uv で自分を起動し直す。戻り値は終了コード
    uv = os.environ.get("UV")
    if not uv or os.environ.get(RELAUNCHED):
        print("翻訳には次のライブラリが必要です:")
        print("  pip install " + " ".join(TRANSLATE_DEPS))
        return 1

    if not os.path.exists(TRANSLATE_OK_FILE):
        print("翻訳には、翻訳用のライブラリ (PyTorch など・約2.5GB) のダウンロードが必要です。")
        print("一度ダウンロードすれば次からは聞きません (.local フォルダに入ります)。")
        try:
            ok = ask_yes_no("ダウンロードしますか？", True)
        except (KeyboardInterrupt, EOFError):
            ok = False
        if not ok:
            print("翻訳をやめて終了します (日本語だけなら --lang ja で動きます)")
            return 0
        os.makedirs(LOCAL_DIR, exist_ok=True)
        with open(TRANSLATE_OK_FILE, "w", encoding="utf-8") as f:
            f.write("翻訳用ライブラリのダウンロードに同意済み。消すとまた聞きます\n")

    cmd = [uv, "run"]
    if sys.platform == "win32":
        cmd += ["--index", TORCH_CUDA_INDEX]  # Windows の PyPI の torch は CPU 版しかない
    for dep in TRANSLATE_DEPS:
        cmd += ["--with", dep]
    cmd += ["--script", os.path.abspath(__file__)] + command_args(args, p)
    child = subprocess.Popen(cmd, env={**os.environ, RELAUNCHED: "1"})
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            pass  # Ctrl+C は起動し直した側にも届くので、そちらが終わるのを待つ


class Translator:
    # 聞き取った外国語を日本語に訳す。torch は重いので、翻訳を使うときだけ読み込む
    def __init__(self, source_lang):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.source_lang = source_lang
        self.context = None  # 直前の原文。文の途中で区切られたときの訳を安定させる
        self.tokenizer = AutoTokenizer.from_pretrained(TRANSLATE_MODEL, trust_remote_code=True)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDAが見つかりません")
            self.model = self._load("cuda", torch.bfloat16)
            self.translate("Hello.")  # 実際に1回動かして確認
            print("⚡ 翻訳もGPUで動かします")
        except Exception as e:
            print(f"翻訳はGPUが使えないのでCPUで動かします ({e})")
            self.model = self._load("cpu", torch.float32)
        self.context = None

    def _load(self, device, dtype):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            TRANSLATE_MODEL, trust_remote_code=True, dtype=dtype)
        return model.to(device).eval()

    def translate(self, text):
        options = dict(source_lang=self.source_lang, target_lang="ja")
        if self.context:
            options["context"] = self.context
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
            **options,
        ).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False,
                                         max_new_tokens=TRANSLATE_MAX_TOKENS)
        result = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                       skip_special_tokens=True)
        self.context = text
        return result.strip()


# ---------- 音量 (実行中に矢印キーで変えられる) ----------
class Volume:
    def __init__(self, value):
        self.value = value  # 0〜100

    def gain(self):
        return self.value / 100

    def change(self, delta):
        self.value = max(0, min(100, self.value + delta))
        print(f"🔊 音量 {self.value}", flush=True)


class Pause:
    # スペースキーで一時停止/再開。止めている間は聞き取らないので Whisper も動かない (GPUが休む)
    def __init__(self, seg_q, text_q):
        self.paused = False
        self.turn = 0  # 一時停止するたびに増やす。処理中のものが古くなったかの目印
        self.seg_q, self.text_q = seg_q, text_q

    def stale(self, turn):
        return self.paused or turn != self.turn

    def toggle(self):
        if self.paused:
            self.paused = False
            print("▶ 再開", flush=True)
            return
        self.paused = True
        self.turn += 1
        # 押した時点で溜まっていた分は捨てる
        for q in (self.seg_q, self.text_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        print("⏸ 一時停止中 (スペースで再開)", flush=True)


def read_keys(on_up, on_down, on_space):
    # ↑↓キーで on_up / on_down、スペースで on_space を呼ぶ。別スレッドで回す
    if sys.platform == "win32":
        import _thread
        import msvcrt
        import time
        last_space = 0.0
        while True:
            if not msvcrt.kbhit():
                time.sleep(0.05)
                continue
            ch = msvcrt.getwch()
            if ch in (" ", "　"):  # 日本語入力がオンだと全角スペースで届く
                # 日本語入力がオンだと1回押しただけで2つ届くことがあるので、続けて来た分は無視する
                now = time.monotonic()
                if now - last_space >= SPACE_REPEAT:
                    on_space()
                last_space = now
            elif ch == "\x03":  # Ctrl+C を読んでしまったときは本体に伝える
                _thread.interrupt_main()
            elif ch in ("\x00", "\xe0"):  # 矢印キーは2文字で届く
                code = msvcrt.getwch()
                if code == "H":
                    on_up()
                elif code == "P":
                    on_down()
    else:
        import termios
        import tty
        if not sys.stdin.isatty():
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # Enterなしで1文字ずつ読む。Ctrl+Cはそのまま効く
        try:
            while True:
                ch = sys.stdin.read(1)
                if ch == " ":
                    on_space()
                    continue
                if ch != "\x1b" or sys.stdin.read(1) != "[":
                    continue
                code = sys.stdin.read(1)
                if code == "A":
                    on_up()
                elif code == "B":
                    on_down()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------- 3. 読み上げ ----------
EDGE_VOICE = "ja-JP-NanamiNeural"
JAPANESE = "411"  # Windowsの言語ID

# Windows標準音声の置き場所。OneCore (Ayumi等) を先に、昔からの SAPI (Haruka Desktop) を後に探す
WINDOWS_VOICE_KEYS = [r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices",
                      r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices"]
SAPI_24KHZ_16BIT_MONO = 26  # SAPIの音声形式の番号 SAFT24kHz16BitMono (TTS_SR と合わせる)
SAPI_IS_NOT_XML = 16        # 文字起こしに < や & が入っていてもタグとして解釈させない

# 読み上げ待ちが溜まった数に応じた速さ (段階 0=ふつう, 1=約1.25倍, 2=約1.5倍)
EDGE_RATES = ["+0%", "+25%", "+50%"]
SAPI_RATES = [0, 2, 4]  # SAPI は -10〜10。1 上げるごとに約1.1倍


def speed_level(backlog_count):
    return min(backlog_count, len(EDGE_RATES) - 1)


def sapi():
    # SAPI は Windows の COM 部品。comtypes は import 時にそのスレッドの COM を初期化するので、
    # com_init() と同じ方式 (マルチスレッド) になるよう先に指定しておく
    sys.coinit_flags = 0
    import comtypes.client
    return comtypes.client


def windows_voices():
    # [(短い名前, SAPIの音声, 言語ID)]。名前は "Microsoft Ayumi - Japanese (Japan)" → "Ayumi"
    voices = []
    for key in WINDOWS_VOICE_KEYS:
        category = sapi().CreateObject("SAPI.SpObjectTokenCategory")
        try:
            category.SetId(key, False)
        except Exception:
            continue  # その種類の音声が入っていない
        tokens = category.EnumerateTokens()
        for i in range(tokens.Count):
            token = tokens.Item(i)
            name = re.sub(r"^Microsoft\s+|\s+-\s.*$", "", token.GetDescription())
            lang = token.GetAttribute("Language").split(";")[0].lower()
            voices.append((name, token, lang))
    return voices


def find_windows_voice(name):
    # 名前の一部で探す (完全一致を優先)。name が None なら最初の日本語の音声
    voices = windows_voices()
    if name is None:
        hits = [v for v in voices if v[2] == JAPANESE]
    else:
        hits = ([v for v in voices if v[0].lower() == name.lower()]
                or [v for v in voices if name.lower() in v[0].lower()])
    return hits[0] if hits else None


def default_voice(engine):
    if engine == "edge":
        return EDGE_VOICE
    found = find_windows_voice(None)
    return found[0] if found else None


class EdgeVoice:
    def __init__(self, voice):
        self.voice = voice

    def synthesize(self, text, level):
        rate = EDGE_RATES[level]

        async def run():
            mp3 = b""
            async for chunk in edge_tts.Communicate(text, self.voice, rate=rate).stream():
                if chunk["type"] == "audio":
                    mp3 += chunk["data"]
            return mp3

        mp3 = asyncio.run(run())
        decoded = miniaudio.decode(
            mp3,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=TTS_SR,
        )
        return np.array(decoded.samples, dtype=np.float32)


class WindowsVoice:
    # COM の部品は作ったスレッドで使うので、読み上げスレッドの中で作ること
    def __init__(self, name):
        self.speaker = sapi().CreateObject("SAPI.SpVoice")
        self.speaker.Voice = find_windows_voice(name)[1]

    def synthesize(self, text, level):
        # スピーカーではなくメモリに読み上げさせ、その音声を受け取る
        stream = sapi().CreateObject("SAPI.SpMemoryStream")
        fmt = sapi().CreateObject("SAPI.SpAudioFormat")
        fmt.Type = SAPI_24KHZ_16BIT_MONO
        stream.Format = fmt
        self.speaker.AudioOutputStream = stream
        self.speaker.Rate = SAPI_RATES[level]
        self.speaker.Speak(text, SAPI_IS_NOT_XML)
        pcm = np.frombuffer(bytes(stream.GetData()), dtype=np.int16)
        return pcm.astype(np.float32) / 32768


def tts_loop(output_name, engine, voice_name, text_q, volume, pause):
    com_init()
    speaker = get_output(output_name)
    voice = WindowsVoice(voice_name) if engine == "windows" else EdgeVoice(voice_name)
    while True:
        text = text_q.get()
        # 読み上げが追いつかず溜まっていたら、まとめて早口で読む (溜まるほど速く)
        backlog = []
        while not text_q.empty():
            backlog.append(text_q.get_nowait())
        text = " ".join([text] + backlog)
        turn = pause.turn

        try:
            audio = voice.synthesize(text, speed_level(len(backlog)))
            # 少しずつ流して、そのつど今の音量を掛ける (再生中の変更もすぐ効く)。
            # 一時停止されたら合成中・再生中のものも捨てる
            n = int(TTS_SR * PLAY_CHUNK)
            with speaker.player(samplerate=TTS_SR) as player:
                for i in range(0, len(audio), n):
                    if pause.stale(turn):
                        break
                    player.play(audio[i:i + n] * volume.gain())
        except Exception as e:
            print(f"⚠ 読み上げ失敗: {e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true", help="デバイス一覧を表示")
    p.add_argument("--capture", help="拾うデバイス名(一部でOK)。省略=既定スピーカーの音")
    p.add_argument("--output", help="AIボイスを鳴らすデバイス名(一部でOK)。省略=既定スピーカー")
    p.add_argument("--model", default="small", help="Whisperモデル: tiny/base/small/medium/large-v3")
    p.add_argument("--engine", choices=["edge", "windows"], default="edge",
                   help="読み上げエンジン: edge=クラウド(要ネット) / windows=Windows標準音声(オフライン)")
    p.add_argument("--voice",
                   help="声。edgeなら例: ja-JP-KeitaNeural (既定 Nanami)、"
                        "windowsなら名前の一部で例: Ayumi (既定 最初の日本語音声。--list で一覧)")
    p.add_argument("--lang", default="ja",
                   help="聞き取る言語 (例: en, zh, ko)。ja 以外にすると日本語に訳して読む")
    p.add_argument("--keep-fillers", action="store_true",
                   help="「えー」「あのー」等のつなぎ語もそのまま読む")
    p.add_argument("--beam-size", type=int, default=5,
                   help="大きいほど正確で遅い。速度優先なら1")
    p.add_argument("--no-prompt", action="store_true",
                   help="config/prompt.txt の語彙ヒントを使わない")
    p.add_argument("--volume", type=int, default=100,
                   help="読み上げの音量 0〜100。100=元の音量のまま")
    p.add_argument("--ask", action="store_true",
                   help="オプションを対話式で聞く (run.bat をオプションなしで起動したとき)")
    args = p.parse_args()

    if args.ask:
        try:
            args, start = ask_options(args)
            if not start:
                print("次のコマンドで、同じ設定のまま起動できます:\n")
                print("  " + build_command(args, p) + "\n")
                input("(Enterで閉じます)")
                return
        except (KeyboardInterrupt, EOFError):
            print("\n終了")
            return

    if args.engine == "windows" and sys.platform != "win32":
        p.error("--engine windows は Windows でだけ使えます")
    if args.voice is None:
        args.voice = default_voice(args.engine)
        if args.voice is None:
            p.error("日本語のWindows標準音声が見つかりません (--list で一覧)")
    elif args.engine == "windows":
        found = find_windows_voice(args.voice)
        if found is None:
            p.error(f"Windows標準音声「{args.voice}」が見つかりません (--list で一覧)")
        args.voice = found[0]

    if not 0 <= args.volume <= 100:
        p.error("--volume は 0〜100 で指定してください")

    if args.list:
        list_devices()
        return

    if sys.platform.startswith("linux") and args.capture is None:
        # WSL2ではWindows側で鳴っている音は直接拾えない。
        # Windowsの既定の録音デバイスが「RDPSource」として見えるのでそれを使う。
        print("WSL2では --capture RDPSource を指定してください (README参照)")
        return

    if args.lang != "ja" and not has_translate_deps():
        sys.exit(relaunch_with_translate_deps(args, p))

    mic = get_capture(args.capture)
    out = get_output(args.output)
    print(f"🎧 拾う:   {mic.name}")
    print(f"🔊 鳴らす: {out.name} (音量 {args.volume})")
    engine_label = "Windows標準音声" if args.engine == "windows" else "Edge"
    print(f"🗣 声:     {args.voice} ({engine_label})")
    if mic.isloopback and mic.name == out.name:
        print("⚠ 拾う側と鳴らす側が同じです。AIボイスを拾ってやまびこになります。")
        print("  --output で別のデバイスを指定してください (--list で一覧)。")
        return

    print(f"Whisperモデル({args.model})を読み込み中...")
    model = load_model(args.model)

    if args.no_prompt:
        prompt = None
        print("📖 語彙ヒント: オフ (--no-prompt)")
    else:
        prompt = load_prompt(model)

    stt_opts = dict(
        language=args.lang,
        beam_size=args.beam_size,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=prompt,
    )

    translator = None
    if args.lang != "ja":
        print(f"🌐 翻訳: {args.lang} → ja (PLaMo 3 Translate 0.8B) を読み込み中...")
        translator = Translator(args.lang)

    seg_q, text_q = queue.Queue(), queue.Queue()
    volume = Volume(args.volume)
    pause = Pause(seg_q, text_q)
    threading.Thread(target=read_keys,
                     args=(lambda: volume.change(VOLUME_STEP), lambda: volume.change(-VOLUME_STEP),
                           pause.toggle),
                     daemon=True).start()

    # つなぎ語は日本語の語なので、翻訳するときは使わない
    filler_re = None if args.keep_fillers or translator else build_filler_re(FILLERS)
    mute = load_mute()
    threading.Thread(target=stt_loop, args=(model, seg_q, text_q, filler_re, stt_opts, pause, translator, mute),
                     daemon=True).start()
    threading.Thread(target=tts_loop, args=(args.output, args.engine, args.voice, text_q, volume, pause), daemon=True).start()

    print(f"開始しました。↑↓キーで音量調整 ({VOLUME_STEP}ずつ)、スペースで一時停止/再開、Ctrl+C で終了\n")
    try:
        capture_loop(mic, seg_q, pause)
    except KeyboardInterrupt:
        print("\n終了")


if __name__ == "__main__":
    main()
