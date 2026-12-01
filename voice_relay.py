# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "soundcard", "numpy", "faster-whisper", "edge-tts", "miniaudio",
#   "nvidia-cublas-cu12; sys_platform == 'win32'",
#   "nvidia-cudnn-cu12; sys_platform == 'win32'",
# ]
# ///
"""
PCで再生中の音声 → リアルタイム文字起こし → AIボイスで読み上げ

  拾う:   soundcard (WASAPIループバック)
  文字化: faster-whisper (ローカル)
  読上げ: edge-tts (Microsoftのニューラル音声)

使い方:
  python voice_relay.py --list                          # デバイス一覧
  python voice_relay.py --capture "CABLE" --output "スピーカー"
"""
import argparse
import asyncio
import ctypes
import os
import queue
import re
import sys
import threading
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


def get_capture(name):
    if name is None:
        # 既定スピーカーで鳴っている音を拾う
        return sc.get_microphone(sc.default_speaker().id, include_loopback=True)
    return sc.get_microphone(name, include_loopback=True)


def get_output(name):
    return sc.default_speaker() if name is None else sc.get_speaker(name)


# ---------- 1. 録音して、しゃべりの区切りごとに切り出す ----------
def capture_loop(mic, seg_q):
    buf = []
    speaking = False
    silent = 0.0
    with mic.recorder(samplerate=SR) as rec:
        while True:
            data = rec.record(numframes=int(SR * BLOCK)).mean(axis=1)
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


def stt_loop(model, seg_q, text_q, filler_re, stt_opts):
    while True:
        audio = seg_q.get()
        segments, _ = model.transcribe(audio, **stt_opts)
        text = "".join(s.text for s in segments).strip()
        if not text or text in HALLUCINATIONS:
            continue

        # 画面は聞こえたまま出し、読み上げだけフィラーを落とす
        print(f"📝 {text}", flush=True)
        spoken = strip_fillers(text, filler_re) if filler_re else text
        if spoken != text:
            print(f"   ✂ {spoken or '（フィラーのみ・読み上げスキップ）'}", flush=True)
        if spoken:
            text_q.put(spoken)


# ---------- 音量 (実行中に矢印キーで変えられる) ----------
class Volume:
    def __init__(self, value):
        self.value = value  # 0〜100

    def gain(self):
        return self.value / 100

    def change(self, delta):
        self.value = max(0, min(100, self.value + delta))
        print(f"🔊 音量 {self.value}", flush=True)


def read_arrow_keys(on_up, on_down):
    # ↑↓キーが押されたら on_up / on_down を呼ぶ。別スレッドで回す
    if sys.platform == "win32":
        import _thread
        import msvcrt
        import time
        while True:
            if not msvcrt.kbhit():
                time.sleep(0.05)
                continue
            ch = msvcrt.getwch()
            if ch == "\x03":  # Ctrl+C を読んでしまったときは本体に伝える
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
                if sys.stdin.read(1) != "\x1b" or sys.stdin.read(1) != "[":
                    continue
                code = sys.stdin.read(1)
                if code == "A":
                    on_up()
                elif code == "B":
                    on_down()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------- 3. 読み上げ ----------
def synthesize(text, voice, rate):
    async def run():
        mp3 = b""
        async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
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


def tts_loop(output_name, voice, text_q, volume):
    com_init()
    speaker = get_output(output_name)
    while True:
        text = text_q.get()
        # 読み上げが追いつかず溜まっていたら、まとめて少し早口で読む
        backlog = []
        while not text_q.empty():
            backlog.append(text_q.get_nowait())
        rate = "+25%" if backlog else "+0%"
        text = " ".join([text] + backlog)

        try:
            audio = synthesize(text, voice, rate)
            # 少しずつ流して、そのつど今の音量を掛ける (再生中の変更もすぐ効く)
            n = int(TTS_SR * PLAY_CHUNK)
            with speaker.player(samplerate=TTS_SR) as player:
                for i in range(0, len(audio), n):
                    player.play(audio[i:i + n] * volume.gain())
        except Exception as e:
            print(f"⚠ 読み上げ失敗: {e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true", help="デバイス一覧を表示")
    p.add_argument("--capture", help="拾うデバイス名(一部でOK)。省略=既定スピーカーの音")
    p.add_argument("--output", help="AIボイスを鳴らすデバイス名(一部でOK)。省略=既定スピーカー")
    p.add_argument("--model", default="small", help="Whisperモデル: tiny/base/small/medium/large-v3")
    p.add_argument("--voice", default="ja-JP-NanamiNeural", help="例: ja-JP-KeitaNeural")
    p.add_argument("--lang", default="ja")
    p.add_argument("--keep-fillers", action="store_true",
                   help="「えー」「あのー」等のつなぎ語もそのまま読む")
    p.add_argument("--beam-size", type=int, default=5,
                   help="大きいほど正確で遅い。速度優先なら1")
    p.add_argument("--no-prompt", action="store_true",
                   help="config/prompt.txt の語彙ヒントを使わない")
    p.add_argument("--volume", type=int, default=100,
                   help="読み上げの音量 0〜100。100=元の音量のまま")
    args = p.parse_args()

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

    mic = get_capture(args.capture)
    out = get_output(args.output)
    print(f"🎧 拾う:   {mic.name}")
    print(f"🔊 鳴らす: {out.name} (音量 {args.volume})")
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

    volume = Volume(args.volume)
    threading.Thread(target=read_arrow_keys,
                     args=(lambda: volume.change(VOLUME_STEP), lambda: volume.change(-VOLUME_STEP)),
                     daemon=True).start()

    seg_q, text_q = queue.Queue(), queue.Queue()
    filler_re = None if args.keep_fillers else build_filler_re(FILLERS)
    threading.Thread(target=stt_loop, args=(model, seg_q, text_q, filler_re, stt_opts), daemon=True).start()
    threading.Thread(target=tts_loop, args=(args.output, args.voice, text_q, volume), daemon=True).start()

    print(f"開始しました。↑↓キーで音量調整 ({VOLUME_STEP}ずつ)、Ctrl+C で終了\n")
    try:
        capture_loop(mic, seg_q)
    except KeyboardInterrupt:
        print("\n終了")


if __name__ == "__main__":
    main()
