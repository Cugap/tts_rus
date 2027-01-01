"""Замер 1/RTF для Silero v5_6_ru на CPU.

Положить v5_6_ru.pt рядом (https://models.silero.ai/models/tts/ru/v5_6_ru.pt)
и запустить в venv с torch: python silero_bench.py [threads...]
"""
import time, torch, sys

MODEL = 'v5_6_ru.pt'
SR = 48000
TEXT = (
    "В милой глубине души, где всё и вся — мечта, "
    "я помню то блаженное мгновенье, когда ты передо мной явилась, как виденье, "
    "как прекрасной незнакомки мимолётное виденье. "
    "Тогда ещё жизнь была полна надежд, и впереди сияла заря, "
    "а ветер нёс с полей запах свежей ржи и далёкой грозы. "
    "Мы шли по узкой тропинке между колосьев, и каждый шаг уносил нас всё дальше от дома, "
    "туда, где за холмами пряталось озеро с ледяной и прозрачной водой. "
    "К вечеру небо потемнело, первые молнии разорвали тучу, и дождь хлынул стеной, "
    "заставив нас укрыться под старой развесистой ивой у самой воды."
)

def run(threads):
    torch.set_num_threads(threads)
    model = torch.package.PackageImporter(MODEL).load_pickle("tts_models", "model")
    model.to(torch.device('cpu'))
    # warmup
    _ = model.apply_tts(text="Привет мир.", speaker='xenia', sample_rate=SR)
    t0 = time.perf_counter()
    audio = model.apply_tts(text=TEXT, speaker='xenia', sample_rate=SR)
    dt = time.perf_counter() - t0
    n = audio.shape[0] if hasattr(audio, 'shape') else len(audio)
    dur = n / SR
    print(f"threads={threads:2d}  audio={dur:6.2f}s  wall={dt:6.2f}s  1/RTF={dur/dt:6.2f}x")
    return dur, dt

if __name__ == '__main__':
    print(f"torch {torch.__version__}, text {len(TEXT)} chars")
    for th in ([1, 4, 8, 32] if len(sys.argv) < 2 else [int(x) for x in sys.argv[1:]]):
        run(th)
