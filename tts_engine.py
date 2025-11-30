import sherpa_onnx
import sounddevice as sd
import numpy as np
import asyncio


class TTSEngine:
    def __init__(self, model_dir: str):
        """
        初始化 TTS 引擎 (VITS)。
        建议模型：vits-melo-tts-zh_en (中英双语，发音自然)
        """
        print(f" 正在加载模型：{model_dir}...")
        model_config = sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=f"{model_dir}/model.onnx",
                lexicon=f"{model_dir}/lexicon.txt",
                tokens=f"{model_dir}/tokens.txt",
                data_dir=f"{model_dir}/espeak-ng-data",
            ),
            provider="cpu",  # VITS 非常轻量，CPU 足够，留 GPU 给 LLM
            num_threads=2
        )
        tts_config = sherpa_onnx.OfflineTtsConfig(model=model_config)
        self.tts = sherpa_onnx.OfflineTts(tts_config)
        self.sample_rate = self.tts.sample_rate

        # 查找虚拟音频线设备 (VB-Cable)
        devices = sd.query_devices()
        self.output_device = None
        for i, dev in enumerate(devices):
            if "CABLE Input" in dev['name'] or "VB-Audio" in dev['name']:
                self.output_device = i
                print(f"[Audio] 已连接到虚拟音频线 (Device Index: {i})")
                break

        if self.output_device is None:
            print("[Audio] 警告：未找到虚拟音频线，将使用默认扬声器（可能导致无法对口型）")

    async def speak(self, text: str):
        """
        合成并播放音频。此函数是阻塞播放的，但在 executor 中运行。
        """
        if not text: return

        print(f" 合成中: {text}")
        # 生成音频数据
        audio = self.tts.generate(text, sid=0, speed=1.0)
        samples = np.array(audio.samples, dtype=np.float32)

        # 播放音频
        loop = asyncio.get_running_loop()
        # run_in_executor 确保音频播放不会卡死 ASR 或 LLM
        await loop.run_in_executor(None, self._play_sync, samples)

    def _play_sync(self, samples):
        sd.play(samples, self.sample_rate, device=self.output_device, blocking=True)