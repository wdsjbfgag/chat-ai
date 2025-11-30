import sherpa_onnx
import sounddevice as sd
import numpy as np
import asyncio
import queue


class ASREngine:
    def __init__(self, model_dir: str):
        """
        初始化实时语音识别引擎。
        使用 Sherpa-ONNX 的流式识别器，支持端点检测（VAD）。
        """
        print(f" 正在加载模型：{model_dir}...")
        # 配置识别器参数
        # 这里的模型路径需指向下载好的 zipformer 文件夹
        self.recognizer = sherpa_onnx.OnlineRecognizer(
            tokens=f"{model_dir}/tokens.txt",
            encoder=f"{model_dir}/encoder-epoch-99-avg-1.onnx",
            decoder=f"{model_dir}/decoder-epoch-99-avg-1.onnx",
            joiner=f"{model_dir}/joiner-epoch-99-avg-1.onnx",
            num_threads=1,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint=True,  # 启用自动断句
            rule1_min_trailing_silence=2.0,  # 句尾静音阈值，越小响应越快，但易被打断
            rule2_min_trailing_silence=0.8,
            rule3_min_utterance_length=1000.0
        )
        self.sample_rate = 16000
        self.audio_queue = queue.Queue()
        self.running = False

    def _audio_callback(self, indata, frames, time, status):
        """SoundDevice 的回调函数，将麦克风音频推入队列"""
        if status:
            print(f"[Audio Error] {status}")
        self.audio_queue.put(bytes(indata))

    async def start_listening(self, output_queue: asyncio.Queue):
        """
        异步监听循环：读取音频 -> 识别 -> 输出文本到队列
        """
        self.running = True
        # 开启麦克风流
        stream_device = sd.InputStream(
            channels=1,
            samplerate=self.sample_rate,
            dtype="float32",
            callback=self._audio_callback
        )

        print(" 监听已启动...")
        with stream_device:
            # 创建识别流状态
            stream = self.recognizer.create_stream()
            while self.running:
                # 1. 处理音频数据
                while not self.audio_queue.empty():
                    data = self.audio_queue.get()
                    samples = np.frombuffer(data, dtype=np.float32)
                    stream.accept_waveform(self.sample_rate, samples)

                # 2. 执行解码（只要有数据就解码）
                while self.recognizer.is_ready(stream):
                    self.recognizer.decode_stream(stream)

                # 3. 检测是否说话结束（Endpoint）
                is_endpoint = self.recognizer.is_endpoint(stream)
                result_text = self.recognizer.get_result(stream)

                # 4. 如果检测到完整句子，输出并重置流
                if result_text and is_endpoint:
                    clean_text = result_text.strip()
                    if len(clean_text) > 0:
                        print(f"\n[User] 听到: {clean_text}")
                        await output_queue.put(clean_text)
                        self.recognizer.reset(stream)

                # 让出控制权，避免阻塞事件循环
                await asyncio.sleep(0.02)