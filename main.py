import asyncio
import re
from asr_engine import ASREngine
from llm_engine import LLMEngine
from tts_engine import TTSEngine
from vts_client import VTSClient

# === 配置路径 ===
# 请根据实际下载位置修改
MODEL_PATHS = {
    "llm": "./models/qwen2-7b-instruct-q5_k_m.gguf",
    "asr": "./models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
    "tts": "./models/vits-melo-tts-zh_en"
}


async def main():
    # 1. 初始化各模块
    print("=== 系统初始化中 ===")

    # 尝试将 LLM 加载到 GPU。如果是 8GB 显卡，且 VTS 占用高，
    # 建议将 n_gpu_layers 设为 25 左右，防止 OOM (Out Of Memory)
    llm = LLMEngine(MODEL_PATHS["llm"], n_gpu_layers=-1)

    asr = ASREngine(MODEL_PATHS["asr"])
    tts = TTSEngine(MODEL_PATHS["tts"])

    vts = VTSClient()
    # 尝试连接 VTS (非阻塞)
    asyncio.create_task(vts.connect())

    # 2. 创建通信队列
    # ASR -> LLM 的文本队列
    user_input_queue = asyncio.Queue()

    # 3. 启动 ASR 监听任务
    asyncio.create_task(asr.start_listening(user_input_queue))

    print("\n=== 初始化完成，请开始对话 ===")

    # 4. 主循环：消费用户输入 -> LLM 思考 -> TTS/VTS 执行
    while True:
        # 等待用户语音输入
        user_text = await user_input_queue.get()

        if user_text:
            print(f" 处理中...")

            # 流式缓冲器
            sentence_buffer = ""

            # 这里的逻辑是：
            # LLM 吐出字符 -> 拼凑成句子 -> 遇到标点符号 -> 切割 ->
            # 提取情感标签发给 VTS -> 纯文本发给 TTS

            async for token in llm.chat_stream(user_text):
                sentence_buffer += token

                # 检测情感标签 [happy] 并立即触发
                tag_match = re.search(r'\[(.*?)]', sentence_buffer)
                if tag_match:
                    emotion = tag_match.group(1)
                    print(f"[Emotion] 检测到情感: {emotion}")
                    asyncio.create_task(vts.trigger_emotion(emotion))
                    # 从文本中移除标签，避免 TTS 读出来
                    sentence_buffer = sentence_buffer.replace(tag_match.group(0), "")

                # 检测句号、感叹号、问号作为断句
                # 这样可以实现 LLM 还没生成完第二句，TTS 已经在读第一句了
                if any(p in sentence_buffer for p in ["。", "！", "？", ".", "!", "?", "\n"]):
                    clean_sent = sentence_buffer.strip()
                    if len(clean_sent) > 0:
                        # 异步生成语音（实际上内部是串行播放的，因为人嘴只有一张）
                        await tts.speak(clean_sent)
                    sentence_buffer = ""

            # 处理剩余的尾巴文本
            if sentence_buffer.strip():
                await tts.speak(sentence_buffer.strip())

            print(" 回复结束，等待下一次输入...")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("系统关闭。")