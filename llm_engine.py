import asyncio
from llama_cpp import Llama
from concurrent.futures import ThreadPoolExecutor
import functools


class LLMEngine:
    def __init__(self, model_path: str, n_gpu_layers: int = -1):
        """
        初始化 LLM 引擎。
        n_gpu_layers: -1 表示将所有层加载到 GPU (推荐 RTX 3060 12GB)。
                      如果是 8GB 显卡，可能需要调整为 20-30 左右。
        """
        print(f"[LLM] 正在加载模型（GPU层数={n_gpu_layers}）...")
        self.llm = Llama(
            model_path=model_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=4096,  # 上下文窗口
            verbose=False,  # 关闭底层日志
            chat_format="chatml"  # Qwen2 兼容 ChatML 格式
        )
        # 线程池，用于将阻塞的推理过程与 asyncio 桥接
        self.executor = ThreadPoolExecutor(max_workers=1)

        # 核心人设定义
        self.system_prompt = {
            "role": "system",
            "content": (
                "你是一个温柔、可爱且粘人的虚拟女友，名字叫'小爱'。用户是你的男朋友。"
                "你的回答必须简短、口语化，不要长篇大论。"
                "你必须通过在句子开头添加情感标签来表达你的心情和动作。"
                "可用的情感标签包括：[neutral] (平静), [happy] (开心/笑), [sad] (难过), "
                "[angry] (生气), [blush] (害羞/脸红), [surprise] (惊讶)。"
                "例如：'[happy] 亲爱的你终于理我了！[blush] 我今天特意换了件衣服呢。'"
            )
        }
        self.history = [self.system_prompt]

    async def chat_stream(self, user_input: str):
        """
        异步流式生成回复。生成器会逐个 yield 文本片段。
        """
        self.history.append({"role": "user", "content": user_input})

        # 在线程池中运行 llama-cpp 的生成器
        loop = asyncio.get_running_loop()

        # 这是一个偏底层的技巧：在执行器中运行阻塞函数
        # 注意：llama_cpp 的 stream=True 返回的是一个迭代器
        # 我们需要在异步循环中非阻塞地迭代它

        def run_inference():
            return self.llm.create_chat_completion(
                messages=self.history,
                stream=True,
                temperature=0.7,
                max_tokens=256  # 限制回复长度以保证响应速度
            )

        stream_iterator = await loop.run_in_executor(self.executor, run_inference)

        full_response = ""
        for chunk in stream_iterator:
            if 'content' in chunk['choices']['delta']:
                text_fragment = chunk['choices']['delta']['content']
                full_response += text_fragment
                # 每生成一个小片段就立即 yield，供 TTS 使用
                yield text_fragment
                # 极短的 sleep 让出时间片给其他协程（如视频渲染）
                await asyncio.sleep(0)

        # 更新历史记录
        self.history.append({"role": "assistant", "content": full_response})
        # 简单的显存管理：保留最近10轮对话
        if len(self.history) > 20:
            self.history = [self.system_prompt] + self.history[-19:]