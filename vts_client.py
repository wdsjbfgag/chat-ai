import websockets
import json
import asyncio


class VTSClient:
    def __init__(self, port=8001):
        self.uri = f"ws://localhost:{port}"
        self.token = None
        self.plugin_name = "PyAI_Girlfriend"
        self.developer = "User"
        self.ws = None

    async def connect(self):
        try:
            self.ws = await websockets.connect(self.uri)
            print(" 已连接到 VTube Studio API")
            await self.authenticate()
        except Exception as e:
            print(f" 连接失败: {e} (请确保 VTS 已启动并开启 API)")

    async def authenticate(self):
        # 1. 请求令牌 (Token)
        # 实际开发中应该将 Token 保存到文件，避免每次都要用户点确认
        # 这里为了简化代码，每次都重新请求
        req_token = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "requestID": "TokenRequest",
            "messageType": "AuthenticationTokenRequest",
            "data": {
                "pluginName": self.plugin_name,
                "pluginDeveloper": self.developer
            }
        }
        await self.ws.send(json.dumps(req_token))
        resp = await self.ws.recv()
        data = json.loads(resp)
        self.token = data['data']

        # 2. 使用令牌登录
        req_auth = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "requestID": "AuthRequest",
            "messageType": "AuthenticationRequest",
            "data": {
                "pluginName": self.plugin_name,
                "pluginDeveloper": self.developer,
                "authenticationToken": self.token
            }
        }
        await self.ws.send(json.dumps(req_auth))
        await self.ws.recv()  # 消耗掉响应
        print(" 认证成功，拥有控制权")

    async def trigger_emotion(self, emotion_tag: str):
        if not self.ws: return

        # 映射：LLM标签 -> VTube Studio 快捷键名称
        # 你需要在 VTube Studio 设置里新建快捷键，命名为 "Happy", "Sad" 等
        tag_map = {
            "happy": "Happy",
            "sad": "Sad",
            "angry": "Angry",
            "blush": "Blush",
            "surprise": "Surprise"
        }

        hotkey_name = tag_map.get(emotion_tag)
        if not hotkey_name: return

        # 查找快捷键 ID (为了简化，这里假设我们遍历查找或直接触发)
        # VTS API 提供了按名称触发的高级方法，或者我们需要先获取所有 ID
        # 下面演示标准的触发流程：

        # 获取所有快捷键
        req_list = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "requestID": "ListHotkeys",
            "messageType": "HotkeysInCurrentModelRequest",
            "data": {}
        }
        await self.ws.send(json.dumps(req_list))
        resp_json = json.loads(await self.ws.recv())

        target_id = None
        if 'data' in resp_json and 'availableHotkeys' in resp_json['data']:
            for key in resp_json['data']['availableHotkeys']:
                if key['name'].lower() == hotkey_name.lower():
                    target_id = key
                    break

        if target_id:
            # 触发快捷键
            req_trigger = {
                "apiName": "VTubeStudioPublicAPI",
                "apiVersion": "1.0",
                "requestID": "Trigger",
                "messageType": "HotkeyTriggerRequest",
                "data": {"hotkeyID": target_id}
            }
            await self.ws.send(json.dumps(req_trigger))
            print(f" 触发动作: {hotkey_name}")