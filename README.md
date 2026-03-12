# Qwen3-ASR Server

OpenAI Whisper API 兼容的语音识别服务，基于 [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 模型。

可搭配 [VoiceInk](https://tryvoiceink.com/)、[Superwhisper](https://superwhisper.com/) 等支持 OpenAI Whisper API 的客户端使用，为局域网内的设备提供高质量 ASR 服务。

## 特性

- **OpenAI API 兼容** — 标准 `/v1/audio/transcriptions` 端点，即插即用
- **52 种语言** — 支持 30 种语言 + 22 种中文方言
- **自动语言检测** — 无需指定语言，自动识别
- **语言代码映射** — 自动将 ISO 639-1 短代码（`zh`、`en`）转为模型所需格式
- **Prompt / Context 支持** — 可配置领域术语表，提升专业词汇识别准确率
- **GPU 加速** — 基于 PyTorch，支持 CUDA GPU 推理

## 快速开始

### 1. 环境准备

```bash
conda create -n qwen3-asr python=3.12 -y
conda activate qwen3-asr

# 基础安装（transformers 后端）
pip install -r requirements.txt

# 如需 vLLM 后端（更高吞吐）
pip install -r requirements.txt "qwen-asr[vllm]"
```

### 2. 下载模型

```bash
# 从 Hugging Face 下载
huggingface-cli download Qwen/Qwen3-ASR-1.7B --local-dir ./models/Qwen3-ASR-1.7B

# 或从 ModelScope 下载（国内更快）
pip install modelscope
modelscope download --model Qwen/Qwen3-ASR-1.7B --local_dir ./models/Qwen3-ASR-1.7B
```

可用模型：
| 模型 | 参数量 | 大小 | 说明 |
|------|--------|------|------|
| [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 1.7B | ~4.5GB | 推荐，精度高 |
| [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | 0.6B | ~1.2GB | 轻量版，速度更快 |

### 3. 启动服务

```bash
python server.py \
    --host 0.0.0.0 \
    --port 8200 \
    --model ./models/Qwen3-ASR-1.7B \
    --prompt-file prompt.txt
```

参数说明：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--host` | `0.0.0.0` | 监听地址 |
| `--port` | `8200` | 监听端口 |
| `--backend` | `transformers` | 推理后端（`transformers` 或 `vllm`） |
| `--model` | - | 模型路径或 HuggingFace repo ID |
| `--prompt-file` | - | 默认 prompt 文件路径（每次请求自动注入） |
| `--prompt` | - | 内联默认 prompt（`--prompt-file` 优先级更高） |

### 4. 测试

```bash
# 健康检查
curl http://localhost:8200/health

# 语音转录
curl -X POST http://localhost:8200/v1/audio/transcriptions \
  -F "file=@test.wav" \
  -F "model=qwen3-asr-1.7b"

# 指定语言
curl -X POST http://localhost:8200/v1/audio/transcriptions \
  -F "file=@test.wav" \
  -F "language=zh"

# 带额外 prompt
curl -X POST http://localhost:8200/v1/audio/transcriptions \
  -F "file=@test.wav" \
  -F "prompt=会议讨论关于电力市场交易结算的问题"
```

## 客户端配置

### VoiceInk (macOS)

1. 打开 VoiceInk → Settings
2. 找到 Custom Endpoint 选项
3. 填入：`http://<服务器IP>:8200/v1/audio/transcriptions`
4. API Key：任意值（如 `sk-1234`，服务器不校验）
5. Model：`qwen3-asr-1.7b`

### 其他 OpenAI Whisper 兼容客户端

Base URL 设为 `http://<服务器IP>:8200/v1`，API Key 随意填写即可。

## Prompt 配置

Prompt 以 system message 注入模型，用于提供领域术语和上下文提示，提升专业词汇识别准确率。

### Prompt 来源（按优先级合并）

1. **服务器默认 prompt**（`--prompt-file` 或 `--prompt`）— 每次请求自动携带
2. **客户端请求 prompt**（API 的 `prompt` 字段）— 单次请求级别

两者会拼接后作为 system context 传入模型。

### 示例 prompt.txt

```
以下是语音转录的上下文提示，请据此提高专业术语的识别准确率。

领域：电力系统与人工智能研究
常见术语：
- 电力系统：负荷频率控制(LFC)、自动发电控制(AGC)、经济调度
- 强化学习：多智能体强化学习(MARL)、PPO、SAC、MAPPO
- 深度学习：Transformer、大语言模型(LLM)、微调、推理
```

修改后重启服务即可生效：
```bash
sudo systemctl restart qwen3-asr
```

## 部署为 systemd 服务

```bash
# 1. 编辑 start.sh 中的路径配置
vim start.sh

# 2. 复制 service 文件并启用
sudo cp qwen3-asr.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qwen3-asr

# 3. 查看状态和日志
sudo systemctl status qwen3-asr
journalctl -u qwen3-asr -f
```

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/v1/audio/transcriptions` | 语音转录（OpenAI 兼容） |
| GET | `/v1/models` | 模型列表 |
| GET | `/health` | 健康检查 |
| GET | `/prompt` | 查看当前生效的 prompt |

### 转录请求参数

| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `file` | File | 是 | 音频文件（WAV, MP3, M4A, WEBM 等） |
| `model` | string | 否 | 模型名（忽略，使用服务器加载的模型） |
| `language` | string | 否 | 语言代码（`zh`, `en`, `ja` 等）或完整名称 |
| `prompt` | string | 否 | 额外上下文提示 |
| `response_format` | string | 否 | 响应格式：`json`（默认）、`text`、`verbose_json` |

## 支持的语言

Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian

另支持 22 种中文方言（普通话、粤语、吴语、闽南语等）。

## License

MIT
