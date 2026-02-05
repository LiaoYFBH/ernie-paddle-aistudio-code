# ERNIE PaddlePaddle AI Studio API Plugin

Dify plugin for PaddlePaddle AI Studio (文心飞桨星河社区) model API.

## Features

- **LLM Models**: ERNIE 3.5/4.0/4.5/5.0, DeepSeek R1/V3, Kimi K2, Qwen3 Coder
- **Text Embedding**: BGE-Large-ZH, Embedding-V1
- **Tool Calling**: Supports agent-thought, tool-call, stream-tool-call
- **Web Search**: Real-time search capability (select models)
- **Vision**: ERNIE 4.5 Turbo VL supports image understanding

## Vision Model Image Input

For multimodal models (e.g., `ernie-4.5-turbo-vl`), visual input can be provided directly through the Dify UI by enabling the visual option. The UI handles image upload and transmission to the model.
![multi-exa](_assets/multi_test.png)
## Quick Start

1. Get Access Token from [AI Studio](https://aistudio.baidu.com/account/accessToken)

2. In Dify, configure provider with your Access Token

## License

See project license.
