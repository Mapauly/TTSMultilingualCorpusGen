# 多语言平行语料生成与语音评测

输入一句英文，选择目标语言和参考音频，即可得到译文、对应的合成语音、语音转写结果和两项文本错误率。网页可以直接播放音频，方便逐句检查模型有没有把时间、地名或数字读对。

项目支持中文、日文、韩文、德文和法文。后端用 FastAPI 把翻译、语音合成、语音识别和评测串在一次请求里，模型在每个服务进程启动时加载一次。

## 一条样本如何生成

以 `The train leaves at nine tomorrow morning.` 为例，选择中文作为目标语言。

| 阶段 | 处理方式 | 可以检查的结果 |
| --- | --- | --- |
| 翻译 | NLLB-200 将英文转换为目标语言 | 译文是否保留了“明天上午九点” |
| 合成 | Whisper 识别英文参考音频，MaskGCT 结合参考音频、参考文本和译文生成语音 | 点击播放，核对发音、停顿和数字 |
| 转写 | Whisper large-v3 按目标语言识别合成音频，中文识别结果统一转为简体 | 译文与转写文本在哪些位置不同 |
| 评测 | 以译文为参考，用 jiwer 对照转写结果计算 WER 和 CER | 哪些样本需要优先回听 |

例如，英文原文写的是九点。如果翻译阶段误写成八点，后续合成和转写都忠实地保留了八点，两项错误率仍可能为零。因此，验收时要把原文与译文的语义核对、音频试听和文本一致性检查分开。

## 代码入口

- [FastAPI 服务](backend/main.py)负责请求校验、五种语言的代码映射、音频存储和静态资源访问。
- [模型与评测逻辑](backend/ai_pipeline.py)封装模型加载、翻译、合成、识别和文本处理。GPU 可用时，Whisper 使用 FP16 推理。
- [网页](frontend/static/index.html)和[请求逻辑](frontend/static/script.js)负责选择参考音频、提交请求、播放语音及显示评测结果。
- [MaskGCT 说明](backend/models/tts/maskgct/README.md)介绍语音合成模型及其上游项目。

## 本地运行

建议使用支持 CUDA 的环境。首次启动需要获取多个模型的权重，请预留磁盘空间，核对显存和模型下载配置。服务入口在 `backend/main.py`，其中指定了 Hugging Face 的缓存目录和镜像地址，可根据本地环境调整。

从仓库根目录进入 `backend`。MaskGCT 按当前工作目录读取相对路径下的配置文件，请在该目录运行服务。

```bash
cd backend
python -m pip install -r requirements.txt
python -m pip install opencc-python-reimplemented janome
python -m pip install git+https://github.com/chameleon-ai/LangSegment-0.3.5-backup.git
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

以上为根据当前代码整理的启动步骤，完整模型环境仍需验证。依赖清单见 [requirements.txt](backend/requirements.txt)。如已安装提供 `opencc` 模块的兼容实现，无需重复安装。

将有使用授权的英文参考音频放入仓库根目录下的 `models_and_data/prompts/`，使用小写 `.wav` 扩展名。当前代码以英语识别参考音频。模型加载完毕后，打开[本地页面](http://127.0.0.1:8000/)或[接口文档](http://127.0.0.1:8000/docs)。

## 调用接口

`GET /prompts` 返回可用参考音频的相对路径。下面的脚本假设已经放入自己的 `sample.wav`，可把路径换成接口返回的其他已授权样本。

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000"
with urlopen(base + "/prompts", timeout=10) as response:
    prompts = json.load(response)

prompt = "/prompts/sample.wav"
if prompt not in prompts:
    raise SystemExit(f"请从以下参考音频中选择一个路径 {prompts}")

payload = {
    "text": "The train leaves at nine tomorrow morning.",
    "target_language": "zh",
    "prompt_wav_path": prompt,
}
request = Request(
    base + "/process",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request, timeout=300) as response:
    result = json.load(response)

print(result["original_text"])
print(result["translated_text"])
print(result["transcribed_text"])
print(base + result["audio_url"])
print(f'WER {result["wer"]:.2%} | CER {result["cer"]:.2%}')
```

`target_language` 可取 `zh`、`ja`、`ko`、`de`、`fr`。生成的 WAV 文件以 UUID 命名，保存在 `models_and_data/generated_audio/`。重复运行会产生新文件。

## 如何读懂评测结果

**词错误率（WER）** 将替换、删除、插入的词数之和除以参考词数。程序先统一大小写、空白和标点，再用 jieba 对中文分词，用 Janome 对日文分词。分词方式会影响结果，比较模型版本时应固定预处理规则。

**字符错误率（CER）** 按字符计算编辑错误，适合结合 WER 检查个别字的变化。例如“明天九点出发”被转写为“明天八点出发”，六个参考字符里有一次替换，CER 约为 16.7%。这是计算示例。

两项指标都受语音合成和语音识别影响。可先回听音频，再判断偏差出在合成还是转写。自然度需要另行听评。

## 当前限制

- 目前按单句处理。相同参考音频会在不同请求中重复转写，可按音频内容和模型版本缓存参考文本。
- 处理函数统一捕获异常，可能把不支持的语言和缺失的音频文件都返回为 HTTP 500。改进时应单独保留原有的 400 和 404，并为两种情况添加回归测试。
- 进程启动时加载全部模型。批量运行前，建议分别记录冷启动时间、各阶段耗时和显存占用，再决定并发数。

## 上游模型

[Meta NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) · [Amphion MaskGCT](https://huggingface.co/amphion/MaskGCT) · [OpenAI Whisper large-v3](https://huggingface.co/openai/whisper-large-v3)
