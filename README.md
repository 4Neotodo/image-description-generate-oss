# Image Description Generate

> v0.1.0 | by Aper

面向摄影作品的本地批处理工具：扫描图片、识别画面与地标并生成中文标题、中文与英文配文；支持审核 Excel、人工调整后导入，并输出已批准结果。通过可配置的提示模板、结构化输出、显式调用预算、状态记录以及重试机制，让批量处理过程更可追踪。常规入口不依赖 Google Cloud Vision。

## 安装

Python 3.13（本次验证版本，建议使用独立虚拟环境）：

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m imgdesc --help
```

需要运行传统辅助脚本、润色及 Excel 工作流时，额外安装 `requirements-legacy.txt`。模型示例配置在 `models.yaml`，其中是适配器需要的公开接口地址和参考模型标识，不含真实账户、选型结果或 API 凭据；不代表该模型仍然可用、具有对应额度或已通过实际联网测试。自行核对供应商当期接口规范和使用许可。

## 无费用离线演示

以下示例只生成纯色模拟图片，不含真实素材：

```sh
python -c "from pathlib import Path; from PIL import Image; p=Path('demo/input'); p.mkdir(parents=True,exist_ok=True); Image.new('RGB',(32,24),(20,40,60)).save(p/'sample.png')"
python -m imgdesc doctor
python -m imgdesc inventory --input demo/input --manifest demo/manifest.json
python -m imgdesc run --manifest demo/manifest.json --evidence-dir demo/run --processed-dir demo/processed --dry-run
python -m imgdesc run --manifest demo/manifest.json --evidence-dir demo/run --processed-dir demo/processed
```

普通 `run` 默认 mock-only，不调用真实模型；生成的 mock 结果仅验证数据流程，不代表摄影配文质量。审核功能可用 `python -m imgdesc export-review --help`、`import-review --help` 和 `reconcile --help` 查看。

## 真实模型与隐私

真实模型适配器及兼容工作流保留在源代码中。真实执行与普通 mock 路径分离，需要用户自行配置账户、执行计划、明确调用预算及运行标识等参数；先执行对应的 preflight，并阅读每个入口的帮助。接口可能发生变更；此仓库未承诺提供订阅或免费调用。不要把 mock 演示当作真实模型验收。适配器可能上传照片或派生图片以及业务文本。凭据应保存在环境变量或用户独立的本地配置中，可参考 `.env.example`；不要把照片、清单、审核数据、运行状态、数据库、日志或服务账号文件提交到仓库。

## 测试

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

自动测试使用合成 fixture、离线 mock 与模拟 HTTP/CLI transport，不需要真实 Provider。开发运行中生成的内容应留在独立工作目录。候选保留结构化输出 schema、通用提示模板以及代码的内部兼容版本标识，不包含真实照片、个人配文库或原仓库开发记录。

## 许可

本项目代码与本项目拥有权利的模板采用 Apache License 2.0，详见 LICENSE 和 NOTICE。第三方依赖各自保留原许可；再分发包含第三方依赖的构建时，应保留其相应声明。
