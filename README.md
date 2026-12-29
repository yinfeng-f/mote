<div align="center">

# Mote

**不建文件夹、不起标题，打开就写；记到一万条，照样一搜就有。**

macOS 上本地优先的极简笔记 + 会议录音工具。AI 帮你归类、转写、出纪要，你的笔记还能直接给 Claude / Cursor 调用。

[![Download](https://img.shields.io/github/v/release/yinfeng-f/mote?label=Download&color=111827)](https://github.com/yinfeng-f/mote/releases/latest)
[![macOS](https://img.shields.io/badge/macOS%2014.2+-Apple%20Silicon-000000?logo=apple)](https://github.com/yinfeng-f/mote/releases/latest)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

简体中文 · [English](README.en.md)

![Mote 主界面瀑布流](docs/images/stream.png)

</div>

## 30 秒看懂

- ✍️ **写下零负担**：按 `⌥ Space` 唤出速记窗，写两个字也能存。标题、摘要、归属哪个流、打什么标签，AI 事后再补。
- 🔍 **找回靠搜**：全文 + 语义混合检索；也能直接问「上次关于 X 是怎么定的？」，回答附带 `[1][2]` 原文引用。
- 🎙️ **开会直接录**：同时录麦克风和系统声音，不用装虚拟声卡；在本地离线转写逐字稿，一键出纪要，或按你的 Word 范文导出文档。
- 🤖 **交给 Agent 用**：在设置里一键装好 `mote` CLI、MCP Server 和 Skill，Claude / Cursor / Codex 等工具都能读写你的笔记（不允许硬删除）。

所有内容都是存在本地的普通 `.md` 文件。不需要注册账号，也没有 Mote 自己的云服务。

## 适合谁

| 你是…… | 合适吗 |
|---|---|
| 在用 Obsidian / Notion，但**随手记总被目录劝退** | ✅ 正合适。长文工程继续留在 Obsidian，碎片想法和会议交给 Mote |
| 会多，需要**录音 + 逐字稿 + 纪要** | ✅ 原生双轨录音 + 离线转写 |
| 想让 **AI Agent 了解你的项目背景和过往决策** | ✅ 原生 MCP + Skill |
| 需要多级目录、双链图谱、团队协作 | ❌ 不是 Mote 的定位，Obsidian / Notion 更合适 |
| 在用 Windows 或 Intel Mac | ❌ 目前只支持 Apple Silicon |

## 功能一览

### ⌘K：搜索，或者直接提问

全文 + 语义混合检索。可以先选定某个瀑布流再搜，也能一键只看会议纪要、待办、图片或代码。有问题直接问，回答会附上可点开的原文引用。

![⌘K 搜索与单流筛选](docs/images/search.png)

### 瀑布流：一篇笔记只放在一个地方

没有文件夹树。每条笔记只归属 1 个主瀑布流，其他维度的线索交给自动提取的 `tags` 和搜索。就算某篇分错了，也绝不会搜不到。

### 会议录音：录音、转写、整理一条龙

- 通过 macOS 原生音频桥同时录「我」和「对方」两轨
- 本地离线语音识别（SenseVoice / FunASR），也可以换成 OpenAI、硅基流动、Groq 等云端服务
- 已有录音文件（m4a / mp3 / wav 等）可以直接导入转写
- 用模板生成纪要；上传一份 Word 范文，Mote 会学习它的版式，之后按同样的格式导出 `.docx`
- 录音过程中会拦住误退出、更新重启和删除操作，保证不丢数据

### 全部瀑布流：轻量总览与时光回放

用星海视图总览所有流，单独预览某个流，沿时间轴回放记录轨迹；把两颗星拖到一起就能合并流。

![全部瀑布流与时光回放](docs/images/explorer.png)

## 几个很固执的设计决定

- **AI 帮你干杂活，但不抢方向盘**：你手动改过的流会被锁定，AI 不会再动；你删掉的流会被记住，不会被反复贴回来。想整理旧笔记时跑一次「分类体检」，先看改动清单，勾选后才应用，不满意还能一键撤销。
- **稳定优先**：重新整理时，健康的流沿用原来的名字，不会因为一次重算就打乱你已经熟悉的结构。
- **为一万条笔记设计**：CI 里跑着 1 万条笔记的压测，瀑布流分页要求在 15 ms 以内。

> 为什么做它？用 Obsidian 时发现：目录搭得越工整，随手记两句的门槛就越高。长文工程留在 Obsidian 里挺好，但**一闪而过的想法和会议**需要一个零负担的地方。[完整故事 →](docs/WHY.md)

## 隐私与数据

- **存储**：笔记库就是一个普通文件夹，里面是 Markdown（带 YAML Frontmatter）、音频和图片，可以放在 iCloud Drive 或 Git 仓库里。`.mote/index.db` 只是索引，删掉后可以用 `mote reindex` 重建。
- **默认不出网**：向量检索（本地 ONNX）和语音转写（本地 ASR）都在本机完成。首次使用时需要从 Hugging Face 下载模型，可以配置镜像源。
- **AI 是可选的**：可以选「纯本地」模式，完全不调用 LLM；也支持用 Ollama 跑本地模型。只有在你**主动配置**了 DeepSeek、OpenAI、Anthropic、Gemini 等云端服务后，相关笔记内容才会发给对应的服务商。
- **密钥**：API Key 只保存在本机配置文件 `~/.config/mote/config.toml` 里，不会上传到任何地方。

## 安装

1. 从 [Releases](https://github.com/yinfeng-f/mote/releases/latest) 下载 `Mote_<version>_aarch64.dmg`，拖进「应用程序」。
2. 应用暂未经过 Apple 公证，首次打开如果提示「无法验证开发者」，到「系统设置 → 隐私与安全性」里点「仍要打开」，或者在终端执行一次：
   ```bash
   xattr -cr /Applications/Mote.app
   ```
3. 以后在「设置 → 关于与更新」里就能直接升级。

**系统要求**：Apple Silicon，macOS 14.2 及以上。

## 接入 AI Agent

打开 **设置 → Agent 生态**：

1. **一键安装 CLI**：优先软链到 `/usr/local/bin/mote`，没有权限时改为 `~/.local/bin/mote`。
2. **一键安装 Skill**：默认装到 `~/.agents/skills/mote/`，也可以选 `~/.claude/skills`、`~/.cursor/skills`、`~/.codex/skills` 等目录。
3. **复制 MCP 配置**，粘贴到 Claude Desktop、Cursor 等工具的 MCP 配置里。生成的配置长这样：

```json
{
  "mcpServers": {
    "mote": {
      "command": "/usr/local/bin/mote",
      "args": ["mcp", "serve"],
      "env": { "MOTE_VAULT": "/path/to/your/vault" }
    }
  }
}
```

然后就可以对 Agent 说：「把刚才讨论的结论记进 Mote」「我上个月关于定价是怎么决定的？」

<details>
<summary>CLI 速查</summary>

```bash
mote new "今天想到的点子"             # 零摩擦新建（也支持 --file 和管道输入）
mote search "定价" --has-todo --days 30
mote ask "上次关于定价是怎么定的？"   # 回答带 [1][2] 引用
mote related <id>                   # 找语义相关的旧笔记
mote trash <id>                     # 移入回收站，可以用 mote restore 恢复
```

所有命令加上 `--json` 都会输出结构化结果，方便脚本和 Agent 解析。完整命令见 `mote --help`。

</details>

## 从 Obsidian / Markdown 迁移

```bash
mote import ~/ObsidianVault --dry-run          # 先预演，不写入任何东西
mote import ~/ObsidianVault --dirs-as-topics   # 把最具体的子目录作为主瀑布流，上层目录转成 tags
```

只读取源目录，不会改动原文件。默认保留每篇笔记原来的创建和修改时间，并自动把 `![[...]]` 和相对路径图片复制进 Mote 笔记库、改写好引用。用 `--exclude` 可以跳过指定子目录。

## FAQ

**不配 AI 能用吗？**
能。写作、全文 + 语义检索、离线转写都能在本地完成。自动标题、归流、纪要和问答在配置 LLM 后效果最好；不配 LLM 时，问答会返回带引用的原文摘录。

**和 flomo、Apple 备忘录有什么区别？**
数据是本地 Markdown，随时可以搬走；支持会议录音和逐字稿；可以通过 MCP 被 AI Agent 直接调用。

**有手机端吗？**
目前没有，只支持 macOS（Apple Silicon）。

## 开发

```bash
cargo test --workspace                                            # Rust 内核测试 + 万级压测 + RAG 评测
cd apps/desktop && pnpm install && pnpm dlx @tauri-apps/cli dev   # 启动桌面端
```

| 目录 | 内容 |
|---|---|
| `crates/mote-core` | 共享内核：Markdown 存储、SQLite FTS5 索引、Embedding、离线 ASR、RAG |
| `crates/mote-cli` | `mote` CLI 与 MCP Server |
| `apps/desktop` | Tauri v2 + React 19 桌面端，Swift 音频桥 |

欢迎提 Issue 和 PR。安全相关的约定见 [SECURITY.md](docs/SECURITY.md)。

## License

[MIT](LICENSE)
