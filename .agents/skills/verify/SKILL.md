---
name: verify
description: >-
  在修改 Mote 的 Rust 内核、CLI/MCP 或桌面端前端代码后运行端到端验证与边界自测。
  用于功能改动、Bug 修复或重构收尾前（纯文档改动可跳过）。
---

# Mote 变更验收（verify）

在仓库根目录执行，只跑与本次改动相关的最小充分集合；全栈或跨层改动跑全部：

1. **版本与依赖一致性**：
   `node scripts/bump-version.mjs --check`
2. **前端检查与构建**（改了 `apps/desktop/src/` 时必跑）：
   `pnpm --dir apps/desktop typecheck && pnpm --dir apps/desktop build`
3. **Rust 单元测试**（改了 `crates/` 或 `src-tauri/` 时必跑）：
   - `cargo test -p mote-core --lib`
   - 若改了桌面壳层：`cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml --lib`
4. **故意找边界问题（别只测 happy path）**：
   - 笔记/搜索相关：空标题+空内容、超长文本、特殊字符/Markdown Frontmatter 畸形、重复触发 AI 整理；
   - 录音/卡片相关：录音进行中尝试删除/退出/重启、合并拆分后播放器状态；
   - UI 改动：实际启动或热更新开发版并确认可见生效，不要只靠编译通过就声称 UI 正常。
5. **如实汇报**：列出实际执行的命令、通过/失败结果与关键输出；未运行的部分明确标注“未验证”，启动或构建失败直接贴报错。
