<div align="center">

# Mote

**No folders, no titles: just start typing. Even at 10,000 notes, one search finds what you need.**

A local-first, minimal notes and meeting-recording app for macOS. AI files your notes, transcribes meetings and drafts minutes, and Claude or Cursor can work with your notes directly.

[![Download](https://img.shields.io/github/v/release/yinfeng-f/mote?label=Download&color=111827)](https://github.com/yinfeng-f/mote/releases/latest)
[![macOS](https://img.shields.io/badge/macOS%2014.2+-Apple%20Silicon-000000?logo=apple)](https://github.com/yinfeng-f/mote/releases/latest)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[简体中文](README.md) · English

![Mote stream view](docs/images/stream.png)

</div>

## Mote in 30 seconds

- ✍️ **Effortless capture**: Press `⌥ Space` to open a quick-capture window. Even two words are enough to save a note. AI fills in the title, summary, stream and tags afterwards.
- 🔍 **Find it by searching**: Hybrid full-text and semantic search. You can also just ask, "What did we decide about X?" Answers come with `[1][2]` citations to the source notes.
- 🎙️ **Record meetings natively**: Capture your mic and system audio together, no virtual audio driver needed. Transcribe offline on your Mac, then generate minutes in one click or export a `.docx` formatted like your own Word sample.
- 🤖 **Agent-ready**: Install the `mote` CLI, MCP server and Skill from Settings in one click each, so Claude, Cursor or Codex can read and write your notes. Hard deletes are not allowed.

Everything is stored as plain `.md` files on your Mac. No account is required, and Mote has no cloud service of its own.

## Who it's for

| You are… | Fit |
|---|---|
| An Obsidian or Notion user who **keeps skipping quick notes because of the folder overhead** | ✅ Ideal. Keep long-form work in Obsidian and send fleeting thoughts and meetings to Mote |
| In lots of meetings and need **recording, transcripts and minutes** | ✅ Native dual-track recording with offline ASR |
| Wanting **AI agents to know your project context and past decisions** | ✅ Native MCP + Skill |
| Looking for nested folders, a backlink graph or team collaboration | ❌ Not Mote's goal; Obsidian or Notion is a better fit |
| On Windows or an Intel Mac | ❌ Apple Silicon only for now |

## Features

### ⌘K: search, or just ask

Hybrid full-text and semantic search. Narrow results to a single stream, or filter to meeting notes, to-dos, images or code in one click. Ask a question and get an answer with clickable source citations.

![⌘K search](docs/images/search.png)

### Streams: one note, one home

There's no folder tree. Each note belongs to exactly one primary stream, and everything else is covered by auto-extracted `tags` and search. A misfiled note can still always be found by search.

### Meetings: record, transcribe, summarize

- Records "me" and "them" as two separate tracks through a native macOS audio bridge
- Offline speech recognition (SenseVoice / FunASR), or cloud providers such as OpenAI, SiliconFlow and Groq
- Import existing audio files (m4a / mp3 / wav and more) and transcribe them
- Generate minutes from templates. Upload a sample Word document and Mote learns its layout, then exports `.docx` files in the same format
- Quitting, restarting for an update and deleting are blocked while a recording is in progress, so nothing gets lost

### All streams: a light overview and a time-lapse

See all your streams in a star-map overview, preview any single stream and replay your note history along a timeline. Drag two stars together to merge their streams.

![All streams and time-lapse](docs/images/explorer.png)

## Opinionated by design

- **AI does the busywork without taking the wheel**: Streams you've edited by hand are locked, so AI won't touch them again. Streams you've deleted are remembered and never come back. When you reorganize old notes, a "classification check-up" first shows you a list of proposed changes. Nothing is applied until you approve it, and everything can be undone in one click.
- **Stability over recomputation**: When notes are reorganized, healthy streams keep their names, so the structure you know doesn't get reshuffled.
- **Built for 10,000+ notes**: CI runs a 10k-note benchmark that requires stream pages to load in under 15 ms.

## Privacy & data

- **Storage**: Your vault is a regular folder of Markdown files (with YAML front matter), audio and images. You can keep it in iCloud Drive or a Git repo. `.mote/index.db` is only an index; if you delete it, `mote reindex` rebuilds it.
- **Offline by default**: Embeddings (local ONNX) and speech recognition (local ASR) run on your Mac. The models are downloaded from Hugging Face the first time you use them, and you can point Mote at a mirror.
- **AI is optional**: Pick the "local only" mode to make no LLM calls at all, or run local models through Ollama. Note content is sent to a cloud provider such as DeepSeek, OpenAI, Anthropic or Gemini only if you **explicitly configure** that provider.
- **Keys**: API keys are stored only in `~/.config/mote/config.toml` on your Mac and are never uploaded.

## Install

1. Download `Mote_<version>_aarch64.dmg` from [Releases](https://github.com/yinfeng-f/mote/releases/latest) and drag Mote into Applications.
2. The app isn't notarized by Apple yet. If macOS says it can't verify the developer the first time you open it, go to **System Settings → Privacy & Security** and click **Open Anyway**, or run this once:
   ```bash
   xattr -cr /Applications/Mote.app
   ```
3. After that, you can update from **Settings → About & Updates**.

**Requirements**: Apple Silicon, macOS 14.2 or later.

## Connect AI agents

Open **Settings → Agent Ecosystem**:

1. **Install the CLI**: Mote creates a symlink at `/usr/local/bin/mote`, or at `~/.local/bin/mote` if it doesn't have permission for the first location.
2. **Install the Skill**: By default it goes to `~/.agents/skills/mote/`. You can also choose `~/.claude/skills`, `~/.cursor/skills`, `~/.codex/skills` and similar folders.
3. **Copy the MCP config** and paste it into the MCP settings of Claude Desktop, Cursor or a similar tool. The generated config looks like this:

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

Then just tell your agent: "Save what we just decided to Mote" or "What did I decide about pricing last month?"

<details>
<summary>CLI cheatsheet</summary>

```bash
mote new "an idea I had today"      # quick capture (also accepts --file and stdin)
mote search "pricing" --has-todo --days 30
mote ask "What did we decide about pricing?"   # answers cite [1][2]
mote related <id>                   # semantically related older notes
mote trash <id>                     # move to trash; undo with mote restore
```

Add `--json` to any command for structured output that scripts and agents can parse. Run `mote --help` for the full list.

</details>

## Migrate from Obsidian / Markdown

```bash
mote import ~/ObsidianVault --dry-run          # preview only; nothing is written
mote import ~/ObsidianVault --dirs-as-topics   # most specific subfolder becomes the stream; parent folders become tags
```

Mote only reads the source folder and never modifies your original files. By default it keeps each note's original created and modified times, copies attachments referenced with `![[...]]` or relative image paths into the Mote vault, and rewrites the links. Use `--exclude` to skip subfolders.

## FAQ

**Does it work without AI?**
Yes. Writing, full-text and semantic search, and offline transcription all run locally. Auto titles, stream filing, minutes and Q&A work best with an LLM configured; without one, Q&A returns cited excerpts from your notes.

**How is it different from Apple Notes?**
Your data is plain local Markdown that you can take anywhere, it records and transcribes meetings, and AI agents can use it directly over MCP.

**Is there a mobile app?**
Not yet. Mote is macOS-only (Apple Silicon).

## Development

```bash
cargo test --workspace                                            # core tests + 10k benchmark + RAG eval
cd apps/desktop && pnpm install && pnpm dlx @tauri-apps/cli dev   # run the desktop app
```

| Path | What's inside |
|---|---|
| `crates/mote-core` | Shared core: Markdown storage, SQLite FTS5 index, embeddings, offline ASR, RAG |
| `crates/mote-cli` | `mote` CLI and MCP server |
| `apps/desktop` | Tauri v2 + React 19 desktop app, with a Swift audio bridge |

Issues and PRs are welcome. Security conventions are documented in [SECURITY.md](docs/SECURITY.md) (in Chinese).

## License

[MIT](LICENSE)
