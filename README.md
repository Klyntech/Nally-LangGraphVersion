# Nally LangGraphVersion — Agent Building Suite

AI agent that **plans, executes, and builds** websites/apps with high tool accuracy.

## Stack
- LangGraph (ReAct + plan-aware prompts)
- Wekoya (Nally Provider) LLM
- Neon Postgres (checkpoints + RAG keyword/vector)
- Telegram bot
- Tools: `file_io`, `web`, `browse`, `rag`, `shell`

## Capabilities
- Plan multi-step work, then execute with tools
- Build static sites / simple apps (`file_io` + `shell`)
- Web search & browse (Creepy Crawley)
- Knowledge base (RAG with vector or keyword fallback)

## Quick start
```bash
pip install -r requirements.txt
cp .env.example .env   # fill WEKOYA_API_KEY, TELEGRAM_BOT_TOKEN, NEON_DATABASE_URL
python main.py
```

## Tools
| Tool | Use |
|------|-----|
| file_io | read/write/list files (html/css/js allowed) |
| shell | npm/pip/build/ls in workspace |
| web | search + scrape |
| browse | crawl + browser actions |
| rag | add/query knowledge |

## Design notes
- Hybrid: short tasks → ReAct; builds → plan then act (prompted)
- RAG: NIM embeddings when available; Postgres FTS fallback if embeddings 410/400
- Shell sandboxed to `./workspace`
