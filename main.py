"""Telegram bot entrypoint for Nally LangGraph agent."""

import asyncio
import logging

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from agent import get_agent
from agent.graph import invoke_agent
from config import get_settings, validate_config

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

agent = None


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Hey! I'm **Nally** — your LangGraph-powered AI assistant.\n\n"
        "I can search the web, browse pages, work with files, and query a knowledge base.\n"
        "Just send me a message!",
        parse_mode="Markdown",
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "*Available tools*\n"
        "• `file_io` – read / write / list files\n"
        "• `web` – search the internet\n"
        "• `browse` – fetch webpage content\n"
        "• `rag` – query / add / list / delete knowledge base\n\n"
        "Just chat normally — I'll use tools when needed.",
        parse_mode="Markdown",
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global agent
    if agent is None:
        agent = get_agent()

    user_text = update.message.text
    chat_id = update.effective_chat.id
    thread_id = str(chat_id)

    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    try:
        # The graph's LLM/tool calls are blocking; running invoke() directly
        # in this async handler froze the whole bot for every other user.
        result, elapsed = await asyncio.to_thread(invoke_agent, agent, user_text, thread_id)
        logger.info("chat=%s latency=%.2fs trace=%s", chat_id, elapsed, result.get("trace"))
        final_msg = result["messages"][-1]
        reply = final_msg.content if hasattr(final_msg, "content") else str(final_msg)

        if len(reply) > 4000:
            reply = reply[:4000] + "\n\n...[truncated]"

        await update.message.reply_text(reply)

    except Exception as e:
        logger.exception("Error while processing message")
        await update.message.reply_text(
            f"Sorry, something went wrong: `{type(e).__name__}: {e}`",
            parse_mode="Markdown",
        )


def main() -> None:
    validate_config()
    s = get_settings()
    logger.info(
        "Starting Nally Telegram bot (provider=%s, model=%s)...",
        s.llm_provider,
        s.active_model(),
    )

    app = Application.builder().token(s.telegram_bot_token).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running. Press Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
