import asyncio
import hashlib
import logging
import os
import re
from typing import Optional

import matplotlib
matplotlib.use("Agg")

from telegram import InputMediaPhoto, Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

import mse_chart

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("mse_render_bot")

# Хувийн чат, групп болон сувгийн шинэ мессежийг хүлээн авна
ALLOWED_MESSAGE_FILTER = filters.UpdateType.MESSAGE | filters.UpdateType.CHANNEL_POST

TICKER_MSG_RE = re.compile(
    r"^[#$]?([A-Za-z0-9.\-]{1,12})(?:\s+(1D|1W|1M))?$",
    re.IGNORECASE,
)

CHART_LOCK = asyncio.Lock()
TICKER_MAP_CACHE: dict = {}


async def get_ticker_map(force_refresh: bool = False) -> dict:
    global TICKER_MAP_CACHE
    if TICKER_MAP_CACHE and not force_refresh:
        return TICKER_MAP_CACHE

    async with CHART_LOCK:
        if TICKER_MAP_CACHE and not force_refresh:
            return TICKER_MAP_CACHE
        TICKER_MAP_CACHE = await asyncio.to_thread(
            mse_chart.build_ticker_map, force_refresh
        )
        return TICKER_MAP_CACHE


def _generate_and_read_bytes(
    ticker: str, timeframe: Optional[str]
) -> tuple[str, list[tuple[str, bytes]]]:
    tmap = mse_chart.build_ticker_map()
    company_name = tmap.get(ticker, {}).get("name", "")

    result = mse_chart.generate_chart(ticker, timeframe)

    if isinstance(result, dict):
        items = [(tf, result[tf]) for tf in ("1D", "1W", "1M") if tf in result]
    else:
        items = [(timeframe or "1D", result)]

    images: list[tuple[str, bytes]] = []
    for tf, path in items:
        with open(path, "rb") as f:
            images.append((tf, f.read()))

    return company_name, images


async def send_charts(
    update: Update,
    ticker: str,
    timeframe: Optional[str] = None,
    strict_unknown: bool = True,
) -> None:
    msg = update.effective_message
    if not msg:
        return

    ticker = ticker.strip().upper()
    timeframe = timeframe.strip().upper() if timeframe else None

    if timeframe and timeframe not in ("1D", "1W", "1M"):
        await msg.reply_text("Timeframe нь зөвхөн 1D, 1W эсвэл 1M байна.")
        return

    tmap = await get_ticker_map()
    if ticker not in tmap:
        if not strict_unknown:
            return
        tmap = await get_ticker_map(force_refresh=True)
        if ticker not in tmap:
            await msg.reply_text(
                f"'{ticker}' тикер open.mse.mn жагсаалтаас олдсонгүй."
            )
            return

    tf_label = timeframe if timeframe else "1D / 1W / 1M"
    status_msg = await msg.reply_text(
        f"{ticker} ({tf_label}) өгөгдөл татаж чарт зурж байна..."
    )

    try:
        if update.effective_chat and update.effective_chat.type != ChatType.CHANNEL:
            try:
                await update.effective_chat.send_action(ChatAction.UPLOAD_PHOTO)
            except Exception:
                pass

        async with CHART_LOCK:
            company_name, images = await asyncio.to_thread(
                _generate_and_read_bytes, ticker, timeframe
            )

        title = f"{ticker} ({company_name})" if company_name else ticker

        if len(images) == 1:
            tf, img_bytes = images[0]
            await msg.reply_photo(
                photo=img_bytes,
                caption=f"{title} | {tf}",
            )
        else:
            media_group = [
                InputMediaPhoto(
                    media=img_bytes,
                    caption=f"{title} | 1D, 1W, 1M" if idx == 0 else None,
                )
                for idx, (tf, img_bytes) in enumerate(images)
            ]
            await msg.reply_media_group(media=media_group)

        try:
            await status_msg.delete()
        except Exception:
            pass

    except Exception as exc:
        logger.exception("Чарт үүсгэхэд алдаа гарлаа: %s %s", ticker, timeframe)
        try:
            await status_msg.edit_text(f"{ticker} чарт үүсгэхэд алдаа гарлаа: {exc}")
        except Exception:
            await msg.reply_text(f"{ticker} чарт үүсгэхэд алдаа гарлаа: {exc}")


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg:
        return
    await msg.reply_text(
        "МХБ (open.mse.mn) техникийн чарт бот.\n\n"
        "Ашиглах хэлбэр:\n"
        "• AARD — 1D, 1W, 1M гурван чарт зэрэг авна\n"
        "• AARD 1D — зөвхөн 1D чарт авна (1W, 1M сонгож болно)\n"
        "• /c KHAN 1W — коммандаар авах\n"
        "• /refresh — тикрийн жагсаалтыг шинэчлэх"
    )


async def chart_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg:
        return
    if not context.args:
        await msg.reply_text("Ашиглах заавар: /c ТИКР [1D|1W|1M]\nЖишээ: /c AARD 1D")
        return

    ticker = context.args[0].lstrip("#$")
    timeframe = context.args[1] if len(context.args) >= 2 else None
    await send_charts(update, ticker, timeframe, strict_unknown=True)


async def refresh_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg:
        return
    status = await msg.reply_text("open.mse.mn тикрийн жагсаалтыг шинэчилж байна...")
    try:
        tmap = await get_ticker_map(force_refresh=True)
        await status.edit_text(f"Шинэчлэгдлээ. Нийт {len(tmap)} үнэт цаас бүртгэгдсэн байна.")
    except Exception as exc:
        await status.edit_text(f"Жагсаалт шинэчлэхэд алдаа гарлаа: {exc}")


async def text_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg or not msg.text:
        return

    text = msg.text.strip()
    match = TICKER_MSG_RE.match(text)
    if not match:
        return

    ticker, timeframe = match.group(1), match.group(2)
    is_private = bool(
        update.effective_chat and update.effective_chat.type == ChatType.PRIVATE
    )
    await send_charts(update, ticker, timeframe, strict_unknown=is_private)


def main() -> None:
    token = os.environ.get("BOT_TOKEN", "").strip()
    if not token:
        raise ValueError("BOT_TOKEN орчны хувьсагч тохируулагдаагүй байна.")

    external_url = (
        os.environ.get("RENDER_EXTERNAL_URL") or os.environ.get("WEBHOOK_URL") or ""
    ).strip().rstrip("/")
    if not external_url:
        raise ValueError("RENDER_EXTERNAL_URL эсвэл WEBHOOK_URL олдсонгүй.")

    port = int(os.environ.get("PORT", "10000"))

    webhook_path = hashlib.sha256(f"path:{token}".encode("utf-8")).hexdigest()[:24]
    secret_token = hashlib.sha256(f"secret:{token}".encode("utf-8")).hexdigest()[:32]
    webhook_url = f"{external_url}/{webhook_path}"

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], start_command, filters=ALLOWED_MESSAGE_FILTER))
    app.add_handler(CommandHandler(["c", "chart"], chart_command, filters=ALLOWED_MESSAGE_FILTER))
    app.add_handler(CommandHandler("refresh", refresh_command, filters=ALLOWED_MESSAGE_FILTER))
    app.add_handler(
        MessageHandler(ALLOWED_MESSAGE_FILTER & filters.TEXT & ~filters.COMMAND, text_message_handler)
    )

    logger.info("MSE Telegram бот Webhook горимоор аслаа: %s (port=%d)", external_url, port)
    app.run_webhook(
        listen="0.0.0.0",
        port=port,
        url_path=webhook_path,
        webhook_url=webhook_url,
        secret_token=secret_token,
        allowed_updates=["message", "channel_post"],
        drop_pending_updates=False,
    )


if __name__ == "__main__":
    main()
