import asyncio
import gc
import hashlib
import logging
import os
import re
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def _generate_charts_low_mem(
    ticker: str, timeframe: Optional[str]
) -> tuple[str, list[tuple[str, bytes]]]:
    """Өгөгдөл татаж чарт тус бүрийн дараа санах ойг цэвэрлэж байтаар буцаана."""
    logger.info("Дата татаж эхэллээ: %s (%s)", ticker, timeframe or "ALL")
    df, company_name = mse_chart.fetch_by_ticker(ticker)
    if df.empty:
        raise ValueError(f"{ticker}-д арилжааны дата олдсонгүй.")

    ticker_clean = ticker.strip().upper()
    timeframes = [timeframe] if timeframe else ["1D", "1W", "1M"]
    images: list[tuple[str, bytes]] = []

    try:
        for tf in timeframes:
            if tf not in ("1D", "1W", "1M"):
                raise ValueError("timeframe нь 1D, 1W, 1M-ийн аль нэг байх ёстой.")
            df_tf = mse_chart.resample_ohlc(df, tf)
            df_ind, res_zones, sup_zones = mse_chart.compute_indicators(df_tf)
            out_path = mse_chart.plot_chart(
                df_ind, res_zones, sup_zones, ticker_clean, company_name, tf, window=150
            )
            with open(out_path, "rb") as f:
                images.append((tf, f.read()))
            try:
                os.remove(out_path)
            except OSError:
                pass
            logger.info("Чарт бэлэн боллоо: %s | %s (%d лаа)", ticker_clean, tf, len(df_ind))
            del df_tf, df_ind, res_zones, sup_zones
            plt.close("all")
            gc.collect()
    finally:
        del df
        plt.close("all")
        gc.collect()

    return company_name, images


async def _reply_or_send(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str):
    msg = update.effective_message
    chat = update.effective_chat
    if not chat:
        return None
    if chat.type == ChatType.CHANNEL or not msg:
        return await context.bot.send_message(chat_id=chat.id, text=text)
    return await msg.reply_text(text)


async def send_charts(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    ticker: str,
    timeframe: Optional[str] = None,
    strict_unknown: bool = True,
) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return

    ticker = ticker.strip().upper()
    timeframe = timeframe.strip().upper() if timeframe else None
    logger.info(
        "Хүсэлт ирлээ: chat_id=%s type=%s ticker=%s tf=%s",
        chat.id, chat.type, ticker, timeframe,
    )

    if timeframe and timeframe not in ("1D", "1W", "1M"):
        await _reply_or_send(update, context, "Timeframe нь зөвхөн 1D, 1W эсвэл 1M байна.")
        return

    tmap = await get_ticker_map()
    if ticker not in tmap:
        if not strict_unknown:
            return
        tmap = await get_ticker_map(force_refresh=True)
        if ticker not in tmap:
            await _reply_or_send(
                update, context, f"'{ticker}' тикер open.mse.mn жагсаалтаас олдсонгүй."
            )
            return

    tf_label = timeframe if timeframe else "1D / 1W / 1M"
    status_msg = await _reply_or_send(
        update, context, f"{ticker} ({tf_label}) өгөгдөл татаж чарт зурж байна..."
    )

    try:
        if chat.type != ChatType.CHANNEL:
            try:
                await chat.send_action(ChatAction.UPLOAD_PHOTO)
            except Exception:
                pass

        async with CHART_LOCK:
            company_name, images = await asyncio.to_thread(
                _generate_charts_low_mem, ticker, timeframe
            )

        title = f"{ticker} ({company_name})" if company_name else ticker
        logger.info("Телеграм руу илгээж байна: %s (%d зураг)", ticker, len(images))

        if len(images) == 1:
            tf, img_bytes = images[0]
            if chat.type == ChatType.CHANNEL:
                await context.bot.send_photo(
                    chat_id=chat.id,
                    photo=img_bytes,
                    caption=f"{title} | {tf}",
                    read_timeout=120,
                    write_timeout=120,
                )
            else:
                await msg.reply_photo(
                    photo=img_bytes,
                    caption=f"{title} | {tf}",
                    read_timeout=120,
                    write_timeout=120,
                )
        else:
            media_group = [
                InputMediaPhoto(
                    media=img_bytes,
                    caption=f"{title} | 1D, 1W, 1M" if idx == 0 else None,
                )
                for idx, (tf, img_bytes) in enumerate(images)
            ]
            if chat.type == ChatType.CHANNEL:
                await context.bot.send_media_group(
                    chat_id=chat.id,
                    media=media_group,
                    read_timeout=120,
                    write_timeout=120,
                )
            else:
                await msg.reply_media_group(
                    media=media_group,
                    read_timeout=120,
                    write_timeout=120,
                )

        if status_msg:
            try:
                await status_msg.delete()
            except Exception:
                pass
        logger.info("Амжилттай илгээлээ: %s", ticker)

    except Exception as exc:
        logger.exception("Чарт үүсгэхэд алдаа гарлаа: %s %s", ticker, timeframe)
        err_text = f"{ticker} чарт үүсгэхэд алдаа гарлаа: {exc}"
        if status_msg:
            try:
                await status_msg.edit_text(err_text)
                return
            except Exception:
                pass
        await _reply_or_send(update, context, err_text)


async def ping_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat = update.effective_chat
    if chat:
        logger.info("/ping ирлээ: chat_id=%s type=%s", chat.id, chat.type)
    await _reply_or_send(update, context, "Бот хэвийн ажиллаж байна.")


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _reply_or_send(
        update,
        context,
        "МХБ (open.mse.mn) техникийн чарт бот.\n\n"
        "Ашиглах хэлбэр:\n"
        "• AARD — 1D, 1W, 1M гурван чарт зэрэг авна\n"
        "• AARD 1D — зөвхөн 1D чарт авна (1W, 1M сонгож болно)\n"
        "• /c KHAN 1W — коммандаар авах\n"
        "• /refresh — тикрийн жагсаалтыг шинэчлэх\n"
        "• /ping — ботын ажиллагаа шалгах",
    )


async def chart_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await _reply_or_send(
            update, context, "Ашиглах заавар: /c ТИКР [1D|1W|1M]\nЖишээ: /c AARD 1D"
        )
        return

    ticker = context.args[0].lstrip("#$")
    timeframe = context.args[1] if len(context.args) >= 2 else None
    await send_charts(update, context, ticker, timeframe, strict_unknown=True)


async def refresh_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    status = await _reply_or_send(
        update, context, "open.mse.mn тикрийн жагсаалтыг шинэчилж байна..."
    )
    try:
        tmap = await get_ticker_map(force_refresh=True)
        text = f"Шинэчлэгдлээ. Нийт {len(tmap)} үнэт цаас бүртгэгдсэн байна."
        if status:
            await status.edit_text(text)
        else:
            await _reply_or_send(update, context, text)
    except Exception as exc:
        err = f"Жагсаалт шинэчлэхэд алдаа гарлаа: {exc}"
        if status:
            await status.edit_text(err)
        else:
            await _reply_or_send(update, context, err)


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
    await send_charts(update, context, ticker, timeframe, strict_unknown=is_private)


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

    app = (
        ApplicationBuilder()
        .token(token)
        .connect_timeout(30.0)
        .read_timeout(120.0)
        .write_timeout(120.0)
        .pool_timeout(30.0)
        .concurrent_updates(True)
        .build()
    )
    app.add_handler(CommandHandler("ping", ping_command, filters=ALLOWED_MESSAGE_FILTER))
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
