import asyncio
import gc
import hashlib
import json
import logging
import os
import re
import signal
import time
from typing import Optional

import tornado.web
from telegram import InputMediaPhoto, Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("tornado.access").setLevel(logging.WARNING)
logger = logging.getLogger("mse_render_bot")

ALLOWED_MESSAGE_FILTER = filters.UpdateType.MESSAGE | filters.UpdateType.CHANNEL_POST

TICKER_TOKEN_RE = re.compile(r"^[#$]?([A-Za-z0-9.\-]{1,12})$")
PRICE_TOKEN_RE = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?₮?$")
TICKER_CACHE_FILE = "ticker_id_map.json"
TICKER_REFRESH_COOLDOWN_SEC = 600.0

CHART_LOCK = asyncio.Lock()
TICKER_MAP_CACHE: dict = {}
TICKER_MAP_LAST_REFRESH: float = 0.0

# Хүнд сангуудыг асах үед биш, хэрэгтэй мөчид нь ачаална
_MSE_CHART = None
_PLT = None
_QUANT_ENGINE = None


def _load_chart_modules():
    global _MSE_CHART, _PLT
    if _MSE_CHART is None:
        logger.info("Чартын сангуудыг ачаалж байна...")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import mse_chart

        _PLT = plt
        _MSE_CHART = mse_chart
        logger.info("Чартын сангууд ачаалагдаж дууслаа.")
    return _MSE_CHART, _PLT


def _load_quant_module():
    global _QUANT_ENGINE
    if _QUANT_ENGINE is None:
        logger.info("Quant сангуудыг ачаалж байна...")
        import quant_engine

        _QUANT_ENGINE = quant_engine
        logger.info("Quant сангууд ачаалагдаж дууслаа.")
    return _QUANT_ENGINE


def _parse_price(raw: str) -> Optional[float]:
    if not PRICE_TOKEN_RE.fullmatch(raw):
        return None
    cleaned = raw.replace(",", "").replace("₮", "")
    try:
        val = float(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def _parse_request_text(
    text: str,
) -> Optional[tuple[str, Optional[str], bool, Optional[float], Optional[float]]]:
    """
    Дэмжих хэлбэрүүд:
      - AARD
      - AARD 1D
      - AARD q / AARD q 6820 / AARD q 6820 6000
      - AARD 1D q 6820 6000 эсвэл AARD q 6820 6000 1D
    """
    tokens = text.strip().split()
    if not tokens or len(tokens) > 5:
        return None

    t_match = TICKER_TOKEN_RE.fullmatch(tokens[0])
    if not t_match:
        return None
    ticker = t_match.group(1).upper()
    if not any("A" <= ch <= "Z" for ch in ticker):
        return None

    timeframe: Optional[str] = None
    want_quant = False
    prices: list[float] = []

    for tok in tokens[1:]:
        up = tok.upper()
        if up in ("1D", "1W", "1M"):
            if timeframe is not None:
                return None
            timeframe = up
        elif up in ("Q", "QUANT"):
            if want_quant:
                return None
            want_quant = True
        else:
            val = _parse_price(tok)
            if val is None:
                return None
            prices.append(val)

    if prices and not want_quant:
        return None
    if len(prices) > 2:
        return None

    entry_price = prices[0] if len(prices) >= 1 else None
    primary_sl = prices[1] if len(prices) >= 2 else None
    return ticker, timeframe, want_quant, entry_price, primary_sl


async def get_ticker_map(force_refresh: bool = False) -> dict:
    global TICKER_MAP_CACHE, TICKER_MAP_LAST_REFRESH
    if TICKER_MAP_CACHE and not force_refresh:
        return TICKER_MAP_CACHE

    async with CHART_LOCK:
        if TICKER_MAP_CACHE and not force_refresh:
            return TICKER_MAP_CACHE

        if not force_refresh and os.path.exists(TICKER_CACHE_FILE):
            try:
                with open(TICKER_CACHE_FILE, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if isinstance(cached, dict) and cached:
                    TICKER_MAP_CACHE = {str(k).upper(): v for k, v in cached.items()}
                    return TICKER_MAP_CACHE
            except Exception:
                pass

        def _fetch():
            mse_chart, _ = _load_chart_modules()
            return mse_chart.build_ticker_map(force_refresh)

        fetched = await asyncio.to_thread(_fetch)
        TICKER_MAP_CACHE = {str(k).upper(): v for k, v in fetched.items()}
        TICKER_MAP_LAST_REFRESH = time.monotonic()
        return TICKER_MAP_CACHE


def _generate_charts_low_mem(
    ticker: str,
    timeframe: Optional[str],
    want_quant: bool = False,
    entry_price: Optional[float] = None,
    primary_sl: Optional[float] = None,
) -> tuple[str, list[tuple[str, bytes]], Optional[str]]:
    mse_chart, plt = _load_chart_modules()
    logger.info(
        "Дата татаж эхэллээ: %s (%s, quant=%s)",
        ticker, timeframe or "ALL", want_quant,
    )
    df, company_name = mse_chart.fetch_by_ticker(ticker)
    if df.empty:
        raise ValueError(f"{ticker}-д арилжааны дата олдсонгүй.")

    ticker_clean = ticker.strip().upper()
    timeframes = [timeframe] if timeframe else ["1D", "1W", "1M"]
    images: list[tuple[str, bytes]] = []
    quant_note: Optional[str] = None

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

        if want_quant:
            try:
                quant_engine = _load_quant_module()
                q_bytes, q_caption = quant_engine.generate_quant_dashboard(
                    df,
                    ticker_clean,
                    entry_price=entry_price,
                    primary_sl=primary_sl,
                )
                images.append(("QUANT", q_bytes))
                quant_note = q_caption
                logger.info("Quant чарт бэлэн боллоо: %s", ticker_clean)
            except Exception as q_exc:
                logger.exception("Quant чарт үүсгэхэд алдаа гарлаа: %s", ticker_clean)
                quant_note = f"⚠️ Quant алгаслаа: {q_exc}"
            finally:
                plt.close("all")
                gc.collect()
    finally:
        del df
        plt.close("all")
        gc.collect()

    return company_name, images, quant_note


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
    want_quant: bool = False,
    entry_price: Optional[float] = None,
    primary_sl: Optional[float] = None,
) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return

    ticker = ticker.strip().upper()
    timeframe = timeframe.strip().upper() if timeframe else None
    logger.info(
        "Хүсэлт ирлээ: chat_id=%s type=%s ticker=%s tf=%s quant=%s entry=%s sl=%s",
        chat.id, chat.type, ticker, timeframe, want_quant, entry_price, primary_sl,
    )

    if timeframe and timeframe not in ("1D", "1W", "1M"):
        await _reply_or_send(update, context, "Timeframe нь зөвхөн 1D, 1W эсвэл 1M байна.")
        return

    if want_quant and entry_price is not None and primary_sl is not None and primary_sl >= entry_price:
        await _reply_or_send(
            update,
            context,
            f"Stop-Loss үнэ ({primary_sl:,.0f}₮) нь оролтын үнээс ({entry_price:,.0f}₮) бага байх ёстой.\n"
            f"Жишээ: {ticker} q 6820 6000",
        )
        return

    tmap = await get_ticker_map()
    if ticker not in tmap:
        if not strict_unknown:
            return
        can_auto_refresh = (
            TICKER_MAP_LAST_REFRESH == 0.0
            or (time.monotonic() - TICKER_MAP_LAST_REFRESH) >= TICKER_REFRESH_COOLDOWN_SEC
        )
        if can_auto_refresh:
            tmap = await get_ticker_map(force_refresh=True)
        if ticker not in tmap:
            await _reply_or_send(
                update,
                context,
                f"'{ticker}' тикер open.mse.mn жагсаалтаас олдсонгүй. "
                "Шинэ үнэт цаас бол /refresh хийгээд дахин оролдоно уу.",
            )
            return

    tf_label = timeframe if timeframe else "1D / 1W / 1M"
    if want_quant:
        status_text = (
            f"{ticker} ({tf_label} + Quant) өгөгдөл татаж чарт болон шинжилгээ бэлдэж байна (20–60 сек)..."
        )
    else:
        status_text = f"{ticker} ({tf_label}) өгөгдөл татаж чарт зурж байна..."
    status_msg = await _reply_or_send(update, context, status_text)

    try:
        if chat.type != ChatType.CHANNEL:
            try:
                await chat.send_action(ChatAction.UPLOAD_PHOTO)
            except Exception:
                pass

        async with CHART_LOCK:
            company_name, images, quant_note = await asyncio.to_thread(
                _generate_charts_low_mem,
                ticker,
                timeframe,
                want_quant,
                entry_price,
                primary_sl,
            )

        title = f"{ticker} ({company_name})" if company_name else ticker
        tf_names = ", ".join(lbl for lbl, _ in images)
        caption = f"{title} | {tf_names}"
        if quant_note:
            caption = f"{caption}\n{quant_note}"
        caption = caption[:1020]

        logger.info("Телеграм руу илгээж байна: %s (%d зураг)", ticker, len(images))

        if len(images) == 1:
            _, img_bytes = images[0]
            if chat.type == ChatType.CHANNEL:
                await context.bot.send_photo(
                    chat_id=chat.id,
                    photo=img_bytes,
                    caption=caption,
                    read_timeout=120,
                    write_timeout=120,
                )
            else:
                await msg.reply_photo(
                    photo=img_bytes,
                    caption=caption,
                    read_timeout=120,
                    write_timeout=120,
                )
        else:
            media_group = [
                InputMediaPhoto(
                    media=img_bytes,
                    caption=caption if idx == 0 else None,
                )
                for idx, (_, img_bytes) in enumerate(images)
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
        "• AARD q 6820 6000 — 1D, 1W, 1M + 4 дэх Quant зураг (оролт, Гол SL)\n"
        "• AARD q 6820 — Break-Even шугамтай 4 зураг\n"
        "• AARD q — оролт/SL шугамгүй 4 зураг\n"
        "• /c KHAN 1W — коммандаар авах (/c AARD q 6820 6000)\n"
        "• /refresh — тикрийн жагсаалтыг шинэчлэх\n"
        "• /ping — ботын ажиллагаа шалгах",
    )


async def chart_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await _reply_or_send(
            update,
            context,
            "Ашиглах заавар: /c ТИКР [1D|1W|1M] [q [оролт] [SL]]\n"
            "Жишээ: /c AARD q 6820 6000",
        )
        return

    parsed = _parse_request_text(" ".join(context.args))
    if not parsed:
        await _reply_or_send(
            update,
            context,
            "Буруу формат. Жишээ: /c AARD 1D эсвэл /c AARD q 6820 6000",
        )
        return

    ticker, timeframe, want_quant, entry_price, primary_sl = parsed
    await send_charts(
        update,
        context,
        ticker,
        timeframe,
        strict_unknown=True,
        want_quant=want_quant,
        entry_price=entry_price,
        primary_sl=primary_sl,
    )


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

    parsed = _parse_request_text(msg.text)
    if not parsed:
        return

    ticker, timeframe, want_quant, entry_price, primary_sl = parsed
    is_private = bool(
        update.effective_chat and update.effective_chat.type == ChatType.PRIVATE
    )
    await send_charts(
        update,
        context,
        ticker,
        timeframe,
        strict_unknown=is_private,
        want_quant=want_quant,
        entry_price=entry_price,
        primary_sl=primary_sl,
    )


class HealthHandler(tornado.web.RequestHandler):
    def get(self):
        self.set_status(200)
        self.set_header("Content-Type", "text/plain; charset=utf-8")
        self.write("OK")

    def head(self):
        self.set_status(200)
        self.set_header("Content-Type", "text/plain; charset=utf-8")


class TelegramWebhookHandler(tornado.web.RequestHandler):
    def initialize(self, ptb_app, secret_token: str):
        self.ptb_app = ptb_app
        self.secret_token = secret_token

    async def post(self):
        header_secret = self.request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if self.secret_token and header_secret != self.secret_token:
            self.set_status(403)
            self.write("Forbidden")
            return

        try:
            data = json.loads(self.request.body.decode("utf-8"))
            update = Update.de_json(data, self.ptb_app.bot)
            if update is not None:
                await self.ptb_app.update_queue.put(update)
            self.set_status(200)
            self.write("OK")
        except Exception:
            logger.exception("Webhook update уншихад алдаа гарлаа")
            self.set_status(500)
            self.write("Error")


async def run_server() -> None:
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

    ptb_app = (
        ApplicationBuilder()
        .token(token)
        .updater(None)
        .connect_timeout(30.0)
        .read_timeout(120.0)
        .write_timeout(120.0)
        .pool_timeout(30.0)
        .concurrent_updates(True)
        .build()
    )
    ptb_app.add_handler(CommandHandler("ping", ping_command, filters=ALLOWED_MESSAGE_FILTER))
    ptb_app.add_handler(CommandHandler(["start", "help"], start_command, filters=ALLOWED_MESSAGE_FILTER))
    ptb_app.add_handler(CommandHandler(["c", "chart"], chart_command, filters=ALLOWED_MESSAGE_FILTER))
    ptb_app.add_handler(CommandHandler("refresh", refresh_command, filters=ALLOWED_MESSAGE_FILTER))
    ptb_app.add_handler(
        MessageHandler(ALLOWED_MESSAGE_FILTER & filters.TEXT & ~filters.COMMAND, text_message_handler)
    )

    web_app = tornado.web.Application([
        (r"/", HealthHandler),
        (r"/health", HealthHandler),
        (
            rf"/{webhook_path}",
            TelegramWebhookHandler,
            {"ptb_app": ptb_app, "secret_token": secret_token},
        ),
    ])

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    async with ptb_app:
        await ptb_app.start()
        http_server = web_app.listen(port, address="0.0.0.0")
        logger.info("HTTP сервер порт %d дээр аслаа: %s", port, external_url)

        await ptb_app.bot.set_webhook(
            url=webhook_url,
            secret_token=secret_token,
            allowed_updates=["message", "channel_post"],
            drop_pending_updates=False,
        )
        logger.info("Webhook амжилттай бүртгэгдлээ.")

        try:
            await stop_event.wait()
        finally:
            logger.info("Серверийг зогсоож байна...")
            http_server.stop()
            await ptb_app.stop()
            logger.info("Сервер амжилттай зогслоо.")


def main() -> None:
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
