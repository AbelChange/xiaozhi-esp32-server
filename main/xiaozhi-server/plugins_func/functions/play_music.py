import os
import re
import time
import random
import difflib
import traceback
import tempfile
import json
from pathlib import Path
import httpx
from core.providers.tts.dto.dto import TTSMessageDTO, SentenceType, ContentType
from plugins_func.register import register_function, ToolType, ActionResponse, Action
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__

MUSIC_CACHE = {}

play_music_function_desc = {
    "type": "function",
    "function": {
        "name": "play_music",
        "description": "当用户要求播放音乐、歌曲时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "song_name": {
                    "type": "string",
                    "description": "歌曲名称，如果用户没有指定具体歌名则为'random', 明确指定的时返回音乐的名字 示例: ```用户:播放两只老虎\n参数：两只老虎``` ```用户:播放音乐 \n参数：random ```",
                }
            },
            "required": ["song_name"],
        },
    },
}


@register_function("play_music", play_music_function_desc, ToolType.SYSTEM_CTL)
async def play_music(conn: "ConnectionHandler", song_name: str):
    try:
        music_intent = (
            f"播放音乐 {song_name}" if song_name != "random" else "随机播放音乐"
        )
        found = await handle_music_command(conn, music_intent)
        if not found:
            return ActionResponse(
                action=Action.RESPONSE,
                result=f"没有找到可播放的《{song_name}》",
                response=f"没有找到可播放的《{song_name}》，请换一首。",
            )
        return ActionResponse(
            action=Action.RECORD, result="指令已接收", response="正在为您播放音乐"
        )
    except Exception as e:
        conn.logger.bind(tag=TAG).error(f"处理音乐意图错误: {e}")
        return ActionResponse(
            action=Action.RESPONSE, result=str(e), response="播放音乐时出错了"
        )


def _extract_song_name(text):
    """从用户输入中提取歌名"""
    for keyword in ["播放音乐"]:
        if keyword in text:
            parts = text.split(keyword)
            if len(parts) > 1:
                return parts[1].strip()
    return None


def _find_best_match(potential_song, music_files):
    """查找最匹配的歌曲"""
    best_match = None
    highest_ratio = 0

    for music_file in music_files:
        song_name = os.path.splitext(music_file)[0]
        ratio = difflib.SequenceMatcher(None, potential_song, song_name).ratio()
        if ratio > highest_ratio and ratio > 0.4:
            highest_ratio = ratio
            best_match = music_file
    return best_match


def get_music_files(music_dir, music_ext):
    music_dir = Path(music_dir)
    music_files = []
    music_file_names = []
    for file in music_dir.rglob("*"):
        # 判断是否是文件
        if file.is_file():
            # 获取文件扩展名
            ext = file.suffix.lower()
            # 判断扩展名是否在列表中
            if ext in music_ext:
                # 添加相对路径
                music_files.append(str(file.relative_to(music_dir)))
                music_file_names.append(
                    os.path.splitext(str(file.relative_to(music_dir)))[0]
                )
    return music_files, music_file_names


def initialize_music_handler(conn: "ConnectionHandler"):
    global MUSIC_CACHE
    if MUSIC_CACHE == {}:
        plugins_config = conn.config.get("plugins", {})
        if "play_music" in plugins_config:
            MUSIC_CACHE["music_config"] = plugins_config["play_music"]
            MUSIC_CACHE["music_dir"] = os.path.abspath(
                MUSIC_CACHE["music_config"].get("music_dir", "./music")  # 默认路径修改
            )
            MUSIC_CACHE["music_ext"] = MUSIC_CACHE["music_config"].get(
                "music_ext", (".mp3", ".wav", ".p3")
            )
            MUSIC_CACHE["refresh_time"] = MUSIC_CACHE["music_config"].get(
                "refresh_time", 60
            )
            MUSIC_CACHE["online_api"] = MUSIC_CACHE["music_config"].get("online_api", "")
        else:
            MUSIC_CACHE["music_dir"] = os.path.abspath("./music")
            MUSIC_CACHE["music_ext"] = (".mp3", ".wav", ".p3")
            MUSIC_CACHE["refresh_time"] = 60
            MUSIC_CACHE["online_api"] = ""
        # 获取音乐文件列表
        MUSIC_CACHE["music_files"], MUSIC_CACHE["music_file_names"] = get_music_files(
            MUSIC_CACHE["music_dir"], MUSIC_CACHE["music_ext"]
        )
        MUSIC_CACHE["scan_time"] = time.time()
    return MUSIC_CACHE


async def handle_music_command(conn: "ConnectionHandler", text):
    initialize_music_handler(conn)
    global MUSIC_CACHE

    """处理音乐播放指令"""
    clean_text = re.sub(r"[^\w\s]", "", text).strip()
    conn.logger.bind(tag=TAG).debug(f"检查是否是音乐命令: {clean_text}")

    potential_song = _extract_song_name(clean_text)
    # 指定歌曲先查本地，再查同机在线音乐服务。
    if os.path.exists(MUSIC_CACHE["music_dir"]):
        if time.time() - MUSIC_CACHE["scan_time"] > MUSIC_CACHE["refresh_time"]:
            # 刷新音乐文件列表
            MUSIC_CACHE["music_files"], MUSIC_CACHE["music_file_names"] = (
                get_music_files(MUSIC_CACHE["music_dir"], MUSIC_CACHE["music_ext"])
            )
            MUSIC_CACHE["scan_time"] = time.time()

        if potential_song and potential_song != "random":
            best_match = _find_best_match(potential_song, MUSIC_CACHE["music_files"])
            if best_match:
                conn.logger.bind(tag=TAG).info(f"找到最匹配的歌曲: {best_match}")
                await play_local_music(conn, specific_file=best_match)
                return True
    if potential_song and potential_song != "random":
        return await play_online_music(conn, potential_song)
    # 检查是否是通用播放音乐命令
    return await play_local_music(conn)


async def play_online_music(conn: "ConnectionHandler", song_name: str) -> bool:
    """Fetch a requested song through the loopback API into a disposable playback file."""
    api = MUSIC_CACHE.get("online_api", "").rstrip("/")
    if not api:
        return False
    temp_path = None
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(20, connect=3), trust_env=False) as client:
            search = await client.get(
                f"{api}/api/v1/music/search",
                params={"q": song_name, "type": "song", "sources": "netease"},
            )
            search.raise_for_status()
            payload = search.json()
            songs = (payload.get("data") or {}).get("songs") or []
            if payload.get("code") != 200 or not songs:
                return False
            song = next((s for s in songs if s.get("name") == song_name), songs[0])
            if not song.get("id") or song.get("source") != "netease":
                return False
            params = {"id": song["id"], "source": "netease", "name": song.get("name", ""),
                      "artist": song.get("artist", ""), "quality": "low"}
            if song.get("extra"):
                params["extra"] = json.dumps(song["extra"], ensure_ascii=False)
            extension = str(song.get("ext", "mp3")).lower().lstrip(".")
            if extension not in {"mp3", "m4a", "aac", "ogg", "wav", "flac"}:
                extension = "mp3"
            output_dir = Path(conn.tts.output_file)
            output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=output_dir, prefix="aipet-online-", suffix=f".{extension}", delete=False) as output:
                temp_path = output.name
            total = 0
            async with client.stream("GET", f"{api}/api/v1/music/stream", params=params) as stream:
                stream.raise_for_status()
                if stream.headers.get("content-type", "").startswith(("text/", "application/json")):
                    return False
                with open(temp_path, "wb") as output:
                    async for chunk in stream.aiter_bytes(65536):
                        total += len(chunk)
                        if total > 30 * 1024 * 1024:
                            raise ValueError("online song exceeds 30 MB")
                        output.write(chunk)
            if total < 4096:
                return False
        # The TTS provider only deletes files whose path begins with output_file.
        playback_path = str(Path(conn.tts.output_file) / Path(temp_path).name)
        enqueue_music_file(conn, playback_path, song.get("name") or song_name)
        temp_path = None  # The TTS file queue removes files under its output directory.
        return True
    except (httpx.HTTPError, ValueError, OSError) as exc:
        conn.logger.bind(tag=TAG).warning(f"在线歌曲不可用: {exc}")
        return False
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def _get_random_play_prompt(song_name):
    """生成随机播放引导语"""
    # 移除文件扩展名
    clean_name = os.path.splitext(song_name)[0]
    prompts = [
        f"正在为您播放，《{clean_name}》",
        f"请欣赏歌曲，《{clean_name}》",
        f"即将为您播放，《{clean_name}》",
        f"现在为您带来，《{clean_name}》",
        f"让我们一起聆听，《{clean_name}》",
        f"接下来请欣赏，《{clean_name}》",
        f"此刻为您献上，《{clean_name}》",
    ]
    # 直接使用random.choice，不设置seed
    return random.choice(prompts)


async def play_local_music(conn: "ConnectionHandler", specific_file=None):
    global MUSIC_CACHE
    """播放本地音乐文件"""
    try:
        if not os.path.exists(MUSIC_CACHE["music_dir"]):
            conn.logger.bind(tag=TAG).error(
                f"音乐目录不存在: " + MUSIC_CACHE["music_dir"]
            )
            return False

        # 确保路径正确性
        if specific_file:
            selected_music = specific_file
            music_path = os.path.join(MUSIC_CACHE["music_dir"], specific_file)
        else:
            if not MUSIC_CACHE["music_files"]:
                conn.logger.bind(tag=TAG).error("未找到MP3音乐文件")
                return False
            selected_music = random.choice(MUSIC_CACHE["music_files"])
            music_path = os.path.join(MUSIC_CACHE["music_dir"], selected_music)

        if not os.path.exists(music_path):
            conn.logger.bind(tag=TAG).error(f"选定的音乐文件不存在: {music_path}")
            return False
        enqueue_music_file(conn, music_path, selected_music)
        return True
    except Exception as e:
        conn.logger.bind(tag=TAG).error(f"播放音乐失败: {str(e)}")
        conn.logger.bind(tag=TAG).error(f"详细错误: {traceback.format_exc()}")
        return False


def enqueue_music_file(conn: "ConnectionHandler", music_path: str, song_name: str):
    text = _get_random_play_prompt(song_name)
    conn.tts.store_tts_text(conn.sentence_id, text)

    if conn.intent_type == "intent_llm":
        conn.tts.tts_text_queue.put(
            TTSMessageDTO(
                sentence_id=conn.sentence_id,
                sentence_type=SentenceType.FIRST,
                content_type=ContentType.ACTION,
            )
        )
    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.MIDDLE,
            content_type=ContentType.TEXT,
            content_detail=text,
        )
    )
    conn.tts.tts_text_queue.put(
        TTSMessageDTO(
            sentence_id=conn.sentence_id,
            sentence_type=SentenceType.MIDDLE,
            content_type=ContentType.FILE,
            content_file=music_path,
        )
    )
    if conn.intent_type == "intent_llm":
        conn.tts.tts_text_queue.put(
            TTSMessageDTO(
                sentence_id=conn.sentence_id,
                sentence_type=SentenceType.LAST,
                content_type=ContentType.ACTION,
            )
        )
