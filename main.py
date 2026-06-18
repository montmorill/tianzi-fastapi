import logging
import traceback
from typing import Sequence

from fuzzywuzzy import process
from pydantic import BaseModel
import fastapi
from fastapi import HTTPException, Request
import regex

import phparser
from lexloaders import LexLoader


logger = logging.getLogger("tianzi")

CRASHACTER = regex.compile(
    "[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f\u1fff\u200b-\u200f\u2028-\u202e\u2060-\u206f\uf900-\ufaff\U000107c0-\U000107ff\U000108b0-\U000108df]"
)


async def tianzi(raw: str, initial_var: dict | None = None) -> str:
    try:
        phparser.reset(initial_var)
        translated: str = str(await phparser.translate(raw, final=True))
    except phparser.BreakOut as bo:
        translated = bo.args[0]
    except TimeoutError:
        translated = "正则超时。您的输入可能太长或太复杂。"
    except Exception as e:
        translated = f"意外的错误：{repr(e)}，栈如下：\n{traceback.format_exc()}\n请联系找北。"
    ret_msg = regex.sub(
        CRASHACTER, lambda char: f"U+{hex(ord(char.group(0)))[2:].upper()}", translated.removeprefix("\n").removeprefix(" "))
    logger.info(f"CALL STACK: {"".join(phparser.CALL_STACK)}")

    return ret_msg


app = fastapi.FastAPI()


@app.get("/")
def translator_help():
    return {
        translator.__name__: translator.__doc__ or ""
        for (_, translator) in phparser.translators
    }


class TranslateRequest(BaseModel):
    text: str
    variables: dict[str, str] | None = None


class TranslateResponse(BaseModel):
    translated: str
    callstack: list[str]


@app.get("/translate/{text}", response_model=TranslateResponse)
async def translate_get(text: str, request: Request):
    translated = await tianzi(text, dict(request.query_params))
    return TranslateResponse(
        translated=translated,
        callstack=phparser.CALL_STACK
    )


@app.post("/translate", response_model=TranslateResponse)
async def translate_post(req: TranslateRequest):
    translated = await tianzi(req.text, req.variables)
    return TranslateResponse(
        translated=translated,
        callstack=phparser.CALL_STACK
    )


@app.get("/list")
def all_lex_names():
    return list(LexLoader.loaded.keys())


@app.get("/list/{name}")
async def lex_values(name: str, prefix: str = "") -> Sequence[str]:
    if lex := LexLoader.loaded.get(name):
        data = await lex.data()
        if isinstance(data, str):
            return list(data)
        return list(data.iterkeys(prefix=prefix))
    raise HTTPException(status_code=404, detail=f"{name} not found")


@app.get("/meta/{name}")
async def meta(name: str):
    if lex := LexLoader.loaded.get(name):
        return lex.meta
    raise HTTPException(status_code=404, detail=f"{name} not found")


@app.get("/find/{word}")
async def find(word: str) -> list[str]:
    lexs = await LexLoader.search_word(word)
    if not lexs:
        return []
    return [lex.meta.name for lex in lexs]


@app.get("/fuzzy/{name}")
async def fuzzy(name: str, limit: int = 5):
    return process.extract(name, list(LexLoader.loaded.keys()), limit=limit)
