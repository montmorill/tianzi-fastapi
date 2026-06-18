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


async def tianzi(raw: str, initial_var: dict | None = None) -> TranslateResponse:
    resp = TranslateResponse(translated="", callstack=[])
    try:
        phparser.reset(initial_var)
        resp.translated = str(await phparser.translate(raw, final=True))
    except phparser.BreakOut as bo:
        resp.translated = bo.args[0]
    except Exception as e:
        resp.translated = "正则超时。您的输入可能太长或太复杂。" if isinstance(e, TimeoutError)\
        else f"意外的错误：{repr(e)}，栈如下：\n{traceback.format_exc()}\n请联系找北。"
        resp.exception = traceback.format_exception(e)
    resp.translated = regex.sub(
        CRASHACTER, lambda char: f"U+{hex(ord(char.group(0)))[2:].upper()}",
        resp.translated.removeprefix("\n").removeprefix(" "))
    resp.callstack = phparser.CALL_STACK
    return resp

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
    exception: list[str] | None = None


@app.get("/translate/{text}", response_model=TranslateResponse)
async def translate_get(text: str, request: Request):
    return await tianzi(text, dict(request.query_params))


@app.post("/translate", response_model=TranslateResponse)
async def translate_post(req: TranslateRequest):
    return await tianzi(req.text, req.variables)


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
