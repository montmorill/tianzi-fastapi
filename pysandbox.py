# ================ pysandbox.py (Windows 客户端) ================

"""pysandbox — PySandbox 客户端库（Windows）。

用法:
    import asyncio
    from pysandbox import Sandbox

    async def main():
        sb = await Sandbox.new()
        result = await sb.run("1 + 1", {"x": 42})
        print(result.ret)           # "2\\n"
        print(result.err.typ)       # None
        print(result.variables.valids)  # {"x": 42}
        await sb.delete()

    asyncio.run(main())
"""

import base64
import pickle
from typing import Any, NamedTuple, Never

import aiohttp
import orjson

TARGET_ADDR = "ka.li"
TARGET_PORT = 59891
BASE_URL = f"http://{TARGET_ADDR}:{TARGET_PORT}"
OCTET_CT = "application/octet-stream"

RETVAL_MISSING = object()


# ── 返回类型定义 ───────────────────────────────────────────────────
# 注意：字段名与沙盒返回不同，避免与 Python 内置函数名冲突
#   type → typ    vars → variables    valid → valids    invalid → invalids


class Err(NamedTuple):
    """执行错误信息。typ 和 msg 为 None 表示无错误。"""

    typ: str | None  # 异常类名 | "TLE" | "MLE" | str(errno) | None
    msg: str | None  # str(err) | None


class Variables(NamedTuple):
    """执行后的变量状态。"""

    valids: dict[str, Any]  # 可 JSON 序列化的变量
    invalids: dict[str, str]  # 不可序列化的变量


class Result(NamedTuple):
    """代码执行结果。"""

    retstr: str  # stdout 捕获输出
    retval: Any  # builtins _ 捕获输出
    err: Err  # 错误信息
    variables: Variables  # 变量状态


# ── 编码工具函数 ───────────────────────────────────────────────────


def _encode_code(code: str) -> str:
    """编码代码：utf8 enc → ascii85 enc → ascii dec"""
    return base64.a85encode(code.encode("utf-8")).decode("ascii")


def _encode_vars(variables: dict) -> str:
    """编码变量：dict → pickle ser → ascii85 enc → ascii dec"""
    return base64.a85encode(pickle.dumps(variables)).decode("ascii")


# ── Sandbox 客户端类 ───────────────────────────────────────────────


class Sandbox:
    _id: str | None
    _session: aiohttp.ClientSession
    _RETVAL_SENITEL: str

    def __init__(self, *_, **_____) -> Never:
        raise TypeError("不允许同步初始化沙盒；请使用异步的 `await Sandbox.new()`")

    @classmethod
    async def new(cls) -> Sandbox:
        instance = object.__new__(cls)
        instance._id = None
        instance._session = aiohttp.ClientSession()
        try:
            async with instance._session.get(f"{BASE_URL}/pysandbox") as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"创建沙盒失败 (HTTP {resp.status}): {text}")
                data = orjson.loads(await resp.read())
                instance._id = data["id"]
                instance._RETVAL_SENITEL = f"RETVAL_SENITEL_{base64.b16encode(data["id"].encode("ascii")).decode("ascii")}"
        except Exception:
            await instance._session.close()
            raise
        return instance

    async def run(self, code: str, variables: dict) -> Result:
        encoded_code = _encode_code(code)
        encoded_vars = _encode_vars(variables)

        payload = orjson.dumps(
            {
                "id": self._id,
                "code": encoded_code,
                "vars": encoded_vars,
            }
        )

        async with self._session.post(
            f"{BASE_URL}/pysandbox",
            data=payload,
            headers={"Content-Type": OCTET_CT},
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"Sandbox execution failed " f"(HTTP {resp.status}): {text}")
            data = orjson.loads(await resp.read())

        err = data.get("err") or {}
        vars_ = data.get("vars") or {}
        retval = data.get("retval")
        return Result(
            retstr=data.get("retstr", ""),
            retval=(RETVAL_MISSING if retval == self._RETVAL_SENITEL else retval),
            err=Err(
                typ=err.get("type"),
                msg=err.get("msg"),
            ),
            variables=Variables(
                valids=vars_.get("valid", {}),
                invalids=vars_.get("invalid", []),
            ),
        )

    async def delete(self) -> None:
        try:
            async with self._session.delete(
                f"{BASE_URL}/pysandbox",
                params={"id": self._id},  # type: ignore
            ) as resp:
                if resp.content_type == OCTET_CT:
                    _ = orjson.loads(await resp.read())
        finally:
            await self._session.close()
