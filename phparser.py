import ast
import asyncio
import contextlib
import numbers
import secrets
import time
import warnings
import weakref
from collections import deque
from collections.abc import Callable, Coroutine, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import pairwise, repeat
from logging import getLogger
from random import Random
from types import NoneType, SimpleNamespace
from typing import Any, Literal, Never, Protocol, cast, no_type_check, runtime_checkable

import numpy as np
import orjson
import regex
import simpleeval
from anyio import Path
from cachetools import LRUCache, TTLCache
from regex import Match as _Match
from regex import Pattern as _Pattern
from regex import escape

import lexloaders
from utils.cacheutil import Cache
from utils.fontutil import fonts
from utils.numutil import NSLVL, Value, numfmt, numify, numsify, numsimp
from pysandbox import RETVAL_MISSING, Sandbox
from utils.randutil import rngs, rsgs
from utils.textutil import find_outmost_bracket

# region init

simpleeval.MAX_POWER = 1024
simpleeval.MAX_COMPREHENSION_LENGTH = 1024
simpleeval.MAX_STRING_LENGTH = 4096
simpleeval.MAX_SHIFT = 1024

type Match = _Match[str]
type Pattern = _Pattern[str]
type Translator = Callable[[Tianzi, Match], Coroutine[None, None, SupportsStr]]

translators: list[tuple[Pattern, Translator]] = []

logger = getLogger("translators")

random = Random(42)
nrandom = np.random.default_rng(42)

LINGERS: TTLCache = TTLCache(maxsize=1024, ttl=86400 * 7)


class BreakOut(Exception):
    pass


class PosteriorReject(Exception):
    pass


class WhatTheFuckIsThis(Exception):
    pass


class PUACharDrained(Exception):
    pass


@runtime_checkable
class SupportsStr(Protocol):
    import contextlib

    def __str__(self) -> str: ...


EPACSE = {n: n - 0xE000 for n in range(0xE000, 0xE080)}

# endregion


# region funs
def translator(pattern: str) -> Callable[[Translator], Translator]:
    def deco(func: Translator) -> Translator:
        translators.append((regex.compile(pattern, flags=80), func))  # 80: DOTALL | VERBOSE
        return func

    return deco


def helps() -> str:
    return "\n".join(trans[1].__doc__ or "" for trans in translators)


def fusr_to_nfmt_fmt(fusr: str) -> Literal["c", "C", "u", "n", "r", "R"]:
    return cast(
        Literal["c", "C", "u", "n", "r", "R"], {"cn": "c", "CN": "C", "u": "u", "U": "u", "unicode": "u", "ro": "r", "RO": "R"}.get(fusr, fusr)
    )


# endregion

# region symbols
SYM_HEAD = "[["
SYM_TAIL = "]]"
SYM_MODIFY = "@"
SYM_LENGTH = "="
SYM_CACHE = ">"

CS_RANGE = "-~－～—到至"  # CharSet
CS_SEGSEP = ";；|/"
CS_SPLITSEP = ";；、 |/"
CS_SEP = "，、；？,.; \n"
CS_INLINE = "\ue104-\ue500"


RSYM_HEAD = escape(SYM_HEAD)
RSYM_TAIL = escape(SYM_TAIL)
RSYM_MODIFY = escape(SYM_MODIFY)
RSYM_LENGTH = escape(SYM_LENGTH)
RSYM_CACHE = escape(SYM_CACHE)

RCS_RANGE = escape(CS_RANGE)
RCS_SEGSEP = escape(CS_SEGSEP)
RCS_SPLITSEP = escape(CS_SPLITSEP)
RCS_SEP = "\\s\\，\\、\\；\\？\\,\\;"  # 此处不用escape是因为\s会被escape转义失效
RCG_ELLIPSIS = "\\.\\.\\.|\\.\\.\\.\\.\\.\\.|\\…|\\…\\…|\\。\\。\\。|\\-|\\~|\\－|\\～|\\—|\\*"
RCS_INLINE = escape(CS_INLINE)

RCS_CJK = (
    "\u3007\u4e00-\u9fff\ufa0e\ufa0f\ufa11\ufa13\ufa14\ufa1f\ufa21\ufa23\ufa24\ufa27-\ufa29\u3300-\u4dbf"
    "\U00020000-\U0002a6df\U0002a700-\U0002b739\U0002b740-\U0002b81d\U0002b820-\U0002cea1\U0002ceb0-\U0002ebe0\U00030000-\U0003134a\U00031350-\U000323af\U0002ebf0-\U0002ee5d\U000323b0-\U0003347f"
)

# endregion


# region configs
@dataclass
class _Stat:
    err_level: Literal["ignore", "abort", "inline", "raise"] = "raise"
    # ignore: 替换成"" abort: 保持原样 inline: 行内替换为缩写 raise: 抛出

    allow_underscore_in_cache_name: bool = False

    max_calc_output_length = 512

    allow_calc_big_number: bool = False

    censor: bool = True

    allow_pua_warning = True
    pua_warning: bool = False


# endregion


class _AsyncCleanupQueue:
    _queue: asyncio.Queue | None = None
    _task: asyncio.Task | None = None

    @classmethod
    def schedule(cls, coro):
        if cls._queue is None:
            cls._queue = asyncio.Queue()
            try:
                loop = asyncio.get_running_loop()
                cls._task = loop.create_task(cls._worker())
            except RuntimeError:
                return
        cls._queue.put_nowait(coro)

    @classmethod
    async def _worker(cls):
        if cls._queue is None:
            return
        while True:
            try:
                coro = await cls._queue.get()
                await coro
                cls._queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    @classmethod
    async def wait_all_cleanup(cls):
        if cls._queue:
            await cls._queue.join()


class Tianzi:
    def __init__(self, initial_vars: Mapping[str, SupportsStr] | None = None):
        self.calc_cache: Cache[Any] = Cache("T.Calc")
        self.result_cache: Cache[SupportsStr] = Cache("T.Ret")
        self.parse_cache: LRUCache[tuple[frozenset[str], frozenset[tuple[str, str]], str], tuple[Translator, Match] | None] = LRUCache(256)
        if initial_vars is not None:
            for k, v in initial_vars.items():
                self.result_cache["Ret":k] = v
        self.otp: deque[str] = deque(maxlen=10)
        self.otp_expire: deque[float] = deque(maxlen=10)
        self.call_stack: list[str] = []
        self.current_stat = _Stat()
        self.nested_inline_epacse: dict[str, str] = {}

        self._sandbox: Sandbox | None = None
        self._sandbox_finalizer: weakref.finalize | None = None

    async def get_sandbox(self) -> Sandbox:
        if self._sandbox is None:
            self._sandbox = await Sandbox.new()

            sandbox = self._sandbox

            def on_gc():
                async def cleanup():
                    with contextlib.suppress(Exception):
                        await sandbox.delete()

                _AsyncCleanupQueue.schedule(cleanup())

            self._sandbox_finalizer = weakref.finalize(self, on_gc)

        return self._sandbox

    def check_otp(self, otp: str) -> int:
        otp = otp.upper()
        return next(
            (0 if time.monotonic() < exp else 1 for valid, exp in zip(self.otp, self.otp_expire) if otp == valid),
            2,  # 0成功1过期2无效
        )

    def set_new_otp(self, exp=60):
        if self.otp_expire and self.otp_expire[-1] > time.monotonic():
            # 已经有正在使用的验证码，直接刷新有效时长，不更新验证码
            self.otp_expire[-1] = time.monotonic() + exp
        else:
            self.otp.append("".join(secrets.choice("0123456789ABCDEFGHKLMNPRSTUWXY") for _ in range(6)))
            self.otp_expire.append(time.monotonic() + exp)
        return self.otp[-1]

    # 目前已占用的PUA: 0xE000-0xE07F(ASCII转义) 0xE104-0xE500(嵌套指令打包)
    async def translate(self, text: str, final: bool = False) -> SupportsStr:
        if len(text) > 65535:
            raise BreakOut("[E31] 尝试转换的文本过长。输入不得大于65535字符")

        if self.current_stat.allow_pua_warning:
            self.current_stat.pua_warning |= bool(regex.search("[\ue000-\ue07f\ue104-\ue500]", text))
        else:
            self.current_stat.pua_warning = False

        logger.info(f"TRANSLATE {text} ↓↓↓")

        text = regex.sub("\\\\([\x00-\x7f])", lambda m: chr(ord(m.group(1)) + 0xE000), text)

        fields_index: list[tuple[int, int]] = find_outmost_bracket((SYM_HEAD, SYM_TAIL), text)
        fields: deque[SupportsStr] = deque(text[i + len(SYM_HEAD) : j - len(SYM_TAIL)] for i, j in fields_index)
        if not fields:
            ret = text

        nested_cmd_chr_it: Iterator[str] = map(chr, range(0xE104, 0xE500))

        for i, field in enumerate(fields):
            print(f"debug: {i=} {field=}")
            sfield = str(field)
            nested_cmds: list[tuple[int, int]] = [(0, 0)] + find_outmost_bracket((SYM_HEAD, SYM_TAIL), sfield) + [(len(sfield), 114514)]
            cmd_segs: list[str] = []
            nested_cmd_map: dict[str, str] = {}
            for segi, segj in pairwise(nested_cmds):
                if segi[0] != segi[1]:
                    try:
                        nested_cmd_chr = next(nested_cmd_chr_it)
                    except StopIteration as e:
                        raise PUACharDrained from e
                    nested_cmd_map[nested_cmd_chr] = sfield[segi[0] : segi[1]]
                    cmd_segs.append(nested_cmd_chr)
                cmd_segs.append(sfield[segi[1] : segj[0]])

            sfield = "".join(cmd_segs)
            print(f"debug: new {sfield=}")
            NIEPACSE_backup = self.nested_inline_epacse.copy()
            self.nested_inline_epacse |= nested_cmd_map
            print(f"debug: {NIEPACSE_backup=} {self.nested_inline_epacse=}")

            pcache_key = (
                frozenset(self.result_cache.caches.get("Ret", {}).keys()),
                frozenset(self.nested_inline_epacse.items()),
                sfield,
            )

            if pcache_key in self.parse_cache:
                try:
                    if pch := self.parse_cache[pcache_key]:
                        fun, mch = pch
                        self.call_stack.append(f"(C){fun.__name__}[")
                        field = await fun(self, mch)
                        if self.call_stack[-1][-1] == "[":
                            self.call_stack[-1] = f"{self.call_stack[-1][:-1]}; "
                        else:
                            self.call_stack.append("]; ")
                    else:
                        field = self.epacse(sfield)
                    fields[i] = field
                    self.nested_inline_epacse = NIEPACSE_backup
                    continue
                except PosteriorReject:
                    self.call_stack.pop(-1)
            for pat, fun in translators:
                if mch := pat.fullmatch(sfield, concurrent=True, timeout=5):
                    self.call_stack.append(f"{fun.__name__}[")
                    try:
                        field = await fun(self, mch)
                        if self.call_stack[-1][-1] == "[":
                            self.call_stack[-1] = f"{self.call_stack[-1][:-1]}; "
                        else:
                            self.call_stack.append("]; ")
                        self.parse_cache[pcache_key] = fun, mch
                        break
                    except PosteriorReject:
                        self.call_stack.pop()
                        continue
            else:
                field = self.epacse(sfield)
                self.parse_cache[pcache_key] = None
            fields[i] = field
            self.nested_inline_epacse = NIEPACSE_backup

        if not final and fields_index == [(0, len(text))]:
            return fields[0]

        text_lst: list[str] = []
        last_j = 0
        for i, j in fields_index:
            text_lst.extend((text[last_j:i], str(fields.popleft())))
            last_j = j
        text_lst.append(text[last_j:])
        ret = "".join(text_lst)

        if isinstance(ret, str):
            ret = ret.translate(EPACSE)
        logger.info(f"TRANSLATE {text} → {ret} ↑↑↑")

        if final:
            ret = self.epacse(ret)

        return ret

    def check_cache_name(self, cn: str):
        if cn and "_" in cn and not self.current_stat.allow_underscore_in_cache_name:
            return partial(
                self.breakout,
                abbr="[E32缓存名无效]",
                msg="{d} - 缓存名中不允许出现下划线，因其可能导致意外的后果。如果一定要使用下划线，请使用[[config<enable_cache_name_with_underscore>]]。 (E32)",
            )

    def group(self, mch: Match, group: str | int) -> str:
        return mch.group(group) or ""

    def egroup(self, mch: Match, group: str | int) -> str:
        return (g := mch.group(group)) and self.epacse(g) or ""

    def epacse(self, s: str):
        for c, r in self.nested_inline_epacse.items():
            s = s.replace(c, r)
        return s.translate(EPACSE)

    async def tegroup(self, mch: Match, group: str | int) -> SupportsStr:
        return await self.translate(self.egroup(mch, group))

    async def stegroup(self, mch: Match, group: str | int) -> str:
        return str(await self.tegroup(mch, group))

    def breakout(self, mch: Match, abbr: str, msg: str) -> str:
        match self.current_stat.err_level:
            case "ignore":
                return ""
            case "abort":
                return self.egroup(mch, 0)
            case "inline":
                return abbr
            case "raise":
                raise BreakOut(msg.replace("{d}", self.egroup(mch, 0)))


# region translators


# region Nocensor
@translator("nocensor\\s*(?P<otp>([0-9A-Z]{6}))?")
async def Nocensor(self: Tianzi, mch: Match) -> SupportsStr:
    """临时关闭屏蔽词系统"""
    logger.info(f"Nocensor ← {mch.groupdict()}")
    otp = self.group(mch, "otp")
    if not otp:
        return self.breakout(
            mch,
            "[E21.3验证码缺失]",
            f"{{d}} - 需要验证码才能执行此操作。当前验证码为【{(val_otp:=self.set_new_otp())}】。请使用[[nocensor {val_otp}]]。 (E21.3)\n警告：使用此指令造成的一切后果由调用者承担，本机不负任何责任！",
        )
    if (chk := self.check_otp(otp)) == 0:
        self.current_stat.censor = False
        return ""
    elif chk == 1:
        return self.breakout(mch, "[E21.1验证码过期]", f"{{d}} - 此验证码已过期。当前验证码为【{self.set_new_otp()}】。 (E21.1)")
    elif chk == 2:
        return self.breakout(mch, "[E21.2验证码无效]", f"{{d}} - 此验证码无效。当前验证码为【{self.set_new_otp()}】。 (E21.2)")
    else:
        raise WhatTheFuckIsThis


# region Reset
@translator("RST")
async def Reset(self: Tianzi, _: Match) -> SupportsStr:
    """重置 「Reset」
    语法：RST"""
    logger.info("Reset")
    self.calc_cache.clear()
    self.result_cache.clear()
    self.parse_cache.clear()
    lexloaders.BatchedFunc.reset_all_pools()
    self.nested_inline_epacse.clear()
    return ""


# region LingerAssign
@translator("(?P<main>.*?)>>>(?P<name>.+)")
async def LingerAssign(self: Tianzi, mch: Match) -> SupportsStr:
    """驻留赋值 「LingerAssign」
    语法：{变量名}>>>{驻留名}"""
    varnames = await self.stegroup(mch, "main")
    linger_name = self.egroup(mch, "name")
    linger_names: set[str] = set()
    if varnames:
        for varname in varnames.split():
            linger_names.add(varname)
    else:
        linger_names |= self.result_cache.caches["Ret"].keys()
    global LINGERS
    LINGERS[linger_name] = {
        varname: self.result_cache.caches["Ret"][varname] for varname in linger_names if varname in self.result_cache.caches["Ret"]
    }
    return ""


# region LingerRef
@translator("<<<(?P<name>.+)")
async def LingerRef(self: Tianzi, mch: Match) -> SupportsStr:
    """驻留引用 「LingerRef」
    语法：<<<{驻留名}"""
    lingername = self.egroup(mch, "name")
    if lingername not in LINGERS.keys():
        return self.breakout(mch, "[E72驻留名无效]", f"{{d}} - 驻留名{lingername}不存在。 (E72)")
    self.result_cache.caches["Ret"].update(LINGERS[lingername])
    return ""


# region Slice
@translator(f"(?P<main>.+?):(?P<start>[\\-0-9{RCS_INLINE}]+)?:(?P<stop>[\\-0-9\\@{RCS_INLINE}]+)?(:(?P<step>[\\-0-9{RCS_INLINE}]+))?")
async def Slice(self: Tianzi, mch: Match) -> SupportsStr:
    """切片 「Slice」
    语法：{值}:{起始}:{结束}[:步长]"""
    logger.info(f"Slice ← {mch.groupdict()}")
    main = await self.stegroup(mch, "main")
    _start = cast(str, await self.tegroup(mch, "start")) or None
    _stop = cast(str, await self.tegroup(mch, "stop")) or None
    _step = cast(str, await self.tegroup(mch, "step")) or None
    try:
        if _stop == "@":
            if not _start:
                raise PosteriorReject
            start = int(_start)
            ret = main[start]
        else:
            if not _start and not _stop and not _step:
                raise PosteriorReject
            start = _start and int(_start)
            stop = _stop and int(_stop)
            step = _step and int(_step)
            ret = main[start:stop:step]
    except ValueError:
        return self.breakout(mch, "[E31.1切片参数无效]", "{d} - 切片参数无效。 (E31.1)")
    except IndexError:
        return self.breakout(mch, "[E31.2切片越界]", "{d} - 切片越界。 (E31.2)")
    logger.info(f"Slice → {ret}")
    return ret


# region Config
@translator("config<(?P<item>.+)>")
async def Config(self: Tianzi, mch: Match) -> SupportsStr:
    """配置项 「Config」
    语法：config<配置项>"""
    logger.info(f"Config ← {mch.groupdict()}")

    item = self.egroup(mch, "item")

    match item.lower():
        case "enable_cache_name_with_underscore":
            self.current_stat.allow_underscore_in_cache_name = True
        case "disable_cache_name_with_underscore":
            self.current_stat.allow_underscore_in_cache_name = False
        case "error_level_ignore":
            self.current_stat.err_level = "ignore"
        case "error_level_abort":
            self.current_stat.err_level = "abort"
        case "error_level_inline":
            self.current_stat.err_level = "inline"
        case "error_level_raise":
            self.current_stat.err_level = "raise"
        case "max_calculate_output_normal":
            self.current_stat.max_calc_output_length = 512
        case "max_calculate_output_long":
            self.current_stat.max_calc_output_length = 1024
        case "max_calculate_output_unlimited":
            self.current_stat.max_calc_output_length = 1145141919810
        case "disable_pua_warning":
            self.current_stat.allow_pua_warning = False
        case "enable_pua_warning":
            self.current_stat.allow_pua_warning = True
        case "enable_calc_bignum":
            self.current_stat.allow_calc_big_number = True
        case "disable_calc_bignum":
            self.current_stat.allow_calc_big_number = False
        case _:
            return self.breakout(mch, "[E33.1配置无效]", f"{{d}} - {item} 不是有效的配置项名称。 (E33.1)")

    return ""


# region 彩蛋
@translator(
    "".join(chr(ord(c) - 42) for c in "畉咧〫宱寃叴个刱皮绲枫签桲"),
)
async def TheAnswer(self: Tianzi, _: Match) -> SupportsStr:
    """..."""
    return 42


# region Calculate
@translator("=\\s?(?P<main>.+)")
async def Calculate(self: Tianzi, mch: Match) -> SupportsStr:
    """计算 「Calculate」
    语法：={表达式}"""

    logger.info(f"Calculate ← {mch.groupdict()}")

    main = self.egroup(mch, "main")
    cache_vars = self.result_cache.caches.get("Ret", {})

    inner_cache_vars = {
        field: SimpleNamespace(**{name: self.calc_cache.get(field, name) for name in names}) for field, names in self.calc_cache.caches.items()
    }

    class FFSEval(simpleeval.SimpleEval):
        @staticmethod
        def _raise(*_, **_____) -> Never:
            raise simpleeval.InvalidExpression

        @no_type_check
        def __init__(self, names=None):
            super().__init__()
            self.builtins = {}
            self.nodes[ast.Call] = self._raise
            self.nodes[ast.ListComp] = self._raise
            self.nodes[ast.SetComp] = self._raise
            self.nodes[ast.DictComp] = self._raise
            self.nodes[ast.GeneratorExp] = self._raise
            self.attrfilter = self._attr_filter
            if names is not None:
                self.names = names

        @staticmethod
        def _attr_filter(_, attr):
            if attr.startswith("_"):
                raise simpleeval.InvalidExpression

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", simpleeval.AssignmentAttempted)
            try:
                safe_cache_vars = {
                    name: value for name, value in cache_vars.items() if type(value) in {int, float, str, bool, NoneType, complex, bytes}
                }  # 有逃逸风险的直接去掉，尝试访问的话从NameError跳出到pysb就行
                ev = FFSEval(safe_cache_vars)
                retdirect: SupportsStr = ev.eval(main)
                logger.info(f"{main} → FFSEval")
            except simpleeval.AssignmentAttempted:
                raise simpleeval.InvalidExpression
    except simpleeval.InvalidExpression as ieexp:
        if not self.current_stat.allow_calc_big_number and isinstance(ieexp, simpleeval.NumberTooHigh):
            return self.breakout(
                mch,
                "[E52.NumberTooHigh计算错误]",
                "{d} - 计算错误：数值过大。如果需要在沙盒中重试，请指定[[config<enable_calc_bignum>]] (E52.N2H)",
            )
        logger.info(f"{main} → PySB")

        try:
            sandbox = await self.get_sandbox()
        except Exception as e:
            return self.breakout(
                mch,
                f"[E52.{type(e).__name__}计算失败]",
                f"{{d}} - 沙盒服务器错误：{type(e).__name__} - {e}；请联系找北 (E52.F{type(e).__name__})",
            )

        output = await sandbox.run(main, cache_vars | inner_cache_vars)
        logger.info(f"Calc Server output: {output}")

        if output.err.msg or output.err.typ:
            return self.breakout(mch, f"[E52.{output.err.typ}计算错误]", f"{{d}} - 计算错误：{output.err.msg} (E52.{output.err.typ})")

        retdirect = output.retstr if (output.retval is RETVAL_MISSING) or (output.retval is None) else output.retval

        self.result_cache.caches["Ret"].update(output.variables.valids)
        self.result_cache.caches["ReadOnly"] = cast(dict[str, SupportsStr], output.variables.invalids)

    except KeyboardInterrupt, SystemExit:
        raise
    except BaseException as e:
        return self.breakout(mch, f"[E52.{type(e).__name__}计算错误]", f"{{d}} - 计算错误：{e} (E52.{type(e).__name__})")

    if (lsr := len(str(retdirect))) > self.current_stat.max_calc_output_length:
        return self.breakout(mch, "[E41结果过长]", f"{{d}} - 计算结果过长（{lsr}字符）。(E41)")

    logger.info(f"Calculate → {retdirect}")
    return retdirect


# region InnerValRef
@translator("<<((?P<field>.+?):)?(?P<name>.+)")
async def InnerValRef(self: Tianzi, mch: Match) -> SupportsStr:
    """内部值引用 「InnerValRef」
    语法：<<[{作用域}:]{缓存名}"""

    logger.info(f"InnerValRef ← {mch.groupdict()}")

    field: str = await self.stegroup(mch, "field")
    name: str = await self.stegroup(mch, "name")

    if bo := self.check_cache_name(name):
        return bo(mch)

    logger.info(f"caches: {self.calc_cache.caches}")

    for _, trans in translators:
        _field = field or trans.__name__
        if ret := self.calc_cache.get(_field, name, None):
            ret = str(ret)
            logger.info(f"InnerValRef → {ret}")
            return ret
        if field:
            break
    ret = self.egroup(mch, 0)
    logger.info(f"InnerValRef → {ret}")
    return ret


# region Reference
@translator("<(?P<name>.+)")
async def Reference(self: Tianzi, mch: Match) -> SupportsStr:
    """引用 「Reference」
    语法：<{缓存名}"""
    logger.info(f"Reference ← {mch.groupdict()}")
    name = await self.stegroup(mch, "name")
    ret = self.result_cache.get("Ret", name, self.result_cache.get("ReadOnly", name))
    if ret is None:
        raise PosteriorReject
    logger.info(f"Reference → {ret}")
    return ret


# region InnerValAssign
@translator("(?P<main>.+?)>>((?P<field>.+?):)?(?P<name>[^>]+?)(?P<output>>?)")
async def InnerValAssign(self: Tianzi, mch: Match) -> SupportsStr:
    """内部值赋值 「InnerValAssign」
    语法：{值}>>{作用域}:{缓存名}[>]"""
    logger.info(f"InnerValAssign ← {mch.groupdict()}")
    field: str = await self.stegroup(mch, "field")

    if not field:
        return self.breakout(mch, "[E34参数缺失]", "在为内部值赋值的时候，必须指定作用域。(E34)")

    val: SupportsStr = await self.tegroup(mch, "main") or ""
    name: str = await self.stegroup(mch, "name") or ""
    output: bool = bool(self.group(mch, "output"))

    if bo := self.check_cache_name(name):
        return bo(mch)

    self.calc_cache[field:name] = val

    return val if output else ""


# region Font
@translator(f"""
    (?P<data>.+?)\\s?
    \\$
    (?P<font>[^{RSYM_TAIL}{RCS_SEP}{RCS_SEGSEP}]+?)
    ({RSYM_MODIFY}
        (?P<charset>.+?)
    )?
    (\\s?{RSYM_CACHE}
        (?P<cname>.+?)
    )?
""")
async def Font(self: Tianzi, mch: Match) -> SupportsStr:
    """字体 「Font」
    语法：{字符串} ${字体}[>{缓存名}]"""

    logger.info(f"Font ← {mch.groupdict()}")

    cache_name: str = await self.stegroup(mch, "cname")
    data: str = await self.stegroup(mch, "data")
    font_name: str = await self.stegroup(mch, "font")
    charset: str = await self.stegroup(mch, "charset")
    if bo := self.check_cache_name(cache_name):
        return bo(mch)

    font: dict[int, int] | dict[int | str, int | str] | dict[str, str] | None = fonts.fuzzy(font_name.lower(), threshold=60)
    if font is None:
        return self.breakout(mch, "[E61字体无效]", f"{{d}} - 「{font_name}」不是有效的字体名称，也无法被模糊匹配到有效的字体名称。(E61)")

    for k, v in font.items():
        if (not isinstance(k, str)) or (charset and (k not in charset)):
            continue
        data = data.replace(k, cast(str, v))
    # 此处的cast是为了直接复用带有str:str的翻译表。

    ret = data.translate({k: v for k, v in font.items() if isinstance(k, int) and (not charset or chr(k) in charset)})
    self.result_cache["Ret":cache_name] = ret
    logger.info(f"Font → {ret}")

    return ret


# region Range
@translator(f"""
    (?P<left>[^{RSYM_HEAD}{RSYM_TAIL}{RSYM_MODIFY}=\\s]+?)
    \\s*(?P<sep>([{RCS_RANGE}]|——))\\s*
    (?P<right>[^{RSYM_HEAD}{RSYM_TAIL}{RSYM_MODIFY}\\s:]+?(?<!({RCG_ELLIPSIS})))
    (
        (:
            (?P<fspec>(?!(cn|CN|u|U|unicode|nul|ro|RO))
                (
                    (?P<fill>[^{{}}<>;]?)
                    (?P<align>[<>=^])
                )?
                (?P<sign>[-+ ]?)
                \\#?
                0?
                [0-9]*
                [_,]?
                (\\.(?P<perc>[0-9]*))?
                (?P<ftype>[bcdeEfFgGnosxX%]?)
            )?
            (
                [{RCS_SEGSEP}]?
                (?P<fusr>(cn|CN|u|U|unicode|nul|ro|RO))
            )?
        )?
        (\\s?{RSYM_MODIFY}
            (?P<rand>({"|".join(map(escape,rngs.names))}))
        )?
        (\\s?[{RSYM_CACHE}]
            (?P<cname>.+?)
        )?
    ){{3}}""")
async def Range(self: Tianzi, mch: Match) -> SupportsStr:
    """随机数 「Range」
    语法：{下界}-{上界}[:[{Python式格式};]{转换格式}][@{分布}][>{缓存名}]"""

    logger.info(f"Range ← {mch.groupdict()}")

    cache_name: str = await self.stegroup(mch, "cname")
    rand_type: str = await self.stegroup(mch, "rand")

    if bo := self.check_cache_name(cache_name):
        return bo(mch)

    cached_rand: float | None = self.calc_cache.get("Range", cache_name, None) if cache_name else None
    rand: float = rngs.get(rand_type, random.random)() if cached_rand is None else cached_rand
    self.calc_cache["Range":cache_name] = rand

    lit_value1, lit_value2 = (await self.tegroup(mch, "left")), (await self.tegroup(mch, "right"))
    try:
        lv1v = isinstance(lit_value1, Value)
        lv2v = isinstance(lit_value2, Value)
        if lv1v and lv2v:
            v_ftype = ""
            v_otype = "n"
            value1, value2 = lit_value1, lit_value2
        elif lv1v:
            value1 = lit_value1
            v_ftype, v_otype, value2, _ = numify(str(lit_value2))
        elif lv2v:
            v_ftype, v_otype, value1, _ = numify(str(lit_value1))
            value2 = lit_value2
        else:
            v_ftype, v_otype, (value1, value2), _ = numsify((str(lit_value1), str(lit_value2)))
    except OverflowError:
        if rand_type:
            return self.breakout(mch, "[E11尚未支持]", "{d} - 尚不支持在分布上进行无界选择，还望谅解。(E11)")
        return self.breakout(mch, "[E35.1边界无效]", "{d} - 边界不可以是Inf或NaN。(E35.1)")
    except ValueError:
        if self.egroup(mch, "sep") == "-":
            # 一般是带有负数的choice被识别成Range了，此时抛个后验拒绝让choice能吃到
            raise PosteriorReject
        return self.breakout(mch, "[E36.1解析不能]", f"{{d}} - 输入的边界「{lit_value1}」「{lit_value2}」无法被解析为范围。(E36.1)")

    c_ftype: str = self.egroup(mch, "ftype")
    c_otype: str = self.egroup(mch, "fusr")

    ftype = c_ftype or v_ftype or "s"
    otype = c_otype or v_otype or "nul"

    cf_fspec: str = self.egroup(mch, "fspec") or ""
    cf_fill: str = self.egroup(mch, "fill") or ""
    cf_align: str = self.egroup(mch, "align") or ""
    cf_sign: str = self.egroup(mch, "sign") or ""
    cf_perc: int | None = int(eperc) if (eperc := self.egroup(mch, "perc")) else None

    logger.info(
        f"Range: {lit_value1=} {lit_value2=} {value1=} {value2=} {v_ftype=} {v_otype=} {ftype=} {otype=} {cf_fspec=} {cf_fill=} {cf_align=} {cf_sign=} {cf_perc=}"
    )

    if isinstance(value1, int) and isinstance(value2, int):
        chosen = value1 + int((value2 - value1 + 1) * rand)
    else:
        chosen = value1 + (value2 - value1) * rand

    chosen: Value = numsimp(chosen)

    self.result_cache["Ret":cache_name] = chosen

    if cf_fspec or (otype != "nul"):
        try:
            ret: str | Value = numfmt(
                fusr_to_nfmt_fmt(otype),
                cf_fspec,
                cf_fill,
                cf_align,
                cf_sign,
                cf_perc,
                ftype,
                chosen,
            )
        except UnicodeError:
            return self.breakout(
                mch, "[E42.1码点无效]", f"{{d}} - 随机结果「{chosen}」不是一个有效的Unicode码点。对于u模式，上下界不应超出0~1114111。(E42.1)"
            )
        except ValueError:
            return self.breakout(
                mch,
                "[E33.2格式无效]",
                f"{{d}} - 输入/推定的格式 {cf_fspec or "NUL"} -> {otype} 不可用于格式化「{chosen}」（{type(chosen).__name__}）。(E33.2)",
            )
    else:
        ret = chosen

    logger.info(f"Range → {ret}")

    return ret


# region ImmediateNumbers
@translator("\\#(?P<val>.+?)([:;](?P<fmt>(c|cn|CN|u|U|unicode|n|norm|normal|ro|RO|x|X|d|f)))?")
async def ImmediateNumbers(self: Tianzi, mch: Match) -> SupportsStr:
    """立即数 「ImmediateNumbers」
    语法：#{数值}"""
    logger.info(f"ImmediateNumbers ← {mch.groupdict()}")

    _fmt = await self.stegroup(mch, "fmt")
    fmt: NSLVL | None = {
        "c": NSLVL.C,
        "cn": NSLVL.C,
        "CN": NSLVL.C,
        "u": NSLVL.U,
        "U": NSLVL.U,
        "unicode": NSLVL.U,
        "n": NSLVL.N,
        "norm": NSLVL.N,
        "normal": NSLVL.N,
        "ro": NSLVL.R,
        "RO": NSLVL.R,
        "x": NSLVL.X,
        "hex": NSLVL.X,
        "X": NSLVL.XU,
        "HEX": NSLVL.XU,
        "d": NSLVL.N,
        "f": NSLVL.N,
        None: None,
        "": None,
    }[_fmt]

    val = await self.tegroup(mch, "val")

    if (fmt == "n") and isinstance(val, numbers.Number):
        ret = val
    else:
        try:
            ret = numify(str(val), lvl=fmt)[2]
        except ValueError:
            return self.breakout(mch, "[E36.2数值无效]", f"{{d}} - {_fmt or "默认/语法糖"}模式下无效的数值。(E36.2)")

    logger.info(f"ImmediateNumbers → {ret}")
    return ret


# region Format
@translator(f"""
    (?P<data>
        [^{RSYM_MODIFY}\\s\\?]+?
        (?<!({RCG_ELLIPSIS}))
    )
    (:
        (?P<fspec>(?!(cn|CN|u|U|unicode|ro|RO))
            (
                (?P<fill>[^{{}}<>;]?)
                (?P<align>[<>=^])
            )?
            (?P<sign>[-+ ]?)
            \\#?
            0?
            [0-9]*
            [_,]?
            (\\.(?P<perc>[0-9]*))?
            (?P<ftype>[bcdeEfFgGnosxX%]?)
        )?
        (
            [{RCS_SEGSEP}]?
            (?P<fusr>(cn|CN|u|U|unicode|ro|RO))
        )?
    )
    (\\s?[{RSYM_CACHE}]
        (?P<cname>.+?)
    )?
""")
async def Format(self: Tianzi, mch: Match) -> SupportsStr:
    """格式化 「Format」
    语法：{数据}[:[{Python式格式};]{转换格式}][>{缓存名}]"""

    logger.info(f"Format ← {mch.groupdict()}")

    cache_name: str = await self.stegroup(mch, "cname")

    if bo := self.check_cache_name(cache_name):
        return bo(mch)

    data: str = await self.stegroup(mch, "data")
    if not data:
        return ""
    cf_fspec: str = self.egroup(mch, "fspec") or ""
    cf_fill: str = self.egroup(mch, "fill") or ""
    cf_align: str = self.egroup(mch, "align") or ""
    cf_sign: str = self.egroup(mch, "sign") or ""
    cf_perc: int | None = int(eperc) if (eperc := self.egroup(mch, "perc")) else None
    c_ftype: str = self.egroup(mch, "ftype")
    c_otype: str = self.egroup(mch, "fusr") or "nul"

    try:
        v_ftype, v_otype, value, _ = numify(data, True)
    except TypeError, ValueError:
        return self.breakout(mch, "[E36.3解析不能]", f"{{d}} - 输入的值「{data}」无法被解析为数值。(E36.3)")

    value = numsimp(value)

    ftype = c_ftype or v_ftype or "s"
    otype = c_otype or v_otype or "nul"

    try:
        ret: str = numfmt(
            fusr_to_nfmt_fmt(otype),
            cf_fspec,
            cf_fill,
            cf_align,
            cf_sign,
            cf_perc,
            ftype,
            value,
        )
    except UnicodeError:
        return self.breakout(
            mch, "[E42.2码点无效]", f"{{d}} - 输入值「{value}」不是一个有效的Unicode码点。对于u模式，码点数值不应超出0~1114111。(E42.2)"
        )
    except ValueError:
        return self.breakout(
            mch,
            "[E33.2格式无效]",
            f"{{d}} - 输入/推定的格式 {cf_fspec or "NUL"} -> {otype} 不可用于格式化「{value}」（{type(value).__name__}）。(E33.2)",
        )

    self.result_cache["Ret":cache_name] = ret
    logger.info(f"Format → {ret}")

    return ret


# region Repeat
@translator(
    f"(?P<main>[^*]+?)(?P<ast>\\*\\*|\\*)(?P<num>[^{RSYM_TAIL}]+?)(\\s?{RSYM_CACHE}(?P<loopvar>[^{RSYM_TAIL}]+?))?(\\s?{RSYM_MODIFY}(?P<offset>[^{RSYM_TAIL}]+?))?(?P<trim>\\.\\.(\\.|\\?|\\!))?"
)
async def Repeat(self: Tianzi, mch: Match) -> SupportsStr:
    """重复 「Repeat」\
    语法：{字符串} *[*]{次数}"""
    lazy = mch.group("ast") == "**"
    loopvar: str = self.egroup(mch, "loopvar")
    trim: str = self.group(mch, "trim")
    trim = trim and trim[2:]
    try:
        offset: int = int(cast(str, ((await self.tegroup(mch, "offset")) or 0)))
    except ValueError:
        return self.breakout(mch, "[E36.5解析不能]", f"{{d}} - 偏移量「{self.egroup(mch, 'offset')}」无法被解析为整数。(E36.5)")

    _head = self.egroup(mch, "main")

    logger.info(f"Repeat ←  {lazy=} {loopvar=}")

    def __sepsep_punct(head: str) -> tuple[str, str]:
        _mch = regex.fullmatch(f"(?P<main>[\\s\\S]+?)(?P<sep>[{RCS_SEP}]+)?", head)
        if not _mch:
            raise PosteriorReject
        logger.info(f"Repeat SSP ← {_mch.groupdict()}")
        return (_mch.group("main") or ""), (_mch.group("sep") or "")

    def __sepsep_tail(head: str) -> tuple[str, str]:
        _end = head.rfind(SYM_TAIL[-1])
        logger.info(f"Repeat SST ← {_end=}")
        return (head[: _end + 1], _head[_end + 1 :]) if _end != -1 else (_head, "")

    match trim:
        case "!":
            main, sep = __sepsep_punct(_head)
        case ".":  # ……...，表示强制不去尾随
            main, sep = _head, ""
        case "?":  # ……..?表示仅自动推断
            main, sep = __sepsep_tail(_head)
        case _:  # 全自动推断
            main, sep = __sepsep_punct(_head)
            if not sep:
                main, sep = __sepsep_tail(_head)

    try:
        num: int = int(cast(str, (await self.tegroup(mch, "num"))) or 1)
    except ValueError:
        return self.breakout(mch, "[E36.4解析不能]", f"{{d}} - 次数「{self.egroup(mch, 'num')}」无法被解析为整数。(E36.4)")

    if num > 4096:
        return self.breakout(mch, "[E22.1次数无效]", f"{{d}} - 次数「{num}」超出范围。最大次数为4096。(E22.2)")
    if len(main) * num > 131072:
        return self.breakout(
            mch,
            "[E22.2次数无效]",
            f"{{d}} -次数「{num}」超出范围。在该输入长度（{len(main)}字符）下，最多重复次数为{131072//len(main)}次。(E22.2)",
        )

    if lazy:
        ret_lst = []
        for lv in range(offset, num + offset):
            self.result_cache["Ret":loopvar] = lv
            ret_lst.append(str(await self.translate(main)))
    else:
        self.result_cache["Ret":loopvar] = offset
        ret_lst = repeat(str(await self.translate(main)), num)
        self.result_cache["Ret":loopvar] = offset + num - 1
    ret = sep.join(ret_lst)

    logger.info(f"Repeat → {ret}")
    return ret


# region Choice
@translator(f"""
    (?P<main>[^>=]+?(?P<sep>[{RCS_SPLITSEP}])[^>=]+(?:(?P=sep)[^>=]+)*)
    (
        (\\s?{RSYM_MODIFY} (?P<rand>({"|".join(rsgs.names)})) )?
        (\\s?{RSYM_CACHE} (?P<cname>[^{RSYM_LENGTH}{RSYM_TAIL}]+?) )?
        (\\s?{RSYM_LENGTH} (?P<length>.+?) )?
    ){{3}}
""")
async def Choice(self: Tianzi, mch: Match) -> SupportsStr:
    """选择 「Choice」 语法：{选项1} {选项2} {选项3}...[>{缓存名}][@{分布}][={选择数}]"""
    logger.info(f"Choice ← {mch.groupdict()}")
    cache_name: str = await self.stegroup(mch, "cname")
    if bo := self.check_cache_name(cache_name):
        return bo(mch)
    length: int = max(1, int(cast(str, await self.tegroup(mch, "length")) or 1))
    rand_type: str = await self.stegroup(mch, "rand")

    sep: str = self.group(mch, "sep") or ""
    main: str = self.group(mch, "main") or ""
    splitted = [self.epacse(seg) for seg in main.split(sep) if seg]
    logger.info(f"Choice ↔ {splitted}")

    if len(splitted) <= 1:
        raise PosteriorReject
    length = min(length, len(splitted))
    _cache_name = f"{cache_name}${length}"

    weights = None
    if cache_name:
        weights: list[float] | None = self.calc_cache.get("Choice", _cache_name)
        if weights is None and length == 1:
            _rand: float | None = self.calc_cache.get("Range", cache_name)
            if _rand is not None:
                weights = [0.0] * len(splitted)
                weights[int(_rand * len(splitted))] = 1.0
    if weights is None:
        if rand_type:
            weights = list(rsgs[rand_type](len(splitted)))
        else:
            weights = [1 / len(splitted)] * len(splitted)

    options: list[str] = []
    opt_weights: list[float] = []
    for item in splitted:
        _parts = item.split(SYM_MODIFY, 1)
        if len(_parts) > 1:
            try:
                opt_weights.append(float(_parts[1]))
            except ValueError:
                raise PosteriorReject
        else:
            opt_weights.append(1.0)
        options.append(_parts[0])
    weights = [w * ow for w, ow in zip(weights, opt_weights)]
    swght = sum(weights)
    weights = [w / swght for w in weights]

    if cache_name:
        self.calc_cache["Choice":_cache_name] = weights

    chosens: list[str] = list(nrandom.choice(options, length, False, weights))
    chosens = [str(await self.translate(opt)) for opt in chosens]
    ret = sep.join(chosens)
    self.result_cache["Ret":cache_name] = ret
    logger.info(f"Choice → {ret}")
    return ret


# region Hitokoto
@translator(f"""
    (?P<typ>(动画|漫画|游戏|文学|原创|网络|其他|影视|诗词|网易云|哲学|抖机灵)?)
    一言
    (?P<req>(出处|作者)?)
    (\\s?[{RSYM_CACHE}]
        (?P<cname>.+?)
    )?
""")
async def Hitokoto(self: Tianzi, mch: Match) -> SupportsStr:
    """一言 「Hitokoto」
    语法：[类型]一言[出处|作者|/]"""
    logger.info(f"Thitokoto ← {mch.groupdict()}")
    typ = await self.stegroup(mch, "typ") or "动画"
    req = await self.stegroup(mch, "req")
    cache_name = await self.stegroup(mch, "cname")

    if bo := self.check_cache_name(cache_name):
        return bo(mch)

    typ_id = {
        "动画": "a",
        "漫画": "b",
        "游戏": "c",
        "文学": "d",
        "原创": "e",
        "网络": "f",
        "其他": "g",
        "影视": "h",
        "诗词": "i",
        "网易云": "j",
        "哲学": "k",
        "抖机灵": "l",
    }[typ]

    _cname = f"{cache_name}${typ_id}"

    hitokoto = self.calc_cache.get("Hitokoto", _cname) if req else None
    if not hitokoto:
        h_file = Path(f"./modules/tianzi/lexicons/Hitokoto/{typ_id}.json")
        h_items = orjson.loads(await h_file.read_text(encoding="utf8"))
        hitokoto = random.choice(h_items)

    self.calc_cache["Hitokoto":_cname] = hitokoto

    match req:
        case "出处":
            ret = hitokoto["from"] or "……"
        case "作者":
            ret = hitokoto["from_who"] or "佚名"
        case _:
            ret = hitokoto["hitokoto"]

    self.result_cache["Ret":cache_name] = ret
    logger.info(f"Hitokoto → {ret}")
    return ret


# region Lex
@translator(f"""
    (?P<lex>({"|".join(lexloaders.LexLoader.loaded.keys())}))
    \\s?
    (
        (:(?P<pinyin>.+?))?
        ({RSYM_LENGTH}(?P<length>.+?))?
        ({RSYM_CACHE}(?P<cname>[^{RSYM_LENGTH}{RSYM_TAIL}]+?))?
    ){{3}}
    (?P<nocache>(,(nc|NC|nocache|rstcache|clearcache|resetcache))?)
    """)
async def Lex(self: Tianzi, mch: Match) -> SupportsStr:
    """词库 「Lex」
    语法：{词库名}[={长度}][>{缓存名}]"""
    logger.info(f"Lex ← {mch.groupdict()}")

    nocache: bool = bool(mch.group("nocache"))
    if nocache:
        lexloaders.BatchedFunc.reset_all_pools()

    lex_name: str = await self.stegroup(mch, "lex")
    _length: str = await self.stegroup(mch, "length")
    length: int | None = int(cast(str, _length)) if _length else None
    cache_name: str = await self.stegroup(mch, "cname") or ""
    pinyin: str | None = await self.stegroup(mch, "pinyin") or None

    if bo := self.check_cache_name(cache_name):
        return bo(mch)
    try:
        ret = await lexloaders.LexLoader.loaded[lex_name][length:pinyin]
    except lexloaders.UnsupportedOperation as e:
        return self.breakout(mch, "[E01填词失败]", f"{{d}} - 意外的填词失败：{repr(e)} (E01)")
    except lexloaders.EmptyResponse, lexloaders.PoolDrained:
        return self.breakout(mch, "[E62填词失败]", "{d} - 没有符合条件的词。(E62)")

    self.result_cache["Ret" : self.egroup(mch, "cname")] = ret
    logger.info(f"Lex → {repr(ret)}")
    return ret


# region Assign
@translator("(?P<main>[^>]+?)>(?P<name>[^>]+)(?P<output>>?)")
async def Assign(self: Tianzi, mch: Match) -> SupportsStr:
    """赋值 「Assign」
    语法：{值}>{缓存名}[>]"""
    logger.info(f"Assign ← {mch.groupdict()}")
    val = await self.tegroup(mch, "main")
    cache_name = await self.stegroup(mch, "name")

    if bo := self.check_cache_name(cache_name):
        return bo(mch)

    self.result_cache["Ret":cache_name] = val
    return val if self.group(mch, "output") else ""
