"""A small, single-user notebook. Only named sessions touch disk."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile


class SessionError(Exception):
    pass


def is_module(text: str) -> bool:
    """Recognize standalone module answers, not prose containing an example."""
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.DOTALL)
    body = re.sub(r"^\s*`[^\n]*", "", body, flags=re.MULTILINE).strip()
    return bool(re.fullmatch(r"module\s+.+?\bendmodule", body, re.DOTALL))


@dataclass
class Session:
    name: str = ""
    history: list = field(default_factory=list)
    versions: list[str] = field(default_factory=list)
    current: int = 0
    runs: list[list[dict] | None] = field(default_factory=list)

    def __post_init__(self):
        # Older sessions saved only the question and answer.
        if not isinstance(self.runs, list) or len(self.runs) != len(self.history):
            self.runs = [None] * len(self.history)

    @property
    def path(self) -> Path:
        if not re.fullmatch(r"[\w-]{1,48}", self.name):
            raise SessionError(
                "会话名仅支持 1 至 48 个汉字、字母、数字、下划线或短横线。"
            )
        return Path("data/sessions") / f"{self.name}.json"

    @classmethod
    def load(cls, name: str = ""):
        session = cls(name)
        if not name:
            return session
        try:
            data = json.loads(session.path.read_text(encoding="utf-8"))
            history, versions, current = (
                data["history"],
                data["versions"],
                data["current"],
            )
            if not (
                isinstance(history, list)
                and len(history) <= 6
                and all(
                    isinstance(pair, list)
                    and len(pair) == 2
                    and all(isinstance(x, str) for x in pair)
                    for pair in history
                )
                and isinstance(versions, list)
                and all(isinstance(v, str) for v in versions)
                and type(current) is int
                and 0 <= current <= len(versions)
            ):
                raise ValueError
            return cls(name, history, versions, current, data.get("runs", []))
        except FileNotFoundError:
            return session
        except (KeyError, ValueError, OSError, TypeError) as exc:
            raise SessionError("无法读取会话，请检查本地文件或使用其他名称。") from exc

    @property
    def code(self) -> str:
        return self.versions[self.current - 1] if self.current else ""

    def _update(self, history, versions, current, runs):
        if self.name:
            path = self.path
            tmp = None
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(
                    "w", dir=path.parent, encoding="utf-8", delete=False
                ) as f:
                    tmp = Path(f.name)
                    json.dump(
                        {
                            "history": history,
                            "versions": versions,
                            "current": current,
                            "runs": runs,
                        },
                        f,
                        ensure_ascii=False,
                    )
                tmp.replace(path)
            except OSError as exc:
                raise SessionError(
                    "会话保存失败，原记录未更新，请检查写入权限和磁盘空间。"
                ) from exc
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)
        self.history, self.versions, self.current = history, versions, current
        self.runs = runs

    def remember(self, request: str, answer: str, steps: list[dict] | None = None):
        versions, current = self.versions, self.current
        if is_module(answer) and answer != self.code:
            versions = [*versions, answer]
            current = len(versions)
        self._update(
            [*self.history[-5:], [request, answer]],
            versions,
            current,
            [*self.runs[-5:], steps],
        )

    def use(self, number: int):
        if not 1 <= number <= len(self.versions):
            raise SessionError("未找到这个代码版本。")
        if number != self.current:
            # Drop stale instructions from the other branch, retain every snapshot.
            self._update([], self.versions, number, [])

    def clear(self):
        self._update([], [], 0, [])
