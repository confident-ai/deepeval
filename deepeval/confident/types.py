from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel
from typing import Any, ClassVar, Dict, FrozenSet, Optional

from deepeval.utils import make_model_config


class ApiModel(BaseModel):
    """A V2 API payload: snake_case in Python, camelCase on the wire."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class _Unset:
    def __deepcopy__(self, memo: Dict[int, Any]) -> "_Unset":
        # Request builders check for omitted fields by identity.
        return self

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET: Any = _Unset()


class _Null:
    def __repr__(self) -> str:
        return "NULL"


NULL: Any = _Null()


def clearable(value: Any) -> Any:
    return NULL if value is None else value


class ApiConfig:
    """A settings dataclass that stands for a group of flat API fields, named
    in `_api_names` as {config field: API field}, so it can be sent in a
    request body and rebuilt from a response."""

    _api_names: ClassVar[Dict[str, str]] = {}
    _clearable: ClassVar[FrozenSet[str]] = frozenset()

    def to_api_fields(self) -> Dict[str, Any]:
        return {
            api_name: (
                clearable(getattr(self, field))
                if field in self._clearable
                else getattr(self, field)
            )
            for field, api_name in self._api_names.items()
        }

    @classmethod
    def from_api_fields(cls, data: Dict[str, Any]) -> "ApiConfig":
        return cls(
            **{
                field: data.get(to_camel(api_name), UNSET)
                for field, api_name in cls._api_names.items()
            }
        )


class UserReference(ApiModel):
    id: str
    email: str
    name: Optional[str] = None
    image: Optional[str] = None


class ApiResponse(BaseModel):
    model_config = make_model_config(extra="ignore")

    success: bool
    data: Optional[Any] = None
    error: Optional[str] = None
    deprecated: Optional[bool] = None
    link: Optional[str] = None


class ConfidentApiError(Exception):
    """Custom exception that preserves API response metadata"""

    def __init__(self, message: str, link: Optional[str] = None):
        super().__init__(message)
        self.link = link
