import logging
import time
import json
import os

from enum import Enum
from typing import Any, Callable, Optional, List, Dict, Tuple, Type, Literal
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.console import Console
from pydantic import BaseModel, ValidationError
import asyncio
import threading

from deepeval.utils import make_model_config, is_read_only_env, print_success

from deepeval.prompt.api import (
    PromptHttpResponse,
    PromptMessage,
    PromptType,
    PromptInterpolationType,
    PromptPushRequest,
    PromptVersionsHttpResponse,
    PromptMessageList,
    PromptCommitsHttpResponse,
    PromptCreateVersion,
    ModelSettings,
    OutputSchema,
    OutputType,
    Tool,
    PromptCommit,
    PromptBranch,
    PromptBranchesHttpResponse,
    PromptCreateBranchRequest,
    PromptUpdateBranchRequest,
    PromptSummary,
    PromptAction,
    PromptActionTrigger,
    PromptCommitTestRunList,
    PromptDetail,
    PromptLabel,
    PromptPullRequest,
    PromptPullRequestList,
    PromptTestRunSource,
    PullRequestStatus,
)
from deepeval.prompt.utils import (
    interpolate_text,
    construct_base_model,
    construct_output_schema,
    output_schema_to_push_schema,
    tool_to_push_input,
)
from deepeval.confident.api import (
    Api,
    ConfidentApiError,
    Endpoints,
    HttpMethods,
    query_params,
    request_body,
    resolve_id_by_alias,
    resolve_id_by_name,
)
from deepeval.confident.types import NULL, UNSET, clearable
from deepeval.test_case.llm_test_case import serialize_images_mapping
from deepeval.constants import HIDDEN_DIR

logger = logging.getLogger(__name__)

portalocker = None
if not is_read_only_env():
    try:
        import portalocker
    except Exception as e:
        logger.warning("failed to import portalocker: %s", e)
else:
    logger.warning("READ_ONLY filesystem: skipping disk cache for prompts.")

CACHE_FILE_NAME = f"{HIDDEN_DIR}/.deepeval-prompt-cache.json"
VERSION_CACHE_KEY = "version"
HASH_CACHE_KEY = "hash"
BRANCH_CACHE_KEY = "branch"
LABEL_CACHE_KEY = "label"


def _is_value(value: Any) -> bool:
    return value is not None and value is not UNSET and value is not NULL


def _polling_cache_key(
    version: Optional[str],
    label: Optional[str],
    hash: Optional[str],
    branch: Optional[str],
) -> Tuple[str, str]:
    """The cache key and value a polling task is registered and run under."""
    if label:
        return LABEL_CACHE_KEY, label
    if version:
        return VERSION_CACHE_KEY, version
    if branch:
        return BRANCH_CACHE_KEY, branch
    return HASH_CACHE_KEY, hash or "latest"


# Global background event loop for polling
_polling_loop: Optional[asyncio.AbstractEventLoop] = None
_polling_thread: Optional[threading.Thread] = None
_polling_loop_lock = threading.Lock()


def _get_or_create_polling_loop() -> asyncio.AbstractEventLoop:
    """Get or create a background event loop for polling that runs in a daemon thread."""
    global _polling_loop, _polling_thread

    with _polling_loop_lock:
        if _polling_loop is None or not _polling_loop.is_running():

            def run_loop():
                global _polling_loop
                _polling_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(_polling_loop)
                _polling_loop.run_forever()

            _polling_thread = threading.Thread(target=run_loop, daemon=True)
            _polling_thread.start()

            # Wait for loop to be ready
            while _polling_loop is None:
                time.sleep(0.01)

        return _polling_loop


class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        elif isinstance(obj, BaseModel):
            return obj.model_dump(by_alias=True, exclude_none=True)
        return json.JSONEncoder.default(self, obj)


class CachedPrompt(BaseModel):
    model_config = make_model_config(use_enum_values=True)

    alias: str
    hash: str
    version: Optional[str]
    label: Optional[str] = None
    branch: Optional[str] = None
    template: Optional[str]
    messages_template: Optional[List[PromptMessage]]
    prompt_id: str
    type: PromptType
    interpolation_type: PromptInterpolationType
    model_settings: Optional[ModelSettings]
    output_type: Optional[OutputType]
    output_schema: Optional[OutputSchema]
    tools: Optional[List[Tool]] = None


def _update_cache_file(mutate: Callable[[Dict], None]) -> None:
    try:
        # Ensure directory exists
        os.makedirs(HIDDEN_DIR, exist_ok=True)
        # Use r+ mode if file exists, w mode if it doesn't
        mode = "r+" if os.path.exists(CACHE_FILE_NAME) else "w"

        with portalocker.Lock(
            CACHE_FILE_NAME,
            mode=mode,
            flags=portalocker.LOCK_EX,
        ) as f:
            # Read existing cache data if file exists and has content
            cache_data = {}
            if mode == "r+":
                try:
                    f.seek(0)
                    content = f.read()
                    if content:
                        cache_data = json.loads(content)
                except (json.JSONDecodeError, Exception):
                    cache_data = {}

            mutate(cache_data)

            # Write back to cache file
            f.seek(0)
            f.truncate()
            json.dump(cache_data, f, cls=CustomEncoder)
            f.flush()
            os.fsync(f.fileno())
    except portalocker.exceptions.LockException:
        # If we can't acquire the lock, silently skip caching
        pass
    except Exception:
        # If any other error occurs during caching, silently skip
        pass


class Prompt:

    def __init__(
        self,
        alias: Optional[str] = None,
        text_template: Optional[str] = None,
        messages_template: Optional[List[PromptMessage]] = None,
        model_settings: Optional[ModelSettings] = None,
        output_type: Optional[OutputType] = None,
        output_schema: Optional[Type[BaseModel]] = None,
        interpolation_type: Optional[PromptInterpolationType] = None,
        confident_api_key: Optional[str] = None,
        branch: Optional[str] = None,
    ):
        if text_template and messages_template:
            raise TypeError(
                "Unable to create Prompt where 'text_template' and 'messages_template' are both provided. Please provide only one to continue."
            )
        self.alias = alias
        self.text_template = text_template
        self.messages_template = messages_template
        self.model_settings: Optional[ModelSettings] = model_settings
        self.output_type: Optional[OutputType] = output_type
        self.output_schema: Optional[Type[BaseModel]] = output_schema
        self.label: Optional[str] = None
        self.interpolation_type: PromptInterpolationType = (
            interpolation_type or PromptInterpolationType.FSTRING
        )
        self.confident_api_key = confident_api_key
        self.tools: Optional[List[Tool]] = None
        self.branch = branch

        self._version = None
        self._hash = None
        # A push returns the prompt's id; a pull, the cache and polling only
        # return the id of the commit pulled, so the two are kept apart.
        self._prompt_id: Optional[str] = None
        self._commit_id: Optional[str] = None
        self._polling_tasks: Dict[str, Dict[str, asyncio.Task]] = {}
        self._refresh_map: Dict[str, Dict[str, int]] = {}
        self._lock = (
            threading.Lock()
        )  # Protect instance attributes from race conditions

        self.type: Optional[PromptType] = None
        if text_template:
            self.type = PromptType.TEXT
        elif messages_template:
            self.type = PromptType.LIST

    def __del__(self):
        """Cleanup polling tasks when instance is destroyed"""
        try:
            self._stop_polling()
        except Exception:
            # Suppress exceptions during cleanup to avoid issues in interpreter shutdown
            pass

    @property
    def hash(self):
        if self._hash is not None and self._hash != "latest":
            return self._hash
        commits = self._get_commits()
        if len(commits) == 0:
            return "latest"
        else:
            return commits[0].hash

    @property
    def version(self):
        if self._version is not None and self._version != "latest":
            return self._version
        else:
            return None

    @hash.setter
    def hash(self, value):
        self._hash = value

    @version.setter
    def version(self, value):
        self._version = value

    @property
    def _is_synced(self) -> bool:
        return self._prompt_id is not None or self._commit_id is not None

    def load(self, file_path: str, messages_key: Optional[str] = None):
        _, ext = os.path.splitext(file_path)
        if ext != ".json" and ext != ".txt":
            raise ValueError("Only .json and .txt files are supported")

        file_name = os.path.basename(file_path).split(".")[0]
        self.alias = file_name
        with open(file_path, "r") as f:
            content = f.read()
        try:
            data = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            self.text_template = content
            self.type = PromptType.TEXT
            self.messages_template = None
            return content

        text_template = None
        messages_template = None
        try:
            if isinstance(data, list):
                messages_template = PromptMessageList.validate_python(data)
            elif isinstance(data, dict):
                if messages_key is None:
                    raise ValueError(
                        "messages `key` must be provided if file is a dictionary"
                    )
                messages = data[messages_key]
                messages_template = PromptMessageList.validate_python(messages)
            else:
                text_template = content
        except ValidationError:
            text_template = content

        self.text_template = text_template
        self.messages_template = messages_template
        self.type = (
            PromptType.LIST
            if messages_template is not None
            else PromptType.TEXT
        )
        return text_template or messages_template

    def interpolate(self, **kwargs):
        with self._lock:
            prompt_type = self.type
            text_template = self.text_template
            messages_template = self.messages_template
            interpolation_type = self.interpolation_type

        if prompt_type == PromptType.TEXT:
            if text_template is None:
                raise TypeError(
                    "Unable to interpolate empty prompt template. Please pull a prompt from Confident AI or set template manually to continue."
                )

            return interpolate_text(interpolation_type, text_template, **kwargs)

        elif prompt_type == PromptType.LIST:
            if messages_template is None:
                raise TypeError(
                    "Unable to interpolate empty prompt template messages. Please pull a prompt from Confident AI or set template manually to continue."
                )

            interpolated_messages = []
            for message in messages_template:
                interpolated_message = {
                    "role": message.role,
                    "content": interpolate_text(
                        interpolation_type, message.content, **kwargs
                    ),
                }
                if message.tool_calls:
                    interpolated_message["tool_calls"] = [
                        tool_call.model_dump()
                        for tool_call in message.tool_calls
                    ]
                if message.tool_call_id:
                    interpolated_message["tool_call_id"] = message.tool_call_id
                interpolated_messages.append(interpolated_message)
            return interpolated_messages
        else:
            raise ValueError(f"Unsupported prompt type: {self.type}")

    ############################################
    ### Utils
    ############################################

    def _get_versions(self) -> List:
        if self.alias is None:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.PROMPTS_VERSIONS_ENDPOINT,
            url_params={"alias": self.alias},
        )
        versions = PromptVersionsHttpResponse(**data)
        return versions.text_versions or versions.messages_versions or []

    def _get_commits(self, branch: Optional[str] = None) -> List[PromptCommit]:
        if self.alias is None:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.PROMPTS_COMMITS_ENDPOINT,
            url_params={"alias": self.alias},
            params={"branch": branch} if branch else None,
        )
        commits = PromptCommitsHttpResponse(**data)
        return commits.commits or []

    def _read_from_cache(
        self,
        alias: str,
        hash: Optional[str] = None,
        version: Optional[str] = None,
        label: Optional[str] = None,
        branch: Optional[str] = None,
    ) -> Optional[CachedPrompt]:
        if portalocker is None or not os.path.exists(CACHE_FILE_NAME):
            return None

        try:
            # Use shared lock for reading to allow concurrent reads
            with portalocker.Lock(
                CACHE_FILE_NAME,
                mode="r",
                flags=portalocker.LOCK_SH | portalocker.LOCK_NB,
            ) as f:
                cache_data = json.load(f)

            if alias in cache_data:
                if hash:
                    if (
                        HASH_CACHE_KEY in cache_data[alias]
                        and hash in cache_data[alias][HASH_CACHE_KEY]
                    ):
                        return CachedPrompt(
                            **cache_data[alias][HASH_CACHE_KEY][hash]
                        )
                elif version:
                    if (
                        VERSION_CACHE_KEY in cache_data[alias]
                        and version in cache_data[alias][VERSION_CACHE_KEY]
                    ):
                        return CachedPrompt(
                            **cache_data[alias][VERSION_CACHE_KEY][version]
                        )
                elif label:
                    if (
                        LABEL_CACHE_KEY in cache_data[alias]
                        and label in cache_data[alias][LABEL_CACHE_KEY]
                    ):
                        return CachedPrompt(
                            **cache_data[alias][LABEL_CACHE_KEY][label]
                        )
                elif branch:
                    if (
                        HASH_CACHE_KEY in cache_data[alias]
                        and branch in cache_data[alias][BRANCH_CACHE_KEY]
                    ):
                        return CachedPrompt(
                            **cache_data[alias][BRANCH_CACHE_KEY][branch]
                        )
            return None
        except (portalocker.exceptions.LockException, Exception):
            # If cache is locked, corrupted or unreadable, return None and let it fetch from API
            return None

    def _write_to_cache(
        self,
        cache_key: Literal[
            VERSION_CACHE_KEY, LABEL_CACHE_KEY, HASH_CACHE_KEY, BRANCH_CACHE_KEY
        ],
        hash: str,
        version: Optional[str] = None,
        label: Optional[str] = None,
        branch: Optional[str] = None,
        text_template: Optional[str] = None,
        messages_template: Optional[List[PromptMessage]] = None,
        prompt_id: Optional[str] = None,
        type: Optional[PromptType] = None,
        interpolation_type: Optional[PromptInterpolationType] = None,
        model_settings: Optional[ModelSettings] = None,
        output_type: Optional[OutputType] = None,
        output_schema: Optional[OutputSchema] = None,
        tools: Optional[List[Tool]] = None,
    ):
        if portalocker is None or not self.alias:
            return

        alias = self.alias

        def add_entry(cache_data: Dict) -> None:
            # Ensure the cache structure is initialized properly
            if alias not in cache_data:
                cache_data[alias] = {}

            if cache_key not in cache_data[alias]:
                cache_data[alias][cache_key] = {}

            # Cache the prompt
            cached_entry = {
                "alias": alias,
                "hash": hash,
                "version": version,
                "label": label,
                "branch": branch,
                "template": text_template,
                "messages_template": messages_template,
                "prompt_id": prompt_id,
                "type": type,
                "interpolation_type": interpolation_type,
                "model_settings": model_settings,
                "output_type": output_type,
                "output_schema": output_schema,
                "tools": tools,
            }

            if cache_key == HASH_CACHE_KEY:
                cache_data[alias][cache_key][hash] = cached_entry
            elif cache_key == VERSION_CACHE_KEY:
                cache_data[alias][cache_key][version] = cached_entry
            elif cache_key == BRANCH_CACHE_KEY:
                cache_data[alias][cache_key][branch] = cached_entry
            else:
                cache_data[alias][cache_key][label] = cached_entry

        _update_cache_file(add_entry)

    def _remove_from_cache(
        self, alias: str, label: Optional[str] = None
    ) -> None:
        if portalocker is None or not os.path.exists(CACHE_FILE_NAME):
            return
        if label is None:
            _update_cache_file(lambda cache_data: cache_data.pop(alias, None))
            return
        _update_cache_file(
            lambda cache_data: cache_data.get(alias, {})
            .get(LABEL_CACHE_KEY, {})
            .pop(label, None)
        )

    def _load_from_cache_with_progress(
        self,
        progress: Progress,
        task_id: int,
        start_time: float,
        version: Optional[str] = None,
        label: Optional[str] = None,
        hash: Optional[str] = None,
        branch: Optional[str] = None,
    ):
        """
        Load prompt from cache and update progress bar.
        Raises if unable to load from cache.
        """
        cached_prompt = self._read_from_cache(
            self.alias, version=version, label=label, hash=hash, branch=branch
        )
        if not cached_prompt:
            raise ValueError("Unable to fetch prompt and load from cache")

        with self._lock:
            self._version = cached_prompt.version
            self._hash = hash
            self.label = cached_prompt.label
            self.branch = cached_prompt.branch
            self.text_template = cached_prompt.template
            self.messages_template = cached_prompt.messages_template
            self._commit_id = cached_prompt.prompt_id
            self.type = (
                PromptType(cached_prompt.type) if cached_prompt.type else None
            )
            self.interpolation_type = (
                PromptInterpolationType(cached_prompt.interpolation_type)
                if cached_prompt.interpolation_type
                else None
            )
            self.model_settings = cached_prompt.model_settings
            self.output_type = (
                OutputType(cached_prompt.output_type)
                if cached_prompt.output_type
                else None
            )
            self.output_schema = construct_base_model(
                cached_prompt.output_schema
            )
            self.tools = cached_prompt.tools

        end_time = time.perf_counter()
        time_taken = format(end_time - start_time, ".2f")
        progress.update(
            task_id,
            description=f"{progress.tasks[task_id].description}[rgb(25,227,160)]Loaded from cache! ({time_taken}s)",
        )

    ############################################
    ### Pull, Push, Update
    ############################################

    def pull(
        self,
        version: Optional[str] = None,
        label: Optional[str] = None,
        hash: Optional[str] = None,
        fallback_to_cache: bool = True,
        write_to_cache: bool = True,
        default_to_cache: bool = True,
        refresh: Optional[int] = 60,
        branch: Optional[str] = None,
    ):
        should_write_on_first_fetch = False
        if refresh:
            # Check if we need to bootstrap the cache
            cached_prompt = self._read_from_cache(
                self.alias,
                version=version,
                label=label,
                hash=hash,
                branch=branch,
            )
            if cached_prompt is None:
                # No cache exists, so we should write after fetching to bootstrap
                should_write_on_first_fetch = True
            write_to_cache = False  # Polling will handle subsequent writes

        if self.alias is None:
            raise TypeError(
                "Unable to pull prompt from Confident AI when no alias is provided."
            )

        # Manage background prompt polling
        if refresh:
            loop = _get_or_create_polling_loop()
            asyncio.run_coroutine_threadsafe(
                self.create_polling_task(version, label, hash, branch, refresh),
                loop,
            )

        if default_to_cache:
            try:
                cached_prompt = self._read_from_cache(
                    self.alias,
                    version=version,
                    label=label,
                    hash=hash,
                    branch=branch,
                )
                if cached_prompt:
                    with self._lock:
                        self._version = cached_prompt.version
                        self._hash = hash
                        self.label = cached_prompt.label
                        self.text_template = cached_prompt.template
                        self.messages_template = cached_prompt.messages_template
                        self._commit_id = cached_prompt.prompt_id
                        self.type = (
                            PromptType(cached_prompt.type)
                            if cached_prompt.type
                            else None
                        )
                        self.interpolation_type = (
                            PromptInterpolationType(
                                cached_prompt.interpolation_type
                            )
                            if cached_prompt.interpolation_type
                            else None
                        )
                        self.model_settings = cached_prompt.model_settings
                        self.output_type = (
                            OutputType(cached_prompt.output_type)
                            if cached_prompt.output_type
                            else None
                        )
                        self.output_schema = construct_base_model(
                            cached_prompt.output_schema
                        )
                        self.tools = cached_prompt.tools
                    return
            except Exception:
                pass

        api = Api(api_key=self.confident_api_key)
        with Progress(
            SpinnerColumn(style="rgb(106,0,255)"),
            BarColumn(bar_width=60),
            TextColumn("[progress.description]{task.description}"),
            transient=False,
        ) as progress:
            if label:
                HINT_TEXT = f"label={label}"
            elif version:
                HINT_TEXT = f"version={version}"
            else:
                branch_name = branch or self.branch
                HINT_TEXT = (
                    f"hash={hash or 'latest'}, branch={branch_name or 'main'}"
                )

            task_id = progress.add_task(
                f"Pulling [rgb(106,0,255)]'{self.alias}' ({HINT_TEXT})[/rgb(106,0,255)] from Confident AI...",
                total=100,
            )

            start_time = time.perf_counter()
            try:
                if label:
                    data, _ = api.send_request(
                        method=HttpMethods.GET,
                        endpoint=Endpoints.PROMPTS_LABEL_ENDPOINT,
                        url_params={
                            "alias": self.alias,
                            "label": label,
                        },
                    )
                elif version:
                    data, _ = api.send_request(
                        method=HttpMethods.GET,
                        endpoint=Endpoints.PROMPTS_VERSION_ID_ENDPOINT,
                        url_params={
                            "alias": self.alias,
                            "version": version,
                        },
                    )
                else:
                    data, _ = api.send_request(
                        method=HttpMethods.GET,
                        endpoint=Endpoints.PROMPTS_COMMIT_HASH_ENDPOINT,
                        url_params={
                            "alias": self.alias,
                            "hash": hash or "latest",
                        },
                        params={"branch": branch or self.branch},
                    )

                response = PromptHttpResponse(
                    id=data["id"],
                    hash=data["hash"],
                    version=data.get("version", None),
                    label=data.get("label", None),
                    text=data.get("text", None),
                    messages=data.get("messages", None),
                    type=data["type"],
                    interpolation_type=data["interpolationType"],
                    model_settings=data.get("modelSettings", None),
                    output_type=data.get("outputType", None),
                    output_schema=data.get("outputSchema", None),
                    tools=data.get("tools", None),
                )
            except Exception:
                if fallback_to_cache:
                    self._load_from_cache_with_progress(
                        progress,
                        task_id,
                        start_time,
                        version=version,
                        label=label,
                        hash=hash,
                        branch=branch,
                    )
                    return
                raise

            with self._lock:
                self._hash = response.hash
                self._version = response.version
                self.label = response.label
                self.text_template = response.text
                self.messages_template = response.messages
                self._commit_id = response.id
                self.type = response.type
                self.interpolation_type = response.interpolation_type
                self.model_settings = response.model_settings
                self.output_type = response.output_type
                self.output_schema = construct_base_model(
                    response.output_schema
                )
                self.tools = response.tools

            end_time = time.perf_counter()
            time_taken = format(end_time - start_time, ".2f")
            progress.update(
                task_id,
                description=f"{progress.tasks[task_id].description}[rgb(25,227,160)]Done! ({time_taken}s)",
            )
            # Write to cache if explicitly requested OR if we need to bootstrap cache for refresh mode
            if write_to_cache or should_write_on_first_fetch:
                if label:
                    cache_key = LABEL_CACHE_KEY
                elif version:
                    cache_key = VERSION_CACHE_KEY
                else:
                    cache_key = HASH_CACHE_KEY
                self._write_to_cache(
                    cache_key=cache_key,
                    version=response.version,
                    label=response.label,
                    hash=response.hash,
                    branch=branch,
                    text_template=response.text,
                    messages_template=response.messages,
                    prompt_id=response.id,
                    type=response.type,
                    interpolation_type=response.interpolation_type,
                    model_settings=response.model_settings,
                    output_type=response.output_type,
                    output_schema=response.output_schema,
                    tools=response.tools,
                )

    def create_version(
        self, hash: Optional[str] = None, _verbose: Optional[bool] = True
    ):
        if self.alias is None:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )

        body = PromptCreateVersion(hash=hash)
        try:
            body = body.model_dump(
                by_alias=True, exclude_none=True, mode="json"
            )
        except AttributeError:
            # Pydantic version below 2.0
            body = body.dict(by_alias=True, exclude_none=True)

        api = Api(api_key=self.confident_api_key)

        data, _ = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.PROMPTS_VERSIONS_ENDPOINT,
            url_params={"alias": self.alias},
            body=body,
        )

        version = data.get("version")
        hash = data.get("hash")
        if version and hash:
            self._version = version
            self._hash = hash
            if _verbose:
                console = Console()
                console.print(
                    f"✅ New Prompt version successfully created: {version}"
                )
        return version

    def push(
        self,
        text: Optional[str] = None,
        messages: Optional[List[PromptMessage]] = None,
        interpolation_type: Optional[
            PromptInterpolationType
        ] = PromptInterpolationType.FSTRING,
        model_settings: Optional[ModelSettings] = None,
        output_type: Optional[OutputType] = None,
        output_schema: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Tool]] = None,
        _verbose: Optional[bool] = True,
        branch: Optional[str] = None,
        commit_message: Optional[str] = None,
    ):
        if not self.alias or not self.alias.strip():
            raise ValueError(
                "Prompt alias is not set or is empty. Please set an alias to continue."
            )
        text_template = text or self.text_template
        messages_template = messages or self.messages_template
        if text_template is None and messages_template is None:
            raise ValueError("Either text or messages must be provided")
        if text_template is not None and messages_template is not None:
            raise ValueError("Only one of text or messages can be provided")

        push_output_schema = construct_output_schema(
            output_schema
        ) or construct_output_schema(self.output_schema)
        push_tools = tools if tools is not None else self.tools
        request = PromptPushRequest(
            alias=self.alias,
            text=text_template,
            messages=messages_template,
            interpolation_type=interpolation_type or self.interpolation_type,
            model_settings=model_settings or self.model_settings,
            output_type=output_type or self.output_type,
            output_schema=(
                output_schema_to_push_schema(push_output_schema)
                if push_output_schema
                else None
            ),
            tools=(
                [tool_to_push_input(tool) for tool in push_tools]
                if push_tools is not None
                else None
            ),
            branch=branch or self.branch,
            commit_message=commit_message,
        )
        request.images_mapping = serialize_images_mapping(
            [request.text, *(m.content for m in request.messages or [])]
        )

        api = Api(api_key=self.confident_api_key)
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_PROMPTS_ENDPOINT,
            body=request.model_dump(
                by_alias=True, exclude_none=True, mode="json"
            ),
        )

        self._prompt_id = data["promptId"]
        self._commit_id = None
        self._hash = data["hash"]
        self.text_template = text_template
        self.messages_template = messages_template
        self.interpolation_type = interpolation_type or self.interpolation_type
        self.model_settings = model_settings or self.model_settings
        self.output_type = output_type or self.output_type
        self.output_schema = output_schema or self.output_schema
        self.tools = push_tools
        self.type = PromptType.TEXT if text_template else PromptType.LIST
        if _verbose:
            print_success("Prompt successfully pushed!", link)

    def update(
        self,
        version: Optional[str] = None,
        text: Optional[str] = None,
        messages: Optional[List[PromptMessage]] = None,
        interpolation_type: Optional[
            PromptInterpolationType
        ] = PromptInterpolationType.FSTRING,
        model_settings: Optional[ModelSettings] = None,
        output_type: Optional[OutputType] = None,
        output_schema: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Tool]] = None,
    ):
        """
        Backward compatibility wrapper for update method.
        """
        import warnings

        warnings.warn(
            "The update() method is deprecated. We no longer support "
            "updating existing versions. Each prompt update will now create a new commit instead. "
            "Please use push() directly for new code. This call is now redirecting to push method.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Delegate to push() which creates a new commit
        return self.push(
            text=text,
            messages=messages,
            interpolation_type=interpolation_type,
            model_settings=model_settings,
            output_type=output_type,
            output_schema=output_schema,
            tools=tools,
            _verbose=True,
        )

    ############################################
    ### Branching
    ############################################

    def get_branches(self) -> List[PromptBranch]:
        if not self.alias:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )

        api = Api(api_key=self.confident_api_key)

        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.PROMPTS_BRANCHES_ENDPOINT,
            url_params={"alias": self.alias},
        )

        response = PromptBranchesHttpResponse(**data)
        return response.branches or []

    def create_branch(self, branch: str, _verbose: Optional[bool] = True):
        if not self.alias:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )

        api = Api(api_key=self.confident_api_key)

        body = PromptCreateBranchRequest(branch=branch)
        try:
            body_dict = body.model_dump(
                by_alias=True, exclude_none=True, mode="json"
            )
        except AttributeError:
            body_dict = body.dict(by_alias=True, exclude_none=True)

        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.PROMPTS_BRANCHES_ENDPOINT,
            url_params={"alias": self.alias},
            body=body_dict,
        )

        self.branch = branch

        if _verbose:
            console = Console()
            console.print(
                f"✅ Prompt branch '{branch}' successfully created! View at "
                f"[link={link}]{link}[/link]"
            )

    def update_branch(
        self,
        name: str,
        branch: Optional[str] = None,
        _verbose: Optional[bool] = True,
    ):
        if not self.alias:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )

        branch_to_update = branch or self.branch
        if branch_to_update == "main":
            raise ValueError("Cannot update the name of the main branch.")

        api = Api(api_key=self.confident_api_key)

        body = PromptUpdateBranchRequest(name=name)
        try:
            body_dict = body.model_dump(
                by_alias=True, exclude_none=True, mode="json"
            )
        except AttributeError:
            body_dict = body.dict(by_alias=True, exclude_none=True)

        api.send_request(
            method=HttpMethods.PUT,
            endpoint=Endpoints.PROMPTS_BRANCH_ENDPOINT,
            url_params={"alias": self.alias, "name": branch_to_update},
            body=body_dict,
        )

        # If we just renamed the branch this instance is tracking, update the instance state
        if branch_to_update == self.branch:
            self.branch = name

        if _verbose:
            console = Console()
            console.print(
                f"✅ Successfully renamed branch '{branch_to_update}' to '{name}'."
            )

    def delete_branch(
        self, branch: Optional[str] = None, _verbose: Optional[bool] = True
    ):
        if not self.alias:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )

        branch_to_delete = branch or self.branch
        if branch_to_delete == "main":
            raise ValueError("Cannot delete the main branch.")

        api = Api(api_key=self.confident_api_key)

        api.send_request(
            method=HttpMethods.DELETE,
            endpoint=Endpoints.PROMPTS_BRANCH_ENDPOINT,
            url_params={"alias": self.alias, "name": branch_to_delete},
        )

        # If we deleted the branch this instance is currently tracking, safely fall back to tracking "main"
        if branch_to_delete == self.branch:
            self.branch = "main"

        if _verbose:
            console = Console()
            console.print(
                f"✅ Successfully deleted branch '{branch_to_delete}'."
            )

    def merge_branch(
        self,
        branch: str,
        message: Optional[str] = None,
        _verbose: Optional[bool] = True,
    ) -> PromptCommit:
        api = Api(api_key=self.confident_api_key)
        prompt_id = self._resolve_prompt_id(api)
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_PROMPT_BRANCH_MERGE_ENDPOINT,
            url_params={
                "promptId": prompt_id,
                "branchId": self._resolve_branch_id(api, prompt_id, branch),
            },
            body={"message": message} if message is not None else {},
        )
        if _verbose:
            print_success(
                f"Branch '{branch}' successfully merged into main!", link
            )
        return PromptCommit(**data)

    ############################################
    ### Prompt, labels and commits
    ############################################

    @classmethod
    def list(
        cls, confident_api_key: Optional[str] = None
    ) -> List[PromptSummary]:
        api = Api(api_key=confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPTS_ENDPOINT,
        )
        return [PromptSummary(**prompt) for prompt in data["prompts"]]

    def rename(
        self, new_alias: str, _verbose: Optional[bool] = True
    ) -> PromptDetail:
        api = Api(api_key=self.confident_api_key)
        data, link = api.send_request(
            method=HttpMethods.PUT,
            endpoint=Endpoints.V2_PROMPT_ENDPOINT,
            url_params={"promptId": self._resolve_prompt_id(api)},
            body={"alias": new_alias},
        )
        previous_alias = self.alias
        self._remove_from_cache(previous_alias)
        self.alias = new_alias
        if _verbose:
            print_success(
                f"Prompt successfully renamed from '{previous_alias}' to '{new_alias}'!",
                link,
            )
        return PromptDetail(**data)

    def delete(self, _verbose: Optional[bool] = True) -> None:
        api = Api(api_key=self.confident_api_key)
        api.send_request(
            method=HttpMethods.DELETE,
            endpoint=Endpoints.V2_PROMPT_ENDPOINT,
            url_params={"promptId": self._resolve_prompt_id(api)},
        )
        self._stop_polling()
        self._remove_from_cache(self.alias)
        self._prompt_id = None
        self._commit_id = None
        if _verbose:
            print_success(f"Prompt '{self.alias}' successfully deleted!")

    def list_labels(self) -> List[PromptLabel]:
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPT_LABELS_ENDPOINT,
            url_params={"promptId": self._resolve_prompt_id(api)},
        )
        return [PromptLabel(**label) for label in data["labels"]]

    def set_label(
        self, label: str, version: str, _verbose: Optional[bool] = True
    ) -> PromptLabel:
        api = Api(api_key=self.confident_api_key)
        data, link = api.send_request(
            method=HttpMethods.PUT,
            endpoint=Endpoints.V2_PROMPT_LABEL_ENDPOINT,
            url_params={
                "promptId": self._resolve_prompt_id(api),
                "label": label,
            },
            body={"version": version},
        )
        self._remove_from_cache(self.alias, label=label)
        if _verbose:
            print_success(
                f"Label '{label}' now points at version {version}!", link
            )
        return PromptLabel(**data)

    def delete_label(
        self, label: str, _verbose: Optional[bool] = True
    ) -> PromptLabel:
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.DELETE,
            endpoint=Endpoints.V2_PROMPT_LABEL_ENDPOINT,
            url_params={
                "promptId": self._resolve_prompt_id(api),
                "label": label,
            },
        )
        self._stop_polling(label=label)
        self._remove_from_cache(self.alias, label=label)
        if _verbose:
            print_success(f"Label '{label}' successfully deleted!")
        return PromptLabel(**data)

    def list_commit_test_runs(
        self,
        hash: str,
        page: Optional[int] = None,
        page_size: Optional[int] = None,
        source: Optional[PromptTestRunSource] = None,
    ) -> PromptCommitTestRunList:
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPT_COMMIT_TEST_RUNS_ENDPOINT,
            url_params={"promptId": self._resolve_prompt_id(api), "hash": hash},
            params=query_params(
                page=page,
                pageSize=page_size,
                source=PromptTestRunSource(source) if source else None,
            ),
        )
        return PromptCommitTestRunList(**data)

    ############################################
    ### Pull requests
    ############################################

    def list_pull_requests(
        self,
        status: Optional[PullRequestStatus] = None,
        source_branch: Optional[str] = None,
        search_term: Optional[str] = None,
        page: Optional[int] = None,
        page_size: Optional[int] = None,
    ) -> PromptPullRequestList:
        api = Api(api_key=self.confident_api_key)
        prompt_id = self._resolve_prompt_id(api)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPT_PULL_REQUESTS_ENDPOINT,
            url_params={"promptId": prompt_id},
            params=query_params(
                status=PullRequestStatus(status) if status else None,
                sourceBranchId=(
                    self._resolve_branch_id(api, prompt_id, source_branch)
                    if source_branch is not None
                    else None
                ),
                searchTerm=search_term,
                page=page,
                pageSize=page_size,
            ),
        )
        return PromptPullRequestList(**data)

    def create_pull_request(
        self,
        title: str,
        source_branch: str,
        target_branch: str = "main",
        description: Optional[str] = None,
        _verbose: Optional[bool] = True,
    ) -> str:
        api = Api(api_key=self.confident_api_key)
        prompt_id = self._resolve_prompt_id(api)
        body = {
            "title": title,
            "sourceBranchId": self._resolve_branch_id(
                api, prompt_id, source_branch
            ),
            "targetBranchId": self._resolve_branch_id(
                api, prompt_id, target_branch
            ),
        }
        if description is not None:
            body["description"] = description
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_PROMPT_PULL_REQUESTS_ENDPOINT,
            url_params={"promptId": prompt_id},
            body=body,
        )
        if _verbose:
            print_success("Pull request successfully opened!", link)
        return data["id"]

    def get_pull_request(self, pull_request_id: str) -> PromptPullRequest:
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPT_PULL_REQUEST_ENDPOINT,
            url_params={
                "promptId": self._resolve_prompt_id(api),
                "pullRequestId": pull_request_id,
            },
        )
        return PromptPullRequest(**data)

    def update_pull_request(
        self,
        pull_request_id: str,
        title: str,
        description: Optional[str] = UNSET,
        _verbose: Optional[bool] = True,
    ) -> PromptPullRequest:
        api = Api(api_key=self.confident_api_key)
        body = request_body(title=title, description=clearable(description))
        data, link = api.send_request(
            method=HttpMethods.PUT,
            endpoint=Endpoints.V2_PROMPT_PULL_REQUEST_ENDPOINT,
            url_params={
                "promptId": self._resolve_prompt_id(api),
                "pullRequestId": pull_request_id,
            },
            body=body,
        )
        if _verbose:
            print_success("Pull request successfully updated!", link)
        return PromptPullRequest(**data)

    def close_pull_request(
        self, pull_request_id: str, _verbose: Optional[bool] = True
    ) -> None:
        api = Api(api_key=self.confident_api_key)
        api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_PROMPT_PULL_REQUEST_CLOSE_ENDPOINT,
            url_params={
                "promptId": self._resolve_prompt_id(api),
                "pullRequestId": pull_request_id,
            },
        )
        if _verbose:
            print_success("Pull request successfully closed!")

    def merge_pull_request(
        self, pull_request_id: str, _verbose: Optional[bool] = True
    ) -> PromptCommit:
        api = Api(api_key=self.confident_api_key)
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_PROMPT_PULL_REQUEST_MERGE_ENDPOINT,
            url_params={
                "promptId": self._resolve_prompt_id(api),
                "pullRequestId": pull_request_id,
            },
        )
        if _verbose:
            print_success("Pull request successfully merged!", link)
        return PromptCommit(**data)

    ############################################
    ### Prompt actions
    ############################################

    def list_actions(self) -> List[PromptAction]:
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPT_ACTIONS_ENDPOINT,
            url_params={"promptId": self._resolve_prompt_id(api)},
        )
        return [PromptAction(**action) for action in data["promptActions"]]

    def create_action(
        self,
        name: str,
        triggers: List[PromptActionTrigger],
        dataset: Optional[str] = None,
        evaluator_collection: Optional[str] = None,
        variable_mapping: Optional[Dict[str, str]] = None,
        enabled: Optional[bool] = None,
        _verbose: Optional[bool] = True,
    ) -> str:
        api = Api(api_key=self.confident_api_key)
        prompt_id = self._resolve_prompt_id(api)
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_PROMPT_ACTIONS_ENDPOINT,
            url_params={"promptId": prompt_id},
            body=request_body(
                trigger=triggers,
                eval_task=self._eval_task_body(
                    api, name, dataset, evaluator_collection, variable_mapping
                ),
                enabled=enabled,
            ),
        )
        if _verbose:
            print_success("Prompt action successfully created!", link)
        return data["id"]

    def update_action(
        self,
        action_id: str,
        triggers: Optional[List[PromptActionTrigger]] = UNSET,
        enabled: Optional[bool] = UNSET,
        name: Optional[str] = UNSET,
        dataset: Optional[str] = UNSET,
        evaluator_collection: Optional[str] = UNSET,
        variable_mapping: Optional[Dict[str, str]] = UNSET,
        _verbose: Optional[bool] = True,
    ) -> PromptAction:
        api = Api(api_key=self.confident_api_key)
        prompt_id = self._resolve_prompt_id(api)
        changes_eval_task = any(
            field is not UNSET
            for field in (name, dataset, evaluator_collection, variable_mapping)
        )
        if changes_eval_task and not name:
            name = self._find_action(api, prompt_id, action_id).name
        data, link = api.send_request(
            method=HttpMethods.PUT,
            endpoint=Endpoints.V2_PROMPT_ACTION_ENDPOINT,
            url_params={"promptId": prompt_id, "promptActionId": action_id},
            body=request_body(
                trigger=triggers,
                eval_task=(
                    self._eval_task_body(
                        api,
                        name,
                        clearable(dataset),
                        clearable(evaluator_collection),
                        clearable(variable_mapping),
                    )
                    if changes_eval_task
                    else None
                ),
                enabled=enabled,
            ),
        )
        if _verbose:
            print_success("Prompt action successfully updated!", link)
        return PromptAction(**data)

    def _eval_task_body(
        self,
        api: Api,
        name: str,
        dataset: Optional[str],
        evaluator_collection: Optional[str],
        variable_mapping: Optional[Dict[str, str]],
    ) -> Dict[str, Any]:
        return request_body(
            name=name,
            dataset_id=(
                resolve_id_by_alias(
                    api,
                    Endpoints.V2_DATASETS_ENDPOINT,
                    "datasets",
                    dataset,
                    "dataset",
                )
                if _is_value(dataset)
                else dataset
            ),
            evaluator_collection_id=(
                resolve_id_by_name(
                    api,
                    Endpoints.V2_EVALUATOR_COLLECTIONS_ENDPOINT,
                    "evaluatorCollections",
                    evaluator_collection,
                    "evaluator collection",
                )
                if _is_value(evaluator_collection)
                else evaluator_collection
            ),
            variable_mapping=variable_mapping,
        )

    def _find_action(
        self, api: Api, prompt_id: str, action_id: str
    ) -> PromptAction:
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPT_ACTIONS_ENDPOINT,
            url_params={"promptId": prompt_id},
        )
        for action in data["promptActions"]:
            if action["id"] == action_id:
                return PromptAction(**action)
        raise ConfidentApiError(
            f"No prompt action '{action_id}' exists on prompt '{self.alias}'."
        )

    def delete_action(
        self, action_id: str, _verbose: Optional[bool] = True
    ) -> None:
        api = Api(api_key=self.confident_api_key)
        api.send_request(
            method=HttpMethods.DELETE,
            endpoint=Endpoints.V2_PROMPT_ACTION_ENDPOINT,
            url_params={
                "promptId": self._resolve_prompt_id(api),
                "promptActionId": action_id,
            },
        )
        if _verbose:
            print_success("Prompt action successfully deleted!")

    def _resolve_prompt_id(self, api: Api) -> str:
        if not self.alias:
            raise ValueError(
                "Prompt alias is not set. Please set an alias to continue."
            )
        return resolve_id_by_alias(
            api, Endpoints.V2_PROMPTS_ENDPOINT, "prompts", self.alias, "prompt"
        )

    def _resolve_branch_id(self, api: Api, prompt_id: str, branch: str) -> str:
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_PROMPT_BRANCHES_ENDPOINT,
            url_params={"promptId": prompt_id},
        )
        for prompt_branch in data.get("branches") or []:
            if prompt_branch.get("name") == branch:
                return prompt_branch["id"]
        raise ConfidentApiError(
            f"No branch '{branch}' exists on prompt '{self.alias}'."
        )

    ############################################
    ### Polling
    ############################################

    async def create_polling_task(
        self,
        version: Optional[str],
        label: Optional[str],
        hash: Optional[str],
        branch: Optional[str],
        refresh: Optional[int] = 60,
    ):
        # If polling task doesn't exist, start it
        CACHE_KEY, cache_value = _polling_cache_key(
            version, label, hash, branch
        )

        # Initialize nested dicts if they don't exist
        if CACHE_KEY not in self._polling_tasks:
            self._polling_tasks[CACHE_KEY] = {}
        if CACHE_KEY not in self._refresh_map:
            self._refresh_map[CACHE_KEY] = {}

        polling_task: Optional[asyncio.Task] = self._polling_tasks[
            CACHE_KEY
        ].get(cache_value)

        if refresh:
            self._refresh_map[CACHE_KEY][cache_value] = refresh
            if not polling_task:
                self._polling_tasks[CACHE_KEY][cache_value] = (
                    asyncio.create_task(self.poll(version, label, hash, branch))
                )

        # If invalid `refresh`, stop the task
        else:
            if polling_task:
                polling_task.cancel()
            if cache_value in self._polling_tasks[CACHE_KEY]:
                self._polling_tasks[CACHE_KEY].pop(cache_value)
            if cache_value in self._refresh_map[CACHE_KEY]:
                self._refresh_map[CACHE_KEY].pop(cache_value)

    async def poll(
        self,
        version: Optional[str] = None,
        label: Optional[str] = None,
        hash: Optional[str] = None,
        branch: Optional[str] = None,
    ):
        CACHE_KEY, cache_value = _polling_cache_key(
            version, label, hash, branch
        )

        while True:
            await asyncio.sleep(self._refresh_map[CACHE_KEY][cache_value])

            api = Api(api_key=self.confident_api_key)
            try:
                if label:
                    data, _ = await api.a_send_request(
                        method=HttpMethods.GET,
                        endpoint=Endpoints.PROMPTS_LABEL_ENDPOINT,
                        url_params={
                            "alias": self.alias,
                            "label": label,
                        },
                    )
                elif version:
                    data, _ = await api.a_send_request(
                        method=HttpMethods.GET,
                        endpoint=Endpoints.PROMPTS_VERSION_ID_ENDPOINT,
                        url_params={
                            "alias": self.alias,
                            "version": version,
                        },
                    )
                else:
                    data, _ = await api.a_send_request(
                        method=HttpMethods.GET,
                        endpoint=Endpoints.PROMPTS_COMMIT_HASH_ENDPOINT,
                        url_params={
                            "alias": self.alias,
                            "hash": hash or "latest",
                        },
                        params=(
                            {"branch": branch or self.branch}
                            if branch or self.branch
                            else None
                        ),
                    )

                response = PromptHttpResponse(
                    id=data["id"],
                    version=data.get("version", None),
                    hash=data["hash"],
                    label=data.get("label", None),
                    text=data.get("text", None),
                    messages=data.get("messages", None),
                    type=data["type"],
                    interpolation_type=data["interpolationType"],
                    model_settings=data.get("modelSettings", None),
                    output_type=data.get("outputType", None),
                    output_schema=data.get("outputSchema", None),
                    tools=data.get("tools", None),
                    branch=data.get("branch", None),
                )

                # Update the cache with fresh data from server
                self._write_to_cache(
                    cache_key=CACHE_KEY,
                    version=response.version,
                    label=response.label,
                    hash=response.hash,
                    branch=response.branch,
                    text_template=response.text,
                    messages_template=response.messages,
                    prompt_id=response.id,
                    type=response.type,
                    interpolation_type=response.interpolation_type,
                    model_settings=response.model_settings,
                    output_type=response.output_type,
                    output_schema=response.output_schema,
                    tools=response.tools,
                )

                # Update in-memory properties with fresh data (thread-safe)
                with self._lock:
                    self._version = response.version
                    self.label = response.label
                    self._hash = hash
                    self.branch = response.branch
                    self.text_template = response.text
                    self.messages_template = response.messages
                    self._commit_id = response.id
                    self.type = response.type
                    self.interpolation_type = response.interpolation_type
                    self.model_settings = response.model_settings
                    self.output_type = response.output_type
                    self.output_schema = construct_base_model(
                        response.output_schema
                    )
                    self.tools = response.tools

            except Exception:
                pass

    def _stop_polling(self, label: Optional[str] = None):
        loop = _polling_loop
        if not loop or not loop.is_running():
            return

        for ck in list(self._polling_tasks.keys()):
            for cv in list(self._polling_tasks[ck].keys()):
                if label is not None and (ck, cv) != (LABEL_CACHE_KEY, label):
                    continue
                task = self._polling_tasks[ck].pop(cv)
                self._refresh_map.get(ck, {}).pop(cv, None)
                if task and not task.done():
                    loop.call_soon_threadsafe(task.cancel)
            if label is None:
                self._refresh_map.get(ck, {}).clear()
        return
