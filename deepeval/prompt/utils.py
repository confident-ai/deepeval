import re
import uuid
from types import UnionType
from jinja2 import Template
from typing import (
    Any,
    Dict,
    Type,
    Tuple,
    Optional,
    List,
    Match,
    Union,
    get_origin,
    get_args,
)
from pydantic import BaseModel, create_model

from deepeval.prompt.api import (
    PromptInterpolationType,
    OutputSchema,
    SchemaDataType,
    OutputSchemaField,
    Tool,
    ToolMode,
)

###################################
# Interpolation
###################################


def interpolate_mustache(text: str, **kwargs: Any) -> str:
    """Interpolate using Mustache format: {{variable}}"""

    def replace_match(match: Match[str]) -> str:
        var_name = match.group(1)
        if var_name in kwargs:
            return str(kwargs[var_name])
        # Raise error for missing variables to maintain consistency
        raise KeyError(f"Missing variable in template: {var_name}")

    return re.sub(r"\{\{([a-zA-Z_][a-zA-Z0-9_]*)\}\}", replace_match, text)


def interpolate_mustache_with_space(text: str, **kwargs: Any) -> str:
    """Interpolate using Mustache with space format: {{ variable }}"""

    def replace_match(match: Match[str]) -> str:
        var_name = match.group(1)
        if var_name in kwargs:
            return str(kwargs[var_name])
        # Raise error for missing variables to maintain consistency
        raise KeyError(f"Missing variable in template: {var_name}")

    return re.sub(r"\{\{ ([a-zA-Z_][a-zA-Z0-9_]*) \}\}", replace_match, text)


def interpolate_fstring(text: str, **kwargs: Any) -> str:
    """Interpolate using F-string format: {variable}"""

    def replace_match(match: Match[str]) -> str:
        var_name = match.group(1)
        if var_name in kwargs:
            return str(kwargs[var_name])
        # Raise error for missing variables to maintain consistency
        raise KeyError(f"Missing variable in template: {var_name}")

    return re.sub(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", replace_match, text)


def interpolate_dollar_brackets(text: str, **kwargs: Any) -> str:
    """Interpolate using Dollar Brackets format: ${variable}"""

    def replace_match(match: Match[str]) -> str:
        var_name = match.group(1)
        if var_name in kwargs:
            return str(kwargs[var_name])
        # Raise error for missing variables to maintain consistency
        raise KeyError(f"Missing variable in template: {var_name}")

    return re.sub(r"\$\{([a-zA-Z_][a-zA-Z0-9_]*)\}", replace_match, text)


def interpolate_jinja(text: str, **kwargs: Any) -> str:
    template = Template(text)
    return template.render(**kwargs)


def interpolate_text(
    interpolation_type: PromptInterpolationType, text: str, **kwargs: Any
) -> str:
    """Apply the appropriate interpolation method based on the type"""
    if interpolation_type == PromptInterpolationType.MUSTACHE:
        return interpolate_mustache(text, **kwargs)
    elif interpolation_type == PromptInterpolationType.MUSTACHE_WITH_SPACE:
        return interpolate_mustache_with_space(text, **kwargs)
    elif interpolation_type == PromptInterpolationType.FSTRING:
        return interpolate_fstring(text, **kwargs)
    elif interpolation_type == PromptInterpolationType.DOLLAR_BRACKETS:
        return interpolate_dollar_brackets(text, **kwargs)
    elif interpolation_type == PromptInterpolationType.JINJA:
        return interpolate_jinja(text, **kwargs)


###################################
# Output Schema Deconstruction
###################################

schema_type_map: Dict[str, Any] = {
    SchemaDataType.STRING.value: str,
    SchemaDataType.INTEGER.value: int,
    SchemaDataType.FLOAT.value: float,
    SchemaDataType.BOOLEAN.value: bool,
    SchemaDataType.NULL.value: type(None),
    SchemaDataType.OBJECT.value: dict,
    SchemaDataType.ARRAY.value: list,
}


def _resolve_field_type(
    field: OutputSchemaField,
    parent_id_map: Dict[Optional[str], List[OutputSchemaField]],
) -> Any:
    field_type = (
        field.type.value if hasattr(field.type, "value") else field.type
    )
    if field_type == SchemaDataType.OBJECT.value:
        return construct_nested_base_model(field, parent_id_map, field.name)
    elif field_type == SchemaDataType.ARRAY.value:
        children = parent_id_map.get(field.id, [])
        if children:
            item_type = _resolve_field_type(children[0], parent_id_map)
            return List[item_type]
        return List[Any]
    else:
        return schema_type_map.get(field_type, Any)


def construct_nested_base_model(
    parent: OutputSchemaField,
    parent_id_map: Dict[Optional[str], List[OutputSchemaField]],
    model_name: str,
) -> Type[BaseModel]:
    child_fields: Dict[str, tuple] = {}
    for child in parent_id_map.get(parent.id, []):
        python_type = _resolve_field_type(child, parent_id_map)
        default = ... if child.required else None
        child_fields[child.name or child.id] = (python_type, default)
    return create_model(model_name, **child_fields)


def construct_base_model(
    schema: Optional[OutputSchema] = None,
) -> Type[BaseModel]:
    if not schema:
        return None
    if not schema.fields:
        return create_model(schema.name or "EmptySchema")

    parent_id_map: Dict[Optional[str], List[OutputSchemaField]] = {}
    for field in schema.fields:
        parent_id = field.parent_id or None
        if parent_id_map.get(parent_id) is None:
            parent_id_map[parent_id] = []
        parent_id_map[parent_id].append(field)

    root_fields: Dict[str, tuple] = {}
    for field in parent_id_map.get(None, []):
        python_type = _resolve_field_type(field, parent_id_map)
        default = ... if field.required else None
        root_fields[field.name] = (python_type, default)

    return create_model(schema.name or "Schema", **root_fields)


###################################
# Output Schema Construction
###################################


def _process_array_item(
    item_type: Any,
    field_name: str,
    parent_id: str,
    ancestors: Tuple[Type[BaseModel], ...],
) -> List[OutputSchemaField]:
    field_id = str(uuid.uuid4())
    is_model = (
        hasattr(item_type, "__bases__") and BaseModel in item_type.__mro__
    )
    if is_model:
        field_type = "OBJECT"
        field_name = item_type.__name__
    elif get_origin(item_type) is list:
        field_type = "ARRAY"
    else:
        primitive_map = {
            str: "STRING",
            int: "INTEGER",
            float: "FLOAT",
            bool: "BOOLEAN",
        }
        field_type = primitive_map.get(item_type, "STRING")

    fields = [
        OutputSchemaField(
            id=field_id,
            name=field_name,
            type=SchemaDataType(field_type),
            required=True,
            parent_id=parent_id,
        )
    ]
    if is_model:
        fields.extend(_process_model(item_type, field_id, ancestors))
    elif field_type == "ARRAY":
        args = get_args(item_type)
        fields.extend(
            _process_array_item(
                args[0] if args else str, field_name, field_id, ancestors
            )
        )
    return fields


def _process_model(
    model_class: Type[BaseModel],
    parent_id: Optional[str] = None,
    ancestors: Tuple[Type[BaseModel], ...] = (),
) -> List[OutputSchemaField]:
    if model_class in ancestors:
        raise ValueError(
            f"Unsupported recursive output schema: {model_class.__name__}."
        )
    ancestors = (*ancestors, model_class)
    fields = []
    model_fields = model_class.model_fields
    for field_name, field_info in model_fields.items():
        field_id = str(uuid.uuid4())
        annotation = field_info.annotation
        field_type = "STRING"

        # Unwrap Optional[X] (Union[X, None]) to its inner type
        origin = get_origin(annotation)
        if origin in (Union, UnionType):
            args = [a for a in get_args(annotation) if a is not type(None)]
            if len(args) == 1:
                annotation = args[0]
                origin = get_origin(annotation)

        if annotation == str:
            field_type = "STRING"
        elif annotation == int:
            field_type = "INTEGER"
        elif annotation == float:
            field_type = "FLOAT"
        elif annotation == bool:
            field_type = "BOOLEAN"
        elif annotation == list:
            raise ValueError(
                "Unsupported structured output: bare list. "
                "Use List[str], List[int], or List[YourModel] instead."
            )
        elif annotation == dict:
            raise ValueError("Unsupported structured output: dict")
        elif origin is list:
            args = get_args(annotation)
            item_type = args[0] if args else str
            array_field = OutputSchemaField(
                id=field_id,
                name=field_name,
                type="ARRAY",
                required=field_info.is_required(),
                parent_id=parent_id,
            )
            fields.append(array_field)
            fields.extend(
                _process_array_item(item_type, field_name, field_id, ancestors)
            )
            continue
        elif hasattr(annotation, "__mro__") and BaseModel in annotation.__mro__:
            field_type = "OBJECT"
            parent_field = OutputSchemaField(
                id=field_id,
                name=field_name,
                type=field_type,
                required=field_info.is_required(),
                parent_id=parent_id,
            )
            fields.append(parent_field)
            nested_fields = _process_model(annotation, field_id, ancestors)
            fields.extend(nested_fields)
            continue
        required = field_info.is_required()
        fields.append(
            OutputSchemaField(
                id=field_id,
                name=field_name,
                type=field_type,
                required=required,
                parent_id=parent_id,
            )
        )
    return fields


def construct_output_schema(
    base_model_class: Optional[Type[BaseModel]] = None,
) -> Optional[OutputSchema]:
    if base_model_class is None:
        return None
    all_fields = _process_model(base_model_class)
    return OutputSchema(fields=all_fields, name=base_model_class.__name__)


def output_schema_to_json_schema(
    schema: Optional[OutputSchema] = None,
    include_descriptions: bool = True,
) -> Dict[str, Any]:
    if not schema or not schema.fields:
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    # Build parent-child mapping
    children_map: Dict[Optional[str], List[OutputSchemaField]] = {}
    for field in schema.fields:
        parent_id = field.parent_id
        children_map.setdefault(parent_id, []).append(field)

    # Map SchemaDataType to JSON Schema types
    def map_type(dtype: SchemaDataType) -> str:
        return {
            SchemaDataType.STRING: "string",
            SchemaDataType.INTEGER: "integer",
            SchemaDataType.FLOAT: "number",
            SchemaDataType.BOOLEAN: "boolean",
            SchemaDataType.OBJECT: "object",
            SchemaDataType.ARRAY: "array",
            SchemaDataType.NULL: "null",
        }.get(dtype, "string")

    def build_field(field: OutputSchemaField) -> Dict[str, Any]:
        field_type = (
            field.type.value if hasattr(field.type, "value") else field.type
        )
        normalized_type = (
            SchemaDataType(field_type)
            if not isinstance(field_type, SchemaDataType)
            else field_type
        )
        field_schema: Dict[str, Any] = {"type": map_type(normalized_type)}
        if include_descriptions and field.description:
            field_schema["description"] = field.description

        children = children_map.get(field.id, [])
        if field_type == SchemaDataType.ARRAY.value:
            field_schema["items"] = build_field(children[0]) if children else {}
        elif field_type == SchemaDataType.OBJECT.value:
            field_schema.update(build_node(children))
        return field_schema

    def build_node(field_list: List[OutputSchemaField]) -> Dict[str, Any]:
        properties = {}
        required_fields = []

        for field in field_list:
            properties[field.name] = build_field(field)
            if field.required:
                required_fields.append(field.name)

        schema_dict = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }

        if required_fields:
            schema_dict["required"] = required_fields

        return schema_dict

    root_fields = children_map.get(None, [])
    return build_node(root_fields)


def output_schema_to_push_schema(schema: OutputSchema) -> Dict[str, Any]:
    """The `outputSchema` a push sends: JSON Schema limited to types, names,
    nesting and `required`, which is all the API accepts and stores."""
    push_schema = output_schema_to_json_schema(
        schema, include_descriptions=False
    )
    if schema.name:
        push_schema["title"] = schema.name
    return push_schema


def tool_to_push_input(tool: Tool) -> Dict[str, Any]:
    """A tool as a push sends it: referenced by name, never by `tool.id`,
    which is generated locally and would be read as an existing tool's id."""
    push_input = {
        "name": tool.name,
        "description": tool.description,
        "mode": ToolMode(tool.mode).value,
        "schema": tool.input_schema,
    }
    if tool.version is not None:
        push_input["version"] = tool.version
    return push_input
