import nunjucks from "nunjucks";
import { v4 as uuidv4 } from "uuid";
import {
  SchemaDataType,
  OutputSchemaField,
  OutputSchemaFieldSchema,
  OutputSchema,
  OutputSchemaSchema,
  SchemaDefinition,
  SchemaDefinitionSchema,
  StructuredSchemaField,
} from "@/prompt/types";

type Variables = { [key: string]: any };

/** Replace each variable `pattern` captures, and throw for one that's missing. */
function interpolate(
  text: string,
  pattern: RegExp,
  variables: Variables,
): string {
  return text.replace(pattern, (_match, name: string) => {
    const value = variables[name];
    // Every object has some that nobody passed, such as `constructor`.
    if (
      value === undefined ||
      value === (Object.prototype as Record<string, unknown>)[name]
    )
      throw new Error(`Missing variable in template: ${name}`);
    return String(value);
  });
}

/** What leads from any value to `Function`, which runs text as code. */
const UNSAFE_NAMES = ["constructor", "prototype", "__proto__"];

function assertSafeName(name: unknown): string {
  // Read once, so that what's checked is what's used.
  const key = String(name);
  if (UNSAFE_NAMES.includes(key))
    throw new Error(`A Jinja template can't use '${key}'.`);
  return key;
}

/**
 * Nunjucks has no sandbox, and a template can be edited by anyone who can edit
 * the prompt. Only this template's lookups are changed, not the app's own.
 */
function renderJinja(text: string, variables: Variables): string {
  const environment = new nunjucks.Environment(null, { autoescape: false });
  const template = new nunjucks.Template(text, environment, undefined, true);
  const compiled = template as unknown as {
    rootRenderFunc: (...args: any[]) => unknown;
  };
  const render = compiled.rootRenderFunc;
  compiled.rootRenderFunc = (env, context, frame, runtime, done) =>
    render(
      env,
      context,
      frame,
      Object.assign(Object.create(runtime), {
        memberLookup: (target: unknown, name: unknown) =>
          runtime.memberLookup(target, assertSafeName(name)),
        contextOrFrameLookup: (scope: unknown, inner: unknown, name: string) =>
          runtime.contextOrFrameLookup(scope, inner, assertSafeName(name)),
      }),
      done,
    );
  return template.render(variables);
}

// Names can't start with a digit, so text such as `{0}` is left alone.
const PATTERNS: Record<string, RegExp> = {
  MUSTACHE: /\{\{([a-zA-Z_]\w*)\}\}/g,
  MUSTACHE_WITH_SPACE: /\{\{ ([a-zA-Z_]\w*) \}\}/g,
  FSTRING: /\{([a-zA-Z_]\w*)\}/g,
  DOLLAR_BRACKETS: /\$\{([a-zA-Z_]\w*)\}/g,
};

export function interpolateText(
  interpolationType: string,
  text: string,
  variables: Variables,
): string {
  if (interpolationType === "JINJA") return renderJinja(text, variables);
  const pattern = PATTERNS[interpolationType];
  if (!pattern)
    throw new Error(`Unsupported interpolation type: ${interpolationType}`);
  return interpolate(text, pattern, variables);
}

// ==========================================
// Schema Generation
// ==========================================

export function generateOutputSchema(
  name: string,
  definition: Record<string, any>,
  parentId: string | null = null,
): OutputSchemaField[] {
  const fields: OutputSchemaField[] = [];

  for (const [key, value] of Object.entries(definition)) {
    const fieldId = uuidv4();
    let type: (typeof SchemaDataType)[keyof typeof SchemaDataType] =
      SchemaDataType.STRING;
    const required = true;

    if (typeof value === "string") {
      const lowerVal = value.toLowerCase();
      if (lowerVal === "string") type = SchemaDataType.STRING;
      else if (lowerVal === "integer") type = SchemaDataType.INTEGER;
      else if (lowerVal === "float" || lowerVal === "number")
        type = SchemaDataType.FLOAT;
      else if (lowerVal === "boolean") type = SchemaDataType.BOOLEAN;
    } else if (Array.isArray(value) && value.length === 1) {
      type = SchemaDataType.ARRAY;
    } else if (typeof value === "object" && value !== null) {
      type = SchemaDataType.OBJECT;
    }

    const field: OutputSchemaField = {
      id: fieldId,
      name: key,
      type: type,
      required: required,
      parentId: parentId,
    };

    fields.push(OutputSchemaFieldSchema.parse(field));

    if (type === SchemaDataType.ARRAY) {
      const itemDef = (value as any[])[0];
      const itemFieldId = uuidv4();
      if (typeof itemDef === "string") {
        const lowerItem = itemDef.toLowerCase();
        let itemType: (typeof SchemaDataType)[keyof typeof SchemaDataType] =
          SchemaDataType.STRING;
        if (lowerItem === "integer") itemType = SchemaDataType.INTEGER;
        else if (lowerItem === "float" || lowerItem === "number")
          itemType = SchemaDataType.FLOAT;
        else if (lowerItem === "boolean") itemType = SchemaDataType.BOOLEAN;
        fields.push(
          OutputSchemaFieldSchema.parse({
            id: itemFieldId,
            name: key,
            type: itemType,
            required: true,
            parentId: fieldId,
          }),
        );
      } else if (typeof itemDef === "object" && itemDef !== null) {
        fields.push(
          OutputSchemaFieldSchema.parse({
            id: itemFieldId,
            name: key,
            type: SchemaDataType.OBJECT,
            required: true,
            parentId: fieldId,
          }),
        );
        const nestedFields = generateOutputSchema("", itemDef, itemFieldId);
        fields.push(...nestedFields);
      }
    } else if (type === SchemaDataType.OBJECT) {
      const nestedFields = generateOutputSchema("", value, fieldId);
      fields.push(...nestedFields);
    }
  }
  return fields;
}

const JSON_SCHEMA_TYPES: Record<SchemaDataType, string> = {
  STRING: "string",
  INTEGER: "integer",
  FLOAT: "number",
  BOOLEAN: "boolean",
  OBJECT: "object",
  ARRAY: "array",
  NULL: "null",
};

export function outputSchemaToJsonSchema(
  schema: OutputSchema | null | undefined,
): Record<string, any> {
  return buildJsonSchema(schema, {
    descriptions: true,
    closed: true,
    anyItems: true,
  });
}

function buildJsonSchema(
  schema: OutputSchema | null | undefined,
  options: {
    descriptions: boolean;
    /** Say that an object takes no other properties. */
    closed: boolean;
    /** Say that a list whose items have no type takes any, with `items: {}`. */
    anyItems: boolean;
  },
): Record<string, any> {
  const fields = schema ? (OutputSchemaSchema.parse(schema).fields ?? []) : [];
  const childrenOf = (id: string | null) =>
    fields.filter((field) => (field.parentId || null) === id);

  function buildField(field: OutputSchemaField): Record<string, any> {
    const built: Record<string, any> = { type: JSON_SCHEMA_TYPES[field.type] };
    if (options.descriptions && field.description)
      built.description = field.description;
    if (field.type === "ARRAY") {
      const [item] = childrenOf(field.id);
      if (item) built.items = buildField(item);
      else if (options.anyItems) built.items = {};
    } else if (field.type === "OBJECT") {
      Object.assign(built, buildObject(childrenOf(field.id)));
    }
    return built;
  }

  function buildObject(children: OutputSchemaField[]): Record<string, any> {
    const required = children.filter((c) => c.required).map((c) => c.name);
    return {
      type: "object",
      properties: Object.fromEntries(
        children.map((child) => [child.name, buildField(child)]),
      ),
      ...(options.closed ? { additionalProperties: false } : {}),
      ...(required.length > 0 ? { required } : {}),
    };
  }

  return buildObject(childrenOf(null));
}

/** Turn the short `{ name, fields }` form into the one the SDK works with. */
export function normalizeOutputSchema(
  schema: OutputSchema | SchemaDefinition,
): OutputSchema {
  if (schema.fields == null || Array.isArray(schema.fields))
    return OutputSchemaSchema.parse(schema);
  const { name, fields } = SchemaDefinitionSchema.parse(schema);
  return { name, fields: generateOutputSchema(name, fields) };
}

/** The API rejects descriptions in an output schema, so they're left out. */
export function outputSchemaToPushSchema(
  schema: OutputSchema,
): Record<string, any> {
  return {
    ...buildJsonSchema(schema, {
      descriptions: false,
      closed: true,
      anyItems: false,
    }),
    ...(schema.name ? { title: schema.name } : {}),
  };
}

/** The API takes other properties from the tool's mode, and rejects them here. */
export const toolSchemaToPushSchema = (
  schema: OutputSchema,
): Record<string, any> =>
  buildJsonSchema(schema, {
    descriptions: true,
    closed: false,
    anyItems: false,
  });

export function fieldsToJsonSchema(
  fields: StructuredSchemaField[],
): Record<string, any> {
  const schema: OutputSchema = {
    fields: fields,
    name: null,
    id: null,
  };
  return outputSchemaToJsonSchema(schema);
}

export type { OutputSchemaField, OutputSchema, StructuredSchemaField };
