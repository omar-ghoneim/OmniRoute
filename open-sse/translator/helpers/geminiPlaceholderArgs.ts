// Drop the synthetic `reason` argument from Gemini/Antigravity tool calls.
//
// cleanJSONSchemaForAntigravity() gives every object schema without properties a
// required `reason` property (Phase 6), because the upstream rejects the empty form.
// The model then fills it, and a strict client rejects the call: Claude Code answers
// "InputValidationError: An unexpected parameter 'reason' was provided" for its
// parameter-less tools (TaskList, CronList, ...). The request keeps the placeholder;
// this removes the argument again, only at the object positions where the cleaner
// added it for that tool's CLIENT schema. A `reason` the client declared is kept.

import { cleanJSONSchemaForAntigravity, GEMINI_PLACEHOLDER_KEY } from "./geminiHelper.ts";
import { geminiFunctionParameters } from "./geminiFunctionParameters.ts";
import { toGeminiParametersSchema } from "./geminiToolsSanitizer.ts";
import { usesGeminiJsonSchema } from "./geminiSchemaMode.ts";

type JsonRecord = Record<string, unknown>;

/** Client parameter schema → the schema actually sent upstream (null when it cannot be built). */
type SentParameters = { schema: unknown; placeholders: WeakSet<object> };
const sentSchemaCache = new WeakMap<object, SentParameters>();

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasOwn(record: JsonRecord, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(record, key);
}

function declaredName(tool: JsonRecord): string {
  const fn = isRecord(tool.function) ? tool.function : null;
  const name = typeof fn?.name === "string" ? fn.name : tool.name;
  return typeof name === "string" ? name.trim() : "";
}

/** The client's tools[] entry for `name`: exact spelling first, then case-insensitive. */
function findClientTool(clientTools: unknown, name: string): JsonRecord | null {
  if (!Array.isArray(clientTools) || !name) return null;
  const lower = name.toLowerCase();
  let caseInsensitive: JsonRecord | null = null;
  for (const tool of clientTools) {
    if (!isRecord(tool)) continue;
    if (Array.isArray(tool.functionDeclarations)) {
      const found = findClientTool(tool.functionDeclarations, name);
      if (found && declaredName(found) === name) return found;
      if (found && !caseInsensitive) caseInsensitive = found;
      continue;
    }
    const declared = declaredName(tool);
    if (declared === name) return tool;
    if (!caseInsensitive && declared && declared.toLowerCase() === lower) caseInsensitive = tool;
  }
  return caseInsensitive;
}

/** Same root coercion + cleaning as buildGeminiTools(), cached per client schema object. */
function sentParametersSchema(tool: JsonRecord): SentParameters {
  const fn = isRecord(tool.function) ? tool.function : null;
  const raw = fn
    ? geminiFunctionParameters(fn)
    : (geminiFunctionParameters(tool) ?? tool.input_schema);
  const cacheKey = isRecord(raw) ? raw : tool;
  const cached = sentSchemaCache.get(cacheKey);
  if (cached) return cached;
  const placeholders = new WeakSet<object>();
  let sent: unknown = null;
  try {
    sent = cleanJSONSchemaForAntigravity(toGeminiParametersSchema(raw), {
      location: "tools",
      placeholderObjects: placeholders,
    });
  } catch {
    // The request already cleaned this schema; if it cannot be rebuilt here, leave args as-is.
    sent = null;
  }
  const result = { schema: sent, placeholders };
  sentSchemaCache.set(cacheKey, result);
  return result;
}

/** Array arm of stripAt(): each item against `items`; a copy only when an item changed. */
function stripArrayItems(
  itemsSchema: unknown,
  value: unknown[],
  placeholders: WeakSet<object>
): unknown[] {
  if (!isRecord(itemsSchema)) return value;
  let changed = false;
  const next = value.map((item) => {
    const stripped = stripAt(itemsSchema, item, placeholders);
    if (stripped !== item) changed = true;
    return stripped;
  });
  return changed ? next : value;
}

/** Walk `value` alongside the sent schema; returns a copy only where something was removed. */
function stripAt(schema: unknown, value: unknown, placeholders: WeakSet<object>): unknown {
  if (!isRecord(schema)) return value;
  if (Array.isArray(value)) return stripArrayItems(schema.items, value, placeholders);
  if (!isRecord(value) || !isRecord(schema.properties)) return value;

  const properties = schema.properties;
  let out = value;
  if (placeholders.has(schema) && hasOwn(value, GEMINI_PLACEHOLDER_KEY)) {
    out = { ...value };
    delete out[GEMINI_PLACEHOLDER_KEY];
  }
  for (const [key, child] of Object.entries(out)) {
    if (!hasOwn(properties, key)) continue;
    const stripped = stripAt(properties[key], child, placeholders);
    if (stripped === child) continue;
    if (out === value) out = { ...value };
    out[key] = stripped;
  }
  return out;
}

/**
 * Remove the synthetic `reason` argument from a Gemini-family tool call. `clientTools`
 * is the CLIENT request's tools[] (Anthropic `input_schema` or OpenAI `function.parameters`).
 * Returns `args` unchanged when the tool is unknown or nothing was injected.
 */
export function stripGeminiPlaceholderArgs(
  toolName: string,
  args: unknown,
  clientTools: unknown,
  provider?: unknown
): unknown {
  // Native JSON Schema requests never inject a placeholder. An open object's reason is data.
  if (usesGeminiJsonSchema(provider)) return args;
  if (!isRecord(args)) return args;
  const tool = findClientTool(clientTools, toolName);
  if (!tool) return args;
  const sent = sentParametersSchema(tool);
  return stripAt(sent.schema, args, sent.placeholders);
}
