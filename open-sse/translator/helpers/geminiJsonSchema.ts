import { createSchemaBudget, createSchemaMeter } from "./schemaBudget.ts";
import type { SchemaBudget } from "./schemaBudget.ts";
import { validateGeminiSchemaRefBudget } from "./geminiHelper.ts";
import { coerceSchemaValueShapes } from "./schemaValueShapes.ts";

/**
 * Prepare native FunctionDeclaration.parametersJsonSchema without the lossy Schema-proto
 * conversions. Meter before recursively coercing/cloning so deeply nested input cannot bypass
 * the processing bounds. Also retain the legacy local-reference expansion guard: changing the
 * wire representation must not admit an exponentially expanding reference graph.
 */
export function prepareGeminiJsonSchema(
  schema: Record<string, unknown>,
  budget: SchemaBudget = createSchemaBudget()
): unknown {
  const meter = createSchemaMeter(budget, "tools");
  function clone(value: unknown, depth: number): unknown {
    meter.value(value, depth);
    if (Array.isArray(value)) return value.map((item) => clone(item, depth + 1));
    if (!value || typeof value !== "object") return value;
    return Object.fromEntries(
      Object.entries(value).map(([key, child]) => {
        meter.key(key);
        return [key, clone(child, depth + 1)];
      })
    );
  }
  const cloned = clone(schema, 0);
  validateGeminiSchemaRefBudget(cloned, budget);
  // Keep boolean schemas and unions, including those beneath additionalProperties.
  return coerceSchemaValueShapes(cloned, { allowBooleanSchemas: true, preserveTupleItems: true });
}
