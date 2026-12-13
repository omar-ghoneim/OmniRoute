import test from "node:test";
import assert from "node:assert/strict";
import { prepareGeminiJsonSchema } from "../../open-sse/translator/helpers/geminiJsonSchema.ts";
import { createSchemaBudget } from "../../open-sse/translator/helpers/schemaBudget.ts";
import { SchemaPreparationError } from "../../open-sse/utils/schemaErrors.ts";
import { buildGeminiTools } from "../../open-sse/translator/helpers/geminiToolsSanitizer.ts";

test("native reference schemas retain definitions and unions without mutation", () => {
  const schema = {
    type: "object",
    $defs: { Entry: { type: "object", additionalProperties: true } },
    properties: {
      params: { $ref: "#/$defs/Entry" },
      choice: { anyOf: [{ type: "string" }, { type: "null" }] },
    },
  };
  const before = structuredClone(schema);
  assert.deepEqual(prepareGeminiJsonSchema(schema), before);
  assert.deepEqual(schema, before);
});

test("native path rejects excessive depth before recursive coercion", () => {
  let schema: Record<string, unknown> = { type: "object" };
  for (let i = 0; i < 80; i++) schema = { type: "object", properties: { next: schema } };
  assert.throws(
    () => prepareGeminiJsonSchema(schema),
    (error: unknown) => error instanceof SchemaPreparationError && error.code === "schema_depth"
  );
});

test("native path retains reference fan-out safeguards", () => {
  const $defs: Record<string, unknown> = { L24: { type: "string" } };
  for (let i = 23; i >= 0; i--)
    $defs[`L${i}`] = {
      type: "object",
      properties: { left: { $ref: `#/$defs/L${i + 1}` }, right: { $ref: `#/$defs/L${i + 1}` } },
    };
  assert.throws(
    () =>
      prepareGeminiJsonSchema({
        type: "object",
        $defs,
        properties: { params: { $ref: "#/$defs/L0" } },
      }),
    (error: unknown) => error instanceof SchemaPreparationError && error.code === "schema_size"
  );
});

test("native tools share request-wide node and byte limits", () => {
  const tools = ["first", "second"].map((name) => ({
    type: "function",
    function: {
      name,
      parameters: {
        type: "object",
        properties: { value: { type: "string", description: "1234567890" } },
      },
    },
  }));
  for (const limits of [{ maxRequestNodes: 10 }, { maxRequestBytes: 75 }]) {
    assert.ok(
      buildGeminiTools(tools.slice(0, 1), {
        schemaMode: "json-schema",
        schemaBudget: createSchemaBudget(limits),
      })
    );
    assert.throws(
      () =>
        buildGeminiTools(tools, {
          schemaMode: "json-schema",
          schemaBudget: createSchemaBudget(limits),
        }),
      (error: unknown) => error instanceof SchemaPreparationError && error.code === "schema_size"
    );
  }
});

test("JSON Schema declarations are read and boolean/dictionary schemas survive", () => {
  const schema = {
    type: "object",
    properties: {
      arbitrary: true,
      forbidden: false,
      bag: { type: "object", additionalProperties: { type: "number" } },
    },
  };
  const sent = buildGeminiTools(
    [{ functionDeclarations: [{ name: "native", parametersJsonSchema: schema }] }],
    { schemaMode: "json-schema" }
  );
  assert.deepEqual(sent?.[0].functionDeclarations?.[0].parametersJsonSchema, schema);
});

test("native tuple schemas keep positional constraints", () => {
  const schema = {
    type: "object",
    properties: {
      pair: {
        type: "array",
        items: [{ type: "string" }, { type: "integer" }],
        additionalItems: false,
      },
      modernPair: {
        type: "array",
        prefixItems: [{ type: "string" }, { type: "integer" }],
        items: false,
      },
    },
  };
  assert.deepEqual(prepareGeminiJsonSchema(schema), schema);
});
