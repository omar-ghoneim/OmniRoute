import test from "node:test";
import assert from "node:assert/strict";
import Ajv from "ajv";

import { translateRequest, initState } from "../../open-sse/translator/index.ts";
import { FORMATS } from "../../open-sse/translator/formats.ts";
import { geminiToOpenAIResponse } from "../../open-sse/translator/response/gemini-to-openai.ts";
import { translateNonStreamingResponse } from "../../open-sse/handlers/responseTranslator.ts";
import { geminiToClaudeResponse } from "../../open-sse/translator/response/gemini-to-claude.ts";
import {
  openaiToGeminiRequest,
  openaiToAntigravityRequest,
} from "../../open-sse/translator/request/openai-to-gemini.ts";
import { buildGeminiTools } from "../../open-sse/translator/helpers/geminiToolsSanitizer.ts";
import { translateNonStreamingClientResponse } from "../../open-sse/handlers/chatCore/nonStreamingClientTranslate.ts";
import { parseNonStreamingSSEPayload } from "../../open-sse/handlers/chatCore/nonStreamingSse.ts";
import { POST as preview } from "../../src/app/api/translator/translate/route.ts";
import { resetDbInstance } from "../../src/lib/db/core.ts";
import { createSSEStream } from "../../open-sse/utils/stream.ts";
import { DefaultExecutor } from "../../open-sse/executors/default.ts";

const originalFetch = globalThis.fetch;
test.before(() => {
  globalThis.fetch = async () => {
    throw new Error("Network forbidden in schema regression tests");
  };
});
test.after(() => {
  globalThis.fetch = originalFetch;
  resetDbInstance();
});

const model = "gemini-3.5-flash-lite";
const schema = {
  type: "object",
  properties: {
    action: { type: "string" },
    params: { type: "object", additionalProperties: true },
  },
  required: ["action", "params"],
};
const tools = [{ type: "function", function: { name: "project_manager", parameters: schema } }];
const args = { action: "create", params: { name: "Benchmark Project", reason: "user value" } };
const body = { messages: [{ role: "user", content: "Prepare a project" }], tools };

function declarations(value: unknown): Array<Record<string, unknown>> {
  return (value as { tools: Array<{ functionDeclarations: Array<Record<string, unknown>> }> })
    .tools[0].functionDeclarations;
}

type Call = { id: string; type: string; function: { name: string; arguments: string } };
type Completion = { choices: Array<{ message: { tool_calls: Call[] } }> };
function calls(value: unknown): Call[] {
  return (value as Completion).choices[0].message.tool_calls;
}
function chunk(input = args) {
  return {
    candidates: [
      {
        content: { parts: [{ functionCall: { name: "project_manager", args: input } }] },
        finishReason: "STOP",
      },
    ],
  };
}

test("native Gemini keeps nested open objects in parametersJsonSchema", () => {
  const before = structuredClone(body);
  for (const stream of [false, true]) {
    const translated = translateRequest(
      FORMATS.OPENAI,
      FORMATS.GEMINI,
      model,
      body,
      stream,
      null,
      "gemini"
    );
    const declaration = declarations(translated)[0];
    assert.equal(declaration.parameters, undefined);
    assert.deepEqual(declaration.parametersJsonSchema, schema);
  }
  assert.deepEqual(body, before);
});

test("native non-streaming response preserves action-specific arguments and reason", () => {
  const response = {
    candidates: [
      {
        content: { parts: [{ functionCall: { name: "project_manager", args } }] },
        finishReason: "STOP",
      },
    ],
  };
  const translated = translateNonStreamingResponse(
    response,
    FORMATS.GEMINI,
    FORMATS.OPENAI,
    null,
    null,
    false,
    tools,
    { provider: "gemini" }
  );
  const calls = (
    translated as {
      choices: Array<{ message: { tool_calls: Array<{ function: { arguments: string } }> } }>;
    }
  ).choices[0].message.tool_calls;
  assert.deepEqual(JSON.parse(calls[0].function.arguments), args);
});

test("native streaming response preserves action-specific arguments and reason", () => {
  const state = { ...initState(FORMATS.OPENAI), clientTools: tools, provider: "gemini" };
  const response = {
    candidates: [
      {
        content: { parts: [{ functionCall: { name: "project_manager", args } }] },
        finishReason: "STOP",
      },
    ],
  };
  const chunks = geminiToOpenAIResponse(response, state);
  const emitted = (
    chunks as Array<{ choices?: Array<{ delta?: { tool_calls?: Call[] } }> }>
  ).flatMap((event) => event.choices?.[0]?.delta?.tool_calls ?? []);
  assert.deepEqual(JSON.parse(emitted[0].function.arguments), args);
});

test("runtime SSE pipeline carries provider context into argument processing", async () => {
  const transform = createSSEStream({
    mode: "translate",
    targetFormat: FORMATS.GEMINI,
    sourceFormat: FORMATS.OPENAI,
    provider: "gemini",
    model,
    body,
    clientTools: tools,
  });
  const source = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(chunk())}\n\n`));
      controller.close();
    },
  });
  const text = await new Response(source.pipeThrough(transform)).text();
  const events = text
    .split("\n")
    .filter((line) => line.startsWith("data: {"))
    .map((line) => JSON.parse(line.slice(6))) as Array<{
    choices?: Array<{ delta?: { tool_calls?: Call[] } }>;
  }>;
  const returned = events.flatMap((event) => event.choices?.[0]?.delta?.tool_calls ?? []);
  assert.deepEqual(JSON.parse(returned[0].function.arguments), args);
});

test("native JSON Schema preserves open, closed and typed dictionary semantics", () => {
  const semanticSchema = {
    type: "object",
    properties: {
      objects: { type: "array", items: { type: "object", additionalProperties: true } },
      dictionary: { type: "object", additionalProperties: { type: "integer" } },
      closed: {
        type: "object",
        properties: { reason: { type: "string" } },
        additionalProperties: false,
      },
      choice: { anyOf: [{ type: "string" }, { type: "null" }] },
      literal: { const: "create" },
    },
    required: ["literal"],
    additionalProperties: false,
  };
  const translated = translateRequest(
    FORMATS.OPENAI,
    FORMATS.GEMINI,
    model,
    {
      ...body,
      tools: [{ type: "function", function: { name: "check", parameters: semanticSchema } }],
    },
    false,
    null,
    "gemini"
  );
  const sent = declarations(translated)[0].parametersJsonSchema;
  assert.deepEqual(sent, semanticSchema);
  const validate = new Ajv().compile(sent as object);
  assert.equal(
    validate({
      objects: [{ name: "x", reason: "value" }],
      dictionary: { count: 2 },
      closed: { reason: "declared" },
      choice: null,
      literal: "create",
    }),
    true
  );
  assert.equal(validate({ dictionary: { count: "wrong type" }, literal: "create" }), false);
  assert.equal(validate({ closed: { unexpected: true }, literal: "create" }), false);
});

test("explicit nested parameters and reason continue to work", () => {
  const explicit = {
    type: "object",
    properties: {
      action: { type: "string" },
      params: {
        type: "object",
        properties: {
          name: { type: "string" },
          reason: {
            type: "string",
            description: "Brief explanation of why you are calling this tool",
          },
        },
        required: ["name"],
      },
    },
    required: ["action", "params"],
  };
  const clientTools = [
    { type: "function", function: { name: "project_manager", parameters: explicit } },
  ];
  const translated = translateRequest(
    FORMATS.OPENAI,
    FORMATS.GEMINI,
    model,
    { ...body, tools: clientTools },
    false,
    null,
    "gemini"
  );
  assert.deepEqual(declarations(translated)[0].parametersJsonSchema, explicit);
  assert.deepEqual(
    JSON.parse(
      calls(
        translateNonStreamingResponse(
          chunk(),
          FORMATS.GEMINI,
          FORMATS.OPENAI,
          null,
          null,
          false,
          clientTools,
          { provider: "gemini" }
        )
      )[0].function.arguments
    ),
    args
  );
});

test("native root open objects and no-argument tools get no synthetic reason", () => {
  for (const raw of [
    { type: "object", additionalProperties: true },
    { type: "object", properties: {}, additionalProperties: false },
  ]) {
    const sent = buildGeminiTools(
      [{ type: "function", function: { name: "root", parameters: raw } }],
      { schemaMode: "json-schema" }
    );
    assert.deepEqual(sent?.[0].functionDeclarations?.[0].parametersJsonSchema, raw);
  }
});

test("native JSON Schema still receives the shared numeric-field coercion", () => {
  const raw = { type: "object", properties: { count: { type: "integer", minimum: "1" } } };
  const translated = translateRequest(
    FORMATS.OPENAI,
    FORMATS.GEMINI,
    model,
    {
      ...body,
      tools: [{ type: "function", function: { name: "count", parameters: raw } }],
    },
    false,
    null,
    "gemini"
  );
  const sent = declarations(translated)[0].parametersJsonSchema as {
    properties: { count: { minimum: unknown } };
  };
  assert.equal(sent.properties.count.minimum, 1);
  assert.equal(raw.properties.count.minimum, "1");
});

test("native Claude input and output preserve open-ended arguments", () => {
  const claudeTools = [{ name: "project_manager", input_schema: schema }];
  const translated = translateRequest(
    FORMATS.CLAUDE,
    FORMATS.GEMINI,
    model,
    {
      messages: [{ role: "user", content: "Prepare a project" }],
      tools: claudeTools,
    },
    true,
    null,
    "gemini"
  );
  assert.deepEqual(declarations(translated)[0].parametersJsonSchema, schema);
  const events = geminiToClaudeResponse(chunk(), {
    ...initState(FORMATS.CLAUDE),
    clientTools: claudeTools,
    provider: "gemini",
  }) as Array<{ delta?: { partial_json?: string } }>;
  const json = events.map((event) => event.delta?.partial_json ?? "").join("");
  assert.deepEqual(JSON.parse(json), args);
  const nonstream = translateNonStreamingResponse(
    chunk(),
    FORMATS.GEMINI,
    FORMATS.CLAUDE,
    null,
    null,
    false,
    claudeTools,
    { provider: "gemini" }
  ) as { content: Array<{ type: string; input?: unknown }> };
  assert.deepEqual(nonstream.content.find((block) => block.type === "tool_use")?.input, args);
});

test("buffered SSE uses the routed provider and preserves legitimate reason", () => {
  const parsed = parseNonStreamingSSEPayload(
    `data: ${JSON.stringify(chunk())}\n\n`,
    FORMATS.GEMINI,
    model
  );
  assert.ok(parsed);
  const { response } = translateNonStreamingClientResponse({
    responseBody: parsed.body,
    responsePayloadFormat: parsed.format,
    clientResponseFormat: FORMATS.OPENAI,
    sourceFormat: FORMATS.OPENAI,
    provider: "gemini",
    model,
    requestBody: body,
    clientRequestBody: body,
    responseToolNameMap: null,
    requestToolIdentityMap: null,
    reasoningCacheScope: null,
    phase: "final",
  } as Parameters<typeof translateNonStreamingClientResponse>[0]);
  assert.deepEqual(JSON.parse(calls(response)[0].function.arguments), args);
});

test("parallel calls and two completed tool-result rounds retain their arguments", () => {
  const messages: unknown[] = [{ role: "user", content: "Prepare two projects" }];
  for (let round = 0; round < 2; round++) {
    const response = {
      candidates: [
        {
          content: {
            parts: [0, 1].map((index) => ({
              thoughtSignature: "TEST_SIGNATURE_" + "B".repeat(80),
              functionCall: {
                id: `call_${round}_${index}`,
                name: "project_manager",
                args: { ...args, params: { ...args.params, name: `Project ${round}-${index}` } },
              },
            })),
          },
          finishReason: "STOP",
        },
      ],
    };
    const returned = calls(
      translateNonStreamingResponse(
        response,
        FORMATS.GEMINI,
        FORMATS.OPENAI,
        null,
        null,
        false,
        tools,
        { provider: "gemini" }
      )
    );
    assert.equal(returned.length, 2);
    messages.push({ role: "assistant", content: null, tool_calls: returned });
    for (const call of returned)
      messages.push({
        role: "tool",
        tool_call_id: call.id,
        content: JSON.stringify({ success: true }),
      });
    const translated = translateRequest(
      FORMATS.OPENAI,
      FORMATS.GEMINI,
      model,
      { messages, tools },
      false,
      null,
      "gemini"
    );
    type Part = { functionCall?: { args: unknown }; functionResponse?: unknown };
    const parts = (translated as { contents: Array<{ parts: Part[] }> }).contents.flatMap(
      (content) => content.parts
    );
    const historicalCalls = parts.filter((part) => part.functionCall);
    assert.equal(historicalCalls.length, (round + 1) * 2);
    assert.equal(parts.filter((part) => part.functionResponse).length, (round + 1) * 2);
    assert.deepEqual(
      historicalCalls.at(-1)?.functionCall?.args,
      JSON.parse(returned[1].function.arguments)
    );
  }
});

test("Translator preview and executor-bound request have identical schemas", async () => {
  const translated = translateRequest(
    FORMATS.OPENAI,
    FORMATS.GEMINI,
    model,
    body,
    true,
    null,
    "gemini"
  );
  const runtime = new DefaultExecutor("gemini").transformRequest(model, translated, true, {});
  assert.deepEqual(
    declarations(runtime),
    declarations(openaiToGeminiRequest(model, body, true, { _provider: "gemini" }))
  );
  for (const step of ["direct", 3]) {
    const response = await preview(
      new Request("http://omniroute.local/api/translator/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          step,
          provider: "gemini",
          sourceFormat: "openai",
          targetFormat: "gemini",
          body: { ...body, model },
        }),
      })
    );
    assert.equal(response.status, 200);
    const data = await response.json();
    assert.deepEqual(
      declarations(step === "direct" ? data.result : data.result.body),
      declarations(runtime)
    );
  }
});

test("Antigravity envelope keeps the legacy cleaner and placeholder", () => {
  const result = openaiToAntigravityRequest(model, body, false, {
    projectId: "test-project",
    _provider: "antigravity",
  });
  const declaration = declarations((result as { request: unknown }).request)[0];
  assert.equal(declaration.parametersJsonSchema, undefined);
  assert.deepEqual((declaration.parameters as typeof schema).properties.params, {
    type: "object",
    properties: {
      reason: { type: "string", description: "Brief explanation of why you are calling this tool" },
    },
    required: ["reason"],
  });
});

test("Vertex and unspecified providers keep the legacy parameter representation", () => {
  for (const provider of ["vertex", "vertex-partner", "gemini-cli", null]) {
    const translated = translateRequest(
      FORMATS.OPENAI,
      FORMATS.GEMINI,
      model,
      body,
      false,
      null,
      provider
    );
    const declaration = declarations(translated)[0];
    assert.equal(declaration.parametersJsonSchema, undefined);
    assert.ok(declaration.parameters);
  }
});
