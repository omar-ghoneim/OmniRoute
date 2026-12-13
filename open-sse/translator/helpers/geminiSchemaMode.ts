/** Only Google's native AI Studio provider opts into the JSON Schema wire format. */
export function usesGeminiJsonSchema(provider: unknown): boolean {
  return provider === "gemini";
}

export type GeminiToolSchemaMode = "legacy" | "json-schema";
