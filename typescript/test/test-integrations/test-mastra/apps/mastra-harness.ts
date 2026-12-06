import { Mastra } from "@mastra/core/mastra";
import { Observability } from "@mastra/observability";
import type { BenchEvalExporter } from "@/integrations/mastra";

export function buildMastra(
  exporter: BenchEvalExporter,
  config: Record<string, any>,
) {
  return new Mastra({
    ...config,
    observability: new Observability({
      configs: {
        bencheval: {
          serviceName: "bencheval-mastra-test",
          exporters: [exporter],
        },
      },
    }),
  });
}
