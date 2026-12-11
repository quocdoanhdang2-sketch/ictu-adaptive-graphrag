export type AblationMode =
  | "full_system"
  | "adaptive_graph_no_verify"
  | "adaptive_only"
  | "static_graph"
  | "naive_rag";

export interface TraceStep {
  step: string;
  latency_ms?: number;
  skills_invoked?: string[];
  decision?: string;
  retry_count?: number;
  chunks_retrieved?: number;
  [key: string]: unknown;
}

export interface SubgraphPayload {
  nodes: Array<{ id: string; label: string; title: string; doc_id?: string }>;
  edges: Array<{ source: string; target: string; type: string }>;
}

export interface ChatResponse {
  session_id: string;
  final_answer: string;
  citations: string[];
  strategy: string;
  retry_count: number;
  verification_passed: boolean;
  confidence_score: number;
  cache_hit: boolean;
  latency_by_node: Record<string, number>;
  total_tokens: Record<string, number>;
  trace_logs: TraceStep[];
  subgraph: SubgraphPayload;
}

export interface CreditAuditResponse {
  program_type: string;
  required_credits: number;
  completed_credits: number;
  remaining_credits: number;
  progress_pct: number;
  cpa_4: number;
  english_exit_met: boolean;
  defense_eligible: boolean;
  graduation_eligible: boolean;
  warnings: string[];
  recommendations: string[];
}

export async function streamChat(
  payload: {
    query: string;
    session_id: string;
    ablation_mode: AblationMode;
    user_profile: Record<string, string>;
  },
  onStep: (step: TraceStep) => void,
  onFinal: (resp: ChatResponse) => void
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Backend HTTP ${res.status}: ${await res.text()}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() ?? "";

    for (const raw of chunks) {
      let eventName = "message";
      let dataLine = "";
      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      }
      if (!dataLine) continue;
      const parsed = JSON.parse(dataLine);
      if (eventName === "step") onStep(parsed as TraceStep);
      if (eventName === "final") onFinal(parsed as ChatResponse);
    }
  }
}

export async function auditCredits(payload: {
  completed_credits: number;
  cpa_4: number;
  program_type: string;
  english_exit_met: boolean;
  failed_credits: number;
}): Promise<CreditAuditResponse> {
  const res = await fetch("/api/audit-credits", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as CreditAuditResponse;
}

export async function fetchEscalations(): Promise<{ count: number; tickets: Array<Record<string, unknown>> }> {
  const res = await fetch("/api/escalations");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as { count: number; tickets: Array<Record<string, unknown>> };
}

export async function fetchAnalytics(): Promise<Record<string, unknown>> {
  const res = await fetch("/api/analytics");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as Record<string, unknown>;
}
