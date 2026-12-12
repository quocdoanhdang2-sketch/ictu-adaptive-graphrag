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
  prompt_version?: string;
  decision?: string;
  retry_count?: number;
  chunks_retrieved?: number;
  [key: string]: unknown;
}

export interface SubgraphNode {
  id: string;
  label: string;
  title: string;
  doc_id?: string;
  sources?: string[];
  description?: string;
}

export interface SubgraphEdge {
  source: string;
  target: string;
  type: string;
}

export interface SubgraphPayload {
  nodes: SubgraphNode[];
  edges: SubgraphEdge[];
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

export interface AdvisorySummary {
  student_id: string;
  credits_remaining: number;
  english_cert_status: string;
  is_warned: boolean;
  is_expelled: boolean;
  scholarship_eligible: boolean;
  scholarship_tier: string | null;
}

export interface AdviseResponse {
  student_id: string;
  session_id: string;
  final_answer: string;
  citations: string[];
  strategy: string;
  confidence_score: number;
  user_profile: Record<string, string>;
  calculation_notes: string[];
  advisory_summary: AdvisorySummary;
}

export interface RegulationAmendment {
  newer_id: string;
  newer_title: string;
  action: string;
  older_id: string;
  older_title: string;
}

export interface RegulationDiffResponse {
  count: number;
  amendments: RegulationAmendment[];
  markdown: string;
}

export interface EscalationChunk {
  node_id?: string;
  breadcrumb?: string;
  content?: string;
}

export interface EscalationTicket {
  ticket_id: string;
  student_id?: string;
  query: string;
  bot_answer: string;
  confidence_score: number;
  retrieved_chunks?: EscalationChunk[];
  status: string;
  created_at: string;
  resolved_at?: string | null;
  officer_name?: string | null;
  official_answer?: string | null;
}

export interface EscalationsListResponse {
  count: number;
  tickets: EscalationTicket[];
}

export interface ResolveEscalationPayload {
  official_answer: string;
  officer_name: string;
  citations: string[];
}

export interface ResolveEscalationResponse {
  ticket_id: string;
  faq_id: string;
  status: string;
  officer_name: string;
  official_answer: string;
  resolved_at: string;
}

export interface AnalyticsResponse {
  total_requests: number;
  topic_distribution?: Record<string, number>;
  strategy_distribution?: Record<string, number>;
  honest_fallback_rate: number;
  avg_confidence_score?: number;
  avg_citation_grounding_rate?: number;
  citation_drift_alert?: boolean;
  latency_ms_p50?: number;
  latency_ms_p95?: number;
  avg_latency_ms?: number;
  cache_hit_rate?: number;
  avg_tokens?: number;
  [key: string]: unknown;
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
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return (await res.json()) as CreditAuditResponse;
}

export async function adviseStudent(payload: {
  student_id: string;
  query: string;
  session_id?: string;
  ablation_mode?: AblationMode;
}): Promise<AdviseResponse> {
  const res = await fetch("/api/advise", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      student_id: payload.student_id.trim(),
      query: payload.query.trim(),
      session_id: payload.session_id ?? "sis_web_session",
      ablation_mode: payload.ablation_mode ?? "full_system",
    }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return (await res.json()) as AdviseResponse;
}

export async function fetchRegulationDiff(
  keyword: string,
  limit = 10
): Promise<RegulationDiffResponse> {
  const params = new URLSearchParams({
    keyword: keyword.trim(),
    limit: String(limit),
  });
  const res = await fetch(`/api/regulation-diff?${params.toString()}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return (await res.json()) as RegulationDiffResponse;
}

export async function fetchEscalations(): Promise<EscalationsListResponse> {
  const res = await fetch("/api/escalations");
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return (await res.json()) as EscalationsListResponse;
}

export async function resolveEscalation(
  ticketId: string,
  payload: ResolveEscalationPayload
): Promise<ResolveEscalationResponse> {
  const res = await fetch(`/api/escalations/${encodeURIComponent(ticketId)}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return (await res.json()) as ResolveEscalationResponse;
}

export async function fetchAnalytics(): Promise<AnalyticsResponse> {
  const res = await fetch("/api/analytics");
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return (await res.json()) as AnalyticsResponse;
}
