import { FormEvent, useMemo, useState } from "react";
import {
  AblationMode,
  AdviseResponse,
  adviseStudent,
  AnalyticsResponse,
  auditCredits,
  ChatResponse,
  CreditAuditResponse,
  EscalationsListResponse,
  EscalationTicket,
  fetchAnalytics,
  fetchEscalations,
  fetchRegulationDiff,
  RegulationDiffResponse,
  resolveEscalation,
  streamChat,
  SubgraphNode,
  SubgraphPayload,
  TraceStep,
} from "./api";

type TabId = "chat" | "trace" | "sis" | "admin";

interface ChatItem {
  role: "user" | "assistant";
  content: string;
  meta?: ChatResponse;
}

interface ResolveFormDraft {
  official_answer: string;
  officer_name: string;
  citations: string;
}

const AGENT_STAGES: Array<{ key: string; label: string; color: string }> = [
  { key: "router", label: "Router", color: "#38bdf8" },
  { key: "retriever", label: "Retriever", color: "#818cf8" },
  { key: "hypothesis", label: "Hypothesis", color: "#2dd4bf" },
  { key: "verifier", label: "Verifier", color: "#22c55e" },
];

function truncateText(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, Math.max(0, maxLen - 1)).trimEnd()}…`;
}

function formatPercent(val: number | undefined): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "0.0%";
  const pct = val <= 1 ? val * 100 : val;
  return `${pct.toFixed(1)}%`;
}

function formatDateTime(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("vi-VN");
}

function AgentLatencyTimeline({ response }: { response: ChatResponse }) {
  const [showRawTrace, setShowRawTrace] = useState(false);

  const stageDetails = useMemo(() => {
    const logs = response.trace_logs ?? [];
    const latencies = response.latency_by_node ?? {};

    const items = AGENT_STAGES.map((stage) => {
      const matchingLogs = logs.filter(
        (l) => String(l.step ?? "").toLowerCase() === stage.key
      );
      const summedFromLogs = matchingLogs.reduce(
        (acc, item) => acc + (typeof item.latency_ms === "number" ? item.latency_ms : 0),
        0
      );
      const latencyMs =
        typeof latencies[stage.key] === "number"
          ? latencies[stage.key]
          : summedFromLogs;

      const skills = Array.from(
        new Set(
          matchingLogs.flatMap((l) =>
            Array.isArray(l.skills_invoked) ? l.skills_invoked.map(String) : []
          )
        )
      );

      let promptVersion: string | undefined;
      let decision: string | undefined;
      let chunksRetrieved: number | undefined;
      for (const l of matchingLogs) {
        if (typeof l.prompt_version === "string" && l.prompt_version.trim()) {
          promptVersion = l.prompt_version;
        }
        if (typeof l.decision === "string" && l.decision.trim()) {
          decision = l.decision;
        }
        if (typeof l.chunks_retrieved === "number") {
          chunksRetrieved = l.chunks_retrieved;
        }
      }

      return {
        ...stage,
        latencyMs,
        skills,
        promptVersion,
        decision,
        chunksRetrieved,
        executed: matchingLogs.length > 0 || latencyMs > 0,
      };
    });

    const totalMs = items.reduce((acc, it) => acc + it.latencyMs, 0);
    return { items, totalMs };
  }, [response]);

  return (
    <div className="trace-section">
      <div className="section-head">
        <div>
          <h3>Chuỗi suy luận 4 Tác tử (Latency Timeline)</h3>
          <p className="muted-sm">
            Chiến lược: <strong>{response.strategy}</strong> · Retry:{" "}
            <strong>{response.retry_count}/2</strong> · Tổng độ trễ:{" "}
            <strong>{Math.round(stageDetails.totalMs)} ms</strong>
            {response.cache_hit ? " · Cache Hit" : ""}
          </p>
        </div>
        <button
          type="button"
          className="btn-ghost"
          onClick={() => setShowRawTrace((v) => !v)}
        >
          {showRawTrace ? "Ẩn Trace JSON" : "Xem Trace JSON thô"}
        </button>
      </div>

      <div className="timeline-bar" role="img" aria-label="Biểu đồ tỷ trọng độ trễ 4 tác tử">
        {stageDetails.items.map((st) => {
          const pct =
            stageDetails.totalMs > 0
              ? Math.max((st.latencyMs / stageDetails.totalMs) * 100, st.executed ? 6 : 0)
              : st.executed
              ? 25
              : 0;
          if (pct <= 0) return null;
          return (
            <div
              key={st.key}
              className="timeline-segment"
              style={{ width: `${pct}%`, background: st.color }}
              title={`${st.label}: ${Math.round(st.latencyMs)} ms`}
            >
              {pct >= 14 ? `${st.label} ${Math.round(st.latencyMs)}ms` : ""}
            </div>
          );
        })}
      </div>

      <div className="agent-flow">
        {stageDetails.items.map((st, idx) => (
          <div key={st.key} className="agent-flow-item">
            <div className={`agent-card ${st.executed ? "executed" : "skipped"}`}>
              <div className="agent-card-top">
                <span className="agent-dot" style={{ background: st.color }} />
                <strong>{st.label}</strong>
                <span className="agent-latency">
                  {st.executed ? `${Math.round(st.latencyMs)} ms` : "Bỏ qua"}
                </span>
              </div>
              <div className="meta-row">
                {st.promptVersion && (
                  <span className="badge badge-prompt">prompt: {st.promptVersion}</span>
                )}
                {st.decision && <span className="badge ok">{st.decision}</span>}
                {typeof st.chunksRetrieved === "number" && (
                  <span className="badge">{st.chunksRetrieved} chunks</span>
                )}
              </div>
              {st.skills.length > 0 && (
                <div className="skills-list">
                  {st.skills.map((sk) => (
                    <span key={sk} className="skill-pill">
                      {sk}
                    </span>
                  ))}
                </div>
              )}
            </div>
            {idx < stageDetails.items.length - 1 && (
              <span className="flow-arrow" aria-hidden="true">
                →
              </span>
            )}
          </div>
        ))}
      </div>

      {showRawTrace && (
        <pre className="code-block" style={{ marginTop: 12 }}>
          {JSON.stringify(response.trace_logs, null, 2)}
        </pre>
      )}
    </div>
  );
}

interface PositionedNode {
  node: SubgraphNode;
  x: number;
  y: number;
  w: number;
  h: number;
  isKhoan: boolean;
}

function SubgraphViewer({ subgraph }: { subgraph: SubgraphPayload }) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [showRawJson, setShowRawJson] = useState(false);

  const layout = useMemo(() => {
    const nodes = subgraph.nodes ?? [];
    const edges = subgraph.edges ?? [];
    const khoanNodes = nodes.filter((n) => n.label === "Khoan");
    const entityNodes = nodes.filter((n) => n.label !== "Khoan");

    const positioned: PositionedNode[] = [];
    const posMap = new Map<string, PositionedNode>();

    const svgWidth = 780;
    const topPad = 48;
    const rowGap = 78;

    if (khoanNodes.length > 0 && entityNodes.length > 0) {
      const leftHeight = khoanNodes.length * rowGap;
      const rightHeight = entityNodes.length * rowGap;
      const contentH = Math.max(leftHeight, rightHeight, 220);

      khoanNodes.forEach((node, i) => {
        const y =
          topPad +
          ((i + 0.5) / khoanNodes.length) * contentH;
        const p: PositionedNode = { node, x: 185, y, w: 230, h: 52, isKhoan: true };
        positioned.push(p);
        posMap.set(node.id, p);
      });

      entityNodes.forEach((node, i) => {
        const y =
          topPad +
          ((i + 0.5) / entityNodes.length) * contentH;
        const p: PositionedNode = { node, x: 605, y, w: 215, h: 42, isKhoan: false };
        positioned.push(p);
        posMap.set(node.id, p);
      });

      return {
        svgWidth,
        svgHeight: Math.max(300, Math.round(contentH + topPad * 2)),
        positioned,
        posMap,
        edges,
      };
    }

    // Single-type layout (2 balanced columns)
    const all = khoanNodes.length > 0 ? khoanNodes : entityNodes;
    const leftCount = Math.ceil(all.length / 2);
    const rightCount = all.length - leftCount;
    const maxRows = Math.max(leftCount, rightCount, 1);
    const contentH = Math.max(maxRows * rowGap, 180);

    all.forEach((node, idx) => {
      const isLeft = idx < leftCount;
      const colIdx = isLeft ? idx : idx - leftCount;
      const colTotal = isLeft ? leftCount : Math.max(rightCount, 1);
      const x = isLeft ? 205 : 575;
      const y = topPad + ((colIdx + 0.5) / colTotal) * contentH;
      const isKhoan = node.label === "Khoan";
      const p: PositionedNode = {
        node,
        x,
        y,
        w: isKhoan ? 230 : 215,
        h: isKhoan ? 52 : 42,
        isKhoan,
      };
      positioned.push(p);
      posMap.set(node.id, p);
    });

    return {
      svgWidth,
      svgHeight: Math.max(280, Math.round(contentH + topPad * 2)),
      positioned,
      posMap,
      edges,
    };
  }, [subgraph]);

  const activeId = hoveredId ?? selectedId;
  const activeNode = activeId ? layout.posMap.get(activeId)?.node ?? null : null;

  const activeConnections = useMemo(() => {
    if (!activeId) return { incoming: [], outgoing: [] };
    const incoming = layout.edges.filter((e) => e.target === activeId);
    const outgoing = layout.edges.filter((e) => e.source === activeId);
    return { incoming, outgoing };
  }, [activeId, layout.edges]);

  function edgeColor(edgeType: string): string {
    const t = edgeType.toUpperCase();
    if (t.includes("NGOAI_LE")) return "#f59e0b";
    if (t.includes("THAM_CHIEU")) return "#38bdf8";
    if (t.includes("SUA_DOI")) return "#f472b6";
    return "#2dd4bf";
  }

  return (
    <div className="subgraph-section">
      <div className="section-head">
        <div>
          <h3>Đồ thị con Tri thức (Interactive SVG Subgraph)</h3>
          <div className="graph-legend">
            <span className="legend-item">
              <span className="legend-swatch swatch-khoan" />
              Khoan ({layout.positioned.filter((p) => p.isKhoan).length})
            </span>
            <span className="legend-item">
              <span className="legend-swatch swatch-entity" />
              SemanticEntity ({layout.positioned.filter((p) => !p.isKhoan).length})
            </span>
            <span className="legend-item muted-sm">
              {layout.edges.length} cạnh quan hệ · Di chuột hoặc nhấp node để xem chi tiết
            </span>
          </div>
        </div>
        <button
          type="button"
          className="btn-ghost"
          onClick={() => setShowRawJson((v) => !v)}
        >
          {showRawJson ? "Ẩn JSON thô" : "Xem JSON thô"}
        </button>
      </div>

      {layout.positioned.length === 0 ? (
        <p className="muted-sm">
          Truy vấn này không có nút đồ thị con nào được trích xuất (có thể ở chế độ DIRECT hoặc Naive RAG).
        </p>
      ) : (
        <div className="graph-canvas-wrap">
          <svg
            className="graph-svg"
            viewBox={`0 0 ${layout.svgWidth} ${layout.svgHeight}`}
            role="img"
            aria-label="Đồ thị con tri thức Neo4j"
          >
            <defs>
              <marker
                id="arrow-blue"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
              </marker>
              <marker
                id="arrow-amber"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b" />
              </marker>
              <marker
                id="arrow-teal"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#2dd4bf" />
              </marker>
              <marker
                id="arrow-pink"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#f472b6" />
              </marker>
            </defs>

            {/* Directed labeled edges */}
            {layout.edges.map((edge, idx) => {
              const src = layout.posMap.get(edge.source);
              const tgt = layout.posMap.get(edge.target);
              if (!src || !tgt) return null;

              const sameCol = Math.abs(src.x - tgt.x) < 20;
              let x1 = src.x;
              let y1 = src.y;
              let x2 = tgt.x;
              let y2 = tgt.y;
              let cx: number;
              let cy: number;

              if (sameCol) {
                const side = src.x < layout.svgWidth / 2 ? -1 : 1;
                x1 = src.x + (side * src.w) / 2;
                x2 = tgt.x + (side * tgt.w) / 2;
                cx = x1 + side * 62;
                cy = (y1 + y2) / 2;
              } else {
                const dir = tgt.x > src.x ? 1 : -1;
                x1 = src.x + (dir * src.w) / 2;
                x2 = tgt.x - (dir * tgt.w) / 2;
                cx = (x1 + x2) / 2;
                cy = (y1 + y2) / 2 + ((idx % 2 === 0 ? -1 : 1) * 14);
              }

              const mx = 0.25 * x1 + 0.5 * cx + 0.25 * x2;
              const my = 0.25 * y1 + 0.5 * cy + 0.25 * y2;
              const color = edgeColor(edge.type);
              const markerId =
                color === "#f59e0b"
                  ? "url(#arrow-amber)"
                  : color === "#38bdf8"
                  ? "url(#arrow-blue)"
                  : color === "#f472b6"
                  ? "url(#arrow-pink)"
                  : "url(#arrow-teal)";

              const isRelated =
                !activeId || edge.source === activeId || edge.target === activeId;
              const labelText = truncateText(edge.type, 18);
              const labelW = Math.max(66, labelText.length * 6.4 + 14);

              return (
                <g
                  key={`${edge.source}-${edge.target}-${idx}`}
                  opacity={isRelated ? 0.95 : 0.22}
                >
                  <path
                    d={`M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}`}
                    fill="none"
                    stroke={color}
                    strokeWidth={activeId && isRelated ? 2.4 : 1.7}
                    markerEnd={markerId}
                  />
                  <rect
                    x={mx - labelW / 2}
                    y={my - 10}
                    width={labelW}
                    height={19}
                    rx={9}
                    fill="#0f172a"
                    stroke={color}
                    strokeWidth={1}
                  />
                  <text
                    x={mx}
                    y={my + 3}
                    textAnchor="middle"
                    fill={color}
                    fontSize="10"
                    fontWeight="600"
                  >
                    {labelText}
                  </text>
                </g>
              );
            })}

            {/* Nodes */}
            {layout.positioned.map((p) => {
              const isSelected = selectedId === p.node.id;
              const isHovered = hoveredId === p.node.id;
              const isConnected =
                !activeId ||
                p.node.id === activeId ||
                layout.edges.some(
                  (e) =>
                    (e.source === activeId && e.target === p.node.id) ||
                    (e.target === activeId && e.source === p.node.id)
                );

              const fill = p.isKhoan ? "#172554" : "#134e4a";
              const stroke = isSelected || isHovered
                ? "#f8fafc"
                : p.isKhoan
                ? "#38bdf8"
                : "#2dd4bf";

              return (
                <g
                  key={p.node.id}
                  className="graph-node"
                  opacity={isConnected ? 1 : 0.35}
                  transform={`translate(${p.x - p.w / 2}, ${p.y - p.h / 2})`}
                  onMouseEnter={() => setHoveredId(p.node.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  onClick={() =>
                    setSelectedId((prev) => (prev === p.node.id ? null : p.node.id))
                  }
                  role="button"
                  tabIndex={0}
                  onKeyDown={(ev) => {
                    if (ev.key === "Enter" || ev.key === " ") {
                      ev.preventDefault();
                      setSelectedId((prev) => (prev === p.node.id ? null : p.node.id));
                    }
                  }}
                >
                  <rect
                    width={p.w}
                    height={p.h}
                    rx={p.isKhoan ? 10 : p.h / 2}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={isSelected || isHovered ? 2.5 : 1.5}
                  />
                  <text
                    x={p.w / 2}
                    y={p.isKhoan ? 20 : 17}
                    textAnchor="middle"
                    fill={p.isKhoan ? "#7dd3fc" : "#5eead4"}
                    fontSize="10"
                    fontWeight="700"
                  >
                    {truncateText(p.node.label, 24)}
                  </text>
                  <text
                    x={p.w / 2}
                    y={p.isKhoan ? 38 : 32}
                    textAnchor="middle"
                    fill="#f8fafc"
                    fontSize="11.5"
                    fontWeight="500"
                  >
                    {truncateText(p.node.title || p.node.id, 28)}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      )}

      {/* Node Detail Inspector */}
      <div className="node-inspector">
        {!activeNode ? (
          <p className="muted-sm" style={{ margin: 0 }}>
            Di chuột hoặc nhấp vào một nút trên đồ thị để xem thông tin chi tiết (`id`, `doc_id`, nguồn truy xuất, cạnh liên kết).
          </p>
        ) : (
          <div>
            <div className="inspector-header">
              <span className={`badge ${activeNode.label === "Khoan" ? "" : "badge-teal"}`}>
                {activeNode.label}
              </span>
              <strong>{activeNode.title || activeNode.id}</strong>
              {selectedId === activeNode.id && (
                <button
                  type="button"
                  className="btn-ghost btn-xs"
                  onClick={() => setSelectedId(null)}
                >
                  Bỏ ghim
                </button>
              )}
            </div>
            <div className="inspector-meta">
              <span>
                <strong>Node ID:</strong> <code>{activeNode.id}</code>
              </span>
              {activeNode.doc_id && (
                <span>
                  <strong>Văn bản:</strong> <code>{activeNode.doc_id}</code>
                </span>
              )}
            </div>
            {activeNode.description && (
              <p className="muted-sm" style={{ margin: "6px 0" }}>
                {activeNode.description}
              </p>
            )}
            {activeNode.sources && activeNode.sources.length > 0 && (
              <div className="meta-row">
                {activeNode.sources.map((src, i) => (
                  <span key={i} className="skill-pill">
                    {src}
                  </span>
                ))}
              </div>
            )}
            {(activeConnections.outgoing.length > 0 ||
              activeConnections.incoming.length > 0) && (
              <div className="inspector-edges">
                {activeConnections.outgoing.map((e, i) => (
                  <span key={`out-${i}`} className="badge">
                    → {e.type} → {truncateText(layout.posMap.get(e.target)?.node.title ?? e.target, 32)}
                  </span>
                ))}
                {activeConnections.incoming.map((e, i) => (
                  <span key={`in-${i}`} className="badge">
                    ← {e.type} ← {truncateText(layout.posMap.get(e.source)?.node.title ?? e.source, 32)}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {showRawJson && (
        <pre className="code-block" style={{ marginTop: 12 }}>
          {JSON.stringify(subgraph, null, 2)}
        </pre>
      )}
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<TabId>("chat");
  const [query, setQuery] = useState("");
  const [ablationMode, setAblationMode] = useState<AblationMode>("full_system");
  const [programType, setProgramType] = useState("dai_tra");
  const [cohort, setCohort] = useState("K23");
  const [messages, setMessages] = useState<ChatItem[]>([]);
  const [liveSteps, setLiveSteps] = useState<TraceStep[]>([]);
  const [lastResponse, setLastResponse] = useState<ChatResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Tab 3: SIS Credit Audit state
  const [completedCredits, setCompletedCredits] = useState(96);
  const [cpa4, setCpa4] = useState(3.15);
  const [failedCredits, setFailedCredits] = useState(0);
  const [englishMet, setEnglishMet] = useState(true);
  const [auditRes, setAuditRes] = useState<CreditAuditResponse | null>(null);

  // Tab 3: Personalized Advisory (/api/advise) state
  const [adviseStudentId, setAdviseStudentId] = useState("DTC235100001");
  const [adviseQuery, setAdviseQuery] = useState(
    "Tình trạng học vụ, nguy cơ cảnh báo và điều kiện học bổng của em hiện tại thế nào?"
  );
  const [adviseLoading, setAdviseLoading] = useState(false);
  const [adviseRes, setAdviseRes] = useState<AdviseResponse | null>(null);
  const [adviseError, setAdviseError] = useState<string | null>(null);

  // Tab 3: Regulation Diff (/api/regulation-diff) state
  const [diffKeyword, setDiffKeyword] = useState("");
  const [diffLoading, setDiffLoading] = useState(false);
  const [diffRes, setDiffRes] = useState<RegulationDiffResponse | null>(null);
  const [diffError, setDiffError] = useState<string | null>(null);

  // Tab 4: Admin Portal state
  const [escalations, setEscalations] = useState<EscalationsListResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [adminLoading, setAdminLoading] = useState(false);
  const [ticketFilter, setTicketFilter] = useState<"all" | "open" | "resolved">("all");
  const [resolveDrafts, setResolveDrafts] = useState<Record<string, ResolveFormDraft>>({});
  const [resolvingTicketId, setResolvingTicketId] = useState<string | null>(null);
  const [resolveFeedback, setResolveFeedback] = useState<Record<string, string>>({});
  const [showRawAnalytics, setShowRawAnalytics] = useState(false);
  const [showRawEscalations, setShowRawEscalations] = useState(false);

  async function handleSend(e: FormEvent) {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || loading) return;
    setErrorMsg(null);
    setLoading(true);
    setLiveSteps([]);
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setQuery("");

    try {
      await streamChat(
        {
          query: trimmed,
          session_id: "web_react_session",
          ablation_mode: ablationMode,
          user_profile: { program_type: programType, cohort },
        },
        (step) => setLiveSteps((prev) => [...prev, step]),
        (resp) => {
          setLastResponse(resp);
          setMessages((prev) => [
            ...prev,
            { role: "assistant", content: resp.final_answer, meta: resp },
          ]);
        }
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleAudit(e: FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    try {
      const res = await auditCredits({
        completed_credits: completedCredits,
        cpa_4: cpa4,
        program_type: programType,
        english_exit_met: englishMet,
        failed_credits: failedCredits,
      });
      setAuditRes(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleAdvise(e: FormEvent) {
    e.preventDefault();
    if (!adviseStudentId.trim() || !adviseQuery.trim() || adviseLoading) return;
    setAdviseError(null);
    setAdviseLoading(true);
    try {
      const res = await adviseStudent({
        student_id: adviseStudentId,
        query: adviseQuery,
        ablation_mode: ablationMode,
      });
      setAdviseRes(res);
    } catch (err) {
      setAdviseError(err instanceof Error ? err.message : String(err));
    } finally {
      setAdviseLoading(false);
    }
  }

  async function handleRegulationDiff(e: FormEvent) {
    e.preventDefault();
    if (diffLoading) return;
    setDiffError(null);
    setDiffLoading(true);
    try {
      const res = await fetchRegulationDiff(diffKeyword, 15);
      setDiffRes(res);
    } catch (err) {
      setDiffError(err instanceof Error ? err.message : String(err));
    } finally {
      setDiffLoading(false);
    }
  }

  async function loadAdminData() {
    setErrorMsg(null);
    setAdminLoading(true);
    try {
      const [esc, ana] = await Promise.all([fetchEscalations(), fetchAnalytics()]);
      setEscalations(esc);
      setAnalytics(ana);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setAdminLoading(false);
    }
  }

  function getDraft(ticketId: string): ResolveFormDraft {
    return (
      resolveDrafts[ticketId] ?? {
        official_answer: "",
        officer_name: "Cán bộ Phòng Đào tạo ICTU",
        citations: "",
      }
    );
  }

  function updateDraft(ticketId: string, patch: Partial<ResolveFormDraft>) {
    setResolveDrafts((prev) => ({
      ...prev,
      [ticketId]: {
        ...getDraft(ticketId),
        ...patch,
      },
    }));
  }

  async function handleResolveTicket(e: FormEvent, ticket: EscalationTicket) {
    e.preventDefault();
    const draft = getDraft(ticket.ticket_id);
    if (!draft.official_answer.trim() || resolvingTicketId) return;

    setErrorMsg(null);
    setResolvingTicketId(ticket.ticket_id);
    try {
      const parsedCitations = draft.citations
        .split(",")
        .map((c) => c.trim())
        .filter(Boolean);

      const resolved = await resolveEscalation(ticket.ticket_id, {
        official_answer: draft.official_answer.trim(),
        officer_name: draft.officer_name.trim() || "Cán bộ Phòng Đào tạo ICTU",
        citations: parsedCitations,
      });

      setResolveFeedback((prev) => ({
        ...prev,
        [ticket.ticket_id]: `Đã duyệt phiếu ${resolved.ticket_id} và đồng bộ Verified FAQ (${resolved.faq_id}).`,
      }));
      await loadAdminData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setResolvingTicketId(null);
    }
  }

  const filteredTickets = useMemo(() => {
    const all = escalations?.tickets ?? [];
    if (ticketFilter === "all") return all;
    return all.filter((t) => t.status.toLowerCase() === ticketFilter);
  }, [escalations, ticketFilter]);

  const openTicketCount = useMemo(
    () => (escalations?.tickets ?? []).filter((t) => t.status.toLowerCase() === "open").length,
    [escalations]
  );

  const avgLatencyDisplay = useMemo(() => {
    if (!analytics) return "0 ms";
    const val =
      typeof analytics.avg_latency_ms === "number"
        ? analytics.avg_latency_ms
        : analytics.latency_ms_p50 ?? 0;
    return `${Math.round(val)} ms`;
  }, [analytics]);

  return (
    <div className="layout">
      <header className="topbar">
        <div className="brand">
          <h1>ICTU Adaptive GraphRAG</h1>
          <p>Multi-Agent GraphRAG + Hypothesis Verification (FastAPI SSE + React)</p>
        </div>
        <nav className="tabs" aria-label="Điều hướng chính">
          <button
            className={`tab-btn ${tab === "chat" ? "active" : ""}`}
            onClick={() => setTab("chat")}
          >
            1. Hỏi đáp Quy chế
          </button>
          <button
            className={`tab-btn ${tab === "trace" ? "active" : ""}`}
            onClick={() => setTab("trace")}
          >
            2. Trace 4 Agent &amp; Subgraph
          </button>
          <button
            className={`tab-btn ${tab === "sis" ? "active" : ""}`}
            onClick={() => setTab("sis")}
          >
            3. Tư vấn Tín chỉ (SIS)
          </button>
          <button
            className={`tab-btn ${tab === "admin" ? "active" : ""}`}
            onClick={() => {
              setTab("admin");
              void loadAdminData();
            }}
          >
            4. Cổng Cán bộ
          </button>
        </nav>
      </header>

      {errorMsg && (
        <div className="panel alert-error" style={{ marginBottom: 14 }}>
          <strong>Lỗi kết nối Backend:</strong> {errorMsg}
        </div>
      )}

      {/* TAB 1: CHAT */}
      {tab === "chat" && (
        <section className="panel">
          <div className="controls">
            <label>
              Chế độ Ablation
              <select
                value={ablationMode}
                onChange={(e) => setAblationMode(e.target.value as AblationMode)}
              >
                <option value="full_system">Full Multi-Agent (Ours)</option>
                <option value="adaptive_graph_no_verify">Adaptive Graph (No Verifier)</option>
                <option value="adaptive_only">Adaptive Only (No Graph)</option>
                <option value="static_graph">Static GraphRAG</option>
                <option value="naive_rag">Naive RAG</option>
              </select>
            </label>
            <label>
              Hệ đào tạo
              <select value={programType} onChange={(e) => setProgramType(e.target.value)}>
                <option value="dai_tra">Đại trà</option>
                <option value="co_che_dac_thu">Cơ chế đặc thù</option>
                <option value="ky_su">Kỹ sư (150 TC)</option>
              </select>
            </label>
            <label>
              Khóa sinh viên
              <select value={cohort} onChange={(e) => setCohort(e.target.value)}>
                <option value="K21">K21</option>
                <option value="K22">K22</option>
                <option value="K23">K23</option>
                <option value="K24">K24</option>
              </select>
            </label>
          </div>

          <div className="messages">
            {messages.length === 0 && (
              <p style={{ color: "var(--muted)" }}>
                Nhập câu hỏi quy chế ICTU (ví dụ: &ldquo;Sinh viên GPA 3.25 và ĐRL 75 có đủ điều
                kiện xét học bổng không?&rdquo;).
              </p>
            )}
            {messages.map((m, idx) => (
              <div key={idx} className={`msg ${m.role}`}>
                <div>{m.content}</div>
                {m.meta && (
                  <div className="meta-row">
                    <span className="badge">Router: {m.meta.strategy}</span>
                    <span className={`badge ${m.meta.verification_passed ? "ok" : "warn"}`}>
                      Verifier: {m.meta.verification_passed ? "PASS" : "FALLBACK"} (Conf{" "}
                      {m.meta.confidence_score.toFixed(2)})
                    </span>
                    <span className="badge">Retry: {m.meta.retry_count}/2</span>
                    {m.meta.citations.slice(0, 3).map((c, ci) => (
                      <span key={ci} className="badge">
                        {c}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {loading && liveSteps.length > 0 && (
              <div className="meta-row">
                {liveSteps.map((s, i) => (
                  <span key={i} className="badge">
                    {s.step} {s.latency_ms ? `(${Math.round(s.latency_ms)}ms)` : ""}
                  </span>
                ))}
              </div>
            )}
          </div>

          <form className="composer" onSubmit={handleSend}>
            <input
              type="text"
              placeholder="Đặt câu hỏi quy chế đào tạo ICTU..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              disabled={loading}
            />
            <button className="btn-primary" type="submit" disabled={loading}>
              {loading ? "Đang suy luận..." : "Gửi câu hỏi"}
            </button>
          </form>
        </section>
      )}

      {/* TAB 2: TRACE 4 AGENT & INTERACTIVE SVG SUBGRAPH */}
      {tab === "trace" && (
        <section className="stack-gap">
          {!lastResponse ? (
            <div className="panel">
              <h3>Nhật ký 4 Tác tử &amp; Đồ thị con Tri thức</h3>
              <p className="muted-sm">
                Chưa có truy vấn nào. Hãy gửi 1 câu hỏi ở tab <strong>1. Hỏi đáp Quy chế</strong>{" "}
                để xem biểu đồ độ trễ 4 tác tử và đồ thị SVG tương tác.
              </p>
            </div>
          ) : (
            <>
              <div className="panel">
                <AgentLatencyTimeline response={lastResponse} />
              </div>
              <div className="panel">
                <SubgraphViewer subgraph={lastResponse.subgraph} />
              </div>
            </>
          )}
        </section>
      )}

      {/* TAB 3: TƯ VẤN TÍN CHỈ (SIS) + PERSONALIZED ADVISE + REGULATION DIFF */}
      {tab === "sis" && (
        <section className="stack-gap">
          {/* 3.1 Graduation Credit Audit */}
          <div className="panel grid-2">
            <form onSubmit={handleAudit}>
              <h3>1. Kiểm toán Tín chỉ &amp; Điều kiện Tốt nghiệp</h3>
              <div className="controls">
                <label>
                  Tín chỉ đã tích lũy
                  <input
                    type="number"
                    value={completedCredits}
                    onChange={(e) => setCompletedCredits(Number(e.target.value))}
                  />
                </label>
                <label>
                  CPA (thang 4.0)
                  <input
                    type="number"
                    step="0.01"
                    value={cpa4}
                    onChange={(e) => setCpa4(Number(e.target.value))}
                  />
                </label>
                <label>
                  Tín chỉ điểm F chưa trả nợ
                  <input
                    type="number"
                    value={failedCredits}
                    onChange={(e) => setFailedCredits(Number(e.target.value))}
                  />
                </label>
                <label>
                  Chuẩn đầu ra Ngoại ngữ
                  <select
                    value={englishMet ? "yes" : "no"}
                    onChange={(e) => setEnglishMet(e.target.value === "yes")}
                  >
                    <option value="yes">Đã đạt</option>
                    <option value="no">Chưa đạt</option>
                  </select>
                </label>
              </div>
              <button className="btn-primary" type="submit">
                Kiểm toán Tín chỉ
              </button>
            </form>

            <div>
              <h3>Kết quả Phân tích Học vụ</h3>
              {!auditRes ? (
                <p className="muted-sm">
                  Bấm &ldquo;Kiểm toán Tín chỉ&rdquo; để xem đánh giá định lượng.
                </p>
              ) : (
                <div>
                  <p>
                    Tiến độ tích lũy:{" "}
                    <strong>
                      {auditRes.completed_credits}/{auditRes.required_credits} tín chỉ (
                      {auditRes.progress_pct}%)
                    </strong>
                  </p>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${auditRes.progress_pct}%` }} />
                  </div>
                  <div className="meta-row">
                    <span className={`badge ${auditRes.defense_eligible ? "ok" : "warn"}`}>
                      Làm ĐATN/KLTN: {auditRes.defense_eligible ? "Đủ điều kiện" : "Chưa đủ"}
                    </span>
                    <span className={`badge ${auditRes.graduation_eligible ? "ok" : "warn"}`}>
                      Xét Tốt nghiệp: {auditRes.graduation_eligible ? "Đủ điều kiện" : "Chưa đủ"}
                    </span>
                  </div>
                  {auditRes.warnings.length > 0 && (
                    <ul>
                      {auditRes.warnings.map((w, i) => (
                        <li key={i} style={{ color: "var(--warn)" }}>
                          {w}
                        </li>
                      ))}
                    </ul>
                  )}
                  {auditRes.recommendations.length > 0 && (
                    <ul>
                      {auditRes.recommendations.map((r, i) => (
                        <li key={i}>{r}</li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* 3.2 Personalized Academic Advisory (/api/advise) */}
          <div className="panel">
            <h3>2. Tư vấn Học vụ Cá nhân hóa (SIS + GraphRAG)</h3>
            <p className="muted-sm" style={{ marginTop: 0 }}>
              Tra cứu hồ sơ SIS theo mã sinh viên và kết hợp suy luận quy chế ICTU qua{" "}
              <code>POST /api/advise</code>.
            </p>
            <form onSubmit={handleAdvise} className="form-stack">
              <div className="controls">
                <label style={{ minWidth: 210 }}>
                  Mã sinh viên (student_id)
                  <input
                    type="text"
                    value={adviseStudentId}
                    onChange={(e) => setAdviseStudentId(e.target.value)}
                    placeholder="VD: DTC235100001"
                    required
                  />
                </label>
                <label style={{ flex: 1, minWidth: 260 }}>
                  Câu hỏi tư vấn cá nhân hóa
                  <input
                    type="text"
                    value={adviseQuery}
                    onChange={(e) => setAdviseQuery(e.target.value)}
                    placeholder="Nhập câu hỏi học vụ cho sinh viên..."
                    required
                  />
                </label>
              </div>
              <div className="inline-actions">
                <div className="quick-chips">
                  <span className="muted-sm">Mẫu SIS:</span>
                  {["DTC235100001", "DTC225100002", "DTC215100003"].map((sid) => (
                    <button
                      key={sid}
                      type="button"
                      className={`btn-ghost btn-xs ${adviseStudentId === sid ? "active-chip" : ""}`}
                      onClick={() => setAdviseStudentId(sid)}
                    >
                      {sid}
                    </button>
                  ))}
                </div>
                <button className="btn-primary" type="submit" disabled={adviseLoading}>
                  {adviseLoading ? "Đang phân tích hồ sơ..." : "Tư vấn Cá nhân hóa"}
                </button>
              </div>
            </form>

            {adviseError && <div className="inline-alert error">{adviseError}</div>}

            {adviseRes && (
              <div className="advisory-result">
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <span className="kpi-label">Mã sinh viên</span>
                    <strong className="kpi-value">{adviseRes.advisory_summary.student_id}</strong>
                    <span className="kpi-sub">
                      Hệ: {adviseRes.user_profile?.program_type ?? "—"} · Khóa{" "}
                      {adviseRes.user_profile?.cohort ?? "—"}
                    </span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Tín chỉ còn thiếu</span>
                    <strong className="kpi-value">
                      {adviseRes.advisory_summary.credits_remaining} TC
                    </strong>
                    <span className="kpi-sub">
                      Ngoại ngữ: {adviseRes.advisory_summary.english_cert_status}
                    </span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Cảnh báo học vụ</span>
                    <strong
                      className={`kpi-value ${
                        adviseRes.advisory_summary.is_expelled
                          ? "text-err"
                          : adviseRes.advisory_summary.is_warned
                          ? "text-warn"
                          : "text-ok"
                      }`}
                    >
                      {adviseRes.advisory_summary.is_expelled
                        ? "Nguy cơ thôi học"
                        : adviseRes.advisory_summary.is_warned
                        ? "Có cảnh báo"
                        : "An toàn"}
                    </strong>
                    <span className="kpi-sub">
                      Buộc thôi học: {adviseRes.advisory_summary.is_expelled ? "Có" : "Không"}
                    </span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Học bổng KKHT</span>
                    <strong
                      className={`kpi-value ${
                        adviseRes.advisory_summary.scholarship_eligible ? "text-ok" : "text-muted"
                      }`}
                    >
                      {adviseRes.advisory_summary.scholarship_eligible
                        ? adviseRes.advisory_summary.scholarship_tier || "Đủ điều kiện"
                        : "Chưa đủ ĐK"}
                    </strong>
                    <span className="kpi-sub">
                      Độ tin cậy: {(adviseRes.confidence_score * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>

                <div className="advisory-answer">
                  <h4>Nội dung Tư vấn Chi tiết</h4>
                  <div className="answer-body">{adviseRes.final_answer}</div>
                  {adviseRes.citations.length > 0 && (
                    <div className="meta-row" style={{ marginTop: 10 }}>
                      {adviseRes.citations.map((cit, i) => (
                        <span key={i} className="badge">
                          {cit}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* 3.3 Regulation Diff (/api/regulation-diff) */}
          <div className="panel">
            <h3>3. So sánh Biến động Quy chế (SUA_DOI_BO_SUNG)</h3>
            <p className="muted-sm" style={{ marginTop: 0 }}>
              Tra cứu các quyết định sửa đổi, bổ sung hoặc thay thế quy chế ICTU qua{" "}
              <code>GET /api/regulation-diff</code>.
            </p>
            <form className="composer" onSubmit={handleRegulationDiff}>
              <input
                type="text"
                placeholder="Nhập từ khóa quy chế (VD: tín chỉ, học bổng, tốt nghiệp — để trống để xem tất cả)..."
                value={diffKeyword}
                onChange={(e) => setDiffKeyword(e.target.value)}
              />
              <button className="btn-primary" type="submit" disabled={diffLoading}>
                {diffLoading ? "Đang tra cứu..." : "So sánh Quy chế"}
              </button>
            </form>

            {diffError && <div className="inline-alert error">{diffError}</div>}

            {diffRes && (
              <div style={{ marginTop: 14 }}>
                <p className="muted-sm">
                  Tìm thấy <strong>{diffRes.count}</strong> quan hệ sửa đổi/bổ sung.
                </p>
                {diffRes.amendments.length === 0 ? (
                  <p className="muted-sm">
                    Không có bản ghi sửa đổi/bổ sung phù hợp với từ khóa đã nhập.
                  </p>
                ) : (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Văn bản mới (newer_id)</th>
                          <th>Hành động (action)</th>
                          <th>Văn bản cũ bị ảnh hưởng (older_id)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {diffRes.amendments.map((row, i) => (
                          <tr key={`${row.newer_id}-${row.older_id}-${i}`}>
                            <td>
                              <strong>{row.newer_id || "—"}</strong>
                              {row.newer_title && row.newer_title !== row.newer_id && (
                                <div className="table-sub">{row.newer_title}</div>
                              )}
                            </td>
                            <td>
                              <span className="badge badge-teal">{row.action}</span>
                            </td>
                            <td>
                              <strong>{row.older_id || "—"}</strong>
                              {row.older_title && row.older_title !== row.older_id && (
                                <div className="table-sub">{row.older_title}</div>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>
      )}

      {/* TAB 4: CỔNG CÁN BỘ (KPI ANALYTICS + STRUCTURED ESCALATION CARDS) */}
      {tab === "admin" && (
        <section className="stack-gap">
          {/* 4.1 Analytics KPI Cards */}
          <div className="panel">
            <div className="section-head">
              <div>
                <h3>Thống kê LLMOps Telemetry</h3>
                <p className="muted-sm">
                  Tổng hợp chỉ số vận hành hệ thống từ <code>GET /api/analytics</code>.
                </p>
              </div>
              <div className="inline-actions">
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setShowRawAnalytics((v) => !v)}
                >
                  {showRawAnalytics ? "Ẩn JSON thô" : "Xem JSON thô"}
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => void loadAdminData()}
                  disabled={adminLoading}
                >
                  {adminLoading ? "Đang tải..." : "Làm mới"}
                </button>
              </div>
            </div>

            {!analytics ? (
              <p className="muted-sm">Đang tải dữ liệu thống kê...</p>
            ) : (
              <>
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <span className="kpi-label">Tổng truy vấn</span>
                    <strong className="kpi-value">{analytics.total_requests ?? 0}</strong>
                    <span className="kpi-sub">
                      Token TB: {Math.round(analytics.avg_tokens ?? 0)}
                    </span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Tỷ lệ Cache Hit</span>
                    <strong className="kpi-value text-accent">
                      {formatPercent(analytics.cache_hit_rate ?? 0)}
                    </strong>
                    <span className="kpi-sub">
                      Độ tin cậy TB: {formatPercent(analytics.avg_confidence_score ?? 0)}
                    </span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Độ trễ trung bình (P50)</span>
                    <strong className="kpi-value">{avgLatencyDisplay}</strong>
                    <span className="kpi-sub">
                      P95: {Math.round(analytics.latency_ms_p95 ?? 0)} ms
                    </span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Tỷ lệ Fallback</span>
                    <strong
                      className={`kpi-value ${
                        (analytics.honest_fallback_rate ?? 0) > 0.25 ? "text-warn" : "text-ok"
                      }`}
                    >
                      {formatPercent(analytics.honest_fallback_rate ?? 0)}
                    </strong>
                    <span className="kpi-sub">
                      {analytics.citation_drift_alert
                        ? "⚠ Cảnh báo trôi trích dẫn"
                        : `Trích dẫn hợp lệ: ${formatPercent(
                            analytics.avg_citation_grounding_rate ?? 0
                          )}`}
                    </span>
                  </div>
                </div>

                {analytics.topic_distribution &&
                  Object.keys(analytics.topic_distribution).length > 0 && (
                    <div className="meta-row" style={{ marginTop: 12 }}>
                      <span className="muted-sm">Chủ đề phổ biến:</span>
                      {Object.entries(analytics.topic_distribution).map(([topic, count]) => (
                        <span key={topic} className="badge">
                          {topic}: {count}
                        </span>
                      ))}
                    </div>
                  )}

                {showRawAnalytics && (
                  <pre className="code-block" style={{ marginTop: 12 }}>
                    {JSON.stringify(analytics, null, 2)}
                  </pre>
                )}
              </>
            )}
          </div>

          {/* 4.2 Escalation Ticket Cards */}
          <div className="panel">
            <div className="section-head">
              <div>
                <h3>Phiếu Escalation Phòng Đào tạo</h3>
                <p className="muted-sm">
                  Tổng số phiếu: <strong>{escalations?.count ?? 0}</strong> · Đang mở:{" "}
                  <strong>{openTicketCount}</strong>
                </p>
              </div>
              <div className="inline-actions">
                <div className="quick-chips">
                  {(["all", "open", "resolved"] as const).map((f) => (
                    <button
                      key={f}
                      type="button"
                      className={`btn-ghost btn-xs ${ticketFilter === f ? "active-chip" : ""}`}
                      onClick={() => setTicketFilter(f)}
                    >
                      {f === "all" ? "Tất cả" : f === "open" ? "Đang mở" : "Đã giải quyết"}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setShowRawEscalations((v) => !v)}
                >
                  {showRawEscalations ? "Ẩn JSON thô" : "Xem JSON thô"}
                </button>
              </div>
            </div>

            {!escalations ? (
              <p className="muted-sm">Đang tải danh sách phiếu escalation...</p>
            ) : filteredTickets.length === 0 ? (
              <p className="muted-sm">
                Không có phiếu escalation nào trong bộ lọc hiện tại.
              </p>
            ) : (
              <div className="ticket-list">
                {filteredTickets.map((ticket) => {
                  const isOpen = ticket.status.toLowerCase() === "open";
                  const draft = getDraft(ticket.ticket_id);
                  const feedback = resolveFeedback[ticket.ticket_id];

                  return (
                    <article
                      key={ticket.ticket_id}
                      className={`ticket-card ${isOpen ? "ticket-open" : "ticket-resolved"}`}
                    >
                      <div className="ticket-header">
                        <div className="ticket-title-row">
                          <strong>{ticket.ticket_id}</strong>
                          <span className={`badge ${isOpen ? "warn" : "ok"}`}>
                            {isOpen ? "Đang mở (Open)" : "Đã giải quyết (Resolved)"}
                          </span>
                          {ticket.student_id && (
                            <span className="badge">SV: {ticket.student_id}</span>
                          )}
                          <span className="badge">
                            Conf: {Number(ticket.confidence_score ?? 0).toFixed(2)}
                          </span>
                        </div>
                        <span className="muted-sm">{formatDateTime(ticket.created_at)}</span>
                      </div>

                      <div className="ticket-body">
                        <div className="ticket-field">
                          <span className="field-label">Câu hỏi sinh viên:</span>
                          <p>{ticket.query}</p>
                        </div>
                        {ticket.bot_answer && (
                          <div className="ticket-field">
                            <span className="field-label">Phản hồi AI ban đầu:</span>
                            <p className="muted-sm">{ticket.bot_answer}</p>
                          </div>
                        )}
                      </div>

                      {feedback && <div className="inline-alert success">{feedback}</div>}

                      {isOpen ? (
                        <form
                          className="resolve-form"
                          onSubmit={(e) => void handleResolveTicket(e, ticket)}
                        >
                          <h4>Duyệt &amp; Giải quyết Phiếu</h4>
                          <label>
                            Câu trả lời chính thức của Phòng Đào tạo *
                            <textarea
                              rows={3}
                              required
                              placeholder="Nhập câu trả lời chính thức để trả lời sinh viên và lưu vào Verified FAQ..."
                              value={draft.official_answer}
                              onChange={(e) =>
                                updateDraft(ticket.ticket_id, {
                                  official_answer: e.target.value,
                                })
                              }
                            />
                          </label>
                          <div className="controls" style={{ marginBottom: 0 }}>
                            <label style={{ flex: 1, minWidth: 200 }}>
                              Tên cán bộ duyệt (officer_name)
                              <input
                                type="text"
                                value={draft.officer_name}
                                onChange={(e) =>
                                  updateDraft(ticket.ticket_id, {
                                    officer_name: e.target.value,
                                  })
                                }
                              />
                            </label>
                            <label style={{ flex: 1, minWidth: 220 }}>
                              Trích dẫn quy chế (phân cách bằng dấu phẩy)
                              <input
                                type="text"
                                placeholder="VD: Điều 14 QĐ 580, Điều 5 QĐ 488"
                                value={draft.citations}
                                onChange={(e) =>
                                  updateDraft(ticket.ticket_id, { citations: e.target.value })
                                }
                              />
                            </label>
                          </div>
                          <div>
                            <button
                              type="submit"
                              className="btn-primary"
                              disabled={resolvingTicketId === ticket.ticket_id}
                            >
                              {resolvingTicketId === ticket.ticket_id
                                ? "Đang lưu..."
                                : "Duyệt & Giải quyết"}
                            </button>
                          </div>
                        </form>
                      ) : (
                        <div className="resolved-box">
                          <div className="resolved-meta">
                            <strong>Câu trả lời chính thức</strong>
                            <span className="muted-sm">
                              {ticket.officer_name || "Cán bộ ICTU"} ·{" "}
                              {formatDateTime(ticket.resolved_at)}
                            </span>
                          </div>
                          <p style={{ margin: "6px 0 0" }}>{ticket.official_answer}</p>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            )}

            {showRawEscalations && escalations && (
              <pre className="code-block" style={{ marginTop: 12 }}>
                {JSON.stringify(escalations, null, 2)}
              </pre>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
