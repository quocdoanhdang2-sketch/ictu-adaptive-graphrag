import { FormEvent, useState } from "react";
import {
  AblationMode,
  auditCredits,
  ChatResponse,
  CreditAuditResponse,
  fetchAnalytics,
  fetchEscalations,
  streamChat,
  TraceStep,
} from "./api";

type TabId = "chat" | "trace" | "sis" | "admin";

interface ChatItem {
  role: "user" | "assistant";
  content: string;
  meta?: ChatResponse;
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

  // SIS Credit Audit state
  const [completedCredits, setCompletedCredits] = useState(96);
  const [cpa4, setCpa4] = useState(3.15);
  const [failedCredits, setFailedCredits] = useState(0);
  const [englishMet, setEnglishMet] = useState(true);
  const [auditRes, setAuditRes] = useState<CreditAuditResponse | null>(null);

  // Admin state
  const [escalations, setEscalations] = useState<{ count: number; tickets: Array<Record<string, unknown>> } | null>(null);
  const [analytics, setAnalytics] = useState<Record<string, unknown> | null>(null);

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
          setMessages((prev) => [...prev, { role: "assistant", content: resp.final_answer, meta: resp }]);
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

  async function loadAdminData() {
    setErrorMsg(null);
    try {
      const [esc, ana] = await Promise.all([fetchEscalations(), fetchAnalytics()]);
      setEscalations(esc);
      setAnalytics(ana);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <div className="layout">
      <header className="topbar">
        <div className="brand">
          <h1>ICTU Adaptive GraphRAG</h1>
          <p>Multi-Agent GraphRAG + Hypothesis Verification (FastAPI SSE + React)</p>
        </div>
        <nav className="tabs" aria-label="Điều hướng chính">
          <button className={`tab-btn ${tab === "chat" ? "active" : ""}`} onClick={() => setTab("chat")}>
            1. Hỏi đáp Quy chế
          </button>
          <button className={`tab-btn ${tab === "trace" ? "active" : ""}`} onClick={() => setTab("trace")}>
            2. Trace 4 Agent & Subgraph
          </button>
          <button className={`tab-btn ${tab === "sis" ? "active" : ""}`} onClick={() => setTab("sis")}>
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
        <div className="panel" style={{ borderColor: "var(--err)", marginBottom: 14 }}>
          <strong>Lỗi kết nối Backend:</strong> {errorMsg}
        </div>
      )}

      {tab === "chat" && (
        <section className="panel">
          <div className="controls">
            <label>
              Chế độ Ablation
              <select value={ablationMode} onChange={(e) => setAblationMode(e.target.value as AblationMode)}>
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
                Nhập câu hỏi quy chế ICTU (ví dụ: &ldquo;Sinh viên GPA 3.25 và ĐRL 75 có đủ điều kiện xét học bổng không?&rdquo;).
              </p>
            )}
            {messages.map((m, idx) => (
              <div key={idx} className={`msg ${m.role}`}>
                <div>{m.content}</div>
                {m.meta && (
                  <div className="meta-row">
                    <span className="badge">Router: {m.meta.strategy}</span>
                    <span className={`badge ${m.meta.verification_passed ? "ok" : "warn"}`}>
                      Verifier: {m.meta.verification_passed ? "PASS" : "FALLBACK"} (Conf {m.meta.confidence_score.toFixed(2)})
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

      {tab === "trace" && (
        <section className="panel grid-2">
          <div>
            <h3>Nhật ký 4 Tác tử (Explainable Trace)</h3>
            {!lastResponse ? (
              <p style={{ color: "var(--muted)" }}>Chưa có truy vấn nào. Hãy gửi 1 câu hỏi ở tab Hỏi đáp Quy chế.</p>
            ) : (
              <pre className="code-block">{JSON.stringify(lastResponse.trace_logs, null, 2)}</pre>
            )}
          </div>
          <div>
            <h3>Đồ thị con Tri thức (Neo4j Subgraph)</h3>
            {!lastResponse ? (
              <p style={{ color: "var(--muted)" }}>Đồ thị trích dẫn sẽ hiển thị sau khi truy vấn hoàn tất.</p>
            ) : (
              <pre className="code-block">{JSON.stringify(lastResponse.subgraph, null, 2)}</pre>
            )}
          </div>
        </section>
      )}

      {tab === "sis" && (
        <section className="panel grid-2">
          <form onSubmit={handleAudit}>
            <h3>Kiểm toán Tín chỉ & Điều kiện Tốt nghiệp</h3>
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
                <select value={englishMet ? "yes" : "no"} onChange={(e) => setEnglishMet(e.target.value === "yes")}>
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
              <p style={{ color: "var(--muted)" }}>Bấm &ldquo;Kiểm toán Tín chỉ&rdquo; để xem đánh giá định lượng.</p>
            ) : (
              <div>
                <p>
                  Tiến độ tích lũy:{" "}
                  <strong>
                    {auditRes.completed_credits}/{auditRes.required_credits} tín chỉ ({auditRes.progress_pct}%)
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
        </section>
      )}

      {tab === "admin" && (
        <section className="panel grid-2">
          <div>
            <h3>Phiếu Escalation Phòng Đào tạo</h3>
            <pre className="code-block">{JSON.stringify(escalations ?? { status: "Loading..." }, null, 2)}</pre>
          </div>
          <div>
            <h3>Thống kê LLMOps Telemetry</h3>
            <pre className="code-block">{JSON.stringify(analytics ?? { status: "Loading..." }, null, 2)}</pre>
          </div>
        </section>
      )}
    </div>
  );
}
