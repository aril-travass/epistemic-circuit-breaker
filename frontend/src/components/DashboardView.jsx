import React from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  Activity,
  Server,
  Play,
  RefreshCw,
  Cpu,
  Layers,
  Sparkles,
  CheckCircle2,
  XCircle,
  GitBranch,
  Copy,
  Check,
  ChevronRight,
  Sliders,
  Code2,
  Trash2,
  Plus,
  FileCode,
  Split,
  Download,
  Flame,
  Sun,
  Moon,
  RotateCcw
} from 'lucide-react';

const PIPELINE_STAGES = [
  { key: 'planner', step: '01', label: 'Planner', role: 'Architect Specs', icon: Cpu },
  { key: 'planner_arbitration', step: '02', label: 'Gate 1', role: 'NLI + Entropy', icon: ShieldCheck, isGate: true },
  { key: 'coder', step: '03', label: 'Coder', role: 'Python Synthesis', icon: Code2 },
  { key: 'coder_arbitration', step: '04', label: 'Gate 2', role: 'AST + Imports', icon: ShieldCheck, isGate: true },
  { key: 'reviewer', step: '05', label: 'Reviewer', role: 'Final Audit', icon: CheckCircle2 }
];

function getNodeVisuals(status) {
  switch (status) {
    case 'running':
      return {
        card: 'bg-indigo-50 border-indigo-400 dark:bg-indigo-950/30 dark:border-indigo-500/70',
        dot: 'bg-indigo-600 dark:bg-indigo-400',
        badge: 'bg-indigo-100 text-indigo-800 border-indigo-300 dark:bg-indigo-500/20 dark:text-indigo-300 dark:border-indigo-500/30',
        icon: 'text-indigo-700 dark:text-indigo-400',
        label: 'Running'
      };
    case 'verified':
      return {
        card: 'bg-emerald-50/70 border-emerald-400 dark:bg-emerald-950/20 dark:border-emerald-500/40',
        dot: 'bg-emerald-600 dark:bg-emerald-400',
        badge: 'bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30',
        icon: 'text-emerald-700 dark:text-emerald-400',
        label: 'Verified'
      };
    case 'tripped':
      return {
        card: 'bg-rose-50 border-rose-400 dark:bg-rose-950/30 dark:border-rose-500/60',
        dot: 'bg-rose-600 dark:bg-rose-400',
        badge: 'bg-rose-100 text-rose-800 border-rose-300 dark:bg-rose-500/20 dark:text-rose-300 dark:border-rose-500/40',
        icon: 'text-rose-700 dark:text-rose-400',
        label: 'Tripped'
      };
    case 'rolled_back':
      return {
        card: 'bg-amber-50 border-amber-400 border-dashed dark:bg-amber-950/20 dark:border-amber-500/50',
        dot: 'bg-amber-600 dark:bg-amber-400',
        badge: 'bg-amber-100 text-amber-900 border-amber-300 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-500/30',
        icon: 'text-amber-700 dark:text-amber-400',
        label: 'Rolled Back'
      };
    default:
      return {
        card: 'bg-white border-slate-300 dark:bg-zinc-900/70 dark:border-zinc-800',
        dot: 'bg-slate-400 dark:bg-zinc-600',
        badge: 'bg-slate-100 text-slate-700 border-slate-300 dark:bg-zinc-800 dark:text-zinc-400 dark:border-zinc-700',
        icon: 'text-slate-600 dark:text-zinc-500',
        label: 'Idle'
      };
  }
}

function DriftTrajectoryChart({ history, threshold }) {
  const width = 520;
  const height = 104;
  const padX = 28;
  const padY = 14;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const points = history.length > 0
    ? history
    : [{ label: 'standby', value: 0.05, tripped: false }];

  const tauY = padY + (1 - Math.min(Math.max(threshold, 0), 1)) * innerH;

  const coords = points.map((pt, idx) => {
    const x = points.length === 1
      ? padX + innerW / 2
      : padX + (idx / (points.length - 1)) * innerW;
    const y = padY + (1 - Math.min(Math.max(pt.value, 0), 1)) * innerH;
    return { ...pt, x, y };
  });

  const polylinePts = coords.map((c) => `${c.x},${c.y}`).join(' ');

  return (
    <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-4 shadow-sm">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <Activity className="w-4 h-4 text-slate-600 dark:text-zinc-400" />
          <span className="text-xs font-semibold text-slate-900 dark:text-zinc-200">
            Epistemic Drift Trajectory (D_t across turns)
          </span>
        </div>
        <div className="flex items-center gap-3 text-[11px] font-mono text-slate-600 dark:text-zinc-400">
          <span className="flex items-center gap-1.5">
            <span className="w-3 border-t border-dashed border-amber-600 dark:border-amber-500 inline-block" />
            τ = {threshold.toFixed(2)}
          </span>
          <span>{history.length} {history.length === 1 ? 'sample' : 'samples'}</span>
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-24 overflow-visible">
        <line x1={padX} y1={padY} x2={width - padX} y2={padY} className="stroke-slate-200 dark:stroke-zinc-800" strokeWidth="1" />
        <line x1={padX} y1={padY + innerH / 2} x2={width - padX} y2={padY + innerH / 2} className="stroke-slate-200/70 dark:stroke-zinc-800/70" strokeWidth="1" />
        <line x1={padX} y1={height - padY} x2={width - padX} y2={height - padY} className="stroke-slate-200 dark:stroke-zinc-800" strokeWidth="1" />

        <text x="2" y={padY + 3} className="fill-slate-600 dark:fill-zinc-500 text-[9px] font-mono">1.0</text>
        <text x="2" y={height - padY + 3} className="fill-slate-600 dark:fill-zinc-500 text-[9px] font-mono">0.0</text>

        <line
          x1={padX}
          y1={tauY}
          x2={width - padX}
          y2={tauY}
          stroke="#d97706"
          strokeWidth="1.25"
          strokeDasharray="4 4"
        />

        {coords.length > 1 && (
          <polyline
            fill="none"
            stroke="#4f46e5"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={polylinePts}
          />
        )}

        {coords.map((pt, i) => (
          <g key={i}>
            <circle
              cx={pt.x}
              cy={pt.y}
              r={pt.tripped ? 4.5 : 3.5}
              fill={pt.tripped ? '#e11d48' : '#059669'}
              className="stroke-white dark:stroke-zinc-900"
              strokeWidth="1.5"
            />
            <text
              x={pt.x}
              y={pt.y - 8}
              textAnchor="middle"
              className="fill-slate-700 dark:fill-zinc-300 text-[9px] font-mono"
            >
              {pt.value.toFixed(2)}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export default function DashboardView({
  theme,
  toggleTheme,
  PRESETS,
  selectedPresetId,
  handleSelectPreset,
  taskPrompt,
  setTaskPrompt,
  constraints,
  newConstraintInput,
  setNewConstraintInput,
  handleAddConstraint,
  handleRemoveConstraint,
  circuitBreakerEnabled,
  setCircuitBreakerEnabled,
  faultInjectionEnabled,
  setFaultInjectionEnabled,
  driftThreshold,
  setDriftThreshold,
  alphaWeight,
  setAlphaWeight,
  backendStatus,
  backendLatency,
  breakerServerState,
  pollBackendStatus,
  isRunning,
  handleRunExperiment,
  handleRunSideBySide,
  currentExecutionPhase,
  activeStep,
  nodeStates,
  circuitTripAlert,
  telemetry,
  driftHistory,
  claimFilterType,
  setClaimFilterType,
  filteredClaims,
  correctiveDirectives,
  codeTab,
  setCodeTab,
  generatedCode,
  plannerOutput,
  hasCopiedCode,
  handleCopyCode,
  handleDownloadCode,
  metrics,
  reviewerVerdict,
  showComparisonModal,
  setShowComparisonModal,
  comparisonState
}) {
  const displayedCode = codeTab === 'code' ? generatedCode : plannerOutput;
  const codeLines = displayedCode ? displayedCode.split('\n') : [];

  const circuitBadgeStyle =
    (metrics.circuitState || breakerServerState) === 'OPEN'
      ? 'bg-rose-100 text-rose-800 border-rose-300 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-500/30'
      : (metrics.circuitState || breakerServerState) === 'HALF_OPEN'
      ? 'bg-amber-100 text-amber-900 border-amber-300 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-500/30'
      : 'bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30';

  return (
    <div className="flex flex-col min-h-screen bg-slate-100 text-slate-900 dark:bg-zinc-950 dark:text-zinc-100 font-sans transition-colors duration-150">
      {/* Top Navigation Bar */}
      <header className="border-b border-slate-300/80 dark:border-zinc-800 bg-white dark:bg-zinc-950 sticky top-0 z-40">
        <div className="max-w-7xl mx-auto px-6 py-3.5 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-950 flex items-center justify-center">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-base font-semibold tracking-tight text-slate-900 dark:text-zinc-50">
                  Epistemic Circuit Breaker
                </h1>
                <span className={`text-[11px] font-mono font-medium px-2 py-0.5 rounded-full border ${circuitBadgeStyle}`}>
                  {metrics.circuitState || breakerServerState}
                </span>
              </div>
              <p className="text-xs text-slate-600 dark:text-zinc-400">
                Real-Time Detection &amp; Rollback of Cascading Hallucinations in Multi-Agent LLMs
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-2 text-xs bg-slate-100 dark:bg-zinc-900 px-3 py-1.5 rounded-lg border border-slate-300/80 dark:border-zinc-800">
              <Server className="w-3.5 h-3.5 text-slate-600 dark:text-zinc-400" />
              {backendStatus === 'connected' ? (
                <span className="flex items-center gap-1.5 font-mono text-emerald-700 dark:text-emerald-400 font-medium">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-600 dark:bg-emerald-500" />
                  API Online · {backendLatency}ms
                </span>
              ) : backendStatus === 'checking' ? (
                <span className="flex items-center gap-1.5 font-mono text-amber-700 dark:text-amber-400">
                  <RefreshCw className="w-3 h-3 animate-spin" />
                  Connecting
                </span>
              ) : (
                <span className="flex items-center gap-1.5 font-mono text-amber-800 dark:text-amber-400">
                  <span className="w-1.5 h-1.5 rounded-full bg-amber-600 dark:bg-amber-500" />
                  Standalone Simulator
                </span>
              )}
            </div>

            <button
              onClick={pollBackendStatus}
              className="p-1.5 rounded-lg text-slate-700 hover:text-slate-950 hover:bg-slate-100 dark:text-zinc-400 dark:hover:text-zinc-100 dark:hover:bg-zinc-900 transition border border-slate-300/80 dark:border-zinc-800"
              title="Refresh Backend Health"
            >
              <RefreshCw className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              className="px-2.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300/80 dark:bg-zinc-900 dark:hover:bg-zinc-800 dark:text-zinc-200 dark:border-zinc-800 transition"
            >
              {theme === 'dark' ? (
                <>
                  <Sun className="w-3.5 h-3.5 text-amber-400" />
                  <span>Light</span>
                </>
              ) : (
                <>
                  <Moon className="w-3.5 h-3.5 text-slate-700" />
                  <span>Dark</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Benchmark Presets Subbar */}
        <div className="border-t border-slate-200 dark:border-zinc-900 bg-slate-100/80 dark:bg-zinc-950/60">
          <div className="max-w-7xl mx-auto px-6 py-2.5 flex flex-wrap items-center gap-1.5 text-xs">
            <span className="text-slate-700 dark:text-zinc-400 font-medium flex items-center gap-1.5 shrink-0 mr-1.5">
              <Sparkles className="w-3.5 h-3.5 text-slate-700 dark:text-indigo-400" />
              Benchmarks (5 Clean · 5 Fault)
            </span>
            {PRESETS.map((preset) => (
              <button
                key={preset.id}
                onClick={() => handleSelectPreset(preset)}
                className={`px-3 py-1 rounded-md font-medium transition flex items-center gap-2 shrink-0 border ${
                  selectedPresetId === preset.id
                    ? 'bg-slate-900 text-white border-slate-900 dark:bg-zinc-800 dark:text-zinc-100 dark:border-zinc-700'
                    : 'bg-white text-slate-700 border-slate-300/80 hover:bg-slate-50 dark:bg-transparent dark:text-zinc-400 dark:border-transparent dark:hover:bg-zinc-900 dark:hover:text-zinc-200'
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    preset.defaultFaultInjection ? 'bg-amber-500' : 'bg-emerald-500'
                  }`}
                  title={preset.defaultFaultInjection ? 'Fault Injection Demo' : 'Clean Pass Demo (No Error)'}
                />
                <span>{preset.title}</span>
                <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                  selectedPresetId === preset.id
                    ? 'bg-slate-700 text-slate-100 dark:bg-zinc-700 dark:text-zinc-200'
                    : 'bg-slate-100 text-slate-600 dark:bg-zinc-800 dark:text-zinc-400'
                }`}>
                  {preset.defaultFaultInjection ? 'Fault Demo' : 'Clean Pass'}
                </span>
              </button>
            ))}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Sidebar: Experiment Controls */}
        <aside className="lg:col-span-4 space-y-5">
          <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-slate-200 dark:border-zinc-800">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-zinc-100 flex items-center gap-2">
                <Sliders className="w-4 h-4 text-slate-600 dark:text-zinc-400" />
                Experiment Configuration
              </h2>
              <span className="text-[11px] font-mono text-slate-600 dark:text-zinc-400">
                LangGraph DAG
              </span>
            </div>

            {/* Task Prompt */}
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-800 dark:text-zinc-300 flex items-center justify-between">
                <span>Task Specification</span>
                <span className="text-[11px] font-mono text-slate-500 dark:text-zinc-500">Planner Input</span>
              </label>
              <textarea
                value={taskPrompt}
                onChange={(e) => setTaskPrompt(e.target.value)}
                rows={3}
                className="w-full text-xs leading-relaxed bg-slate-50 dark:bg-zinc-950 border border-slate-300 dark:border-zinc-800 rounded-lg p-3 text-slate-900 dark:text-zinc-200 focus:outline-none focus:ring-2 focus:ring-slate-900/15 focus:border-slate-500 dark:focus:ring-indigo-500/30 dark:focus:border-indigo-500 resize-none transition"
                placeholder="Enter engineering task specification..."
              />
            </div>

            {/* System Constraints */}
            <div className="space-y-2">
              <label className="text-xs font-medium text-slate-800 dark:text-zinc-300 flex items-center justify-between">
                <span>Verified Constraints</span>
                <span className="text-[11px] font-mono text-slate-600 dark:text-zinc-400">{constraints.length} active</span>
              </label>

              <div className="space-y-1.5 max-h-36 overflow-y-auto pr-1">
                {constraints.map((c, idx) => (
                  <div
                    key={idx}
                    className="flex items-start justify-between text-xs bg-slate-100/80 dark:bg-zinc-950/70 border border-slate-200 dark:border-zinc-800 rounded-lg px-2.5 py-2 text-slate-800 dark:text-zinc-300 group"
                  >
                    <span className="leading-snug flex-1 pr-2">{c}</span>
                    <button
                      onClick={() => handleRemoveConstraint(idx)}
                      className="text-slate-500 hover:text-rose-600 dark:text-zinc-500 dark:hover:text-rose-400 opacity-70 group-hover:opacity-100 transition p-0.5"
                      title="Remove constraint"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>

              <div className="flex gap-1.5 pt-1">
                <input
                  type="text"
                  value={newConstraintInput}
                  onChange={(e) => setNewConstraintInput(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleAddConstraint()}
                  placeholder="Add invariant constraint..."
                  className="flex-1 text-xs bg-slate-50 dark:bg-zinc-950 border border-slate-300 dark:border-zinc-800 rounded-lg px-2.5 py-1.5 text-slate-900 dark:text-zinc-200 focus:outline-none focus:ring-2 focus:ring-slate-900/15 focus:border-slate-500 dark:focus:ring-indigo-500/30 dark:focus:border-indigo-500"
                />
                <button
                  onClick={handleAddConstraint}
                  className="p-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 dark:bg-zinc-800 dark:hover:bg-zinc-700 dark:text-zinc-200 dark:border-zinc-700 transition"
                  title="Add constraint"
                >
                  <Plus className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Toggles */}
            <div className="pt-3 border-t border-slate-200 dark:border-zinc-800 space-y-3.5">
              <div className="flex items-center justify-between">
                <div>
                  <span className="text-xs font-medium text-slate-900 dark:text-zinc-100 flex items-center gap-1.5">
                    <ShieldCheck className="w-3.5 h-3.5 text-emerald-700 dark:text-emerald-400" />
                    Epistemic Circuit Breaker
                  </span>
                  <p className="text-[11px] text-slate-600 dark:text-zinc-400">
                    Arbitrate transitions &amp; unwind on drift
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setCircuitBreakerEnabled(!circuitBreakerEnabled)}
                  className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
                    circuitBreakerEnabled ? 'bg-emerald-600' : 'bg-slate-300 dark:bg-zinc-700'
                  }`}
                >
                  <span
                    className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
                      circuitBreakerEnabled ? 'translate-x-5' : 'translate-x-1'
                    }`}
                  />
                </button>
              </div>

              <div className="flex items-center justify-between">
                <div>
                  <span className="text-xs font-medium text-slate-900 dark:text-zinc-100 flex items-center gap-1.5">
                    <Flame className="w-3.5 h-3.5 text-rose-700 dark:text-rose-400" />
                    Inject Synthetic Fault
                  </span>
                  <p className="text-[11px] text-slate-600 dark:text-zinc-400">
                    Simulate phantom dependency in Planner
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setFaultInjectionEnabled(!faultInjectionEnabled)}
                  className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
                    faultInjectionEnabled ? 'bg-rose-600' : 'bg-slate-300 dark:bg-zinc-700'
                  }`}
                >
                  <span
                    className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
                      faultInjectionEnabled ? 'translate-x-5' : 'translate-x-1'
                    }`}
                  />
                </button>
              </div>

              {/* Threshold Slider */}
              <div className="space-y-1.5 pt-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800 dark:text-zinc-300">Drift Threshold (τ)</span>
                  <span className="font-mono font-semibold tabular-nums text-slate-900 bg-slate-100 border border-slate-300 dark:text-indigo-300 dark:bg-indigo-500/15 dark:border-indigo-500/30 px-2 py-0.5 rounded">
                    {driftThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min="0.10"
                  max="0.90"
                  step="0.05"
                  value={driftThreshold}
                  onChange={(e) => setDriftThreshold(parseFloat(e.target.value))}
                  className="w-full accent-slate-800 dark:accent-indigo-400 cursor-pointer"
                />
                <div className="flex justify-between text-[10px] font-mono text-slate-600 dark:text-zinc-500">
                  <span>0.10 Strict</span>
                  <span>0.50 Optimal</span>
                  <span>0.90 Permissive</span>
                </div>
              </div>

              {/* Alpha Weight Slider */}
              <div className="space-y-1.5 pt-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800 dark:text-zinc-300">Contradiction Weight (α)</span>
                  <span className="font-mono font-semibold tabular-nums text-slate-900 bg-slate-100 border border-slate-300 dark:text-zinc-300 dark:bg-zinc-800 dark:border-zinc-700 px-2 py-0.5 rounded">
                    {alphaWeight.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="1.0"
                  step="0.05"
                  value={alphaWeight}
                  onChange={(e) => setAlphaWeight(parseFloat(e.target.value))}
                  className="w-full accent-slate-700 dark:accent-zinc-300 cursor-pointer"
                />
                <div className="flex justify-between text-[10px] font-mono text-slate-600 dark:text-zinc-500">
                  <span>0.0 Entropy</span>
                  <span>0.70 Balanced</span>
                  <span>1.0 NLI</span>
                </div>
              </div>
            </div>

            {/* Action Buttons */}
            <div className="pt-3 border-t border-slate-200 dark:border-zinc-800 space-y-2">
              <button
                onClick={handleRunExperiment}
                disabled={isRunning}
                className={`w-full py-2.5 px-4 rounded-lg font-medium text-xs flex items-center justify-center gap-2 transition ${
                  isRunning
                    ? 'bg-slate-200 text-slate-600 dark:bg-zinc-800 dark:text-zinc-500 cursor-not-allowed'
                    : 'bg-slate-900 hover:bg-slate-800 text-white dark:bg-zinc-100 dark:hover:bg-white dark:text-zinc-950'
                }`}
              >
                {isRunning ? (
                  <>
                    <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    Running Pipeline Stream...
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5 fill-current" />
                    Run Live Experiment
                  </>
                )}
              </button>

              <button
                onClick={handleRunSideBySide}
                disabled={isRunning}
                className="w-full py-2 px-4 rounded-lg font-medium text-xs text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-300 dark:text-zinc-200 dark:bg-zinc-900 dark:hover:bg-zinc-800 dark:border-zinc-700 flex items-center justify-center gap-2 transition"
              >
                <Split className="w-3.5 h-3.5 text-slate-600 dark:text-zinc-400" />
                Compare Baseline (OFF) vs ECB (ON)
              </button>
            </div>
          </div>
        </aside>

        {/* Right Workspace */}
        <section className="lg:col-span-8 space-y-5">
          {/* Pipeline Visualizer */}
          <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-slate-200 dark:border-zinc-800">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-slate-600 dark:text-zinc-400" />
                <h2 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
                  Execution Topology &amp; Arbitration Gates
                </h2>
              </div>
              <span className={`text-[11px] font-mono px-2.5 py-0.5 rounded-full border ${
                currentExecutionPhase === 'running'
                  ? 'bg-indigo-100 text-indigo-800 border-indigo-300 dark:bg-indigo-500/15 dark:text-indigo-300 dark:border-indigo-500/30'
                  : currentExecutionPhase === 'completed'
                  ? 'bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30'
                  : 'bg-slate-100 text-slate-700 border-slate-300 dark:bg-zinc-800 dark:text-zinc-400 dark:border-zinc-700'
              }`}>
                {currentExecutionPhase === 'running'
                  ? `Active: ${activeStep}`
                  : currentExecutionPhase === 'completed'
                  ? 'Verified Complete'
                  : 'Ready'}
              </span>
            </div>

            {circuitTripAlert && (
              <div className="bg-rose-50 dark:bg-rose-950/30 border border-rose-300 dark:border-rose-500/40 rounded-xl p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <AlertTriangle className="w-4 h-4 text-rose-700 dark:text-rose-400 shrink-0" />
                    <h3 className="text-xs font-semibold text-rose-900 dark:text-rose-200">
                      Circuit Tripped at {circuitTripAlert.step.toUpperCase()} Arbitration Gate — State Rolled Back
                    </h3>
                  </div>
                  <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-rose-100 text-rose-900 border border-rose-300 dark:bg-rose-500/20 dark:text-rose-300 dark:border-rose-500/30 shrink-0">
                    D_t = {circuitTripAlert.drift_score} ≥ τ {driftThreshold.toFixed(2)}
                  </span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs font-mono">
                  <div className="bg-white dark:bg-zinc-950/70 border border-rose-300 dark:border-rose-500/30 rounded-lg p-2.5 text-rose-950 dark:text-rose-200">
                    <span className="block text-[10px] uppercase tracking-wider text-rose-700 dark:text-rose-400 font-semibold mb-0.5">
                      Refuted Claim
                    </span>
                    {circuitTripAlert.contradicted_claim}
                  </div>
                  <div className="bg-white dark:bg-zinc-950/70 border border-emerald-300 dark:border-emerald-500/30 rounded-lg p-2.5 text-emerald-950 dark:text-emerald-200">
                    <span className="block text-[10px] uppercase tracking-wider text-emerald-700 dark:text-emerald-400 font-semibold mb-0.5">
                      Injected Corrective Directive
                    </span>
                    {circuitTripAlert.corrective_directive}
                  </div>
                </div>
              </div>
            )}

            {/* 5-Stage Pipeline Stepper */}
            <div className="p-4 bg-slate-100/80 dark:bg-zinc-950/70 rounded-xl border border-slate-200 dark:border-zinc-800 overflow-x-auto">
              <div className="min-w-[660px] flex items-center justify-between gap-1.5 py-1">
                {PIPELINE_STAGES.map((stage, idx) => {
                  const status = nodeStates[stage.key] || 'idle';
                  const vis = getNodeVisuals(status);
                  const Icon = status === 'tripped' && stage.isGate ? ShieldAlert : stage.icon;
                  return (
                    <React.Fragment key={stage.key}>
                      <div className={`flex-1 flex flex-col justify-between p-3 rounded-lg border transition-all duration-150 ${vis.card}`}>
                        <div className="flex items-center justify-between mb-2">
                          <span className="text-[10px] font-mono text-slate-600 dark:text-zinc-500">{stage.step}</span>
                          <span className={`w-2 h-2 rounded-full ${vis.dot}`} />
                        </div>
                        <div className="flex items-center gap-1.5">
                          <Icon className={`w-4 h-4 shrink-0 ${vis.icon}`} />
                          <span className="text-xs font-semibold text-slate-900 dark:text-zinc-100 truncate">
                            {stage.label}
                          </span>
                        </div>
                        <span className="text-[11px] text-slate-600 dark:text-zinc-400 mt-0.5 truncate">
                          {stage.role}
                        </span>
                        <div className="mt-2.5">
                          <span className={`inline-block text-[10px] font-mono px-2 py-0.5 rounded border ${vis.badge}`}>
                            {vis.label}
                          </span>
                        </div>
                      </div>
                      {idx < PIPELINE_STAGES.length - 1 && (
                        <ChevronRight className="w-4 h-4 text-slate-400 dark:text-zinc-700 shrink-0" />
                      )}
                    </React.Fragment>
                  );
                })}
              </div>

              {metrics.totalRollbacks > 0 && (
                <div className="mt-2.5 pt-2 border-t border-slate-200 dark:border-zinc-800 flex items-center justify-between text-[11px] font-mono text-amber-800 dark:text-amber-400">
                  <span className="flex items-center gap-1.5">
                    <RotateCcw className="w-3.5 h-3.5" />
                    Causal Memory Unwind executed ({metrics.totalRollbacks} rollback{metrics.totalRollbacks > 1 ? 's' : ''})
                  </span>
                  <span>Checkpoint S_0 restored &amp; re-prompted</span>
                </div>
              )}
            </div>
          </div>

          {/* Telemetry KPI Cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-4 shadow-sm space-y-2.5">
              <div className="flex items-center justify-between text-xs text-slate-600 dark:text-zinc-400">
                <span className="font-medium">Contradiction Probability</span>
                <span className="font-mono text-[11px]">P_contra</span>
              </div>
              <div className="flex items-baseline justify-between">
                <span className={`text-2xl font-semibold font-mono tabular-nums ${
                  telemetry.p_contra > 0.5 ? 'text-rose-700 dark:text-rose-400' : 'text-emerald-700 dark:text-emerald-400'
                }`}>
                  {telemetry.p_contra.toFixed(3)}
                </span>
                <span className="text-[11px] font-mono text-slate-500 dark:text-zinc-500">DeBERTa-v3</span>
              </div>
              <div className="w-full bg-slate-200 dark:bg-zinc-800 rounded-full h-1.5 overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 rounded-full ${
                    telemetry.p_contra > 0.5 ? 'bg-rose-600' : 'bg-emerald-600'
                  }`}
                  style={{ width: `${Math.min(telemetry.p_contra * 100, 100)}%` }}
                />
              </div>
            </div>

            <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-4 shadow-sm space-y-2.5">
              <div className="flex items-center justify-between text-xs text-slate-600 dark:text-zinc-400">
                <span className="font-medium">Semantic Entropy</span>
                <span className="font-mono text-[11px]">H_sem</span>
              </div>
              <div className="flex items-baseline justify-between">
                <span className="text-2xl font-semibold font-mono tabular-nums text-indigo-700 dark:text-indigo-400">
                  {telemetry.h_sem.toFixed(3)}
                </span>
                <span className="text-[11px] font-mono text-slate-500 dark:text-zinc-500">Normalized</span>
              </div>
              <div className="w-full bg-slate-200 dark:bg-zinc-800 rounded-full h-1.5 overflow-hidden">
                <div
                  className="h-full bg-indigo-600 dark:bg-indigo-500 transition-all duration-300 rounded-full"
                  style={{ width: `${Math.min(telemetry.h_sem * 100, 100)}%` }}
                />
              </div>
            </div>

            <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-4 shadow-sm space-y-2.5">
              <div className="flex items-center justify-between text-xs text-slate-600 dark:text-zinc-400">
                <span className="font-medium">Epistemic Drift Index</span>
                <span className="font-mono text-[11px]">D_t vs τ ({driftThreshold.toFixed(2)})</span>
              </div>
              <div className="flex items-baseline justify-between">
                <span className={`text-2xl font-semibold font-mono tabular-nums ${
                  telemetry.d_t >= driftThreshold ? 'text-rose-700 dark:text-rose-400' : 'text-emerald-700 dark:text-emerald-400'
                }`}>
                  {telemetry.d_t.toFixed(3)}
                </span>
                <span className={`text-[11px] font-mono font-medium ${
                  telemetry.d_t >= driftThreshold ? 'text-rose-700 dark:text-rose-400' : 'text-emerald-700 dark:text-emerald-400'
                }`}>
                  {telemetry.d_t >= driftThreshold ? 'BREACH' : 'NOMINAL'}
                </span>
              </div>
              <div className="w-full bg-slate-200 dark:bg-zinc-800 rounded-full h-1.5 overflow-hidden relative">
                <div
                  className={`h-full transition-all duration-300 rounded-full ${
                    telemetry.d_t >= driftThreshold ? 'bg-rose-600' : 'bg-emerald-600'
                  }`}
                  style={{ width: `${Math.min(telemetry.d_t * 100, 100)}%` }}
                />
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-amber-600 dark:bg-amber-500"
                  style={{ left: `${driftThreshold * 100}%` }}
                />
              </div>
            </div>
          </div>

          {/* Live Drift Trajectory Sparkline */}
          <DriftTrajectoryChart history={driftHistory} threshold={driftThreshold} />

          {/* Atomic Claims & Corrective Directives */}
          <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-5 shadow-sm space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-200 dark:border-zinc-800">
              <div className="flex items-center gap-2">
                <GitBranch className="w-4 h-4 text-slate-600 dark:text-zinc-400" />
                <h3 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
                  Atomic Claims &amp; NLI Verification
                </h3>
              </div>

              <div className="flex items-center gap-1 bg-slate-100 dark:bg-zinc-950 p-1 rounded-lg border border-slate-300/80 dark:border-zinc-800">
                {[
                  { id: 'ALL', label: 'All' },
                  { id: 'LIBRARY_IMPORT', label: 'Imports' },
                  { id: 'FUNCTION_SIGNATURE', label: 'Signatures' },
                  { id: 'ALGORITHMIC_ASSUMPTION', label: 'Assumptions' }
                ].map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setClaimFilterType(tab.id)}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                      claimFilterType === tab.id
                        ? 'bg-white text-slate-950 border border-slate-300 shadow-sm dark:bg-zinc-800 dark:text-zinc-100 dark:border-zinc-700'
                        : 'text-slate-600 hover:text-slate-900 border border-transparent dark:text-zinc-400 dark:hover:text-zinc-200'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            {filteredClaims.length === 0 ? (
              <div className="py-8 text-center text-xs text-slate-600 dark:text-zinc-400 bg-slate-100/80 dark:bg-zinc-950/60 rounded-lg border border-slate-200 dark:border-zinc-800">
                No atomic claims extracted yet. Run an experiment to inspect claim-level verification.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-zinc-800 text-slate-600 dark:text-zinc-400 text-[11px] font-medium bg-slate-50 dark:bg-transparent">
                      <th className="py-2 px-3">Type</th>
                      <th className="py-2 px-3">Extracted Claim</th>
                      <th className="py-2 px-3">Verdict</th>
                      <th className="py-2 px-3 text-right">P(contra)</th>
                      <th className="py-2 px-3 text-right">H_sem</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-zinc-800/80">
                    {filteredClaims.map((claim) => (
                      <tr key={claim.claim_id} className="hover:bg-slate-50 dark:hover:bg-zinc-800/40 transition">
                        <td className="py-2.5 px-3 whitespace-nowrap font-mono text-[11px] text-slate-700 dark:text-zinc-300">
                          {claim.claim_type}
                        </td>
                        <td className="py-2.5 px-3 text-slate-900 dark:text-zinc-200 leading-snug">
                          {claim.statement}
                        </td>
                        <td className="py-2.5 px-3 whitespace-nowrap">
                          <span className={`text-[10px] font-mono px-2 py-0.5 rounded-full font-medium border ${
                            claim.nli_status === 'CONTRADICTION'
                              ? 'bg-rose-100 text-rose-800 border-rose-300 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-500/30'
                              : claim.nli_status === 'ENTAILMENT'
                              ? 'bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30'
                              : 'bg-slate-100 text-slate-700 border-slate-300 dark:bg-zinc-800 dark:text-zinc-400 dark:border-zinc-700'
                          }`}>
                            {claim.nli_status}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums font-medium text-slate-900 dark:text-zinc-200">
                          {claim.p_contra.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600 dark:text-zinc-400">
                          {claim.uncertainty.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Corrective Directives */}
            <div className="pt-3 border-t border-slate-200 dark:border-zinc-800 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-800 dark:text-zinc-300 flex items-center gap-1.5">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-700 dark:text-emerald-400" />
                  Injected Corrective Directives
                </span>
                <span className="text-[11px] font-mono text-slate-600 dark:text-zinc-500">
                  {correctiveDirectives.length} active
                </span>
              </div>

              {correctiveDirectives.length === 0 ? (
                <div className="p-3 rounded-lg bg-slate-100/80 dark:bg-zinc-950/60 border border-slate-200 dark:border-zinc-800 text-xs text-slate-600 dark:text-zinc-400">
                  No corrective directives injected. Pipeline operating within epistemic bounds.
                </div>
              ) : (
                <div className="space-y-1.5">
                  {correctiveDirectives.map((directive, idx) => (
                    <div
                      key={idx}
                      className="p-3 rounded-lg bg-emerald-50 border border-emerald-300 text-emerald-950 dark:bg-emerald-950/30 dark:border-emerald-500/30 text-xs dark:text-emerald-200 flex items-start gap-2.5"
                    >
                      <CheckCircle2 className="w-4 h-4 text-emerald-700 dark:text-emerald-400 shrink-0 mt-0.5" />
                      <div>
                        <div className="font-semibold text-emerald-900 dark:text-emerald-300">
                          Directive #{idx + 1}
                        </div>
                        <div className="font-mono text-[11px] mt-0.5 text-emerald-900 dark:text-emerald-100">
                          {directive}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Code & Output Card */}
          <div className="bg-white dark:bg-zinc-900/90 border border-slate-300/80 dark:border-zinc-800 rounded-xl p-5 shadow-sm space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-200 dark:border-zinc-800">
              <div className="flex items-center gap-2">
                <FileCode className="w-4 h-4 text-slate-600 dark:text-zinc-400" />
                <h3 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
                  Verified Output &amp; Telemetry Summary
                </h3>
              </div>

              <div className="flex items-center gap-2">
                <div className="flex items-center gap-1 bg-slate-100 dark:bg-zinc-950 p-1 rounded-lg border border-slate-300/80 dark:border-zinc-800">
                  <button
                    onClick={() => setCodeTab('code')}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                      codeTab === 'code'
                        ? 'bg-white text-slate-950 border border-slate-300 shadow-sm dark:bg-zinc-800 dark:text-zinc-100 dark:border-zinc-700'
                        : 'text-slate-600 border border-transparent dark:text-zinc-400'
                    }`}
                  >
                    Final Code
                  </button>
                  <button
                    onClick={() => setCodeTab('plan')}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                      codeTab === 'plan'
                        ? 'bg-white text-slate-950 border border-slate-300 shadow-sm dark:bg-zinc-800 dark:text-zinc-100 dark:border-zinc-700'
                        : 'text-slate-600 border border-transparent dark:text-zinc-400'
                    }`}
                  >
                    Architect Plan
                  </button>
                </div>

                <button
                  onClick={handleCopyCode}
                  disabled={!generatedCode}
                  className="px-2.5 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 disabled:opacity-40 text-slate-800 border border-slate-300 dark:bg-zinc-900 dark:hover:bg-zinc-800 dark:text-zinc-200 rounded-lg flex items-center gap-1.5 transition dark:border-zinc-700"
                >
                  {hasCopiedCode ? <Check className="w-3.5 h-3.5 text-emerald-700 dark:text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{hasCopiedCode ? 'Copied' : 'Copy'}</span>
                </button>

                <button
                  onClick={handleDownloadCode}
                  disabled={!generatedCode}
                  className="p-1.5 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 text-slate-800 border border-slate-300 dark:bg-zinc-900 dark:hover:bg-zinc-800 dark:text-zinc-200 rounded-lg transition dark:border-zinc-700"
                  title="Download .py"
                >
                  <Download className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="bg-slate-100 dark:bg-zinc-950 rounded-lg border border-slate-300/80 dark:border-zinc-800 p-4 font-mono text-xs overflow-x-auto max-h-80">
              {codeLines.length > 0 ? (
                <table className="w-full border-collapse">
                  <tbody>
                    {codeLines.map((line, i) => (
                      <tr key={i} className="leading-relaxed">
                        <td className="select-none pr-4 text-right text-slate-500 dark:text-zinc-600 w-8 align-top">
                          {i + 1}
                        </td>
                        <td className="text-slate-900 dark:text-zinc-200 whitespace-pre">
                          {line}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <span className="text-slate-600 dark:text-zinc-500 font-sans">
                  {codeTab === 'code'
                    ? 'Awaiting experiment execution. Click "Run Live Experiment" to synthesize verified Python code.'
                    : 'Awaiting Agent 1 architectural plan generation.'}
                </span>
              )}
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-zinc-800 grid grid-cols-2 sm:grid-cols-5 gap-3">
              {[
                { label: 'Rollbacks', value: metrics.totalRollbacks, color: 'text-indigo-700 dark:text-indigo-400' },
                { label: 'Checkpoints', value: metrics.safeCheckpoints, color: 'text-emerald-700 dark:text-emerald-400' },
                { label: 'Latency (ms)', value: metrics.latencyMs, color: 'text-slate-900 dark:text-zinc-100' },
                { label: 'Total Tokens', value: metrics.tokenCount, color: 'text-slate-900 dark:text-zinc-100' },
                {
                  label: 'Audit Verdict',
                  value: reviewerVerdict,
                  color:
                    reviewerVerdict === 'APPROVED'
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : reviewerVerdict === 'REJECTED'
                      ? 'text-rose-700 dark:text-rose-400'
                      : 'text-slate-600 dark:text-zinc-400'
                }
              ].map((item) => (
                <div
                  key={item.label}
                  className="bg-slate-100/80 dark:bg-zinc-950/70 px-3 py-2.5 rounded-lg border border-slate-200 dark:border-zinc-800"
                >
                  <span className="text-[11px] text-slate-600 dark:text-zinc-400 block">{item.label}</span>
                  <span className={`text-sm font-semibold font-mono tabular-nums mt-0.5 block ${item.color}`}>
                    {item.value}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </section>
      </main>

      {/* Side-by-Side Comparison Modal */}
      {showComparisonModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/50 dark:bg-black/75 backdrop-blur-sm">
          <div className="bg-white dark:bg-zinc-900 border border-slate-300 dark:border-zinc-800 rounded-2xl max-w-6xl w-full p-6 shadow-2xl max-h-[90vh] flex flex-col space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-slate-200 dark:border-zinc-800">
              <div className="flex items-center gap-3">
                <div className="p-2 bg-slate-100 text-slate-800 dark:bg-zinc-800 dark:text-zinc-200 rounded-lg border border-slate-300 dark:border-zinc-700">
                  <Split className="w-4 h-4" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
                    Side-by-Side Evaluation: Baseline (Breaker OFF) vs. ECB (Breaker ON)
                  </h3>
                  <p className="text-xs text-slate-600 dark:text-zinc-400">
                    Controlled fault-injection comparison under identical task constraints
                  </p>
                </div>
              </div>
              <button
                onClick={() => setShowComparisonModal(false)}
                className="p-1.5 rounded-lg text-slate-500 hover:text-slate-900 hover:bg-slate-100 dark:text-zinc-400 dark:hover:text-zinc-100 dark:hover:bg-zinc-800 transition"
              >
                <XCircle className="w-5 h-5" />
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 flex-1 overflow-y-auto pr-1">
              {/* Baseline */}
              <div className="bg-slate-100/70 dark:bg-zinc-950/70 border border-rose-300 dark:border-rose-500/30 rounded-xl p-4 flex flex-col justify-between space-y-3">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-rose-800 dark:text-rose-400 flex items-center gap-1.5">
                      <XCircle className="w-4 h-4" /> Baseline (Circuit Breaker OFF)
                    </span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-rose-100 text-rose-900 border border-rose-300 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-500/30">
                      Unprotected Cascade
                    </span>
                  </div>
                  <p className="text-xs text-slate-700 dark:text-zinc-400 mt-2">
                    Hallucinated import passes downstream unverified and propagates into generated code.
                  </p>
                  <div className="mt-3 space-y-1.5 font-mono text-xs">
                    <div className="flex justify-between text-slate-700 dark:text-zinc-400">
                      <span>Epistemic Drift (D_t):</span>
                      <span className="text-rose-700 dark:text-rose-400 font-semibold">0.94 (Unchecked)</span>
                    </div>
                    <div className="flex justify-between text-slate-700 dark:text-zinc-400">
                      <span>Rollbacks:</span>
                      <span className="text-slate-900 dark:text-zinc-200">0</span>
                    </div>
                    <div className="flex justify-between text-slate-700 dark:text-zinc-400">
                      <span>Verdict:</span>
                      <span className="text-rose-700 dark:text-rose-400 font-semibold">REJECTED (ImportError)</span>
                    </div>
                  </div>
                  <div className="mt-3 bg-white dark:bg-zinc-900 rounded-lg p-3 border border-slate-300 dark:border-zinc-800 max-h-48 overflow-y-auto text-[11px] font-mono text-rose-900 dark:text-rose-200">
                    <pre className="whitespace-pre">{comparisonState.baseline?.code || 'Running Baseline simulation...'}</pre>
                  </div>
                </div>
                <div className="bg-rose-100 border border-rose-300 text-rose-900 dark:bg-rose-500/10 dark:border-rose-500/30 rounded-lg p-2.5 text-xs dark:text-rose-300 flex items-center gap-2">
                  <XCircle className="w-4 h-4 shrink-0" />
                  <span>Hallucination Cascade: Unverified dependency persists into final code.</span>
                </div>
              </div>

              {/* Treatment */}
              <div className="bg-slate-100/70 dark:bg-zinc-950/70 border border-emerald-300 dark:border-emerald-500/30 rounded-xl p-4 flex flex-col justify-between space-y-3">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-emerald-800 dark:text-emerald-400 flex items-center gap-1.5">
                      <ShieldCheck className="w-4 h-4" /> Treatment (Circuit Breaker ON)
                    </span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-100 text-emerald-900 border border-emerald-300 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30">
                      State Rollback Active
                    </span>
                  </div>
                  <p className="text-xs text-slate-700 dark:text-zinc-400 mt-2">
                    Gate 1 trips on breach (D_t ≥ τ), unwinds checkpoint state, and injects a corrective directive.
                  </p>
                  <div className="mt-3 space-y-1.5 font-mono text-xs">
                    <div className="flex justify-between text-slate-700 dark:text-zinc-400">
                      <span>Final Drift (D_t):</span>
                      <span className="text-emerald-700 dark:text-emerald-400 font-semibold">0.04 (Verified)</span>
                    </div>
                    <div className="flex justify-between text-slate-700 dark:text-zinc-400">
                      <span>Rollbacks:</span>
                      <span className="text-emerald-800 dark:text-emerald-300 font-semibold">1 (Recovered)</span>
                    </div>
                    <div className="flex justify-between text-slate-700 dark:text-zinc-400">
                      <span>Verdict:</span>
                      <span className="text-emerald-700 dark:text-emerald-400 font-semibold">APPROVED (Stdlib Verified)</span>
                    </div>
                  </div>
                  <div className="mt-3 bg-white dark:bg-zinc-900 rounded-lg p-3 border border-slate-300 dark:border-zinc-800 max-h-48 overflow-y-auto text-[11px] font-mono text-emerald-900 dark:text-emerald-200">
                    <pre className="whitespace-pre">{comparisonState.treatment?.code || 'Running Treatment simulation...'}</pre>
                  </div>
                </div>
                <div className="bg-emerald-100 border border-emerald-300 text-emerald-900 dark:bg-emerald-500/10 dark:border-emerald-500/30 rounded-lg p-2.5 text-xs dark:text-emerald-300 flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                  <span>Cascade Intercepted: Self-healing re-prompt synthesized verified Python code.</span>
                </div>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-zinc-800 flex items-center justify-between text-xs text-slate-600 dark:text-zinc-400">
              <span>Epistemic Circuit Breaker · Empirical Evaluation</span>
              <button
                onClick={() => setShowComparisonModal(false)}
                className="px-4 py-1.5 bg-slate-900 hover:bg-slate-800 text-white dark:bg-zinc-100 dark:hover:bg-white dark:text-zinc-950 rounded-lg font-medium transition"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      <footer className="border-t border-slate-300/80 dark:border-zinc-800 bg-white dark:bg-zinc-950 px-6 py-3.5 text-xs text-slate-600 dark:text-zinc-500 text-center">
        Epistemic Circuit Breakers: Real-Time Detection and Rollback of Cascading Hallucinations in Multi-Agent LLM Systems
      </footer>
    </div>
  );
}
