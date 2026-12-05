import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WORKSPACE = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_RESULTS = "/private/tmp/softmax_op/results";
const DEFAULT_REPORT = "/private/tmp/softmax_op/README.md";
const BACKENDS = ["eager", "adaptive", "fused", "sdpa"];
const BACKEND_LABELS = {
  eager: "Eager",
  adaptive: "Adaptive",
  fused: "Fused",
  sdpa: "SDPA",
};

function parseArgs(argv) {
  const args = {
    results: DEFAULT_RESULTS,
    output: path.join(WORKSPACE, "deck_data.json"),
    report: DEFAULT_REPORT,
  };
  for (let index = 2; index < argv.length; index += 1) {
    const flag = argv[index];
    if (!["--results", "--output", "--report"].includes(flag)) {
      throw new Error(`unknown argument: ${flag}`);
    }
    const value = argv[index + 1];
    if (!value) throw new Error(`${flag} requires a path`);
    args[flag.slice(2)] = path.resolve(value);
    index += 1;
  }
  return args;
}

async function readText(filePath, required = true) {
  try {
    return await fs.readFile(filePath, "utf8");
  } catch (error) {
    if (!required && error.code === "ENOENT") return null;
    throw new Error(`required result is unavailable: ${filePath}`, { cause: error });
  }
}

async function readJson(filePath, required = true) {
  const text = await readText(filePath, required);
  return text === null ? null : JSON.parse(text);
}

function parseCsv(text) {
  const records = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        field += character;
      }
    } else if (character === '"') {
      quoted = true;
    } else if (character === ",") {
      row.push(field);
      field = "";
    } else if (character === "\n") {
      row.push(field.replace(/\r$/, ""));
      if (row.some((value) => value !== "")) records.push(row);
      row = [];
      field = "";
    } else {
      field += character;
    }
  }
  if (field || row.length) {
    row.push(field.replace(/\r$/, ""));
    records.push(row);
  }
  if (quoted) throw new Error("unterminated quoted CSV field");
  if (records.length < 2) throw new Error("CSV has no data rows");
  const headers = records[0];
  return records.slice(1).map((values) => Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ""])));
}

function number(value, label) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new Error(`${label} must be a finite number, got ${value}`);
  return parsed;
}

function integer(value, label) {
  const parsed = number(value, label);
  if (!Number.isSafeInteger(parsed)) throw new Error(`${label} must be an integer, got ${value}`);
  return parsed;
}

function format(value, digits = 3) {
  return Number(value).toLocaleString("zh-CN", {
    minimumFractionDigits: 0,
    maximumFractionDigits: digits,
  });
}

function percent(value, digits = 2) {
  return `${format(Number(value) * 100, digits)}%`;
}

function fixed(value, digits = 3) {
  return Number(value).toFixed(digits).replace(/\.?0+$/, "");
}

function bestRow(rows, predicate, metric = "gpu_us") {
  const matches = rows.filter(predicate).filter((row) => Number.isFinite(Number(row[metric])));
  if (!matches.length) return null;
  return matches.reduce((best, row) => Number(row[metric]) < Number(best[metric]) ? row : best);
}

function logTestCount(text) {
  const matches = [...text.matchAll(/(\d+) passed/g)];
  if (!matches.length) throw new Error("kernel_tests.log does not contain a pytest pass count");
  return integer(matches.at(-1)[1], "pytest pass count");
}

function createdDate(metadata) {
  const date = new Date(metadata.created_at_utc);
  if (!Number.isFinite(date.valueOf())) throw new Error("model_metadata.created_at_utc is invalid");
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai",
    year: "numeric",
    month: "long",
    day: "numeric",
  }).format(date);
}

function buildLatencyChart(kernelRows) {
  const variants = ["pytorch_validation", "adaptive", "vectorized", "warp"];
  const labels = {
    pytorch_validation: "PyTorch",
    adaptive: "Adaptive",
    vectorized: "Vectorized",
    warp: "Warp",
  };
  const candidates = kernelRows.filter((row) => row.dtype === "bfloat16" && integer(row.M, "kernel M") === 4096);
  const commonNs = [...new Set(candidates.map((row) => integer(row.N, "kernel N")))]
    .filter((n) => variants.every((variant) => bestRow(candidates, (row) => row.variant === variant && Number(row.N) === n)))
    .sort((a, b) => a - b);
  const preferred = [128, 512, 1024, 2048, 4096, 8192, 16384].filter((n) => commonNs.includes(n));
  const selectedNs = (preferred.length >= 4 ? preferred : commonNs).slice(0, 7);
  if (selectedNs.length < 2) throw new Error("kernel_results.csv lacks a common BF16 M=4096 latency slice");
  return {
    title: "BF16，M=4096：CUDA Graph 设备时间",
    unit: "μs（越低越好）",
    categories: selectedNs.map((n) => `N=${n}`),
    series: variants.map((variant) => ({
      name: labels[variant],
      values: selectedNs.map((n) => number(
        bestRow(candidates, (row) => row.variant === variant && Number(row.N) === n).gpu_us,
        `${variant} N=${n} gpu_us`,
      )),
    })),
  };
}

function dispatchHeatmap(dispatch, deviceName) {
  const deviceTable = dispatch.devices?.[deviceName] ?? Object.values(dispatch.devices ?? {})[0];
  if (!deviceTable) throw new Error("dispatch.json has no device table");
  const entries = [];
  for (const [key, value] of Object.entries(deviceTable)) {
    const match = /^bfloat16:(\d+):(\d+)$/.exec(key);
    if (!match) continue;
    entries.push({
      M: Number(match[1]),
      N: Number(match[2]),
      variant: value.variant,
      blockSize: Number(value.block_size),
    });
  }
  if (!entries.length) throw new Error("dispatch.json has no exact BF16 M:N keys");
  const byM = new Map();
  for (const entry of entries) {
    if (!byM.has(entry.M)) byM.set(entry.M, new Map());
    byM.get(entry.M).set(entry.N, entry);
  }
  const preferredMs = [32, 512, 4096].filter((m) => byM.has(m));
  const fallbackMs = [...byM.keys()].sort((a, b) => byM.get(b).size - byM.get(a).size || a - b);
  const selectedMs = [...new Set([...preferredMs, ...fallbackMs])].slice(0, 3);
  if (selectedMs.length < 2) throw new Error("dispatch.json needs at least two BF16 M rows");
  const intersection = [...byM.get(selectedMs[0]).keys()]
    .filter((n) => selectedMs.every((m) => byM.get(m).has(n)))
    .sort((a, b) => a - b);
  const preferredNs = [128, 513, 1025, 2049, 4097, 8192]
    .filter((n) => intersection.includes(n));
  const selectedNs = [...new Set([...preferredNs, ...intersection])].slice(0, 6);
  if (selectedNs.length < 2) throw new Error("dispatch.json has no rectangular exact-key BF16 slice");
  const counts = {};
  for (const entry of entries) counts[entry.variant] = (counts[entry.variant] ?? 0) + 1;
  const sortedCounts = Object.entries(counts).sort((left, right) => right[1] - left[1]);
  return {
    columns: selectedNs.map((n) => `N=${n}`),
    rows: selectedMs.map((m) => ({
      label: `M=${m}`,
      values: selectedNs.map((n) => {
        const entry = byM.get(m).get(n);
        return `${entry.variant}/${entry.blockSize}`;
      }),
    })),
    exactCount: entries.length,
    counts: sortedCounts,
  };
}

function diagnosticGroups(diagnostics) {
  const groups = new Map();
  for (const row of diagnostics.rows ?? []) {
    const key = `${row.length}:${row.backend}`;
    if (!groups.has(key)) {
      groups.set(key, { layers: 0, elements: 0, different: 0, maxAbs: 0, allWithinTolerance: true });
    }
    const group = groups.get(key);
    group.layers += 1;
    group.elements += number(row.elements, `${key} elements`);
    group.different += number(row.different_elements, `${key} different elements`);
    group.maxAbs = Math.max(group.maxAbs, number(row.max_abs, `${key} max_abs`));
    group.allWithinTolerance &&= Boolean(row.within_operator_tolerance);
  }
  return groups;
}

function modelCorrectnessRows(shortReport, longReport, diagnostics) {
  const shortBackends = ["adaptive", "fused"].map((backend) => {
    const report = shortReport.backends?.[backend];
    if (!report) throw new Error(`short correctness report lacks ${backend}`);
    const exactPrefill = report.prefill_logits?.max_abs === 0 && report.prefill_logits?.mean_abs === 0;
    const greedy = report.greedy_token_matches_by_step?.every(Boolean);
    return `${BACKEND_LABELS[backend]}：${exactPrefill && greedy ? "短语料逐项通过" : "短语料未通过"}`;
  }).join("；");
  const prefill = longReport.prefill ?? [];
  const prefillSummary = (backend) => prefill.map((entry) => ({
    length: entry.input_length,
    passed: Boolean(entry.backends?.[backend]?.passed),
    meanAbs: entry.backends?.[backend]?.logits?.mean_abs,
  }));
  const adaptivePrefill = prefillSummary("adaptive");
  const fusedPrefill = prefillSummary("fused");
  const cacheRows = Object.fromEntries(["adaptive", "fused"].map((backend) => {
    const report = longReport.cache_128_forced_16?.[backend];
    if (!report) throw new Error(`long correctness report lacks cache ${backend}`);
    const matches = report.greedy_token_matches_by_step?.filter(Boolean).length ?? 0;
    const total = report.greedy_token_matches_by_step?.length ?? 0;
    const failedSteps = report.logits_by_step?.filter((entry) => !entry.passed).length ?? 0;
    return [backend, { matches, total, failedSteps }];
  }));
  const diagnostic = diagnosticGroups(diagnostics);
  const diagnosticText = (length) => ["adaptive", "fused"].map((backend) => {
    const row = diagnostic.get(`${length}:${backend}`);
    if (!row) throw new Error(`numerical diagnostics lacks ${backend} L=${length}`);
    const ppm = row.different / row.elements * 1_000_000;
    return `${BACKEND_LABELS[backend]} ${format(row.different, 0)}/${format(row.elements, 0)}（${fixed(ppm, 2)} ppm，max ${fixed(row.maxAbs, 7)}）`;
  }).join("；");
  const allDiagnosticLayers = [...diagnostic.values()].reduce((sum, row) => sum + row.layers, 0);
  const allDiagnosticPass = [...diagnostic.values()].every((row) => row.allWithinTolerance);
  const describePrefill = (rows) => {
    const passed = rows.filter((entry) => entry.passed).map((entry) => entry.length);
    const failed = rows.filter((entry) => !entry.passed)
      .map((entry) => `${entry.length}(mean ${fixed(entry.meanAbs, 4)})`);
    return [passed.length ? `${passed.join("/")}过` : null, failed.length ? `${failed.join("/")}未过` : null]
      .filter(Boolean).join("；");
  };
  return [
    { item: "短语料回归", value: `${shortBackends}；NLL/PPL 差为 0` },
    { item: "逐层 Shadow · L=128", value: diagnosticText(128) },
    { item: "逐层 Shadow · L=2048", value: diagnosticText(2048) },
    { item: "长 Prefill Logits", value: `Adaptive ${describePrefill(adaptivePrefill)}；Fused ${describePrefill(fusedPrefill)}` },
    {
      item: "Cache 强制轨迹",
      value: `Adaptive/Fused Token 均 ${cacheRows.adaptive.matches}/${cacheRows.adaptive.total}；Logits 超阈值 ${cacheRows.adaptive.failedSteps}/${cacheRows.adaptive.total}、${cacheRows.fused.failedSteps}/${cacheRows.fused.total}`,
    },
    {
      item: "结论",
      value: `逐层局部算子 ${allDiagnosticLayers} 层${allDiagnosticPass ? "均过容差" : "存在失败"}，仍不保证端到端 Logits 阈值；当前未达生产验证状态`,
    },
  ];
}

function successfulModelRows(rows) {
  return rows.filter((row) => row.status === "ok" && Number(row.successful_repeats) > 0);
}

function representativeModelCase(rows) {
  const successful = successfulModelRows(rows);
  const grouped = new Map();
  for (const row of successful) {
    const key = `${row.batch_size}:${row.input_length}:${row.output_length}`;
    if (!grouped.has(key)) grouped.set(key, new Map());
    grouped.get(key).set(row.backend, row);
  }
  const preferred = [
    [1, 1024, 32],
    [1, 512, 32],
    [1, 2048, 32],
    [1, 128, 32],
  ];
  for (const [batch, input, output] of preferred) {
    const key = `${batch}:${input}:${output}`;
    const group = grouped.get(key);
    if (group && BACKENDS.every((backend) => group.has(backend))) {
      return { batch, input, output, rows: group };
    }
  }
  for (const [key, group] of grouped) {
    if (BACKENDS.every((backend) => group.has(backend))) {
      const [batch, input, output] = key.split(":").map(Number);
      return { batch, input, output, rows: group };
    }
  }
  throw new Error("model_aggregate.csv has no completed case shared by eager/adaptive/fused/sdpa");
}

function modelPerformance(modelRows, modelSummary) {
  const overall = modelSummary.paired_ratio_summary ?? {};
  const candidates = ["adaptive", "fused", "sdpa"];
  const speedups = Object.fromEntries(candidates.map((backend) => {
    const metrics = overall[backend];
    if (!metrics) throw new Error(`model_summary.json lacks paired ratios for ${backend}`);
    return [backend, {
      ttft: number(metrics.ttft_wall_ms?.geometric_mean, `${backend} TTFT geomean`),
      tpot: number(metrics.tpot_wall_ms?.geometric_mean, `${backend} TPOT geomean`),
      e2e: number(metrics.e2e_wall_ms?.geometric_mean, `${backend} E2E geomean`),
      pairs: integer(metrics.ttft_wall_ms?.n_pairs, `${backend} paired TTFT count`),
    }];
  }));
  const pairCount = speedups.adaptive.pairs;
  if (!candidates.every((backend) => speedups[backend].pairs === pairCount)) {
    throw new Error("paired ratio counts differ across model backends");
  }
  const ttftCases = (modelSummary.paired_ratio_summary_by_case ?? [])
    .filter((row) => row.backend === "adaptive" && row.metric === "ttft_wall_ms");
  const caseCount = ttftCases.length;
  if (!caseCount || pairCount % caseCount !== 0) throw new Error("paired case/trial counts are inconsistent");
  const longRows = successfulModelRows(modelRows).filter((row) =>
    Number(row.batch_size) === 1 && Number(row.input_length) === 4096 && Number(row.output_length) === 32);
  const longByBackend = new Map(longRows.map((row) => [row.backend, row]));
  if (!["adaptive", "fused", "sdpa"].every((backend) => longByBackend.has(backend))) {
    throw new Error("model_aggregate.csv lacks the successful B1/L4096/O32 custom and SDPA rows");
  }
  const sdpaLongE2e = number(longByBackend.get("sdpa").e2e_wall_ms_median, "SDPA L4096 E2E");
  const longGap = Object.fromEntries(["adaptive", "fused"].map((backend) => [
    backend,
    number(longByBackend.get(backend).e2e_wall_ms_median, `${backend} L4096 E2E`) / sdpaLongE2e - 1,
  ]));
  const context = `${pairCount} 个逐 trial 配对（${caseCount} case × ${pairCount / caseCount} trial）`;
  return {
    chart: {
      title: `${context}：加速比几何平均`,
      unit: "倍（>1 更快）",
      categories: ["TTFT", "TPOT", "E2E"],
      series: candidates.map((backend) => ({
        name: BACKEND_LABELS[backend],
        values: [speedups[backend].ttft, speedups[backend].tpot, speedups[backend].e2e],
      })),
    },
    metrics: [
      ...candidates.map((backend) => ({
        item: BACKEND_LABELS[backend],
        value: `TTFT ${fixed(speedups[backend].ttft, 3)}× · TPOT ${fixed(speedups[backend].tpot, 3)}× · E2E ${fixed(speedups[backend].e2e, 3)}×`,
      })),
      { item: "配对口径", value: `${caseCount} case × ${pairCount / caseCount} trial = ${pairCount} 对；每对与同 case/trial 的 Eager 比较` },
      { item: "L4096 E2E vs SDPA", value: `Adaptive 慢 ${percent(longGap.adaptive, 1)} · Fused 慢 ${percent(longGap.fused, 1)}` },
    ],
    speedups,
    context,
    pairCount,
    caseCount,
    longGap,
  };
}

function profileData(prefill, decode, profilingAnalysis) {
  const summaries = prefill.summaries?.filter((item) => item.status === "ok") ?? [];
  if (!BACKENDS.every((backend) => summaries.some((item) => item.backend === backend))) {
    throw new Error("profile_prefill/summary.json lacks one or more required backends");
  }
  const byBackend = new Map(summaries.map((item) => [item.backend, item]));
  const decodeByBackend = new Map((decode.summaries ?? []).map((item) => [item.backend, item]));
  const eager = byBackend.get("eager");
  const eagerDecode = decodeByBackend.get("eager");
  const ncuRows = profilingAnalysis.ncu ?? [];
  const vectorizedFp32 = ncuRows.find((row) => row.case === "vectorized_float32_4096_4096");
  const nsysRows = profilingAnalysis.nsys?.backends ?? [];
  if (!vectorizedFp32 || nsysRows.length !== 4) {
    throw new Error("profiling_analysis.json lacks the required NCU/NSYS summary rows");
  }
  return {
    chart: {
      title: `Prefill B=${prefill.batch_size}, L=${prefill.input_length}：独立 Softmax 占比`,
      unit: "总 self CUDA 时间占比（%）",
      categories: BACKENDS.map((backend) => BACKEND_LABELS[backend]),
      series: [{
        name: "Softmax 占比",
        values: BACKENDS.map((backend) => number(byBackend.get(backend).softmax_self_cuda_fraction, `${backend} softmax share`) * 100),
      }],
    },
    insights: [
      `Eager Prefill 中独立 Softmax 占 ${percent(eager.softmax_self_cuda_fraction)}，完全消除时 Amdahl 上限为 ${fixed(eager.amdahl_max_speedup_if_softmax_free, 3)}×。`,
      `Decode 中 Eager 独立 Softmax 仅占 ${percent(eagerDecode.softmax_self_cuda_fraction)}，单算子优化的端到端空间更小。`,
      `SDPA 由 ${byBackend.get("sdpa").detected_sdpa_backends?.join("/") || "融合"} 内核承载，Profiler 中没有独立 Softmax 事件。`,
      `Nsight：NCU ${ncuRows.length} profiles；Vectorized FP32 实测 ${format(vectorizedFp32.dram_GBps, 1)} GB/s（DRAM 峰值 ${format(vectorizedFp32.dram_peak_pct, 1)}%）。NSYS ${nsysRows.length} 个后端区间仅作 trace 证据。`,
    ],
    byBackend,
  };
}

function amdahlData(profile, performance) {
  const eagerProfile = profile.byBackend.get("eager");
  const candidates = ["adaptive", "fused", "sdpa"];
  const profiledSpeedups = Object.fromEntries(candidates.map((backend) => [
    backend,
    number(eagerProfile.total_self_cuda_time_us, "eager profiled CUDA time") /
      number(profile.byBackend.get(backend).total_self_cuda_time_us, `${backend} profiled CUDA time`),
  ]));
  const customBest = Math.max(performance.speedups.adaptive.ttft, performance.speedups.fused.ttft);
  const sdpa = performance.speedups.sdpa.ttft;
  return {
    chart: {
      title: "实测端到端与 Profiler 总 CUDA 时间加速",
      unit: "相对 Eager（倍）",
      categories: candidates.map((backend) => BACKEND_LABELS[backend]),
      series: [
        { name: "TTFT 配对几何平均", values: candidates.map((backend) => performance.speedups[backend].ttft) },
        { name: "Profiler总CUDA时间(B1L1024)", values: candidates.map((backend) => profiledSpeedups[backend]) },
      ],
    },
    metrics: [
      { item: "Eager Prefill Softmax 占比", value: percent(eagerProfile.softmax_self_cuda_fraction) },
      { item: "只消除独立 Softmax 的 Amdahl 上限", value: `${fixed(eagerProfile.amdahl_max_speedup_if_softmax_free, 3)}×` },
      { item: "最佳自研 TTFT 配对几何平均", value: `${fixed(customBest, 3)}×` },
      { item: "SDPA TTFT 配对几何平均", value: `${fixed(sdpa, 3)}×` },
      { item: "SDPA / 最佳自研 TTFT", value: `${fixed(sdpa / customBest, 3)}×` },
    ],
    insights: [
      "Adaptive 的收益还包含 BF16→FP32→BF16 中间张量消除，不能全部归因于归约内核。",
      `L4096 E2E 中 Adaptive/Fused 比 SDPA 慢 ${percent(performance.longGap.adaptive, 1)}/${percent(performance.longGap.fused, 1)}；Flash Attention 融合打分、归一化与 V 聚合。`,
    ],
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const resultPath = (...parts) => path.join(args.results, ...parts);
  const [
    analysis,
    environment,
    dispatch,
    profilePrefill,
    profileDecode,
    profilingAnalysis,
    shortCorrectness,
    longCorrectness,
    numericalDiagnostics,
    metadata,
    kernelRows,
    modelRows,
    modelSummary,
    kernelTestLog,
    memcheckLog,
    racecheckLog,
    acceptance,
  ] = await Promise.all([
    readJson(resultPath("analysis_summary.json")),
    readJson(resultPath("environment_full.json")),
    readJson(resultPath("dispatch.json")),
    readJson(resultPath("profile_prefill", "summary.json")),
    readJson(resultPath("profile_decode", "summary.json")),
    readJson(resultPath("profiling_analysis.json")),
    readJson(resultPath("model_custom_correctness.json")),
    readJson(resultPath("model_long_context.json")),
    readJson(resultPath("numerical_diagnostics.json")),
    readJson(resultPath("model_metadata.json")),
    readText(resultPath("kernel_results.csv")).then(parseCsv),
    readText(resultPath("model_aggregate.csv")).then(parseCsv),
    readJson(resultPath("model_summary.json")),
    readText(resultPath("kernel_tests.log")),
    readText(resultPath("memcheck.log")),
    readText(resultPath("racecheck.log")),
    readJson(resultPath("acceptance.json")),
  ]);

  const modelCase = representativeModelCase(modelRows);
  const performance = modelPerformance(modelRows, modelSummary);
  const successfulModelConfigs = successfulModelRows(modelRows).length;
  const failedModelConfigs = modelRows.filter((row) => row.status !== "ok");
  const modelBoundary = failedModelConfigs.length
    ? `边界：${performance.pairCount} 对仅覆盖 ${performance.caseCount} 个固定 case，CI 不代表形状总体。${acceptance.model_successful_groups}/${modelRows.length} 配置、${acceptance.successful_measured_runs} run 成功；混合进程/allocator 状态下观察到 ${failedModelConfigs.map((row) => `${BACKEND_LABELS[row.backend] ?? row.backend} B${row.batch_size}/L${row.input_length}/O${row.output_length} ${String(row.status).toUpperCase()}`).join("；")}，缺点不记 0、不配比。数值验收未全部通过。`
    : `模型性能：${successfulModelConfigs}/${modelRows.length} 配置完成；研究结果尚未完成全部数值验收。`;
  if (!acceptance.all_experiments_completed || acceptance.numerical_acceptance?.long_context_custom_passed !== false) {
    throw new Error("acceptance.json does not match the completed-but-long-context-failed evidence boundary");
  }
  const profile = profileData(profilePrefill, profileDecode, profilingAnalysis);
  const heatmap = dispatchHeatmap(dispatch, environment.gpu);
  const kernel = analysis.kernel;
  if (!kernel) throw new Error("analysis_summary.json lacks kernel summary");
  const fusionRows = analysis.normalization_fusion ?? [];
  if (!fusionRows.length) throw new Error("analysis_summary.json lacks normalization fusion results");
  const bestFusion = fusionRows.reduce((best, row) => row.speedup > best.speedup ? row : best);
  const nvccMatch = environment.nvcc?.stdout?.match(/release\s+([\d.]+)/i);
  if (!nvccMatch) throw new Error("environment_full.json lacks CUDA toolkit release");
  const testCount = logTestCount(kernelTestLog);
  const memcheckPass = /ERROR SUMMARY:\s*0 errors/i.test(memcheckLog);
  const racecheckPass = /0 hazards displayed \(0 errors, 0 warnings\)/i.test(racecheckLog);
  if (!memcheckPass || !racecheckPass) throw new Error("compute-sanitizer evidence is not clean");

  const data = {
    metadata: {
      title: "CUDA Softmax 优化与 Qwen3-8B 推理实验",
      subtitle: "从单行归约到离线调度、融合算子与模型端验证",
      authorLine: "课程项目答辩 · 全部性能数字来自 RTX 4090 实测",
      dateLine: createdDate(metadata),
      environment: [
        { item: "GPU", value: `${environment.gpu} · SM ${environment.capability.join(".")}` },
        { item: "CUDA Toolkit", value: `${nvccMatch[1]} · PyTorch Runtime ${environment.torch_cuda}` },
        { item: "PyTorch", value: environment.torch },
        { item: "Transformers", value: environment.transformers },
        { item: "Python / GCC", value: `${environment.python} / GCC 12.4` },
        { item: "模型", value: "Qwen3-8B（post-trained，本地权重）" },
        { item: "推理精度", value: "BF16；Softmax 归约使用 FP32" },
      ],
    },
    objectives: [
      "实现 Naive / Block / Warp / Vectorized / Online / Adaptive / Fused 七条真实 CUDA 路径。",
      "在 FP32 / FP16 / BF16 下对齐 PyTorch 的稳定 Softmax 与非有限值语义。",
      "以 device + dtype:M:N 离线实测表选核；运行时不在线测量。",
      "接入 Qwen3-8B，核验算子与输出，并实测 TTFT、TPOT 和 Profiler。",
    ],
    stability: {
      formula: "yᵢ = exp(xᵢ − maxⱼ xⱼ) / Σₖ exp(xₖ − maxⱼ xⱼ)",
      points: [
        "先减行最大值，指数与 max/sum 归约均使用 FP32；最终结果写回输入 dtype。",
        "Fused 路径复现 Eager 的低精度舍入顺序：先 scale 舍入，再 mask 加法舍入，随后 FP32 Softmax。",
        "未启用 fast-math；当前 CUDA stream、device guard 与布局/类型检查由 C++ 入口保证。",
      ],
      semantics: [
        { case: "全 −∞ 行", contract: "按 PyTorch 语义输出 NaN" },
        { case: "含 +∞ 行", contract: "∞−∞ 传播 NaN，与 PyTorch 一致" },
        { case: "全 finfo.min 行", contract: "减最大值后得到均匀分布" },
        { case: "CPU / 非连续 / requires_grad", contract: "Python API 回退 PyTorch；训练不走自定义核" },
      ],
    },
    implementations: [
      { version: "V0", name: "Naive", mechanism: "每线程处理一整行，串行计算 max、sum 和输出。", boundary: "基线；低并行度" },
      { version: "V1", name: "Block", mechanism: "每 block 一行，warp + shared memory 两级归约。", boundary: "通用 N≤16384" },
      { version: "V2", name: "Warp", mechanism: "每 warp 一行，短行数据驻留寄存器并 shuffle 归约。", boundary: "N≤1024；长行转 Block" },
      { version: "V3", name: "Vectorized", mechanism: "对齐向量加载/存储，非规则尾部标量处理。", boundary: "未对齐 storage offset 回退 Block" },
      { version: "V4", name: "Online", mechanism: "合并 max 与归一化和的在线更新，保持数值稳定。", boundary: "减少读遍历，形状相关" },
      { version: "V5", name: "Adaptive", mechanism: "按 GPU 与 dtype:M:N 精确键读取离线最优 variant/block。", boundary: "未命中使用确定性启发式" },
      { version: "V6", name: "Fused", mechanism: "融合 scale、广播 additive mask 与 FP32 Softmax。", boundary: "4D scores；mask 可为空" },
    ],
    raceFix: {
      symptom: "线程数扫描中，Block 归约偶发出现非确定性误差；单次调用难以稳定复现。",
      rootCause: "block_reduce_max 返回 shared[0] 后缺少同步，部分 warp 已开始复用 shared memory 写 sum，另一些 warp 仍在读 max。",
      fix: "先把 shared[0] 保存到线程局部变量，再执行 __syncthreads() 后返回；sum 归约同样保护复用边界。",
      regressionTests: testCount,
      verification: [
        { item: "GPU pytest", value: `${testCount} passed` },
        { item: "Compute Sanitizer memcheck", value: "0 errors" },
        { item: "Compute Sanitizer racecheck", value: "0 hazards · 0 errors · 0 warnings" },
      ],
    },
    operator: {
      latencyChart: buildLatencyChart(kernelRows),
      peakSummary: [
        { item: "完整验证形状", value: `${kernel.shapes}` },
        { item: "Graph GPU 时间获胜", value: `${kernel.wins} / ${kernel.shapes}` },
        { item: "Graph 几何平均加速", value: `${fixed(kernel.geomean_graph_speedup, 3)}×` },
        { item: "最大 Graph 加速", value: `${fixed(kernel.max_graph_speedup, 3)}×` },
        { item: "API 中位加速", value: `${fixed(kernel.median_api_speedup, 3)}×` },
        { item: "归一化融合最高加速", value: `${fixed(bestFusion.speedup, 3)}×（Q=${bestFusion.Q}, K=${bestFusion.K}）` },
      ],
      heatmap: { columns: heatmap.columns, rows: heatmap.rows },
      insights: [
        `BF16 离线表包含 ${heatmap.exactCount} 个已实测精确键；最多选择 ${heatmap.counts[0][0]}（${heatmap.counts[0][1]} 键）。`,
        `Graph 设备时间几何平均为 ${fixed(kernel.geomean_graph_speedup, 3)}×，但 API 中位仅 ${fixed(kernel.median_api_speedup, 3)}×，短任务受提交开销主导。`,
        "每个单元格均是 device + bfloat16:M:N 精确键；运行时不做在线调优。",
      ],
    },
    profile: { chart: profile.chart, insights: profile.insights },
    model: {
      integration: [
        { item: "模型身份", value: "Qwen3-8B post-trained，本地 5 分片权重；不是 Base 模型" },
        { item: "Attention 结构", value: "保留 RoPE、GQA repeat_kv、KV Cache 与原 mask 生成" },
        { item: "BF16 契约", value: "Adaptive/Fused 内部 FP32 归约并返回 BF16；B1 同时消除显式 cast 中间张量" },
        { item: "接入方式", value: "可恢复上下文切换 eager attention 函数；模块补丁是进程级实验接口" },
        { item: "评测口径", value: "固定长度、忽略 EOS、每次重建 Cache；TTFT/TPOT 同步计时" },
      ],
      correctness: modelCorrectnessRows(shortCorrectness, longCorrectness, numericalDiagnostics),
      performanceChart: performance.chart,
      metrics: performance.metrics,
      performanceNote: modelBoundary,
    },
    amdahl: (() => {
      const value = amdahlData(profile, performance);
      value.insights.push(modelBoundary);
      return value;
    })(),
    limitations: [
      "长上下文 Prefill 与 Cache Logits 未通过预先冻结阈值；即使逐步 greedy Token 一致，也不能判定数值验证通过。",
      "自研 Qwen 后端目前属于研究性性能实验，尚未达到 production-validated 状态。",
      "结论来自单张 RTX 4090、固定 PyTorch / Transformers / CUDA 组合，跨 GPU 需要重新离线调优。",
      "自定义算子面向推理、连续最后一维且 N≤16384；训练和不支持布局由 PyTorch 接管。",
      "SDPA/Flash Attention 的融合范围更大；Softmax 微优化不能替代完整 Attention 结构优化。",
    ],
    reproduction: [
      { step: "编译", command: "python setup.py build_ext --inplace" },
      { step: "算子正确性", command: "python -m pytest tests/test_correctness.py -q" },
      { step: "完整算子网格", command: "python benchmarks/benchmark_softmax.py --suite full" },
      { step: "Qwen 形状调优", command: "python benchmarks/tune_qwen_shapes.py" },
      { step: "模型基准", command: "python benchmarks/benchmark_qwen3.py --dispatch-table results/dispatch.json ..." },
      { step: "Profiler", command: "python profiling/profile_model.py --phase prefill --input-length 1024 ..." },
    ],
    sources: {
      report: args.report,
      operator: resultPath("kernel_results.csv"),
      profile: `${resultPath("profile_prefill", "summary.json")}；${resultPath("profiling_analysis.json")}`,
      model: resultPath("model_aggregate.csv"),
      correctness: resultPath("model_long_context.json"),
    },
  };

  const outputPath = path.resolve(args.output);
  const relative = path.relative(WORKSPACE, outputPath);
  if (relative.startsWith("..") || path.isAbsolute(relative)) {
    throw new Error("output must stay inside /private/tmp/softmax_deck");
  }
  await fs.mkdir(path.dirname(outputPath), { recursive: true });
  await fs.writeFile(outputPath, `${JSON.stringify(data, null, 2)}\n`, { flag: "wx" });
  console.log(JSON.stringify({
    output: outputPath,
    kernelShapes: kernel.shapes,
    exactBf16DispatchKeys: heatmap.exactCount,
    modelCase: performance.context,
    modelRows: modelRows.length,
  }, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
