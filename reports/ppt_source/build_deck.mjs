import fs from "node:fs/promises";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";

import { Presentation, PresentationFile } from "@oai/artifact-tool";

const WORKSPACE = path.dirname(fileURLToPath(import.meta.url));
const SKILL_DIR = "/Users/mac/.codex/plugins/cache/openai-primary-runtime/presentations/26.1116.12010/skills/presentations";
const RUNTIME_PYTHON = "/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python";
const RUNTIME_BIN_DIR = "/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin";
const RUNTIME_NODE = "/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node";
const RUNTIME_NODE_MODULES = "/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules";
const FONT = "PingFang SC";
const SLIDE_WIDTH = 1280;
const SLIDE_HEIGHT = 720;
const EXPECTED_SIZE_EMU = "12192000,6858000";

const COLORS = {
  navy: "#0B1F3A",
  blue: "#2563EB",
  cyan: "#0891B2",
  teal: "#0F766E",
  purple: "#7C3AED",
  amber: "#B45309",
  red: "#B42318",
  slate: "#475569",
  muted: "#64748B",
  grid: "#D8E1EC",
  pale: "#F4F7FB",
  white: "#FFFFFF",
};
const SERIES_COLORS = [COLORS.blue, COLORS.cyan, COLORS.purple, COLORS.amber];

process.env.RUNTIME_NODE_MODULES ??= RUNTIME_NODE_MODULES;
process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES ??= RUNTIME_NODE_MODULES;

const {
  applyPresentationChartFont,
  finalizePresentation,
  makeNativeBulletParagraphs,
} = await import(pathToFileURL(path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs")).href);

function parseArgs(argv) {
  const args = {
    input: path.join(WORKSPACE, "deck_data.json"),
    output: path.join(WORKSPACE, "output", "editable.pptx"),
  };
  for (let index = 2; index < argv.length; index += 1) {
    const flag = argv[index];
    if (flag === "--input" || flag === "--output") {
      const value = argv[index + 1];
      if (!value) throw new Error(`${flag} requires a path`);
      args[flag.slice(2)] = path.resolve(value);
      index += 1;
    } else {
      throw new Error(`unknown argument: ${flag}`);
    }
  }
  return args;
}

function requireObject(value, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be an object`);
  }
  return value;
}

function requireText(value, label) {
  if (typeof value !== "string" || !value.trim()) throw new Error(`${label} must be nonempty text`);
  return value.trim();
}

function requireArray(value, label, minimum = 1) {
  if (!Array.isArray(value) || value.length < minimum) {
    throw new Error(`${label} must contain at least ${minimum} item(s)`);
  }
  return value;
}

function validateMetricRows(rows, label) {
  requireArray(rows, label);
  for (const [index, row] of rows.entries()) {
    requireObject(row, `${label}[${index}]`);
    requireText(row.item, `${label}[${index}].item`);
    requireText(row.value, `${label}[${index}].value`);
  }
}

function validateChart(chart, label) {
  requireObject(chart, label);
  requireText(chart.title, `${label}.title`);
  requireText(chart.unit, `${label}.unit`);
  const categories = requireArray(chart.categories, `${label}.categories`, 2);
  const series = requireArray(chart.series, `${label}.series`);
  for (const [index, item] of series.entries()) {
    requireText(item.name, `${label}.series[${index}].name`);
    if (!Array.isArray(item.values) || item.values.length !== categories.length ||
        item.values.some((value) => typeof value !== "number" || !Number.isFinite(value))) {
      throw new Error(`${label}.series[${index}].values must be finite numbers matching categories`);
    }
  }
}

function validateData(data) {
  requireObject(data, "deck data");
  const metadata = requireObject(data.metadata, "metadata");
  for (const key of ["title", "subtitle", "authorLine", "dateLine"]) {
    requireText(metadata[key], `metadata.${key}`);
  }
  validateMetricRows(metadata.environment, "metadata.environment");
  requireArray(data.objectives, "objectives", 2).forEach((item, index) => requireText(item, `objectives[${index}]`));

  const stability = requireObject(data.stability, "stability");
  requireText(stability.formula, "stability.formula");
  requireArray(stability.points, "stability.points", 2)
    .forEach((item, index) => requireText(item, `stability.points[${index}]`));
  requireArray(stability.semantics, "stability.semantics", 3).forEach((row, index) => {
    requireText(row.case, `stability.semantics[${index}].case`);
    requireText(row.contract, `stability.semantics[${index}].contract`);
  });

  const implementations = requireArray(data.implementations, "implementations", 7);
  if (implementations.length !== 7) {
    throw new Error("implementations must contain exactly V0 through V6");
  }
  implementations.forEach((item, index) => {
    for (const key of ["version", "name", "mechanism", "boundary"]) {
      requireText(item[key], `implementations[${index}].${key}`);
    }
  });
  const raceFix = requireObject(data.raceFix, "raceFix");
  for (const key of ["symptom", "rootCause", "fix"]) requireText(raceFix[key], `raceFix.${key}`);
  if (!Number.isSafeInteger(raceFix.regressionTests) || raceFix.regressionTests < 1) {
    throw new Error("raceFix.regressionTests must be a positive integer");
  }
  validateMetricRows(raceFix.verification, "raceFix.verification");

  const operator = requireObject(data.operator, "operator");
  validateChart(operator.latencyChart, "operator.latencyChart");
  validateMetricRows(operator.peakSummary, "operator.peakSummary");
  const heatmap = requireObject(operator.heatmap, "operator.heatmap");
  const heatmapColumns = requireArray(heatmap.columns, "operator.heatmap.columns", 2);
  for (const [index, row] of requireArray(heatmap.rows, "operator.heatmap.rows", 2).entries()) {
    requireText(row.label, `operator.heatmap.rows[${index}].label`);
    if (!Array.isArray(row.values) || row.values.length !== heatmapColumns.length) {
      throw new Error(`operator.heatmap.rows[${index}].values must match columns`);
    }
  }
  requireArray(operator.insights, "operator.insights", 2)
    .forEach((item, index) => requireText(item, `operator.insights[${index}]`));

  const profile = requireObject(data.profile, "profile");
  validateChart(profile.chart, "profile.chart");
  requireArray(profile.insights, "profile.insights", 2)
    .forEach((item, index) => requireText(item, `profile.insights[${index}]`));

  const model = requireObject(data.model, "model");
  validateMetricRows(model.integration, "model.integration");
  validateMetricRows(model.correctness, "model.correctness");
  validateChart(model.performanceChart, "model.performanceChart");
  validateMetricRows(model.metrics, "model.metrics");
  requireText(model.performanceNote, "model.performanceNote");

  const amdahl = requireObject(data.amdahl, "amdahl");
  validateChart(amdahl.chart, "amdahl.chart");
  validateMetricRows(amdahl.metrics, "amdahl.metrics");
  requireArray(amdahl.insights, "amdahl.insights", 2)
    .forEach((item, index) => requireText(item, `amdahl.insights[${index}]`));
  requireArray(data.limitations, "limitations", 3)
    .forEach((item, index) => requireText(item, `limitations[${index}]`));
  for (const [index, row] of requireArray(data.reproduction, "reproduction", 4).entries()) {
    requireText(row.step, `reproduction[${index}].step`);
    requireText(row.command, `reproduction[${index}].command`);
  }
  const sources = requireObject(data.sources, "sources");
  for (const key of ["report", "operator", "profile", "model", "correctness"]) {
    requireText(sources[key], `sources.${key}`);
  }
}

function addTextbox(slide, text, position, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position,
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    typeface: FONT,
    fontSize: "18pt",
    color: COLORS.navy,
    autoFit: "none",
    insets: 0,
    ...style,
  };
  return shape;
}

function addTitle(slide, title) {
  return addTextbox(slide, title, { left: 72, top: 42, width: 1136, height: 56 }, {
    fontSize: "32pt",
    bold: true,
    color: COLORS.navy,
  });
}

function addBullets(slide, items, position, options = {}) {
  const shape = addTextbox(slide, "", position, {
    fontSize: options.fontSize ?? "18pt",
    color: options.color ?? COLORS.slate,
    lineSpacing: options.lineSpacing ?? 1.08,
  });
  shape.text = makeNativeBulletParagraphs(items.map(String), {
    marginLeftPoints: options.marginLeftPoints ?? 18,
    hangingPoints: options.hangingPoints ?? 9,
    spaceAfterPoints: options.spaceAfterPoints ?? 12,
  });
  shape.text.style = {
    typeface: FONT,
    fontSize: options.fontSize ?? "18pt",
    color: options.color ?? COLORS.slate,
    autoFit: "none",
    insets: 0,
  };
  return shape;
}

function metricValues(rows, headers = ["项目", "结果"]) {
  return [headers, ...rows.map((row) => [row.item, row.value])];
}

function addTable(slide, values, position, options = {}) {
  const rows = values.length;
  const columns = values[0].length;
  if (!values.every((row) => Array.isArray(row) && row.length === columns)) {
    throw new Error("table rows must have equal column counts");
  }
  const table = slide.tables.add({
    rows,
    columns,
    left: position.left,
    top: position.top,
    width: position.width,
    height: position.height,
    values,
    ...(options.columnWidths ? { columnWidths: options.columnWidths } : {}),
  });
  table.styleOptions = { headerRow: true, bandedRows: false };
  table.borders.assign({ style: "solid", fill: COLORS.grid, width: 1 });
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      const cell = table.getCell(row, column);
      cell.fill = row === 0 ? COLORS.navy : (row % 2 === 0 ? COLORS.pale : COLORS.white);
      cell.text.style = {
        typeface: FONT,
        fontSize: options.fontSize ?? "16pt",
        color: row === 0 ? COLORS.white : COLORS.navy,
        bold: row === 0 || (options.boldFirstColumn && column === 0),
        verticalAlignment: "middle",
        autoFit: "shrinkText",
      };
    }
  }
  if (table.rows?.[0]) table.rows[0].height = options.headerHeight ?? 46;
  return table;
}

function chartSeries(series, type) {
  return series.map((item, index) => type === "line" ? {
    name: item.name,
    values: item.values,
    line: { style: "solid", fill: SERIES_COLORS[index % SERIES_COLORS.length], width: 3 },
    marker: { symbol: "circle", size: 6, fill: SERIES_COLORS[index % SERIES_COLORS.length] },
  } : {
    name: item.name,
    values: item.values,
    fill: SERIES_COLORS[index % SERIES_COLORS.length],
  });
}

function addChart(slide, config, position, type = "bar") {
  const chart = slide.charts.add(type, {
    position,
    title: config.title,
    titlePlacement: "aboveChart",
    titleTextStyle: { typeface: FONT, fontSize: "18pt", bold: true, fill: COLORS.navy },
    categories: config.categories,
    series: chartSeries(config.series, type),
    hasLegend: config.series.length > 1,
    legend: {
      position: "bottom",
      overlay: false,
      textStyle: { typeface: FONT, fontSize: "12pt", fill: COLORS.slate },
    },
    ...(type === "bar" ? {
      barOptions: { direction: "column", grouping: "clustered", gapWidth: 70 },
    } : {
      lineOptions: { grouping: "standard", smooth: false },
    }),
    xAxis: {
      textStyle: { typeface: FONT, fontSize: "11pt", fill: COLORS.slate },
      line: { style: "solid", fill: COLORS.grid, width: 1 },
    },
    yAxis: {
      title: { text: config.unit, textStyle: { typeface: FONT, fontSize: "11pt", fill: COLORS.slate } },
      textStyle: { typeface: FONT, fontSize: "11pt", fill: COLORS.slate },
      majorGridlines: { style: "solid", fill: COLORS.grid, width: 1 },
      line: { style: "solid", fill: COLORS.grid, width: 1 },
    },
    dataLabels: type === "bar" ? {
      showValue: true,
      position: "outEnd",
      numberFormatCode: "0.000",
      numberFormatSourceLinked: false,
      textStyle: { typeface: FONT, fontSize: "10pt", fill: COLORS.navy },
    } : {
      showValue: false,
      textStyle: { typeface: FONT, fontSize: "10pt", fill: COLORS.navy },
    },
    chartFill: COLORS.white,
    chartLine: { style: "solid", fill: "none", width: 0 },
    plotAreaFill: COLORS.white,
    plotAreaLine: { style: "solid", fill: "none", width: 0 },
  });
  applyPresentationChartFont(chart, { fontFamily: FONT });
  return chart;
}

function addNotes(slide, sources, detail = "") {
  const sourceText = sources.filter(Boolean).map((source) => `数据来源：${source}`).join("\n");
  slide.speakerNotes.text = [sourceText, detail].filter(Boolean).join("\n");
}

function variantFill(value) {
  const text = String(value).toLowerCase();
  if (text.includes("warp")) return "#DCFCE7";
  if (text.includes("vector")) return "#EDE9FE";
  if (text.includes("online")) return "#FEF3C7";
  if (text.includes("block")) return "#DBEAFE";
  if (text.includes("naive")) return "#FEE2E2";
  return COLORS.pale;
}

function buildPresentation(data) {
  const presentation = Presentation.create({ slideSize: { width: SLIDE_WIDTH, height: SLIDE_HEIGHT } });

  // 1. Cover
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTextbox(slide, data.metadata.title, { left: 96, top: 150, width: 1088, height: 150 }, {
      fontSize: "42pt",
      bold: true,
      color: COLORS.navy,
      verticalAlignment: "middle",
    });
    addTextbox(slide, data.metadata.subtitle, { left: 96, top: 322, width: 980, height: 78 }, {
      fontSize: "22pt",
      color: COLORS.blue,
    });
    addTextbox(slide, `${data.metadata.authorLine}\n${data.metadata.dateLine}`, {
      left: 96, top: 520, width: 700, height: 92,
    }, { fontSize: "17pt", color: COLORS.slate, lineSpacing: 1.3 });
    addNotes(slide, [data.sources.report]);
  }

  // 2. Objective and environment
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "实验目标与运行环境");
    addTextbox(slide, "研究问题", { left: 72, top: 135, width: 430, height: 42 }, {
      fontSize: "21pt", bold: true, color: COLORS.blue,
    });
    addBullets(slide, data.objectives, { left: 72, top: 190, width: 475, height: 410 }, {
      fontSize: "18pt", spaceAfterPoints: 14,
    });
    addTable(slide, metricValues(data.metadata.environment, ["环境", "版本或配置"]), {
      left: 590, top: 136, width: 618, height: 470,
    }, { columnWidths: [190, 428], fontSize: "15pt", boldFirstColumn: true });
    addNotes(slide, [data.sources.report, data.sources.operator]);
  }

  // 3. Stable semantics
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "数值稳定的 Softmax 语义");
    addTextbox(slide, data.stability.formula, { left: 92, top: 130, width: 1096, height: 92 }, {
      fontSize: "28pt", bold: true, color: COLORS.blue, alignment: "center", verticalAlignment: "middle",
    });
    addBullets(slide, data.stability.points, { left: 72, top: 246, width: 500, height: 335 }, {
      fontSize: "18pt", spaceAfterPoints: 13,
    });
    addTable(slide, [
      ["边界输入", "与 PyTorch 对齐的输出契约"],
      ...data.stability.semantics.map((row) => [row.case, row.contract]),
    ], { left: 610, top: 238, width: 598, height: 350 }, {
      columnWidths: [190, 408], fontSize: "15pt", boldFirstColumn: true,
    });
    addNotes(slide, [data.sources.report, data.sources.correctness]);
  }

  // 4. V0-V6
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "V0–V6 实现路径");
    const values = [["版本", "实现", "核心机制", "适用边界"], ...data.implementations.map((item) => [
      item.version, item.name, item.mechanism, item.boundary,
    ])];
    addTable(slide, values, { left: 72, top: 126, width: 1136, height: 500 }, {
      columnWidths: [92, 178, 535, 331], fontSize: "15pt", boldFirstColumn: true, headerHeight: 48,
    });
    addNotes(slide, [data.sources.report, data.sources.operator]);
  }

  // 5. Race and correctness
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "共享内存竞态修复与正确性回归");
    addTextbox(slide, `${data.raceFix.regressionTests}`, { left: 78, top: 132, width: 210, height: 105 }, {
      fontSize: "48pt", bold: true, color: COLORS.blue, alignment: "center", verticalAlignment: "middle",
    });
    addTextbox(slide, "项 GPU 回归通过", { left: 76, top: 238, width: 230, height: 42 }, {
      fontSize: "18pt", bold: true, color: COLORS.navy, alignment: "center",
    });
    addTextbox(slide, "触发症状", { left: 350, top: 132, width: 150, height: 34 }, {
      fontSize: "18pt", bold: true, color: COLORS.blue,
    });
    addTextbox(slide, data.raceFix.symptom, { left: 350, top: 170, width: 830, height: 64 }, {
      fontSize: "17pt", color: COLORS.slate,
    });
    addTextbox(slide, "根因与修复", { left: 350, top: 252, width: 160, height: 34 }, {
      fontSize: "18pt", bold: true, color: COLORS.blue,
    });
    addTextbox(slide, `${data.raceFix.rootCause}\n${data.raceFix.fix}`, {
      left: 350, top: 290, width: 830, height: 104,
    }, { fontSize: "17pt", color: COLORS.slate, lineSpacing: 1.2 });
    addTable(slide, metricValues(data.raceFix.verification, ["验证范围", "结果"]), {
      left: 72, top: 430, width: 1136, height: 190,
    }, { columnWidths: [310, 826], fontSize: "15pt", boldFirstColumn: true });
    addNotes(slide, [data.sources.correctness, data.sources.report]);
  }

  // 6. Operator results
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "算子延迟与最优内核");
    addChart(slide, data.operator.latencyChart, { left: 58, top: 120, width: 810, height: 500 }, "line");
    addTable(slide, metricValues(data.operator.peakSummary, ["统计项", "实测值"]), {
      left: 900, top: 166, width: 308, height: 330,
    }, { columnWidths: [138, 170], fontSize: "14pt", boldFirstColumn: true });
    addTextbox(slide, data.operator.insights.slice(0, 2).join("\n"), {
      left: 900, top: 520, width: 308, height: 105,
    }, { fontSize: "14pt", color: COLORS.slate, lineSpacing: 1.18 });
    addNotes(slide, [data.sources.operator], "图中所有数值直接来自算子基准结果，未插值未补点。");
  }

  // 7. Dispatch heatmap
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "离线调度表的形状分区");
    const values = [
      ["M / N", ...data.operator.heatmap.columns],
      ...data.operator.heatmap.rows.map((row) => [row.label, ...row.values]),
    ];
    const table = addTable(slide, values, { left: 72, top: 132, width: 1136, height: 390 }, {
      fontSize: "14pt", boldFirstColumn: true,
    });
    for (let row = 1; row < values.length; row += 1) {
      for (let column = 1; column < values[0].length; column += 1) {
        table.getCell(row, column).fill = variantFill(values[row][column]);
      }
    }
    addBullets(slide, data.operator.insights, { left: 92, top: 548, width: 1080, height: 100 }, {
      fontSize: "15pt", spaceAfterPoints: 7,
    });
    addNotes(slide, [data.sources.operator], "表格单元格均对应已实测的 device + dtype:M:N 精确键。");
  }

  // 8. Profiling
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "Prefill 路径的耗时构成");
    addChart(slide, data.profile.chart, { left: 62, top: 126, width: 790, height: 500 }, "bar");
    addTextbox(slide, "分析结论", { left: 900, top: 160, width: 280, height: 40 }, {
      fontSize: "20pt", bold: true, color: COLORS.blue,
    });
    addBullets(slide, data.profile.insights, { left: 900, top: 220, width: 300, height: 330 }, {
      fontSize: "15pt", spaceAfterPoints: 10,
    });
    addNotes(slide, [data.sources.profile]);
  }

  // 9. Integration and BF16
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "模型集成与 BF16 舍入契约");
    addTextbox(slide, "集成边界", { left: 72, top: 124, width: 220, height: 40 }, {
      fontSize: "20pt", bold: true, color: COLORS.blue,
    });
    addTable(slide, metricValues(data.model.integration, ["项目", "实现约束"]), {
      left: 72, top: 174, width: 548, height: 410,
    }, { columnWidths: [175, 373], fontSize: "14pt", boldFirstColumn: true });
    addTextbox(slide, "正确性核验", { left: 660, top: 124, width: 220, height: 40 }, {
      fontSize: "20pt", bold: true, color: COLORS.blue,
    });
    addTable(slide, metricValues(data.model.correctness, ["场景", "实测结果"]), {
      left: 660, top: 174, width: 548, height: 470,
    }, { columnWidths: [150, 398], fontSize: "11pt", boldFirstColumn: true, headerHeight: 40 });
    addNotes(slide, [data.sources.model, data.sources.correctness]);
  }

  // 10. Model performance
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "模型端 TTFT 与 TPOT");
    addChart(slide, data.model.performanceChart, { left: 58, top: 120, width: 810, height: 500 }, "bar");
    addTable(slide, metricValues(data.model.metrics, ["指标", "实测值"]), {
      left: 900, top: 158, width: 308, height: 350,
    }, { columnWidths: [112, 196], fontSize: "12pt", boldFirstColumn: true });
    addTextbox(slide, data.model.performanceNote, {
      left: 900, top: 522, width: 308, height: 120,
    }, { fontSize: "10.5pt", color: COLORS.muted, lineSpacing: 1.08 });
    addNotes(slide, [data.sources.model]);
  }

  // 11. Amdahl and SDPA
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "Amdahl 上限与 SDPA 差距");
    addChart(slide, data.amdahl.chart, { left: 58, top: 120, width: 720, height: 490 }, "bar");
    addTable(slide, metricValues(data.amdahl.metrics, ["量化项", "结果"]), {
      left: 822, top: 134, width: 386, height: 280,
    }, { columnWidths: [245, 141], fontSize: "12pt", boldFirstColumn: true, headerHeight: 40 });
    addBullets(slide, data.amdahl.insights.slice(0, 2), { left: 822, top: 438, width: 386, height: 158 }, {
      fontSize: "13pt", spaceAfterPoints: 7,
    });
    addTextbox(slide, data.amdahl.insights.at(-1), { left: 838, top: 606, width: 360, height: 68 }, {
      fontSize: "9.5pt", color: COLORS.red, lineSpacing: 1.04,
    });
    addNotes(slide, [data.sources.model, data.sources.profile]);
  }

  // 12. Limitations and reproduction
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLORS.white;
    addTitle(slide, "限制、复现与后续工作");
    addTextbox(slide, "实验限制", { left: 72, top: 128, width: 220, height: 40 }, {
      fontSize: "20pt", bold: true, color: COLORS.blue,
    });
    addBullets(slide, data.limitations, { left: 72, top: 180, width: 430, height: 430 }, {
      fontSize: "17pt", spaceAfterPoints: 13,
    });
    addTextbox(slide, "复现步骤", { left: 550, top: 128, width: 220, height: 40 }, {
      fontSize: "20pt", bold: true, color: COLORS.blue,
    });
    addTable(slide, [
      ["步骤", "命令"],
      ...data.reproduction.map((row) => [row.step, row.command]),
    ], { left: 550, top: 180, width: 658, height: 430 }, {
      columnWidths: [130, 528], fontSize: "12pt", boldFirstColumn: true,
    });
    addNotes(slide, [data.sources.report, data.sources.operator, data.sources.model]);
  }

  return presentation;
}

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

function runPython(script, args) {
  const result = spawnSync(RUNTIME_PYTHON, ["-B", script, ...args], {
    cwd: WORKSPACE,
    shell: false,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
    env: {
      ...process.env,
      PATH: `${RUNTIME_BIN_DIR}:${process.env.PATH ?? ""}`,
      RUNTIME_NODE,
      RUNTIME_NODE_MODULES,
      CODEX_PRIMARY_RUNTIME_NODE_MODULES: RUNTIME_NODE_MODULES,
      PYTHONDONTWRITEBYTECODE: "1",
    },
  });
  if (result.error || result.signal || result.status !== 0) {
    throw new Error(`validation command failed: ${script}\n${result.stdout}\n${result.stderr}`);
  }
  return result;
}

async function main() {
  const args = parseArgs(process.argv);
  const raw = await fs.readFile(args.input, "utf8").catch((error) => {
    throw new Error(
      `deck data is unavailable at ${args.input}; create it from the completed GPU result files before building`,
      { cause: error },
    );
  });
  const data = JSON.parse(raw);
  validateData(data);

  const outputPath = path.resolve(args.output);
  const relativeOutput = path.relative(WORKSPACE, outputPath);
  if (relativeOutput.startsWith("..") || path.isAbsolute(relativeOutput)) {
    throw new Error("output must stay inside /private/tmp/softmax_deck");
  }
  try {
    await fs.access(outputPath);
    throw new Error(`refusing to overwrite existing output: ${outputPath}`);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }

  const buildDir = path.join(WORKSPACE, "build", "final");
  const previewDir = path.join(WORKSPACE, "previews", "artifact-tool");
  const finalSlidesDir = path.join(WORKSPACE, "previews", "final-slides");
  await fs.mkdir(buildDir, { recursive: true });
  await fs.mkdir(previewDir, { recursive: true });
  await fs.mkdir(path.dirname(outputPath), { recursive: true });

  const presentation = buildPresentation(data);
  if (presentation.slides.items.length !== 12) {
    throw new Error(`expected 12 slides, built ${presentation.slides.items.length}`);
  }

  for (const [index, slide] of presentation.slides.items.entries()) {
    const stem = `slide-${String(index + 1).padStart(2, "0")}`;
    await writeBlob(
      path.join(previewDir, `${stem}.png`),
      await presentation.export({ slide, format: "png", scale: 1 }),
    );
    const layout = await slide.export({ format: "layout" });
    await fs.writeFile(path.join(previewDir, `${stem}.layout.json`), await layout.text());
  }

  const candidatePath = path.join(buildDir, "candidate.pptx");
  await (await PresentationFile.exportPptx(presentation)).save(candidatePath);
  const receiptPath = path.join(
    buildDir,
    `${path.basename(path.dirname(outputPath))}-${path.basename(outputPath)}.validation.json`,
  );
  const requirements = {
    explicitTotalSlideCount: 12,
    requiredNativeTableOwnerSlides: [2, 3, 4, 5, 6, 7, 9, 10, 11, 12],
    requiredNativeChartOwnerSlides: [6, 8, 10, 11],
    requiredEmbeddedWorkbookChartOwnerSlides: [],
    materializeLiteralChartWorkbooks: true,
    nativeChartTargetApplication: "powerpoint",
  };
  const result = await finalizePresentation({
    ...requirements,
    workspaceDir: WORKSPACE,
    candidatePath,
    finalPath: outputPath,
    pythonExecutable: RUNTIME_PYTHON,
    integrityValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_layout_geometry.py"),
    layoutArgs: [
      "--expected-slide-size-emu", EXPECTED_SIZE_EMU,
      "--expected-slide-count", "12",
      "--expected-aspect", "16:9",
      "--validate-bullet-geometry",
      "--validate-heading-fit",
      "--validate-heading-punctuation",
      "--cover-role", "cover",
      "--cover-word-limit", "48",
      "--max-content-prose-words", "210",
      ...requirements.requiredNativeTableOwnerSlides.flatMap((number) => ["--require-native-table-slide", String(number)]),
    ],
    requiredNativeTableOwnerSlides: requirements.requiredNativeTableOwnerSlides,
    fontPolicy: {
      basis: "design",
      families: [FONT],
      scriptFonts: { ea: FONT },
    },
    verifyArtifactToolImport: true,
    receiptPath,
  });

  await fs.rm(finalSlidesDir, { recursive: true, force: true });
  runPython(path.join(SKILL_DIR, "container_tools/render_slides.py"), [
    outputPath,
    "--output_dir", finalSlidesDir,
    "--width", "1600",
    "--height", "900",
  ]);
  runPython(path.join(SKILL_DIR, "container_tools/slides_test.py"), [outputPath]);
  console.log(JSON.stringify({
    outputPath,
    slideCount: 12,
    previewDir,
    finalSlidesDir,
    receiptPath,
    finalizer: result,
  }, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
