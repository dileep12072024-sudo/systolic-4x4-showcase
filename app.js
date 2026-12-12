const PRESETS = {
  edge: {
    A: [[1, 2, 1, 0], [0, 1, 2, 1], [-1, 0, 1, 2], [2, 1, 0, -1]],
    B: [[1, 0, -1, 2], [2, 1, 0, 1], [1, 2, 1, 0], [0, -1, 2, 1]],
  },
  identity: {
    A: [[12, -5, 8, 3], [4, 9, -2, 7], [-6, 11, 5, 1], [3, 0, -8, 15]],
    B: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
  },
  attention: {
    A: [[3, -1, 4, 2], [1, 5, -2, 0], [-3, 2, 6, 1], [2, 4, -1, 3]],
    B: [[2, 1, -1, 3], [0, 4, 2, -2], [1, -3, 5, 1], [3, 2, 0, 4]],
  },
};

const VERILOG_SRC = `// 4x4 INT8 Systolic Array Matrix-Multiply Accelerator (AI/ML Inference Core)
module pe_mac (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    input  wire signed [7:0]  a_in,
    input  wire signed [7:0]  b_in,
    output reg  signed [7:0]  a_out,
    output reg  signed [7:0]  b_out,
    output reg  signed [19:0] acc_out
);
    wire signed [15:0] prod;
    assign prod = a_in * b_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out   <= 8'sd0;
            b_out   <= 8'sd0;
            acc_out <= 20'sd0;
        end else if (clear_acc) begin
            a_out   <= 8'sd0;
            b_out   <= 8'sd0;
            acc_out <= 20'sd0;
        end else if (en) begin
            a_out   <= a_in;
            b_out   <= b_in;
            acc_out <= acc_out + {{4{prod[15]}}, prod};
        end
    end
endmodule

module systolic_4x4 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    input  wire [31:0] a_vec,   // 4 x 8-bit signed row inputs
    input  wire [31:0] b_vec,   // 4 x 8-bit signed col inputs
    input  wire [3:0]  out_sel, // Select which of 16 accumulators to read
    output reg  [19:0] c_out,
    output reg         valid_out
);
    wire signed [7:0]  a_wire [0:3][0:4];
    wire signed [7:0]  b_wire [0:4][0:3];
    wire signed [19:0] acc    [0:3][0:3];

    genvar i, j;
    generate
        for (i = 0; i < 4; i = i + 1) begin : ROW_IN
            assign a_wire[i][0] = a_vec[i*8 +: 8];
        end
        for (j = 0; j < 4; j = j + 1) begin : COL_IN
            assign b_wire[0][j] = b_vec[j*8 +: 8];
        end
        for (i = 0; i < 4; i = i + 1) begin : ROW
            for (j = 0; j < 4; j = j + 1) begin : COL
                pe_mac u_pe (
                    .clk(clk), .rst_n(rst_n), .clear_acc(clear_acc), .en(en),
                    .a_in(a_wire[i][j]), .b_in(b_wire[i][j]),
                    .a_out(a_wire[i][j+1]), .b_out(b_wire[i+1][j]),
                    .acc_out(acc[i][j])
                );
            end
        end
    endgenerate

    wire [1:0] sel_r = out_sel[3:2];
    wire [1:0] sel_c = out_sel[1:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_out     <= 20'd0;
            valid_out <= 1'b0;
        end else begin
            c_out     <= acc[sel_r][sel_c];
            valid_out <= en;
        end
    end
endmodule`;

const SDC_CONFIG_SRC = `# === constraint.sdc ===
current_design systolic_4x4
set clk_name  clk
set clk_port_name clk
set clk_period 2.5
set clk_io_pct 0.2

set clk_port [get_ports $clk_port_name]
create_clock -name $clk_name -period $clk_period $clk_port

set non_clock_inputs [lsearch -inline -all -not -exact [all_inputs] $clk_port]
set_input_delay  [expr $clk_period * $clk_io_pct] -clock $clk_name $non_clock_inputs
set_output_delay [expr $clk_period * $clk_io_pct] -clock $clk_name [all_outputs]

# === config.mk ===
export DESIGN_NAME = systolic_4x4
export PLATFORM    = nangate45
export VERILOG_FILES = $(DESIGN_HOME)/src/$(DESIGN_NAME)/systolic_4x4.v
export SDC_FILE      = $(DESIGN_HOME)/$(PLATFORM)/$(DESIGN_NAME)/constraint.sdc
export CORE_UTILIZATION = 55
export PLACE_DENSITY_LB_ADDON = 0.20
export TNS_END_PERCENT = 100
export GPL_PLACE_IOS = 1`;

let matA = structuredClone(PRESETS.edge.A);
let matB = structuredClone(PRESETS.edge.B);
let cycle = 0;
const MAX_CYCLES = 10;
let playTimer = null;
let selectedPE = [0, 0];

let PEs = [];
function initPEs() {
  PEs = Array.from({ length: 4 }, () =>
    Array.from({ length: 4 }, () => ({ a: 0, b: 0, aOut: 0, bOut: 0, prod: 0, acc: 0, active: false }))
  );
}
initPEs();

function goldenC(r, c) {
  let s = 0;
  for (let k = 0; k < 4; k++) s += matA[r][k] * matB[k][c];
  return s;
}

function stepCycle() {
  if (cycle >= MAX_CYCLES) {
    stopPlay();
    return;
  }
  const t = cycle;
  const next = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => ({})));
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const kA = t - r;
      const aIn = c === 0 ? (kA >= 0 && kA < 4 ? matA[r][kA] : 0) : PEs[r][c - 1].aOut;
      const kB = t - c;
      const bIn = r === 0 ? (kB >= 0 && kB < 4 ? matB[kB][c] : 0) : PEs[r - 1][c].bOut;
      const prod = aIn * bIn;
      const active = (t >= r + c) && (t < r + c + 4);
      next[r][c] = { a: aIn, b: bIn, aOut: aIn, bOut: bIn, prod, acc: PEs[r][c].acc + prod, active };
    }
  }
  PEs = next;
  cycle++;
  updateUI();
}

function resetSim() {
  stopPlay();
  cycle = 0;
  initPEs();
  updateUI();
}

function stopPlay() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
    document.getElementById('btnPlay').textContent = 'Auto-Play';
  }
}

function togglePlay() {
  if (playTimer) {
    stopPlay();
    return;
  }
  if (cycle >= MAX_CYCLES) resetSim();
  const ms = Number(document.getElementById('speedRange').value);
  document.getElementById('btnPlay').textContent = 'Pause';
  playTimer = setInterval(stepCycle, ms);
}

function renderMatrixInputs() {
  const build = (elId, mat, isA) => {
    const el = document.getElementById(elId);
    el.innerHTML = '';
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const inp = document.createElement('input');
        inp.type = 'number';
        inp.min = -128;
        inp.max = 127;
        inp.value = mat[r][c];
        inp.addEventListener('change', () => {
          const v = Math.max(-128, Math.min(127, parseInt(inp.value || '0', 10)));
          inp.value = v;
          if (isA) matA[r][c] = v;
          else matB[r][c] = v;
          resetSim();
        });
        el.appendChild(inp);
      }
    }
  };
  build('matA', matA, true);
  build('matB', matB, false);
}

function renderOutputMatrix() {
  const el = document.getElementById('matC');
  el.innerHTML = '';
  let settledCount = 0;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const settled = cycle >= r + c + 4 && PEs[r][c].acc === goldenC(r, c);
      if (settled) settledCount++;
      const div = document.createElement('div');
      div.className = 'c-cell' + (settled ? ' settled' : '');
      div.innerHTML = `${PEs[r][c].acc}<small>gold ${goldenC(r, c)}</small>`;
      el.appendChild(div);
    }
  }
  const b = document.getElementById('matrixMatchBadge');
  b.textContent = `${settledCount} / 16 Settled`;
  b.className = settledCount === 16 ? 'pill ok' : 'pill';
}

function toHex8(v) {
  return ((v & 0xff) >>> 0).toString(16).padStart(2, '0').toUpperCase();
}
function toHex20(v) {
  return ((v & 0xfffff) >>> 0).toString(16).padStart(5, '0').toUpperCase();
}

function updateInspector() {
  const [r, c] = selectedPE;
  const pe = PEs[r][c];
  const gold = goldenC(r, c);
  const sel = r * 4 + c;
  document.getElementById('inspPe').textContent = `PE[${r}][${c}] (4'b${sel.toString(2).padStart(4, '0')})`;
  document.getElementById('inspCout').textContent = `${pe.acc} (0x${toHex20(pe.acc)})`;
  document.getElementById('inspGold').textContent = `${gold} (0x${toHex20(gold)})`;

  // Compute bit-exact packed RTL buses a_vec[31:0] & b_vec[31:0] at current cycle
  const prevCyc = Math.max(0, cycle - 1);
  let aHex = '0x', bHex = '0x';
  for (let i = 3; i >= 0; i--) {
    const ka = prevCyc - i;
    const av = cycle > 0 && ka >= 0 && ka < 4 ? matA[i][ka] : 0;
    const kb = prevCyc - i;
    const bv = cycle > 0 && kb >= 0 && kb < 4 ? matB[kb][i] : 0;
    aHex += toHex8(av);
    bHex += toHex8(bv);
  }
  document.getElementById('busAvec').textContent = aHex;
  document.getElementById('busBvec').textContent = bHex;
  document.getElementById('busValid').textContent = cycle > 0 ? '1 (en=1)' : '0';

  const badge = document.getElementById('inspStatus');
  if (cycle >= r + c + 4 && pe.acc === gold) {
    badge.textContent = 'VERIFIED MATCH';
    badge.className = 'pill ok';
  } else {
    badge.textContent = cycle === 0 ? 'IDLE' : 'ACCUMULATING';
    badge.className = 'pill';
  }
}

function isDark() {
  return document.documentElement.getAttribute('data-theme') === 'dark';
}

function drawSystolicCanvas() {
  const dark = isDark();
  const canvas = document.getElementById('systolicCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const startX = 148, startY = 100, cellW = 128, cellH = 90, gapX = 24, gapY = 20;
  const colA = dark ? '#93c5fd' : '#1e3a8a';
  const colB = dark ? '#5eead4' : '#0f766e';
  const colIdle = dark ? '#334155' : '#cbd5e1';
  const colMuted = dark ? '#94a3b8' : '#64748b';

  ctx.font = '11px monospace';
  ctx.textAlign = 'center';
  for (let r = 0; r < 4; r++) {
    const cy = startY + r * (cellH + gapY) + cellH / 2;
    const k = cycle - r;
    const val = k >= 0 && k < 4 ? matA[r][k] : 0;
    const hot = k >= 0 && k < 4;
    ctx.fillStyle = hot ? (dark ? '#1e3a5f' : '#dbeafe') : (dark ? '#1e293b' : '#f1f5f9');
    ctx.strokeStyle = hot ? colA : colIdle;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(16, cy - 17, 90, 34, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = hot ? colA : colMuted;
    ctx.fillText(`a[${r}] = ${val}`, 61, cy + 4);

    ctx.strokeStyle = hot ? colA : colIdle;
    ctx.beginPath();
    ctx.moveTo(108, cy);
    ctx.lineTo(startX - 4, cy);
    ctx.stroke();
  }

  for (let c = 0; c < 4; c++) {
    const cx = startX + c * (cellW + gapX) + cellW / 2;
    const k = cycle - c;
    const val = k >= 0 && k < 4 ? matB[k][c] : 0;
    const hot = k >= 0 && k < 4;
    ctx.fillStyle = hot ? (dark ? '#134e4a' : '#ccfbf1') : (dark ? '#1e293b' : '#f1f5f9');
    ctx.strokeStyle = hot ? colB : colIdle;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(cx - 44, 18, 88, 32, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = hot ? colB : colMuted;
    ctx.fillText(`b[${c}] = ${val}`, cx, 38);

    ctx.strokeStyle = hot ? colB : colIdle;
    ctx.beginPath();
    ctx.moveTo(cx, 52);
    ctx.lineTo(cx, startY - 4);
    ctx.stroke();
  }

  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const x = startX + c * (cellW + gapX);
      const y = startY + r * (cellH + gapY);
      const pe = PEs[r][c];
      const isSel = selectedPE[0] === r && selectedPE[1] === c;
      const done = cycle >= r + c + 4;

      if (c < 3) {
        ctx.strokeStyle = pe.active ? colA : colIdle;
        ctx.lineWidth = pe.active ? 2 : 1;
        ctx.beginPath();
        ctx.moveTo(x + cellW, y + cellH / 2);
        ctx.lineTo(x + cellW + gapX, y + cellH / 2);
        ctx.stroke();
      }
      if (r < 3) {
        ctx.strokeStyle = pe.active ? colB : colIdle;
        ctx.lineWidth = pe.active ? 2 : 1;
        ctx.beginPath();
        ctx.moveTo(x + cellW / 2, y + cellH);
        ctx.lineTo(x + cellW / 2, y + cellH + gapY);
        ctx.stroke();
      }

      ctx.fillStyle = pe.active
        ? (dark ? '#172554' : '#eff6ff')
        : done
          ? (dark ? '#143326' : '#f0fdf4')
          : (dark ? '#1e293b' : '#ffffff');
      ctx.strokeStyle = isSel
        ? (dark ? '#fbbf24' : '#b45309')
        : pe.active
          ? colA
          : done
            ? (dark ? '#4ade80' : '#16a34a')
            : (dark ? '#475569' : '#94a3b8');
      ctx.lineWidth = isSel ? 2.5 : 1.5;
      ctx.beginPath();
      ctx.roundRect(x, y, cellW, cellH, 6);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.fillStyle = dark ? '#cbd5e1' : '#475569';
      ctx.font = 'bold 11px monospace';
      ctx.fillText(`PE[${r}][${c}]`, x + 8, y + 16);

      ctx.textAlign = 'right';
      ctx.fillStyle = done ? (dark ? '#86efac' : '#166534') : pe.active ? colA : colMuted;
      ctx.fillText(done ? 'DONE' : pe.active ? 'MAC' : 'IDLE', x + cellW - 8, y + 16);

      ctx.textAlign = 'center';
      ctx.fillStyle = dark ? '#e2e8f0' : '#334155';
      ctx.font = '11px monospace';
      ctx.fillText(`a:${pe.a}  b:${pe.b}`, x + cellW / 2, y + 36);
      ctx.fillStyle = pe.active ? (dark ? '#fbbf24' : '#b45309') : colMuted;
      ctx.fillText(`a*b = ${pe.prod}`, x + cellW / 2, y + 54);

      ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
      ctx.font = 'bold 13px monospace';
      ctx.fillText(`acc = ${pe.acc}`, x + cellW / 2, y + 76);
    }
  }
}

function updateUI() {
  const macCount = PEs.flat().filter((p) => p.active).length;
  let totalDoneMacs = 0;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      totalDoneMacs += Math.max(0, Math.min(4, cycle - (r + c)));
    }
  }

  document.getElementById('statCycle').textContent = `${cycle} / ${MAX_CYCLES}`;
  document.getElementById('statTime').textContent = `${(cycle * 2.5).toFixed(1)} ns`;
  document.getElementById('statMacs').textContent = `${totalDoneMacs} / 64`;
  document.getElementById('statReuse').textContent = cycle === 0 ? '0%' : '75%';

  const phase = document.getElementById('wavePhase');
  if (cycle === 0) {
    phase.textContent = 'IDLE — Press Step or Auto-Play';
    phase.className = 'pill';
  } else if (cycle < MAX_CYCLES) {
    phase.textContent = `WAVEFRONT ACTIVE (${macCount} PEs computing)`;
    phase.className = 'pill';
  } else {
    phase.textContent = '4x4 COMPLETE (64 MACs in 25.0 ns)';
    phase.className = 'pill ok';
  }

  renderOutputMatrix();
  updateInspector();
  drawSystolicCanvas();
}

document.getElementById('systolicCanvas').addEventListener('click', (ev) => {
  const canvas = ev.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
  const y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
  const startX = 148, startY = 100, cellW = 128, cellH = 90, gapX = 24, gapY = 20;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const bx = startX + c * (cellW + gapX);
      const by = startY + r * (cellH + gapY);
      if (x >= bx && x <= bx + cellW && y >= by && y <= by + cellH) {
        selectedPE = [r, c];
        updateInspector();
        drawSystolicCanvas();
        return;
      }
    }
  }
});

// ================= TAB 2: PHYSICAL DESIGN & SIGNOFF =================
const STAGES = [
  {
    id: 'rtl',
    name: '1. Verilog RTL & SDC',
    badge: 'systolic_4x4.v',
    desc: 'Defines 16 parameterized pe_mac instances in a 4x4 grid with a 2.5 ns (400 MHz) clock constraint.',
    metrics: ['16 PEs', 'INT8 x INT8 -> INT20', '2.5 ns Clock (400 MHz)'],
    layers: ['io'],
  },
  {
    id: 'synth',
    name: '2. Logic Synthesis (Yosys)',
    badge: '1_2_yosys.v (1.8 MB)',
    desc: 'Yosys 0.68+ & ABC synthesize behavioral arithmetic into Nangate45 standard cells and D-flip-flops.',
    metrics: ['6,779 Combinational', '533 Sequential FFs', '419 Inverters'],
    layers: ['cells', 'seq', 'io'],
  },
  {
    id: 'floorplan',
    name: '3. Floorplan & PDN',
    badge: '2_floorplan.odb (5.0 MB)',
    desc: 'Establishes the 122.5 um x 122.5 um (15,000 um^2) silicon die at 55% utilization, inserts 296 tap cells, and constructs VDD/VSS rails.',
    metrics: ['15,000 um^2 Die', '55% Utilization', '296 Tap Cells'],
    layers: ['tap', 'pdn', 'io'],
  },
  {
    id: 'place',
    name: '4. Placement & Timing Repair',
    badge: '3_place.odb (4.8 MB)',
    desc: 'Places standard cells and I/O pins across standard-cell rows without overlap and inserts 175 timing repair buffers.',
    metrics: ['175 Timing Buffers', '0 Cell Overlaps', '3_place.odb'],
    layers: ['cells', 'seq', 'tap', 'pdn', 'io'],
  },
  {
    id: 'cts',
    name: '5. Clock Tree Synthesis (CTS)',
    badge: '4_cts.odb (4.9 MB)',
    desc: 'TritonCTS builds a balanced H-tree buffer network (127 buffers, 36 inverters) feeding all 533 sequential flip-flops.',
    metrics: ['127 Clock Buffers', '36 Clock Inverters', '533 Clock Sinks'],
    layers: ['cells', 'seq', 'cts', 'pdn', 'io'],
  },
  {
    id: 'route',
    name: '6. Global & Detail Routing',
    badge: '5_1_grt.odb -> 6_final.spef',
    desc: 'FastRoute + TritonRoute complete signal routing across Metal 1–7 and Via 1–6 arrays, extracting 8.2 MB RC parasitics.',
    metrics: ['metal1–metal7 + via1–via6', '6_final.spef (8.2 MB)', '0.24% Worst IR Drop'],
    layers: ['cells', 'seq', 'cts', 'metal1', 'via1', 'metal2', 'via2', 'metal3', 'via3', 'metal4', 'via4', 'metal5', 'via5', 'metal6', 'via6', 'metal7', 'pdn', 'io'],
  },
  {
    id: 'gds',
    name: '7. Chip Finish & GDSII Mask',
    badge: '6_final.gds (6.8 MB)',
    desc: 'Inserts 8,439 fill cells across 165.87 × 163.32 µm VDD BBox, verifies 4.42 mW VSS IR drop, and merges into final 6_final.gds.',
    metrics: ['16,804 ITerms', '8,439 Fill Cells', '0 Orphan Cells'],
    layers: ['cells', 'seq', 'tap', 'fill', 'cts', 'metal1', 'via1', 'metal2', 'via2', 'metal3', 'via3', 'metal4', 'via4', 'metal5', 'via5', 'metal6', 'via6', 'metal7', 'pdn', 'ir', 'io'],
  },
];

// Exact OpenROAD 26Q4 Display Control layers & colors (from 6_final.odb viewport)
const LAYERS = [
  { id: 'metal1', label: 'metal1 (Local H)', color: '#3b5cf6' },
  { id: 'via1', label: 'via1 (M1 ↔ M2)', color: '#93a5f7' },
  { id: 'metal2', label: 'metal2 (Local V)', color: '#ef4444' },
  { id: 'via2', label: 'via2 (M2 ↔ M3)', color: '#fca5a5' },
  { id: 'metal3', label: 'metal3 (Mid Route)', color: '#22c55e' },
  { id: 'via3', label: 'via3 (M3 ↔ M4)', color: '#15803d' },
  { id: 'metal4', label: 'metal4 (Bus/Straps)', color: '#bef264' },
  { id: 'via4', label: 'via4 (M4 ↔ M5)', color: '#65a30d' },
  { id: 'metal5', label: 'metal5 (H-Power/Sig)', color: '#ec4899' },
  { id: 'via5', label: 'via5 (M5 ↔ M6)', color: '#9d174d' },
  { id: 'metal6', label: 'metal6 (Center V-Spine)', color: '#22d3ee' },
  { id: 'via6', label: 'via6 (M6 ↔ M7)', color: '#0e7490' },
  { id: 'metal7', label: 'metal7 (Top Mesh)', color: '#eab308' },
  { id: 'cells', label: 'Std Cells Comb (6,779)', color: '#1d4ed8' },
  { id: 'seq', label: 'Flip-Flops DFF (533)', color: '#0f766e' },
  { id: 'tap', label: 'Tap Cells (296)', color: '#64748b' },
  { id: 'fill', label: 'Density Fill (8,439)', color: '#cbd5e1' },
  { id: 'cts', label: 'Clock H-Tree (127+36)', color: '#f59e0b' },
  { id: 'pdn', label: 'VDD/VSS PDN (16,804 ITerms)', color: '#facc15' },
  { id: 'ir', label: 'IR Drop Heatmap (0.24%)', color: '#ea580c' },
  { id: 'io', label: 'IO BTerms & Pin Arrows', color: '#f472b6' },
];

let activeStage = 6;
let enabledLayers = new Set(STAGES[activeStage].layers);
let viewScale = 1.0, panX = 0, panY = 0;
let isDragging = false, dragStart = [0, 0], panStart = [0, 0];

function renderStageControls() {
  const list = document.getElementById('stageList');
  list.innerHTML = '';
  STAGES.forEach((st, idx) => {
    const b = document.createElement('button');
    b.className = 'stage-btn' + (idx === activeStage ? ' active' : '');
    b.innerHTML = `${st.name}<span>${st.badge}</span>`;
    b.onclick = () => {
      activeStage = idx;
      enabledLayers = new Set(st.layers);
      renderStageControls();
      renderStageView();
    };
    list.appendChild(b);
  });

  const lt = document.getElementById('layerToggles');
  lt.innerHTML = '';
  LAYERS.forEach((l) => {
    const label = document.createElement('label');
    label.className = 'layer-chk';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = enabledLayers.has(l.id);
    cb.onchange = () => {
      if (cb.checked) enabledLayers.add(l.id);
      else enabledLayers.delete(l.id);
      drawDieCanvas();
    };
    const sw = document.createElement('span');
    sw.className = 'swatch';
    sw.style.background = l.color;
    label.append(cb, sw, document.createTextNode(l.label));
    lt.appendChild(label);
  });
}

function renderStageView() {
  const st = STAGES[activeStage];
  document.getElementById('stageTitle').textContent = st.name;
  document.getElementById('stageBadge').textContent = st.badge;
  document.getElementById('stageDesc').textContent = st.desc;
  document.getElementById('stageMetrics').innerHTML = st.metrics.map((x) => `<span class="metric-chip">${x}</span>`).join('');
  drawDieCanvas();
}

function getDieGeom(W, H) {
  const baseSide = Math.min(W, H) - 70;
  const side = baseSide * viewScale;
  const dx = (W - side) / 2 + panX;
  const dy = (H - side) / 2 + panY;
  return { dx, dy, side };
}

function drawDieCanvas() {
  const dark = isDark();
  const canvas = document.getElementById('dieCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Pure procedural CAD canvas in our theme (no static PNG underlay)
  ctx.fillStyle = dark ? '#0b1120' : '#fafbfd';
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = dark ? '#1e293b' : '#e2e8f0';
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 28) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
  for (let y = 0; y < H; y += 28) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  const { dx, dy, side } = getDieGeom(W, H);
  const corePad = side * 0.05;
  const cx = dx + corePad, cy = dy + corePad, cs = side - corePad * 2;

  ctx.fillStyle = dark ? '#131d31' : '#ffffff';
  ctx.fillRect(dx, dy, side, side);
  ctx.strokeStyle = dark ? '#64748b' : '#334155';
  ctx.lineWidth = 2;
  ctx.strokeRect(dx, dy, side, side);
  ctx.strokeStyle = dark ? '#475569' : '#94a3b8';
  ctx.lineWidth = 1;
  ctx.strokeRect(cx, cy, cs, cs);

  if (enabledLayers.has('fill')) {
    ctx.fillStyle = dark ? 'rgba(148, 163, 184, 0.14)' : 'rgba(203, 213, 225, 0.28)';
    ctx.fillRect(cx, cy, cs, cs);
  }

  if (enabledLayers.has('ir')) {
    const grad = ctx.createRadialGradient(cx + cs * 0.5, cy + cs * 0.5, cs * 0.05, cx + cs * 0.5, cy + cs * 0.5, cs * 0.65);
    grad.addColorStop(0, 'rgba(234, 88, 12, 0.24)');
    grad.addColorStop(0.55, 'rgba(217, 119, 6, 0.12)');
    grad.addColorStop(1, 'rgba(15, 118, 110, 0.03)');
    ctx.fillStyle = grad;
    ctx.fillRect(cx, cy, cs, cs);
  }

  if (enabledLayers.has('cells')) {
    for (let row = 0; row < 28; row++) {
      const ry = cy + (row / 28) * cs;
      ctx.fillStyle = row % 2 === 0 ? 'rgba(29, 78, 216, 0.14)' : 'rgba(29, 78, 216, 0.07)';
      ctx.fillRect(cx + 1, ry + 1, cs - 2, Math.max(1, cs / 28 - 2));
    }
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const px = cx + (c + 0.06) * (cs / 4);
        const py = cy + (r + 0.06) * (cs / 4);
        const pw = (cs / 4) * 0.88;
        ctx.strokeStyle = dark ? 'rgba(147, 197, 253, 0.45)' : 'rgba(30, 58, 138, 0.45)';
        ctx.lineWidth = 1;
        ctx.strokeRect(px, py, pw, pw);
        if (side > 240) {
          ctx.fillStyle = dark ? '#cbd5e1' : '#334155';
          ctx.font = '10px monospace';
          ctx.fillText(`pe[${r}][${c}]`, px + 4, py + 12);
        }
      }
    }
  }

  if (enabledLayers.has('seq')) {
    ctx.fillStyle = 'rgba(15, 118, 110, 0.60)';
    for (let i = 0; i < 64; i++) {
      const rx = cx + (((i * 37) % 93) / 100) * (cs - 6);
      const ry = cy + (((i * 53) % 93) / 100) * (cs - 6);
      ctx.fillRect(rx, ry, Math.max(2, cs * 0.014), Math.max(2, cs * 0.011));
    }
  }

  if (enabledLayers.has('tap')) {
    ctx.fillStyle = '#64748b';
    for (let col = 1; col <= 6; col++) {
      const tx = cx + (col / 7) * cs;
      for (let row = 0; row < 14; row++) ctx.fillRect(tx - 1, cy + ((row + 0.4) / 14) * cs, 2, 3);
    }
  }

  if (enabledLayers.has('metal1')) {
    ctx.strokeStyle = 'rgba(59, 92, 246, 0.55)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 36; i++) {
      const y = cy + (i / 36) * cs;
      ctx.beginPath(); ctx.moveTo(cx + ((i * 19) % 30), y); ctx.lineTo(cx + cs - ((i * 13) % 30), y); ctx.stroke();
    }
  }
  if (enabledLayers.has('metal2')) {
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.50)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 30; i++) {
      const x = cx + (i / 30) * cs;
      ctx.beginPath(); ctx.moveTo(x, cy + ((i * 17) % 28)); ctx.lineTo(x, cy + cs - ((i * 23) % 28)); ctx.stroke();
    }
  }
  if (enabledLayers.has('metal3')) {
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.50)';
    ctx.lineWidth = 1.2;
    for (let i = 1; i < 22; i++) {
      const y = cy + (i / 22) * cs;
      ctx.beginPath(); ctx.moveTo(cx + cs * 0.06, y); ctx.lineTo(cx + cs * 0.94, y); ctx.stroke();
    }
  }
  if (enabledLayers.has('metal4')) {
    ctx.strokeStyle = 'rgba(132, 204, 22, 0.55)';
    ctx.lineWidth = 1.4;
    for (let i = 1; i < 14; i++) {
      const x = cx + (i / 14) * cs;
      ctx.beginPath(); ctx.moveTo(x, cy); ctx.lineTo(x, cy + cs); ctx.stroke();
    }
  }
  if (enabledLayers.has('metal5')) {
    ctx.strokeStyle = 'rgba(236, 72, 153, 0.62)';
    ctx.lineWidth = 2.0;
    for (let i = 1; i <= 7; i++) {
      const y = cy + (i / 8) * cs;
      ctx.beginPath(); ctx.moveTo(dx, y); ctx.lineTo(dx + side, y); ctx.stroke();
    }
  }
  if (enabledLayers.has('metal6')) {
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.60)';
    ctx.lineWidth = 1.8;
    for (let i = 0; i < 9; i++) {
      const x = cx + cs * (0.40 + (i / 8) * 0.22);
      ctx.beginPath(); ctx.moveTo(x, cy + cs * 0.04); ctx.lineTo(x, cy + cs * 0.96); ctx.stroke();
    }
  }
  if (enabledLayers.has('metal7') || enabledLayers.has('pdn')) {
    ctx.strokeStyle = dark ? 'rgba(250, 204, 21, 0.72)' : 'rgba(180, 83, 9, 0.72)';
    ctx.lineWidth = 2.4;
    for (const frac of [0.12, 0.29, 0.71, 0.88]) {
      const x = dx + side * frac;
      ctx.beginPath(); ctx.moveTo(x, dy); ctx.lineTo(x, dy + side); ctx.stroke();
    }
    ctx.strokeRect(dx + 2, dy + 2, side - 4, side - 4);
  }
  const anyVia = ['via1', 'via2', 'via3', 'via4', 'via5', 'via6'].some((v) => enabledLayers.has(v));
  if (anyVia) {
    ctx.fillStyle = dark ? 'rgba(147, 197, 253, 0.72)' : 'rgba(30, 58, 138, 0.55)';
    for (let i = 1; i <= 22; i++) {
      const vx = cx + ((i * 29) % 92) / 100 * cs;
      const vy = cy + ((i * 47) % 92) / 100 * cs;
      ctx.fillRect(vx - 1.5, vy - 1.5, 3, 3);
    }
  }

  if (enabledLayers.has('cts')) {
    ctx.strokeStyle = '#d97706';
    ctx.lineWidth = 2;
    const midX = cx + cs / 2, midY = cy + cs / 2;
    ctx.beginPath();
    ctx.moveTo(dx, midY); ctx.lineTo(midX, midY);
    for (const sx of [cx + cs * 0.25, cx + cs * 0.75]) {
      ctx.moveTo(midX, midY); ctx.lineTo(sx, midY);
      ctx.moveTo(sx, cy + cs * 0.25); ctx.lineTo(sx, cy + cs * 0.75);
      for (const sy of [cy + cs * 0.25, cy + cs * 0.75]) {
        ctx.moveTo(sx - cs * 0.12, sy); ctx.lineTo(sx + cs * 0.12, sy);
      }
    }
    ctx.stroke();
  }

  if (enabledLayers.has('io')) {
    ctx.fillStyle = dark ? '#f472b6' : '#991b1b';
    for (let i = 0; i < 32; i++) {
      const py = cy + (i / 32) * cs;
      ctx.fillRect(dx - 5, py, 6, 2.5);
      ctx.fillRect(dx + side - 1, py, 6, 2.5);
    }
    for (let i = 0; i < 24; i++) {
      const px = cx + (i / 24) * cs;
      ctx.fillRect(px, dy - 5, 2.5, 6);
      ctx.fillRect(px, dy + side - 1, 2.5, 6);
    }
  }

  const pxPerUm = side / 165.87;
  const barW = 30 * pxPerUm;
  const bx = Math.max(18, dx + 10), by = H - 22;
  ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
  ctx.strokeStyle = ctx.fillStyle;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(bx, by - 6); ctx.lineTo(bx, by); ctx.lineTo(bx + barW, by); ctx.lineTo(bx + barW, by - 6);
  ctx.moveTo(bx + barW / 3, by - 4); ctx.lineTo(bx + barW / 3, by);
  ctx.stroke();
  ctx.font = '11px monospace';
  ctx.fillText('0   10    30 µm', bx - 2, by - 10);

  ctx.fillStyle = dark ? '#e2e8f0' : '#0f172a';
  ctx.fillText(`BBox: 165.87 × 163.32 µm (Core 15,000 µm²) · Zoom: ${Math.round(viewScale * 100)}%`, 14, 20);
}

const dieCanvas = document.getElementById('dieCanvas');
dieCanvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  viewScale = Math.max(0.6, Math.min(4.0, viewScale * (e.deltaY < 0 ? 1.12 : 0.89)));
  drawDieCanvas();
}, { passive: false });

dieCanvas.addEventListener('mousedown', (e) => {
  isDragging = true;
  dragStart = [e.clientX, e.clientY];
  panStart = [panX, panY];
});
window.addEventListener('mouseup', () => { isDragging = false; });
dieCanvas.addEventListener('mousemove', (e) => {
  const rect = dieCanvas.getBoundingClientRect();
  const mx = ((e.clientX - rect.left) / rect.width) * dieCanvas.width;
  const my = ((e.clientY - rect.top) / rect.height) * dieCanvas.height;
  if (isDragging) {
    panX = panStart[0] + (e.clientX - dragStart[0]);
    panY = panStart[1] + (e.clientY - dragStart[1]);
    drawDieCanvas();
  }
  const { dx, dy, side } = getDieGeom(dieCanvas.width, dieCanvas.height);
  const ux = (1.14 + ((mx - dx) / side) * 165.87).toFixed(2);
  const uy = (2.34 + ((my - dy) / side) * 163.32).toFixed(2);
  document.getElementById('dieCursor').textContent = `OpenROAD Coords: (${ux} µm, ${uy} µm)`;
});
dieCanvas.addEventListener('click', (e) => {
  const rect = dieCanvas.getBoundingClientRect();
  const mx = ((e.clientX - rect.left) / rect.width) * dieCanvas.width;
  const my = ((e.clientY - rect.top) / rect.height) * dieCanvas.height;
  const { dx, dy, side } = getDieGeom(dieCanvas.width, dieCanvas.height);
  const corePad = side * 0.05;
  const cx = dx + corePad, cy = dy + corePad, cs = side - corePad * 2;
  if (mx >= cx && mx <= cx + cs && my >= cy && my <= cy + cs) {
    const col = Math.min(3, Math.max(0, Math.floor(((mx - cx) / cs) * 4)));
    const row = Math.min(3, Math.max(0, Math.floor(((my - cy) / cs) * 4)));
    document.getElementById('dieInspect').textContent =
      `Inspector: ROW[${row}].COL[${col}].u_pe · VDD ITerms: 16,804 · 33 FFs · 420 std cells · BBox 165.87×163.32 µm`;
  }
});

document.getElementById('zoomIn').onclick = () => { viewScale = Math.min(4.0, viewScale * 1.25); drawDieCanvas(); };
document.getElementById('zoomOut').onclick = () => { viewScale = Math.max(0.6, viewScale * 0.8); drawDieCanvas(); };
document.getElementById('zoomFit').onclick = () => { viewScale = 1.0; panX = 0; panY = 0; drawDieCanvas(); };

// Subtabs for Signoff / RTL / SDC
document.querySelectorAll('.subtab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.subtab').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.subpanel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`sub-${btn.dataset.sub}`).classList.add('active');
  });
});

// ================= TABS & HEALTH =================
let vncLoaded = false;
const LIVE_VNC_DEFAULT = 'https://poems-kiss-institution-minds.trycloudflare.com';
const guiParam = new URLSearchParams(window.location.search).get('gui');
const isStaticHost = window.location.hostname.endsWith('github.io');
const vncBase = (guiParam || (!isStaticHost ? '' : LIVE_VNC_DEFAULT)).replace(/\/$/, '');

function syncGuiView(online) {
  const frame = document.getElementById('vncFrame');
  const offBox = document.getElementById('vncOffline');
  const link = document.querySelector('#tab-livegui a.btn.primary');
  const targetUrl = `${vncBase}/vnc.html?autoconnect=true&resize=scale`;
  if (link) link.href = targetUrl;
  if (online) {
    offBox.style.display = 'none';
    frame.style.display = 'block';
    if (!vncLoaded || frame.src !== targetUrl) {
      frame.src = targetUrl;
      vncLoaded = true;
    }
  } else {
    frame.style.display = 'none';
    offBox.style.display = 'block';
    const msg = document.getElementById('guiStatusText');
    if (msg) msg.textContent = vncBase
      ? `Tunnel ${vncBase} is offline or restarting.`
      : 'Live OpenROAD stream URL not configured yet.';
  }
}

document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    const id = btn.dataset.tab;
    document.getElementById(`tab-${id}`).classList.add('active');
    if (id === 'livegui') pollHealth();
    if (id === 'forge') drawDieCanvas();
  });
});

document.getElementById('btnStep').onclick = stepCycle;
document.getElementById('btnPlay').onclick = togglePlay;
document.getElementById('btnReset').onclick = resetSim;
document.getElementById('speedRange').oninput = (e) => {
  document.getElementById('speedLabel').textContent = `${e.target.value} ms`;
  if (playTimer) { stopPlay(); togglePlay(); }
};
document.getElementById('presetSelect').onchange = (e) => {
  const val = e.target.value;
  if (val === 'random') {
    const rnd = () => Math.floor(Math.random() * 17) - 8;
    matA = Array.from({ length: 4 }, () => Array.from({ length: 4 }, rnd));
    matB = Array.from({ length: 4 }, () => Array.from({ length: 4 }, rnd));
  } else {
    matA = structuredClone(PRESETS[val].A);
    matB = structuredClone(PRESETS[val].B);
  }
  renderMatrixInputs();
  resetSim();
};

async function pollHealth() {
  const dot = document.getElementById('vncDot');
  if (isStaticHost && !vncBase) {
    dot.className = 'dot offline';
    dot.title = 'Waiting for live OpenROAD GUI URL';
    syncGuiView(false);
    return;
  }
  try {
    const r = await fetch(`${vncBase}/api/health`);
    const d = await r.json();
    dot.className = 'dot ' + (d.vncUp ? 'online' : 'offline');
    dot.title = d.vncUp ? 'Live interactive OpenROAD 26Q4 GUI Ready' : 'Live OpenROAD GUI offline';
    syncGuiView(Boolean(d.vncUp));
  } catch {
    dot.className = 'dot offline';
    dot.title = 'Live OpenROAD GUI unreachable';
    syncGuiView(false);
  }
}

function applyTheme(theme) {
  const btn = document.getElementById('themeToggle');
  if (theme === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark');
    btn.textContent = 'Light Mode';
  } else {
    document.documentElement.removeAttribute('data-theme');
    btn.textContent = 'Dark Mode';
  }
  localStorage.setItem('systolic_theme', theme);
  drawSystolicCanvas();
  drawDieCanvas();
}

document.getElementById('themeToggle').onclick = () => {
  applyTheme(isDark() ? 'light' : 'dark');
};

document.getElementById('rtlCode').textContent = VERILOG_SRC;
document.getElementById('sdcCode').textContent = SDC_CONFIG_SRC;
renderMatrixInputs();
updateUI();
renderStageControls();
renderStageView();
applyTheme(localStorage.getItem('systolic_theme') || 'light');
pollHealth();
setInterval(pollHealth, 6000);
