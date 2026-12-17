const pages = {
  live: ['实时画面 · 点击定位', '感知', '实时定位'],
  depth: ['模型估计 · 深度图', '感知', '深度图'],
  cloud: ['单视角点云', '感知', '点云'],
  multi: ['多视角重建', '感知', '多视角'],
  motion: ['运动验证', '运动', '运动验证'],
  detect: ['抓取点检测', '抓取任务', '抓取点检测'],
  crucible: ['坩埚抓取', '抓取任务', '坩埚抓取'],
  deformable: ['形变物体抓取', '抓取任务', '形变物体抓取'],
  cup: ['形变物体抓取', '抓取任务', '形变物体抓取'],
};

const $ = id => document.getElementById(id);
const baseFrame = 'fr3_link0';
const cameraLabels = {fixed: '固定相机', wrist: '腕部相机'};
const snapshots = new Map();
const cameraByPage = {depth: 'fixed', cloud: 'fixed'};
let diagnostic = false;
let depthCaptured = false;
let multi = null;
const multiOptions = {cams: ['fixed', 'wrist'], stride: 1, z_min_m: 0.1, z_max_m: 2.5};
const operations = {
  pick: {label: '仅抓取', points: ['a']},
  place: {label: '仅放置', points: ['b']},
  both: {label: '抓取并放置', points: ['a', 'b']},
};
const crucibleOperations = {
  pick: {label: '仅抓取并抬升', points: ['a']},
  return: {label: '抓取并恢复初始关节姿态', points: ['a']},
  place: {label: '抓取、放置并恢复初始姿态', points: ['a', 'b']},
};
const pointLabels = {a: '抓取点 A', b: '放置中心 B'};
const cupPlacementDefaults = {x: 514, y: -111, z: 100};
const tasks = Object.fromEntries(
  ['live', 'motion', 'detect', 'crucible', 'deformable', 'cup'].map(name => [
    name, { mode: 'a', camera: 'fixed', a: null, b: null, drafts: {}, frame: null, detection: null, pickSequence: 0,
      operation: name === 'crucible' ? 'return' : 'both',
      size: name === 'crucible' ? 'large' : 'small',
      graspAngle: 'auto',
      textResult: null, locateSequence: 0, textSource: 'rs',
      phrase: name === 'crucible' ? 'ceramic crucible' : name === 'live' ? 'the object on the table' : '' },
  ])
);
let page = null;
let status = {};
function emergencyStopBlocksMotion() {
  return Boolean(status.emergency_stop_latched);
}
let viewVersion = 0;
let displayedFrame = null;
let loadingFrame = null;
let selectionDrag = null;
let hoverPending = false;
let hoverHeight = '150';
let cloud = null;
let panX = 0;
let panY = 0;
let cloudSelection = null;
let yaw = 0.48;
let pitch = -0.55;
let zoom = 1;
let eventLogCursor = 0;
let eventLogTimer = null;
let visionStatusTimer = null;
let visionStatus = {};
let pickplacePreview = null;
let pickplacePending = false;
let pickplaceExecuting = false;
let lastGripperWidth = null;
let gripperPending = false;
const targetMotionModes = ['target-motion', 'orientation-motion'];
const targetMotionPreviews = new Map();
let targetMotionRevision = 0;
let targetMotionPending = false;
let cupGraspPending = false;
let cupScanPending = false;
const localizationCapturePending = {fixed: false, wrist: false};
let restorePosePending = false;
let crucibleScanPending = false;
const cupPhases = {
  WAIT_POSES: '待触发', SCENE: '准备 MoveIt 场景', PREGRASP: '移动到预抓取位姿',
  GENERATE_GRASPS: '生成并筛选抓取位姿',
  OPEN: '张开夹爪', GRASP: '接近杯子', CLOSE: '闭合夹爪',
  LIFT: '抬升杯子', RETURN: '携杯返回任务开始时的末端位置',
  DONE: '抓杯完成', FAILED: '抓杯失败',
};

function currentCamera() {
  return tasks[page] ? tasks[page].camera : (cameraByPage[page] || 'fixed');
}

function cameraSelector() {
  return `<label class="field camera-select">相机<select id="page-camera">
    <option value="fixed">固定相机</option><option value="wrist">腕部相机</option>
  </select></label>`;
}

async function request(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || '请求失败');
  return result;
}

function message(content, error = false) {
  $('message').textContent = content;
  $('message').classList.toggle('error', error);
}

function coordinates(element, point, waiting = '等待点选') {
  element.replaceChildren();
  if (!point) {
    element.textContent = waiting;
    element.className = 'metadata';
    return;
  }
  element.className = 'coords';
  ['X', 'Y', 'Z'].forEach((axis, index) => {
    const row = document.createElement('span');
    const value = document.createElement('strong');
    value.textContent = `${(point.xyz[index] * 1000).toFixed(1)} mm`;
    row.append(axis, value);
    element.append(row);
  });
  const frame = document.createElement('small');
  frame.className = 'metadata';
  frame.textContent = point.frame;
  element.append(frame);
}

function targetSelect(mode) {
  return `<label class="field target-select">画面编号<select id="target-${mode}"></select></label>`;
}

function dualCoordinates(element, result) {
  element.replaceChildren();
  if (!result) {
    element.textContent = '等待画面框选';
    element.className = 'metadata';
    return;
  }
  if (result.cupFit) {
    const row = document.createElement('div');
    row.className = 'coordinate-result';
    const heading = document.createElement('strong');
    heading.textContent = '杯体拟合中心';
    const value = document.createElement('span');
    value.textContent = `${result.xyz.map(axis => (axis * 1000).toFixed(1)).join(' / ')} mm`;
    row.append(heading, value);
    element.append(row);
    return;
  }
  element.className = 'dual-coordinates';
  for (const [source, label] of [['vggt', 'VGGT 模型'], ['rs', 'RealSense 实测']]) {
    const row = document.createElement('div');
    row.className = 'coordinate-result';
    const heading = document.createElement('strong');
    heading.textContent = label;
    const value = document.createElement('span');
    const point = result[source];
    value.textContent = point ? `${point.xyz.map(axis => (axis * 1000).toFixed(1)).join(' / ')} mm` :
      source === 'vggt' ? result.model_error || '无有效深度' : '无有效深度';
    row.append(heading, value);
    element.append(row);
  }
  const delta = document.createElement('small');
  delta.className = 'metadata';
  delta.textContent = result.delta_mm == null ? '无法对照' : `两种深度的 XYZ 差值 ${result.delta_mm} mm`;
  element.append(delta);
}

function sourceSelector() {
  return `<label class="field depth-source">定位深度源<select id="text-source">
    <option value="rs">RealSense 实测</option><option value="vggt">VGGT 模型估计</option>
  </select></label>`;
}

function coordinateFields(mode, title, numbered) {
  return `<section class="side-section" id="point-${mode}-section" aria-labelledby="point-${mode}-title">
    <h2 id="point-${mode}-title">${title}</h2>
    ${numbered ? targetSelect(mode) : ''}
    <div class="coordinate-fields" id="point-${mode}">
      ${['X', 'Y', 'Z'].map(axis => `<label class="field">${axis}
        <input type="number" step="any" aria-label="${title} ${axis}（毫米）">
      </label>`).join('')}
    </div>
    <div class="coordinate-comparison" id="dual-point-${mode}"></div>
    <div class="metadata coordinate-meta"><span>${baseFrame} · mm</span><span id="point-${mode}-source"></span></div>
  </section>`;
}

function updatePointSource(mode) {
  const point = tasks[page][mode];
  const source = point && !point.xyz ? '所选深度源无有效坐标' : point && (point.targetNumber ? `识别 #${point.targetNumber}` :
    point.source === 'vggt' ? 'VGGT 框内中值' : point.source === 'rs' ? 'RealSense 框内中值' :
      point.image_frame ? '画面点选' : point.source === 'cup-fit' ? '杯体几何拟合' :
        point.source === 'chips-mask' ? '薯片分割定位' : '手动输入');
  $('point-' + mode + '-source').textContent = source || '等待输入或点选';
}

function changeTaskDepthSource(task, source) {
  task.textSource = source;
  for (const mode of ['a', 'b']) {
    const current = task[mode];
    if (!current || !current.coordinates || current.source === 'cup-fit') continue;
    const point = current.coordinates[source];
    task[mode] = point ? {...point, targetNumber: current.targetNumber,
      source, coordinates: current.coordinates} : {...current, xyz: null, source};
  }
}

function updatePointActions() {
  if ($('check-hover')) {
    const height = Number(hoverHeight);
    $('check-hover').disabled = hoverPending || !status.moveit || !status.arm ||
      !tasks.motion.a || !tasks.motion.a.xyz ||
      !Number.isFinite(height) || height <= 0;
  }
}

function targetMotionInputs(mode) {
  const orientationOnly = mode === 'orientation-motion';
  const orientation = ['x', 'y', 'z', 'w'].map(axis => $(mode + '-q' + axis).valueAsNumber);
  const speed = $(mode + '-speed').valueAsNumber;
  if (!orientation.every(Number.isFinite) || Math.hypot(...orientation) < 1e-6 ||
      !(speed >= 0.03 && speed <= 0.25)) return null;
  const inputs = {orientation_xyzw: orientation, speed_scale: speed};
  if (orientationOnly) return {...inputs, orientation_only: true};
  const position = ['x', 'y', 'z'].map(axis => $(mode + '-' + axis).valueAsNumber);
  return position.every(Number.isFinite) ? {...inputs, position_mm: position} : null;
}

function invalidateTargetMotionPreview(mode) {
  targetMotionRevision++;
  targetMotionPreviews.delete(mode);
  const output = $(mode + '-preview');
  if (output) output.replaceChildren();
  updateTargetMotionActions();
}

function updateTargetMotionActions() {
  for (const mode of targetMotionModes) {
    const plan = $(mode + '-plan');
    if (!plan) continue;
    const orientationOnly = mode === 'orientation-motion';
    const inputs = targetMotionInputs(mode);
    const reason = status.emergency_stop_latched ? '全局软件急停已锁定。' :
      status.task_active || status.pickplace_active || status.target_motion_active ?
        '机械臂当前正在执行任务。' :
      !status.arm || !status.moveit ? '等待机械臂关节状态和 MoveIt。' :
      orientationOnly && !status.orientation_planner ? '等待 MoveIt 正运动学和笛卡尔规划服务。' : '';
    $(mode + '-readiness').textContent = reason || (inputs ? '生成轨迹预览后确认执行。' :
      orientationOnly ? '填写有效的目标四元数和速度比例。' : '填写目标位置、方向和速度。');
    plan.disabled = targetMotionPending || Boolean(reason) || !inputs;
    $(mode + '-execute').disabled = plan.disabled || !targetMotionPreviews.has(mode);
    $(mode + '-estop').disabled = !status.target_motion_active;
    if (orientationOnly) $(mode + '-current').disabled = !status.arm || !status.orientation_planner;
  }
}

function renderTargetMotionProgress(motion) {
  for (const mode of targetMotionModes) {
    const output = $(mode + '-progress');
    if (!output) continue;
    const orientationOnly = mode === 'orientation-motion';
    if (!motion || Boolean(motion.orientation_only) !== orientationOnly ||
        (!motion.running && !motion.finished && !motion.error)) {
      output.textContent = '';
      continue;
    }
    output.textContent = motion.running ?
      (orientationOnly ? '正在调整 TCP 方向…' : '机械臂正在移动到目标位姿…') :
      motion.aborted ? '运动已急停' : motion.error ? `执行失败：${motion.error}` :
        `运动结束 · ${motion.finished}`;
  }
}

async function planTargetMotion(mode) {
  if ($(mode + '-plan').disabled) return;
  const inputs = targetMotionInputs(mode);
  invalidateTargetMotionPreview(mode);
  const revision = targetMotionRevision;
  const output = $(mode + '-preview');
  targetMotionPending = true;
  updateTargetMotionActions();
  output.textContent = 'MoveIt 正在计算轨迹…';
  try {
    const preview = await request('/api/target-motion/preview', inputs);
    if (revision !== targetMotionRevision) return;
    targetMotionPreviews.set(mode, preview);
    const positionLabel = preview.orientation_only ? '旋转中心 TCP' : '目标 TCP';
    output.textContent =
      `规划成功 · ${preview.points} 个关节轨迹点 · 预计 ${preview.seconds.toFixed(1)} 秒\n` +
      `${positionLabel}（${baseFrame}） ${preview.position_mm.map(v => v.toFixed(1)).join(' / ')} mm\n` +
      `方向 XYZW ${preview.orientation_xyzw.map(v => v.toFixed(4)).join(' / ')}`;
  } catch (error) {
    if (revision === targetMotionRevision) output.textContent = error.message;
  } finally {
    targetMotionPending = false;
    updateTargetMotionActions();
  }
}

async function executeTargetMotion(mode) {
  if ($(mode + '-execute').disabled) return;
  const preview = targetMotionPreviews.get(mode);
  const target = preview.position_mm.map(v => v.toFixed(1)).join(', ');
  const action = preview.orientation_only ?
    `绕 TCP ${target} mm 旋转到 XYZW ${preview.orientation_xyzw.map(v => v.toFixed(4)).join(', ')}` :
    `将机械臂末端移动到 ${target} mm`;
  if (!window.confirm(`${action}（${baseFrame}）。确认工作区路径安全？`)) return;
  if (window.prompt('再次确认，输入 GO 执行已预览轨迹') !== 'GO') return;
  const version = viewVersion;
  const output = $(mode + '-preview');
  targetMotionPending = true;
  targetMotionPreviews.delete(mode);
  updateTargetMotionActions();
  try {
    await request('/api/target-motion/execute', {token: preview.token, confirmed: true, go: 'GO'});
    if (version === viewVersion) output.textContent = '轨迹已发送，执行状态见下方。';
  } catch (error) {
    if (version === viewVersion) output.textContent = error.message;
  } finally {
    targetMotionPending = false;
    updateTargetMotionActions();
  }
}

async function fillCurrentTargetPose(mode) {
  const revision = targetMotionRevision;
  let current = status.tcp_target;
  if (mode === 'orientation-motion') {
    try {
      current = await request('/api/target-motion/current-tcp');
    } catch (error) {
      if (revision === targetMotionRevision) message(error.message, true);
      return;
    }
    if (revision !== targetMotionRevision) return;
  }
  if (!current) {
    message('尚未收到有效的末端位姿或 TCP 标定', true);
    return;
  }
  if (mode === 'target-motion') {
    current.xyz.forEach((value, index) => {
      $(mode + '-' + ['x', 'y', 'z'][index]).value = (value * 1000).toFixed(1);
    });
  }
  current.orientation_xyzw.forEach((value, index) => {
    $(mode + '-q' + ['x', 'y', 'z', 'w'][index]).value = value.toFixed(6);
  });
  invalidateTargetMotionPreview(mode);
}

async function stopTargetMotion() {
  try {
    await request('/api/pickplace/estop', {});
    message('已请求取消当前机械臂轨迹', true);
  } catch (error) {
    message(error.message, true);
  }
}

function bindPointFields(mode) {
  const fields = [...$('point-' + mode).querySelectorAll('input')];
  for (const field of fields) {
    field.addEventListener('input', () => {
      const task = tasks[page];
      task.pickSequence++;
      task.drafts[mode] = fields.map(input => input.value);
      const xyz = fields.map(input => input.valueAsNumber / 1000);
      task[mode] = xyz.every(Number.isFinite) ? {frame: baseFrame, xyz} : null;
      updatePointSource(mode);
      if ($('target-' + mode)) $('target-' + mode).value = '';
      if (page === 'crucible') renderCruciblePage();
      clearPointPreview();
      overlay();
      message('');
    });
  }
}

function clearPointPreview() {
  if ($('preview-state')) $('preview-state').textContent = '';
  if ($('hover-status')) $('hover-status').textContent = '';
  if (page === 'motion') invalidatePickplacePreview();
  updatePointActions();
}

function renderStatus() {
  const selectedCamera = currentCamera();
  const selectedCameraOnline = Boolean((status.cameras || {})[selectedCamera] ||
    (selectedCamera === 'fixed' && status.camera));
  const connections = {
    [cameraLabels[selectedCamera]]: selectedCameraOnline, '杯子感知': status.detection,
    'FR3': status.arm, 'MoveIt': status.moveit, 'Robotiq': status.gripper,
  };
  $('devices').replaceChildren(...Object.entries(connections).map(([name, ready]) => {
    const item = document.createElement('li');
    item.className = 'device';
    const label = document.createElement('span');
    label.className = 'device-status';
    const dot = document.createElement('span');
    dot.className = ready ? 'dot online' : 'dot';
    label.append(dot, ready ? '在线' : '离线');
    item.append(name, label);
    return item;
  }));
  coordinates($('tcp'), status.tcp, '等待 FR3 状态');
  const tcpOrientation = $('tcp-orientation');
  if (tcpOrientation) {
    const quaternion = status.tcp_target && status.tcp_target.orientation_xyzw;
    if (!quaternion || quaternion.length !== 4) {
      tcpOrientation.textContent = '等待 FR3 状态';
    } else {
      const [x, y, z, w] = quaternion;
      const roll = Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
      const pitch = Math.asin(Math.max(-1, Math.min(1, 2 * (w * y - z * x))));
      const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
      tcpOrientation.textContent = `XYZW [${quaternion.map(value => value.toFixed(4)).join(', ')}]\n` +
        `RPY [${[roll, pitch, yaw].map(value => (value * 180 / Math.PI).toFixed(1)).join(', ')}]° · ${baseFrame}`;
      tcpOrientation.style.whiteSpace = 'pre-line';
    }
  }
  const estop = $('global-estop');
  const estopReset = $('global-estop-reset');
  if (estop && estopReset) {
    const latched = Boolean(status.emergency_stop_latched);
    estop.disabled = latched;
    estop.textContent = latched ? '软件急停已锁定' : '全局急停';
    estopReset.hidden = !latched;
    $('global-estop-state').textContent = latched ?
      '机械臂和夹爪动作已锁定，急停请求已发送。' : '';
  }
  const restorePose = $('restore-initial-pose');
  if (restorePose) {
    restorePose.disabled = restorePosePending || emergencyStopBlocksMotion() ||
      !status.arm || !status.moveit || !status.recovery_available ||
      status.task_active || status.pickplace_active || status.target_motion_active;
  }
  if (status.pickplace_active) pickplaceExecuting = true;
  else if (status.pickplace && status.pickplace.finished) pickplaceExecuting = false;
  if ($('hand-width-readout')) {
    $('hand-width-readout').textContent = lastGripperWidth == null ? '等待动作回读' : `开口 ${lastGripperWidth.toFixed(1)} mm`;
  }
  if ($('joint-state')) {
    const joints = Object.entries(status.joints || {}).sort(([a], [b]) => a.localeCompare(b));
    $('joint-state').textContent = joints.length ?
      joints.map(([name, angle]) => `${name.replace('fr3_', '')}  ${angle.toFixed(3)} rad`).join('\n') :
      '等待关节状态';
    for (const button of $('hand-controls').querySelectorAll('button')) {
      const exactWidthAction = ['move-hand-width', 'close-hand'].includes(button.id);
      button.disabled = emergencyStopBlocksMotion() || gripperPending || !status.gripper || status.pickplace_active || status.task_active || status.target_motion_active ||
        (exactWidthAction && !status.gripper_move);
    }
  }
  updatePickPlaceActions();
  renderPickPlaceProgress(status.pickplace);
  updateTargetMotionActions();
  updateLocalizationCaptureActions();
  renderTargetMotionProgress(status.target_motion);
  updatePointActions();
  renderCupGrasp();
}

function updateLocalizationCaptureActions() {
  const fixedButton = $('fixed-localization-capture');
  const wristButton = $('wrist-localization-capture');
  if (!fixedButton || !wristButton) return;
  const activePhase = task => task && task.phase &&
    !['WAIT_POSES', 'DONE', 'FAILED'].includes(task.phase);
  const busy = Boolean(status.pickplace_active || status.target_motion_active ||
    activePhase(status.cup_task) || activePhase(status.chips_task) ||
    activePhase(status.crucible_task));
  const capturing = localizationCapturePending.fixed || localizationCapturePending.wrist;
  fixedButton.disabled = busy || capturing ||
    !(status.cameras && status.cameras.fixed);
  wristButton.disabled = busy || capturing || !status.arm ||
    !(status.cameras && status.cameras.wrist);
  fixedButton.textContent = localizationCapturePending.fixed ?
    '固定相机采集中…' : '固定相机识别 5 帧';
  wristButton.textContent = localizationCapturePending.wrist ?
    '腕部相机采集中…' : '腕部相机识别 5 帧';
}

async function captureLocalizationValidation(camera) {
  if (localizationCapturePending[camera]) return;
  localizationCapturePending[camera] = true;
  const output = $('localization-capture-status');
  updateLocalizationCaptureActions();
  output.textContent = `${cameraLabels[camera]}正在采集5帧并逐帧识别…`;
  output.classList.remove('error');
  try {
    const result = await request('/api/localization-validation/capture', {camera});
    const frameLines = result.frames.map((frame, index) => {
      const detections = frame.targets.map(target =>
        `#${target.number} ${target.xyz.map(value => (value * 1000).toFixed(1)).join(' / ')} mm`);
      return `第${index + 1}帧 ${frame.error ||
        (detections.length ? detections.join('；') : '未检出可靠坩埚')}`;
    });
    output.textContent = `${cameraLabels[camera]}完成 ${result.valid_frame_count}/5 帧 · ` +
      `${result.report_path}\n${frameLines.join('\n')}`;
  } catch (error) {
    output.textContent = error.message;
    output.classList.add('error');
  } finally {
    localizationCapturePending[camera] = false;
    updateLocalizationCaptureActions();
  }
}

function renderCupGrasp() {
  const start = $('cup-grasp-start');
  if (!start) return;
  const target = $('cup-target') ? $('cup-target').value : 'cup';
  const targetLabel = target === 'chips' ? '薯片' : '杯子';
  const task = target === 'chips' ? status.chips_task : status.cup_task;
  const scan = target === 'chips' ? status.chips_scan : status.cup_scan;
  const detectionTitle = $('cup-detection-title');
  if (detectionTitle) detectionTitle.textContent = `${targetLabel}检测位姿`;
  start.textContent = target === 'chips' ? '抓取薯片' : '抓取杯子';
  $('cup-pose-generation-hint').textContent = target === 'chips' ?
    '用掩码点云计算薯片袋中心和长轴，夹爪沿短轴闭合。' :
    '预抓取、抬升距离和杯子开口由抓取位姿层计算。杯子默认开口 67 mm。';
  if ($('cup-geometry-summary')) {
    if (target === 'chips' && status.chips_defaults) {
      const profile = status.chips_defaults;
      $('cup-geometry-summary').textContent =
        `包装 ${profile.length_mm} × ${profile.width_mm} × ${profile.thickness_mm} mm · ` +
        `开口 ${profile.gripper_width_mm} mm`;
    } else if (status.cup_defaults) {
      $('cup-geometry-summary').textContent =
        `杯高 ${status.cup_defaults.height_mm.toFixed(2)} mm · 杯口直径 ${status.cup_defaults.diameter_mm.toFixed(1)} mm`;
    }
  }
  const taskMode = $('cup-task-mode') && $('cup-task-mode').value;
  const placementFields = $('cup-placement-fields');
  if (placementFields) placementFields.hidden = taskMode !== 'place';
  const scanButton = $('cup-scan');
  if (scanButton) {
    scanButton.textContent = `刷新并识别${targetLabel}`;
    const detectorReady = target !== 'chips' || status.chips_scan_ready;
    scanButton.disabled = !detectorReady || emergencyStopBlocksMotion() || cupScanPending || !status.camera || status.task_active ||
      status.pickplace_active || Boolean(scan && ['queued', 'processing'].includes(scan.state));
  }
  $('cup-grasp-phase').textContent = task ? (task.ready ? '等待确认抓取' :
    cupPhases[task.phase]) : `等待${targetLabel}抓取执行器上线`;
  const scanMessages = {
    queued: '已请求检测，等待固定相机下一帧。',
    processing: `正在识别${targetLabel}并计算位姿…`,
    detected: task && task.ready ? `${targetLabel}位姿已就绪，可以开始抓取。` :
      task && task.reason ? task.reason : `已检测到${targetLabel}，正在等待抓取位姿。`,
    not_found: `当前画面没有检测到${targetLabel}，请调整物体或相机后重试。`,
    error: scan && scan.message,
  };
  const detail = scan && scanMessages[scan.state] || (task && (task.reason ||
    (task.ready ? '位姿已就绪' : task.phase === 'DONE' ? '抓取流程已结束。' : '')));
  $('cup-grasp-detail').textContent = [
    detail || '',
    target === 'cup' ? '杯子抓取使用预设 67 mm 开口。' : '薯片抓取使用独立的 63 mm 开口和位姿规则。',
  ].filter(Boolean).join(' ');
  const detectedPoint = tasks.cup.detection && tasks.cup.detection.point;
  coordinates($('cup-grasp-point'), task && task.point ? task.point : detectedPoint,
              `等待${targetLabel}位姿`);
  start.disabled = emergencyStopBlocksMotion() || cupGraspPending || !cupPoseInputValues() || !task || !task.ready || !status.arm ||
    status.task_active || status.pickplace_active;
}

function cupPoseInputValues() {
  const target = $('cup-target') ? $('cup-target').value : 'cup';
  const task = target === 'chips' ? status.chips_task : status.cup_task;
  if (!$('cup-task-mode') || !task || !task.point) return null;
  const result = {};
  if ($('cup-task-mode') && $('cup-task-mode').value === 'place') {
    const placement = ['x', 'y', 'z'].map(axis => $('cup-place-' + axis).valueAsNumber);
    if (!placement.every(Number.isFinite)) return null;
    result.placement_mm = placement;
  }
  return result;
}

async function startCupGrasp(event) {
  event.preventDefault();
  if ($('cup-grasp-start').disabled) return;
  const pose = cupPoseInputValues();
  if (!pose) return;
  const target = $('cup-target').value;
  const targetLabel = target === 'chips' ? '薯片' : '杯子';
  if (!window.confirm(`确认固定相机画面中的${targetLabel}与当前定位一致，且机械臂工作区已清空？确认后立即执行抓取。`)) return;
  const version = viewVersion;
  cupGraspPending = true;
  renderCupGrasp();
  try {
    const result = await request('/api/cup-grasp/start', {
      target,
      task_mode: $('cup-task-mode').value,
      ...(tasks.cup.detection ? {
        box: tasks.cup.detection.box,
        image_frame: tasks.cup.detection.id,
        mask_png_base64: tasks.cup.detection.mask,
      } : {}),
      ...pose,
    });
    if (version === viewVersion) message(result.message);
  } catch (error) {
    if (version === viewVersion) message(error.message, true);
  } finally {
    cupGraspPending = false;
    renderCupGrasp();
  }
}

function changePageCamera(camera) {
  if (!Object.prototype.hasOwnProperty.call(cameraLabels, camera)) return;
  const task = tasks[page];
  if (!task || task.camera === camera) return;
  task.camera = camera;
  task.pickSequence++;
  task.locateSequence++;
  Object.assign(task, {frame: null, textResult: null, detection: null, a: null, b: null, drafts: {}});
  displayedFrame = null;
  loadingFrame = null;
  if ($('text-state')) $('text-state').textContent = '';
  $('camera-empty').textContent = `等待${cameraLabels[camera]}彩色图、深度和内参`;
  $('camera-image').alt = `${cameraLabels[camera]}画面`;
  renderPoints();
  refreshFrame();
  message(`${cameraLabels[camera]}已选择，旧点位已清除`);
}

function copyLivePointToMotion(mode) {
  const point = tasks.live.a;
  if (!point || !point.xyz) {
    message('先在实时定位页检测或点选一个有效目标坐标', true);
    return;
  }
  tasks.motion[mode] = {...point};
  tasks.motion.camera = point.camera || tasks.live.camera;
  delete tasks.motion.drafts[mode];
  tasks.motion.pickSequence++;
  invalidatePickplacePreview();
  location.hash = '#motion';
  setTimeout(() => message(`${pointLabels[mode]}已从实时定位结果带入`), 0);
}

function invalidatePickplacePreview() {
  pickplacePreview = null;
  if ($('pickplace-preview-output')) $('pickplace-preview-output').replaceChildren();
  updatePickPlaceActions();
}

function pickPlaceInputs() {
  const a = tasks.motion.a;
  const b = tasks.motion.b;
  if (!a || !a.xyz || !b || !b.xyz) return null;
  const graspZ = $('pick-grasp-z').valueAsNumber;
  const liftZ = $('pick-lift-z').valueAsNumber;
  const placeZ = $('pick-place-z').valueAsNumber;
  const speed = $('pick-speed').valueAsNumber;
  const force = $('pick-force').valueAsNumber;
  const values = [graspZ, liftZ, placeZ, speed, force];
  if (!values.every(Number.isFinite)) return null;
  return {
    a_mm: a.xyz.map(value => value * 1000),
    b_mm: b.xyz.map(value => value * 1000),
    grasp_z_mm: graspZ, lift_z_mm: liftZ, place_z_mm: placeZ,
    speed_scale: speed, grip_force_n: force,
  };
}

function updatePickPlaceActions() {
  if (!$('pickplace-plan')) return;
  const values = pickPlaceInputs();
  const readiness = $('pickplace-readiness');
  if (readiness) {
    if (status.task_active) readiness.textContent = '杯子抓取流程占用机械臂。';
    else if (status.pickplace_active) readiness.textContent = 'A→B 抓放正在运行。';
    else if (!status.arm || !status.moveit || !status.gripper || !status.gripper_move) {
      readiness.textContent = '等待机械臂、MoveIt 和夹爪动作接口在线。';
    } else if (!values) readiness.textContent = '填写 A/B 坐标和三个绝对 Z 高度后生成规划。';
    else readiness.textContent = '规划仅生成轨迹，不会移动机械臂。';
  }
  $('pickplace-plan').disabled = emergencyStopBlocksMotion() || pickplacePending || !values || !status.arm || !status.moveit ||
    !status.gripper || !status.gripper_move || status.task_active || status.pickplace_active;
  $('pickplace-execute').disabled = pickplacePending || !pickplacePreview ||
    !status.arm || !status.moveit || status.pickplace_active || status.task_active || emergencyStopBlocksMotion();
  $('pickplace-estop').disabled = !status.pickplace_active && !pickplaceExecuting;
}

function renderPickPlacePreview(data) {
  pickplacePreview = data;
  const output = $('pickplace-preview-output');
  output.replaceChildren();
  const summary = document.createElement('p');
  summary.className = 'metadata';
  summary.textContent = `已按当前夹爪姿态生成 MoveIt 轨迹 · 预计末端坐标系 ${baseFrame} · ${data.phases.filter(phase => phase.kind === 'arm').length} 段路径`;
  output.append(summary);
  for (const phase of data.phases) {
    const row = document.createElement('div');
    row.className = 'phase-row';
    const name = document.createElement('span');
    name.textContent = phase.name;
    const detail = document.createElement('span');
    detail.textContent = phase.target_mm ?
      `${phase.target_mm.map(value => value.toFixed(0)).join(' / ')} mm · ${phase.points} 点 · ${phase.seconds.toFixed(1)} s` :
      '夹爪动作';
    row.append(name, detail);
    output.append(row);
  }
  const approach = document.createElement('p');
  approach.className = 'metadata';
  approach.textContent = `预览关节起点检查有效 · 起始 TCP [${data.current_tcp_mm.map(value => value.toFixed(1)).join(', ')}] mm · 预览有效期 180 秒`;
  output.append(approach);
  updatePickPlaceActions();
}

function renderPickPlaceProgress(progress) {
  if (!$('pickplace-progress')) return;
  const output = $('pickplace-progress');
  if (!progress || !progress.phases || !progress.phases.length) {
    output.textContent = '';
    return;
  }
  output.replaceChildren();
  for (const phase of progress.phases) {
    const row = document.createElement('div');
    row.className = 'phase-row';
    const name = document.createElement('span');
    name.textContent = phase.name;
    const state = document.createElement('span');
    state.textContent = phase.status;
    row.append(name, state);
    output.append(row);
  }
  if (progress.error) {
    const error = document.createElement('p');
    error.className = 'metadata error';
    error.textContent = progress.error;
    output.append(error);
  } else if (!progress.running) {
    const final = document.createElement('p');
    final.className = 'metadata';
    final.textContent = progress.aborted ? '任务已中止' : '任务阶段已完成';
    output.append(final);
  }
}

async function planPickPlace() {
  const values = pickPlaceInputs();
  if (!values) {
    message('请先准备 A/B 坐标和抓取、抬升、放置 Z 高度', true);
    return;
  }
  if (values.grasp_z_mm >= values.lift_z_mm || values.place_z_mm >= values.lift_z_mm) {
    message('抬升 Z 必须高于抓取和放置 Z', true);
    return;
  }
  const version = viewVersion;
  const signature = JSON.stringify(values);
  pickplacePending = true;
  updatePickPlaceActions();
  $('pickplace-preview-output').textContent = '正在按当前姿态逐阶段调用 MoveIt 规划，机械臂不会移动…';
  try {
    const data = await request('/api/pickplace/preview', values);
    if (version !== viewVersion) return;
    if (JSON.stringify(pickPlaceInputs()) !== signature) {
      $('pickplace-preview-output').textContent = '规划期间参数已变化，请重新生成预览。';
      return;
    }
    renderPickPlacePreview(data);
    message('分阶段轨迹预览已生成');
  } catch (error) {
    if (version === viewVersion) {
      invalidatePickplacePreview();
      $('pickplace-preview-output').textContent = error.message;
      message(error.message, true);
    }
  } finally {
    pickplacePending = false;
    if (version === viewVersion) updatePickPlaceActions();
  }
}

async function executePickPlace() {
  if (!pickplacePreview) return;
  const values = pickPlaceInputs();
  if (!values) return;
  const summary = `将执行 ${pickplacePreview.phases.length} 个阶段。抓取 A [${values.a_mm.map(v => v.toFixed(1)).join(', ')}] mm，放置 B [${values.b_mm.map(v => v.toFixed(1)).join(', ')}] mm。`;
  if (!window.confirm(`${summary}\n\n这是实际机械臂动作。请确认夹爪姿态、坐标和工作区路径已核对。继续第一步确认？`)) return;
  if (!window.confirm('第二次确认：现场人员、工件和机械臂周边已清空，且你已核对所有分阶段目标？')) return;
  if (window.prompt('输入 GO 启动已预览的轨迹') !== 'GO') return;
  pickplacePending = true;
  pickplaceExecuting = true;
  updatePickPlaceActions();
  try {
    await request('/api/pickplace/execute', {token: pickplacePreview.token, confirmed: true, go: 'GO'});
    pickplacePreview = null;
    message('A→B 抓放已启动，可在此查看阶段状态；需要中止时按急停');
  } catch (error) {
    pickplaceExecuting = false;
    message(error.message, true);
  } finally {
    pickplacePending = false;
    updatePickPlaceActions();
  }
}

async function emergencyStopPickPlace() {
  try {
    await request('/api/pickplace/estop', {});
    message('软件急停已发送，机械臂轨迹正在取消，夹爪停止请求已发出', true);
  } catch (error) {
    message(error.message, true);
  }
}

async function emergencyStopAll() {
  status.emergency_stop_latched = true;
  pickplaceAbortUi();
  renderStatus();
  try {
    const result = await request('/api/emergency-stop', {});
    message(`全局急停请求已发送：${result.message}`, true);
  } catch (error) {
    message(`急停请求未确认：${error.message}`, true);
  } finally {
    renderStatus();
  }
}

function pickplaceAbortUi() {
  pickplacePreview = null;
  for (const mode of targetMotionModes) invalidateTargetMotionPreview(mode);
  pickplaceExecuting = false;
  pickplacePending = false;
  gripperPending = false;
}

async function resetEmergencyStop() {
  try {
    const result = await request('/api/emergency-stop/reset', {});
    status.emergency_stop_latched = false;
    message(`软件急停锁定已解除：${result.message}`);
  } catch (error) {
    message(error.message, true);
  } finally {
    renderStatus();
  }
}

async function restoreInitialRobotPose() {
  if (!window.confirm('将机械臂规划回已记录的初始关节位姿，并完全张开夹爪。若夹爪仍夹着物体，物体会被释放。继续？')) return;
  restorePosePending = true;
  renderStatus();
  try {
    const result = await request('/api/robot/restore-initial-pose', {});
    message(result.message);
  } catch (error) {
    message(error.message, true);
  } finally {
    restorePosePending = false;
    renderStatus();
  }
}

async function refreshEventLog() {
  if (!$('event-log')) return;
  try {
    const result = await request(`/api/logs?after=${eventLogCursor}`);
    const list = $('event-log');
    for (const entry of result.entries) {
      const row = document.createElement('li');
      row.className = entry.level.toLowerCase();
      const timeNode = document.createElement('span');
      timeNode.className = 'log-time';
      timeNode.textContent = entry.time;
      const sourceNode = document.createElement('span');
      sourceNode.className = 'log-source';
      sourceNode.textContent = entry.source;
      const messageNode = document.createElement('span');
      messageNode.textContent = entry.message;
      row.append(timeNode, sourceNode, messageNode);
      list.append(row);
      eventLogCursor = Math.max(eventLogCursor, entry.id);
    }
    while (list.children.length > 300) list.firstElementChild.remove();
    if (result.entries.length) list.scrollTop = list.scrollHeight;
  } catch {
    // Keep the last visible log entries while the ROS console is reconnecting.
  }
}

async function pollVisionStatus() {
  if (!$('vision-state')) return;
  try {
    visionStatus = await request('/api/vision/status');
    $('vision-state').textContent = visionStatus.running ?
      (visionStatus.owner === '工作台' ? '在线 · 工作台启动' : '在线 · franka3 ROS launch 管理') :
      visionStatus.starting ? '启动中 · 模型正在加载' : '离线';
    $('vision-state').classList.toggle('online', Boolean(visionStatus.running));
    $('vision-stop').disabled = !visionStatus.managed;
    $('vision-start').disabled = Boolean(visionStatus.running || visionStatus.starting);
  } catch (error) {
    $('vision-state').textContent = error.message;
    $('vision-stop').disabled = true;
    $('vision-start').disabled = false;
  }
}

async function manageVisionService(action) {
  const confirmation = action === 'start' ?
    '启动 GroundingDINO/SAM2 检测服务会加载模型并占用 GPU。继续？' :
    '停止检测服务也会停止杯子掩码和杯子位姿感知。继续？';
  if (!window.confirm(confirmation)) return;
  try {
    $('vision-state').textContent = action === 'start' ? '正在启动并加载模型…' : '正在停止…';
    await request('/api/vision/service', {action});
    await pollVisionStatus();
  } catch (error) {
    $('vision-state').textContent = error.message;
    message(error.message, true);
  }
}

function mount() {
  const hash = location.hash.slice(1);
  const next = hash === 'deformable' ? 'cup' :
    (Object.prototype.hasOwnProperty.call(pages, hash) ? hash : 'live');
  if (hash !== next) history.replaceState(null, '', '#' + next);
  if (page === next) return;
  page = next;
  viewVersion++;
  targetMotionRevision++;
  targetMotionPreviews.clear();
  displayedFrame = null;
  loadingFrame = null;
  const [title, group] = pages[page];
  $('section-name').textContent = group;
  $('page-title').textContent = title;
  for (const link of $('navigation').children) {
    if (link.hash === '#' + page) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  $('inspector').innerHTML = '';
  message('');

  if (page === 'depth') {
    mountSnapshotPage(false);
    return;
  }
  if (page === 'cloud') {
    mountSnapshotPage(true);
    return;
  }
  if (page === 'multi') {
    mountMultiPage();
    return;
  }

  $('stage').innerHTML = '<div class="viewer"><div class="empty" id="camera-empty">等待固定相机彩色图、深度和内参</div><div class="frame" id="frame-wrap" hidden><img id="camera-image" alt="固定相机画面"><canvas class="pick" id="overlay" aria-label="在画面点选位置"></canvas></div></div>';
  if (page === 'cup') {
    $('overlay').classList.remove('pick');
    $('overlay').setAttribute('aria-label', '杯子检测标注');
    $('inspector').innerHTML = `
      <form id="cup-grasp-form">
        <label class="field">抓取目标<select id="cup-target">
          <option value="cup">cup（杯子，默认）</option>
          <option value="chips">chips（薯片）</option>
        </select></label>
        <p class="metadata" id="cup-geometry-summary"></p>
        <section class="side-section">
          <h2 id="cup-detection-title">杯子检测位姿</h2>
          <div id="cup-grasp-point"></div>
          <div class="button-row">
            <button type="button" id="cup-scan" class="primary">刷新并识别</button>
          </div>
        </section>
        <section class="side-section">
          <h2>抓取位姿生成</h2>
          <p class="metadata text-hint" id="cup-pose-generation-hint"></p>
        </section>
        <section class="side-section">
          <label class="field">任务模式<select id="cup-task-mode">
            <option value="grasp">仅抓取并抬升</option>
            <option value="return">抓取并恢复初始关节姿态</option>
            <option value="place">抓取、放置并恢复初始关节姿态</option>
          </select></label>
          <div id="cup-placement-fields" class="coordinate-fields" hidden>
            ${['x', 'y', 'z'].map(axis => `<label class="field">放置 ${axis.toUpperCase()}（mm）
              <input type="number" step="any" id="cup-place-${axis}"
                value="${cupPlacementDefaults[axis]}"></label>`).join('')}
          </div>
          <p class="metadata text-hint">坐标表示目标物体中心在 fr3_link0 中的位置，Z 为中心高度。</p>
        </section>
        <section class="side-section" aria-live="polite">
          <h2 id="cup-grasp-phase">等待抓杯执行器上线</h2>
          <p class="metadata" id="cup-grasp-detail"></p>
        </section>
        <div class="button-row">
          <button type="submit" id="cup-grasp-start" class="primary" disabled>抓取杯子</button>
        </div>
      </form>`;
    $('cup-grasp-form').onsubmit = startCupGrasp;
    for (const input of $('cup-grasp-form').querySelectorAll('input[type="number"]')) {
      input.addEventListener('input', renderCupGrasp);
    }
    $('cup-task-mode').addEventListener('change', renderCupGrasp);
    $('cup-target').addEventListener('change', () => {
      tasks.cup.pickSequence++;
      tasks.cup.frame = tasks.cup.detection = tasks.cup.a = null;
      renderCupGrasp();
      refreshFrame();
    });
    $('cup-scan').onclick = () => readDetection();
    clearInterval(visionStatusTimer);
    visionStatusTimer = null;
    renderStatus();
    refreshFrame();
    return;
  }
  if (page === 'crucible') {
    $('overlay').classList.add('pick');
    $('overlay').setAttribute('aria-label', '坩埚检测和点位选择');
    $('overlay').onpointerdown = beginPick;
    $('overlay').onpointermove = updatePick;
    $('overlay').onpointerup = finishPick;
    $('overlay').onpointercancel = cancelPick;
    $('inspector').innerHTML = `
      <form id="crucible-grasp-form">
        <label class="field">抓取目标<select id="crucible-target" disabled>
          <option value="crucible">crucible（坩埚，默认）</option>
        </select></label>
        <section class="side-section" aria-labelledby="crucible-detection-title">
          <h2 id="crucible-detection-title">坩埚检测</h2>
          <button type="button" id="crucible-scan" class="primary wide">点击识别坩埚</button>
          <p class="metadata" id="crucible-scan-state" aria-live="polite"></p>
          <p class="metadata" id="crucible-localization-state" aria-live="polite"></p>
          <p class="metadata text-hint">检测结果按画面从左到右编号。请选择要抓取的坩埚序号。</p>
        </section>
        <label class="field">坩埚型号<select id="crucible-size">
          <option value="small">小坩埚 · Ø53 × H45 mm</option>
          <option value="large" selected>大坩埚 · Ø64 × H60 mm</option>
        </select></label>
        ${coordinateFields('a', '抓取目标 A', true)}
        ${coordinateFields('b', '放置中心 B', false)}
        <section class="side-section">
          <label class="field">抓取方向（fr3_link0 +X为0°，逆时针）<select id="crucible-grasp-angle">
            <option value="auto">自动优选角度</option>
          </select></label>
          <p class="metadata text-hint">固定角度仍会经过 IK、路径和碰撞检查。</p>
          <h2>任务模式</h2>
          <div id="task-modes" class="button-row task-mode-buttons" role="group" aria-label="坩埚任务模式">
            ${Object.entries(crucibleOperations).map(([key, op]) => `<button type="button" value="${key}">${op.label}</button>`).join('')}
          </div>
          <label class="field">画面点击用途<select id="pick-mode"></select></label>
        </section>
        <section class="side-section">
          <h2>坩埚抓取位姿</h2>
          <p class="metadata">按所选角度评估夹持轴，检查两侧夹指净距及下降、闭合和抬升碰撞。</p>
          <p class="metadata" id="crucible-pose-state"></p>
        </section>
        <div class="button-row">
          <button type="button" id="crucible-clear">清除点位并恢复实时</button>
          <button type="button" id="crucible-start" class="primary" disabled>启动所选任务</button>
        </div>
      </form>`;
    $('crucible-scan').onclick = scanCrucibles;
    $('crucible-clear').onclick = () => {
      const task = tasks.crucible;
      task.pickSequence++;
      task.locateSequence++;
      Object.assign(task, {frame: null, textResult: null, detection: null, a: null, b: null, drafts: {}});
      renderCruciblePage();
      renderPoints();
      overlay();
      refreshFrame();
      message('已恢复实时画面并清除坩埚点位');
    };
    for (const input of $('crucible-grasp-form').querySelectorAll('input[type="number"]')) {
      input.addEventListener('input', renderPoints);
    }
    for (const button of $('task-modes').querySelectorAll('button')) {
      button.onclick = () => {
        const task = tasks.crucible;
        if (task.operation !== button.value) {
          task.operation = button.value;
          task.pickSequence++;
          renderOperation();
          renderPoints();
          renderCruciblePage();
          overlay();
        }
      };
    }
    $('pick-mode').onchange = event => {
      tasks.crucible.mode = event.target.value;
      message(event.target.value === 'b' ? '点击希望放置坩埚的中心' : '点击要抓取的坩埚');
    };
    $('crucible-size').value = tasks.crucible.size;
    $('crucible-size').onchange = event => {
      const task = tasks.crucible;
      task.size = event.target.value;
      task.pickSequence++;
      task.frame = null;
      task.textResult = null;
      task.a = null;
      renderCruciblePage();
      overlay();
      message('坩埚型号已更改，请按新型号重新识别');
    };
    $('crucible-grasp-angle').onchange = event => {
      tasks.crucible.graspAngle = event.target.value;
    };
    bindPointFields('a');
    $('point-a').querySelectorAll('input').forEach(input => { input.readOnly = true; });
    bindPointFields('b');
    $('target-a').onchange = () => selectTarget('a');
    $('crucible-start').onclick = startCrucibleTask;
    renderOperation();
    renderCruciblePage();
    renderPoints();
    renderStatus();
    refreshFrame();
    return;
  }
  $('overlay').onpointerdown = beginPick;
  $('overlay').onpointermove = updatePick;
  $('overlay').onpointerup = finishPick;
  $('overlay').onpointercancel = cancelPick;
  const placement = page === 'crucible' || page === 'deformable';
  const motion = page === 'motion';
  const detection = page === 'detect';
  const textLocation = page === 'live' || placement;
  const titleForA = page === 'live' ? '定位坐标' : motion ? pointLabels.a : pointLabels.a;
  $('inspector').innerHTML = `
    ${page === 'live' || motion || placement ? cameraSelector() : '<div class="metadata">固定相机</div>'}
    <div class="button-row"><button id="live-frame">清除点位并恢复实时</button>
      ${detection ? '<button id="read-detection" class="primary">识别杯子</button>' : ''}</div>
    ${placement ? `<div class="side-section">
      <label class="field">画面点击用途<select id="pick-mode"></select></label>
    </div>` : ''}
    ${textLocation ? `<form id="text-form" class="side-section">
      <h2>文本定位</h2>
      <label class="field">目标描述<input id="target-phrase" type="text" maxlength="200" required
        placeholder="例如 cup, bottle, red object"></label>
      ${sourceSelector()}
      <p class="metadata text-hint">输入自然语言目标描述。检测结果按画面从左到右编号。</p>
      <button type="submit" class="primary wide" id="locate-text">一键检测</button>
      <p class="metadata" id="text-state" role="status"></p>
      ${page === 'live' ? targetSelect('a') : ''}
      ${page === 'live' ? `<div class="button-row"><button type="button" id="live-set-a">将选择设为抓取点 A</button>
        <button type="button" id="live-set-b">将选择设为放置点 B</button></div>` : ''}
    </form>` : ''}
    ${page === 'live' ? `<section class="side-section" aria-labelledby="vision-service-title">
      <h2 id="vision-service-title">检测服务</h2>
      <div class="service-controls"><button type="button" id="vision-start">启动服务</button>
        <button type="button" id="vision-stop">停止服务</button></div>
      <p class="metadata service-state" id="vision-state">检查服务状态…</p>
      <p class="metadata service-note">停止检测服务会同时停止杯子掩码感知。若服务由 ROS launch 启动，工作台不会直接终止该进程。</p>
    </section>` : ''}
    ${detection ? `<div class="side-section"><label class="field">抓取点来源<select id="candidate-list"></select></label>
      ${sourceSelector()}<div class="side-section"><h2>定位坐标对照</h2><div id="detection-coordinates"></div></div></div>` : ''}
    ${!textLocation && !detection && motion ? sourceSelector() : ''}
    ${motion ? `<section class="side-section"><label class="field">画面点击用途<select id="motion-pick-mode">
        <option value="a">设置抓取点 A</option><option value="b">设置放置点 B</option>
      </select></label></section>
      ${coordinateFields('a', pointLabels.a, false)}${coordinateFields('b', pointLabels.b, false)}` :
      placement ? coordinateFields('a', titleForA, true) :
      `<div class="side-section"><h2>${titleForA}</h2><div id="point-a"></div>${page === 'live' ? '<div id="dual-point-a"></div>' : ''}</div>`}
    ${motion ? `<section class="side-section" id="localization-validation">
      <h2>定位重复性采集</h2>
      <p class="metadata">每次采集所选相机的5帧 RGB-D，独立识别并保存坐标和拟合质量。此操作不会移动机械臂。</p>
      <div class="button-row">
        <button type="button" id="fixed-localization-capture">固定相机识别 5 帧</button>
        <button type="button" id="wrist-localization-capture">腕部相机识别 5 帧</button>
      </div>
      <p class="metadata" id="localization-capture-status" aria-live="polite"></p>
    </section>` : ''}
    ${placement ? `${coordinateFields('b', pointLabels.b, true)}
      <section class="side-section" aria-labelledby="task-preview-title">
        <h2 id="task-preview-title">任务点位预览</h2>
        <p class="metadata">抓放轨迹与执行待接入。</p>
        <p class="metadata" id="preview-state" role="status"></p>
        <div id="task-modes" class="button-row task-mode-buttons" role="group" aria-label="任务模式">
          ${Object.entries(operations).map(([key, op]) => `<button type="button" value="${key}">${op.label}</button>`).join('')}
        </div>
      </section>` : ''}
    ${motion ? `<section class="side-section"><h2>悬停验证</h2>
      <label class="field">悬停高度（mm）<input type="number" id="hover-height" step="any"></label>
      <button id="check-hover" class="wide primary" disabled>规划悬停预览</button>
      <p class="metadata" id="hover-status" role="status"></p></section>
      <section class="side-section" id="target-motion-section">
        <h2>移动末端到指定位姿</h2>
        <p class="metadata">输入相对 ${baseFrame} 的 TCP 目标位置和方向。先规划预览，再双确认执行。</p>
        <div class="coordinate-fields">
          ${['x', 'y', 'z'].map(axis => `<label class="field">${axis.toUpperCase()}（mm）
            <input type="number" step="any" id="target-motion-${axis}"></label>`).join('')}
        </div>
        <label class="field text-hint">方向四元数 XYZW
          <div class="quaternion-fields">
            ${['x', 'y', 'z', 'w'].map(axis => `<input type="number" step="any"
              id="target-motion-q${axis}" aria-label="目标四元数 ${axis.toUpperCase()}" value="${axis === 'w' ? 1 : 0}">`).join('')}
          </div>
        </label>
        <label class="field text-hint">速度比例（0.03–0.25）
          <input type="number" id="target-motion-speed" min="0.03" max="0.25" step="0.01" value="0.10">
        </label>
        <div class="pickplace-actions">
          <button type="button" id="target-motion-current">填入当前末端位姿</button>
          <button type="button" id="target-motion-plan">规划并预览</button>
          <button type="button" id="target-motion-estop" class="button-danger" disabled>急停当前运动</button>
          <button type="button" id="target-motion-execute" class="primary wide" disabled>双确认执行</button>
        </div>
        <p id="target-motion-readiness" class="metadata service-state"></p>
        <div id="target-motion-preview" class="metadata" aria-live="polite"></div>
        <div id="target-motion-progress" class="metadata" aria-live="polite"></div>
      </section>
      <section class="side-section" id="orientation-motion-section">
        <h2>单独调整末端方向</h2>
        <p class="metadata">输入基座坐标系下的目标四元数。规划以当前工具中心点（TCP）为旋转中心。</p>
        <div class="quaternion-fields text-hint">
          ${['x', 'y', 'z', 'w'].map(axis => `<label class="field">Q${axis.toUpperCase()}
            <input type="number" step="any" id="orientation-motion-q${axis}"></label>`).join('')}
        </div>
        <label class="field text-hint">速度比例（0.03–0.25）
          <input type="number" id="orientation-motion-speed" min="0.03" max="0.25" step="0.01" value="0.10">
        </label>
        <div class="pickplace-actions">
          <button type="button" id="orientation-motion-current">填入当前方向</button>
          <button type="button" id="orientation-motion-plan">规划旋转</button>
          <button type="button" id="orientation-motion-estop" class="button-danger" disabled>急停当前运动</button>
          <button type="button" id="orientation-motion-execute" class="primary wide" disabled>双确认执行旋转</button>
        </div>
        <p id="orientation-motion-readiness" class="metadata service-state"></p>
        <div id="orientation-motion-preview" class="metadata" aria-live="polite"></div>
        <div id="orientation-motion-progress" class="metadata" aria-live="polite"></div>
      </section>
      <section class="side-section" id="hand-controls"><h2>夹爪控制</h2>
        <div class="gripper-control-grid">
          <label class="field">目标开口（mm）<input type="number" id="gripper-width" min="0" max="85" step="1" value="40"></label>
          <label class="field">夹持力（N）<input type="number" id="gripper-force" min="1" max="30" step="1" value="20"></label>
          <button id="move-hand-width" disabled>移动到开口</button>
        </div>
        <div class="button-row text-hint">
          <button id="open-hand" disabled>全开 85 mm</button>
          <button id="close-hand" disabled>一键闭合</button>
          <button id="clamp-hand" class="primary" disabled>夹紧</button>
        </div>
        <p class="gripper-readout" id="hand-width-readout">等待动作回读</p>
      </section>
      <section class="side-section danger-section" aria-labelledby="pickplace-title">
        <h2 id="pickplace-title">抓放 A→B（分阶段 · 双确认 · 可急停）</h2>
        <p class="metadata">按当前末端姿态规划纯平移路径。A/B 的 Z 是表面参考值，抓取、抬升和放置的绝对基座 Z 需单独填写。请先确认夹爪朝向、路径和工作区无障碍。</p>
        <p id="pickplace-readiness" class="metadata service-state"></p>
        <div class="coordinate-fields pickplace-z-fields">
          <label class="field">抓取 Z（mm）<input type="number" id="pick-grasp-z" step="any"></label>
          <label class="field">抬升 Z（mm）<input type="number" id="pick-lift-z" step="any"></label>
          <label class="field">放置 Z（mm）<input type="number" id="pick-place-z" step="any"></label>
        </div>
        <label class="field text-hint">抓取夹持力（N）<input type="number" id="pick-force" min="1" max="30" step="1" value="20"></label>
        <label class="field text-hint">关节轨迹速度比例（0.03–0.25）<input type="number" id="pick-speed" min="0.03" max="0.25" step="0.01" value="0.10"></label>
        <div class="pickplace-actions">
          <button type="button" id="pickplace-plan">① 规划并预览</button>
          <button type="button" id="pickplace-estop" class="button-danger">急停当前 A→B</button>
          <button type="button" id="pickplace-execute" class="primary wide" disabled>② 执行抓放</button>
        </div>
        <div id="pickplace-preview-output" class="metadata" aria-live="polite"></div>
        <div id="pickplace-progress" class="metadata" aria-live="polite"></div>
        <p class="metadata">软件急停会取消当前机械臂轨迹并发送 Robotiq 停止请求，现场实体急停仍可直接使用。</p>
      </section>
      <div class="side-section"><h2>关节角</h2><pre class="metadata" id="joint-state"></pre></div>` : ''}`;
  $('live-frame').onclick = () => {
    const task = tasks[page];
    task.pickSequence++;
    task.locateSequence++;
    Object.assign(task, {frame: null, detection: null, textResult: null, a: null, b: null, drafts: {}});
    if ($('text-state')) $('text-state').textContent = '';
    renderPoints();
    overlay();
    refreshFrame();
    message('已恢复实时画面并清除点位');
  };
  if ($('page-camera')) {
    $('page-camera').value = currentCamera();
    $('page-camera').onchange = event => changePageCamera(event.target.value);
  }
  if (page === 'live') {
    $('live-set-a').onclick = () => copyLivePointToMotion('a');
    $('live-set-b').onclick = () => copyLivePointToMotion('b');
    $('vision-start').onclick = () => manageVisionService('start');
    $('vision-stop').onclick = () => manageVisionService('stop');
    pollVisionStatus();
    if (!visionStatusTimer) visionStatusTimer = setInterval(pollVisionStatus, 4000);
  } else if (visionStatusTimer) {
    clearInterval(visionStatusTimer);
    visionStatusTimer = null;
  }
  if (detection) {
    $('read-detection').onclick = () => readDetection();
    $('candidate-list').onchange = event => {
      const task = tasks.detect;
      task.pickSequence++;
      task.a = event.target.value === 'cup' ? {...task.detection.point,
        source: 'cup-fit', coordinates: {cupFit: true, xyz: task.detection.point.xyz}} : null;
      renderPoints();
      overlay();
    };
  }
  if (textLocation) {
    $('target-phrase').value = tasks[page].phrase;
    $('target-phrase').oninput = event => { tasks[page].phrase = event.target.value; };
    $('text-source').value = tasks[page].textSource;
    $('text-source').onchange = event => {
      const task = tasks[page];
      changeTaskDepthSource(task, event.target.value);
      renderPoints();
      overlay();
    };
    $('text-form').onsubmit = locateText;
    if ($('target-a')) $('target-a').onchange = () => selectTarget('a');
    updateTextStatus();
  }
  if (page === 'crucible') {
    $('target-a').onchange = () => selectTarget('a');
    renderCruciblePage();
  }
  if (motion || detection) {
    $('text-source').value = tasks[page].textSource;
    $('text-source').onchange = event => {
      changeTaskDepthSource(tasks[page], event.target.value);
      renderPoints();
      overlay();
    };
  }
  if (motion || placement) bindPointFields('a');
  if (motion) {
    bindPointFields('b');
    $('motion-pick-mode').value = tasks.motion.mode;
    $('motion-pick-mode').onchange = event => {
      tasks.motion.mode = event.target.value;
      message(event.target.value === 'b' ? '点击画面设置放置点 B' : '点击画面设置抓取点 A');
    };
    $('fixed-localization-capture').onclick = () => captureLocalizationValidation('fixed');
    $('wrist-localization-capture').onclick = () => captureLocalizationValidation('wrist');
    updateLocalizationCaptureActions();
  }
  if (placement) {
    for (const button of $('task-modes').querySelectorAll('button')) {
      button.onclick = () => {
        const task = tasks[page];
        if (task.operation !== button.value) {
          task.operation = button.value;
          task.pickSequence++;
          renderOperation();
          overlay();
        }
        message('');
        previewTask();
      };
    }
    $('pick-mode').onchange = event => {
      tasks[page].mode = event.target.value;
      message(event.target.value === 'b' ? '点击希望放置物体的中心' : '点击目标的抓取点');
    };
    bindPointFields('b');
    $('target-b').onchange = () => selectTarget('b');
    renderOperation();
  }
  if (motion) {
    $('hover-height').value = hoverHeight;
    $('hover-height').oninput = event => {
      hoverHeight = event.target.value;
      clearPointPreview();
    };
    $('check-hover').onclick = previewHover;
    for (const mode of targetMotionModes) {
      for (const input of $(mode + '-section').querySelectorAll('input')) {
        input.addEventListener('input', () => invalidateTargetMotionPreview(mode));
      }
      $(mode + '-current').onclick = () => fillCurrentTargetPose(mode);
      $(mode + '-plan').onclick = () => planTargetMotion(mode);
      $(mode + '-execute').onclick = () => executeTargetMotion(mode);
      $(mode + '-estop').onclick = stopTargetMotion;
    }
    $('open-hand').onclick = () => commandHand('open', '张开');
    $('close-hand').onclick = () => commandHand('width', '闭合到 0 mm', 0);
    $('clamp-hand').onclick = () => commandHand('clamp', '夹紧', null, $('gripper-force').valueAsNumber);
    $('move-hand-width').onclick = () => commandHand(
      'width', '移动到指定开口', $('gripper-width').valueAsNumber);
    for (const id of ['pick-grasp-z', 'pick-lift-z', 'pick-place-z', 'pick-force', 'pick-speed']) {
      $(id).addEventListener('input', invalidatePickplacePreview);
    }
    for (const mode of ['a', 'b']) {
      for (const field of $('point-' + mode).querySelectorAll('input')) {
        field.addEventListener('input', invalidatePickplacePreview);
      }
    }
    $('pickplace-plan').onclick = planPickPlace;
    $('pickplace-execute').onclick = executePickPlace;
    $('pickplace-estop').onclick = emergencyStopPickPlace;
    renderPickPlaceProgress(status.pickplace);
  }
  renderPoints();
  renderStatus();
  refreshFrame();
}

function renderOperation() {
  const task = tasks[page];
  const taskModes = page === 'crucible' ? crucibleOperations : operations;
  if (!taskModes[task.operation]) task.operation = 'both';
  const {points} = taskModes[task.operation];
  for (const button of $('task-modes').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.value === task.operation));
  }
  for (const mode of ['a', 'b']) $('point-' + mode + '-section').hidden = !points.includes(mode);
  if (!points.includes(task.mode)) task.mode = points[0];
  const selector = $('pick-mode');
  selector.replaceChildren(...points.map(mode => new Option(pointLabels[mode], mode)));
  selector.value = task.mode;
}

function previewTask() {
  const task = tasks[page];
  const taskModes = page === 'crucible' ? crucibleOperations : operations;
  const {label, points} = taskModes[task.operation];
  const missing = points.filter(mode => !task[mode] || !task[mode].xyz);
  const output = $('preview-state');
  if (missing.length) {
    output.textContent = `请选取或填写${missing.map(mode => pointLabels[mode]).join('和')}`;
    return;
  }
  const {a, b} = task;
  const lines = points.map(mode => `${pointLabels[mode]} · ${task[mode].xyz.map(axis => (axis * 1000).toFixed(1)).join(' / ')} mm`);
  if (points.length === 2) {
    if (a.image_frame && b.image_frame && a.image_frame !== b.image_frame) {
      output.textContent = '请在同一张画面上重新选取 A / B，或手动填写其中一个点';
      return;
    }
    const distance = Math.hypot(...b.xyz.map((value, axis) => value - a.xyz[axis])) * 1000;
    lines.push(`A 到 B 的直线距离 ${distance.toFixed(1)} mm`);
  }
  output.textContent = [label, ...lines].join('\n');
}

function renderTargetOptions(selector, task, mode) {
  const targets = task.textResult ? task.textResult.targets : [];
  const placeholder = new Option(targets.length ? '选择画面编号' : '等待识别结果', '');
  placeholder.disabled = true;
  selector.replaceChildren(placeholder, ...targets.map(target => {
    const point = target.coordinates && target.coordinates[task.textSource];
    const option = new Option(`#${target.number} ${target.label}${point ? '' : '（所选深度无有效坐标）'}`, target.number);
    option.disabled = !point;
    return option;
  }));
  selector.disabled = !targets.some(target => target.coordinates && target.coordinates[task.textSource]);
  selector.value = task[mode] && task[mode].targetNumber ? String(task[mode].targetNumber) : '';
}

function selectTarget(mode) {
  const task = tasks[page];
  const number = Number($('target-' + mode).value);
  const item = task.textResult.targets.find(target => target.number === number);
  const source = task.textSource;
  const point = item && item.coordinates && item.coordinates[source];
  if (!item || !point) return;
  task.pickSequence++;
  task[mode] = {...point, camera: task.camera, targetNumber: number,
    source, coordinates: item.coordinates};
  if (page === 'crucible' && mode === 'a') {
    $('crucible-size').value = task.size;
  }
  delete task.drafts[mode];
  renderPoints();
  if (page === 'crucible') renderCruciblePage();
  overlay();
  message('');
}

function updateTextStatus() {
  const result = tasks[page].textResult;
  if (!result) {
    $('text-state').textContent = '';
  } else if (!result.targets.length) {
    $('text-state').textContent = '定格画面 · 未检出目标，可调整描述或手动点选。';
  } else {
    const available = result.targets.filter(target =>
      target.coordinates && target.coordinates[tasks[page].textSource]).length;
    $('text-state').textContent = `定格画面 · 已识别 ${result.targets.length} 个目标，${available} 个有基座坐标。` +
      (result.position_error ? ` ${result.position_error}` : '');
  }
}

async function locateText(event) {
  event.preventDefault();
  const task = tasks[page];
  const button = $('locate-text');
  const phrase = task.phrase.trim();
  if (!phrase || button.disabled) return;
  const version = viewVersion;
  const sequence = ++task.locateSequence;
  const source = $('text-source').value;
  const camera = task.camera;
  button.disabled = true;
  $('text-state').textContent = `正在使用${cameraLabels[camera]}定位（${source === 'rs' ? 'RealSense' : 'VGGT'}）…`;
  try {
    const result = await request('/api/locate-text', {phrase, source, camera});
    if (version !== viewVersion || sequence !== task.locateSequence) return;
    task.pickSequence++;
    task.frame = result;
    task.textResult = result;
    for (const mode of ['a', 'b']) {
      const point = task[mode];
      if (point && (point.targetNumber || (point.image_frame && point.image_frame !== result.id))) task[mode] = null;
    }
    task.textSource = source;
    renderPoints();
    refreshFrame();
    overlay();
    updateTextStatus();
    message('');
  } catch (error) {
    if (version === viewVersion && sequence === task.locateSequence) {
      $('text-state').textContent = error.message;
    }
  } finally {
    button.disabled = false;
  }
}

function renderPoints() {
  const task = tasks[page];
  for (const mode of ['a', 'b']) {
    const element = $('point-' + mode);
    if (!element) continue;
    const fields = [...element.querySelectorAll('input')];
    const dual = $('dual-point-' + mode);
    if (fields.length) {
      const point = task[mode];
      const values = task.drafts[mode] || (point && point.xyz ? point.xyz.map(value => (value * 1000).toFixed(1)) : []);
      fields.forEach((input, index) => {
        input.value = values[index] === undefined ? '' : values[index];
      });
    } else if (!dual) {
      coordinates(element, task[mode]);
    }
    if (fields.length) updatePointSource(mode);
    if (dual) dualCoordinates(dual, task[mode] ? task[mode].coordinates : null);
    const selector = $('target-' + mode);
    if (selector) renderTargetOptions(selector, task, mode);
  }
  if ($('detection-coordinates')) dualCoordinates($('detection-coordinates'), task.a ? task.a.coordinates : null);
  if ($('candidate-list')) {
    const list = $('candidate-list');
    list.replaceChildren(new Option('画面手动点选', 'manual'));
    if (task.detection) list.add(new Option('杯子候选点', 'cup'));
    if (task.detection && task.a && task.a.source === 'cup-fit') list.value = 'cup';
  }
  if ($('live-set-a')) $('live-set-a').disabled = !tasks.live.a || !tasks.live.a.xyz;
  if ($('live-set-b')) $('live-set-b').disabled = !tasks.live.a || !tasks.live.a.xyz;
  clearPointPreview();
}

function renderCruciblePage() {
  if (page !== 'crucible' || !$('crucible-scan-state')) return;
  const task = tasks.crucible;
  const angleSelect = $('crucible-grasp-angle');
  if (angleSelect) {
    const configuredAngles = status.crucible_defaults?.opening_axis_absolute_angles_deg || [];
    const optionsKey = configuredAngles.join(',');
    if (angleSelect.dataset.configuredAngles !== optionsKey) {
      angleSelect.replaceChildren(new Option('自动优选角度', 'auto'));
      for (const angle of configuredAngles) {
        const value = Number(angle);
        angleSelect.add(new Option(`${value}°（+X起算）`, String(value)));
      }
      angleSelect.dataset.configuredAngles = optionsKey;
    }
    const selectedAngle = String(task.graspAngle || 'auto');
    angleSelect.value = [...angleSelect.options].some(option => option.value === selectedAngle) ?
      selectedAngle : 'auto';
  }
  const taskMode = crucibleOperations[task.operation];
  const result = task.textResult;
  const count = result ? (result.candidate_count ?? (result.targets || []).length) : 0;
  const selected = task.a && task.a.targetNumber ? `已选择坩埚 #${task.a.targetNumber}` :
    '尚未选择坩埚';
  const scanMatches = Boolean(status.crucible_scan && result &&
    status.crucible_scan.id === result.id);
  const dualMode = status.crucible_vision_mode === 'dual';
  const unresolved = result && result.unresolved && result.unresolved.length;
  const unresolvedWithoutPosition = result && result.unresolved_candidates &&
    result.unresolved_candidates.some(candidate => !candidate.coarse);
  $('crucible-scan-state').textContent = result && scanMatches ?
    `按${task.size === 'small' ? '小' : '大'}坩埚规格识别 ${count} 个候选 · ${selected}${unresolved ?
      (dualMode ? ' · 未定位候选将由腕部相机复核' : ' · 有候选定位不可靠，请重新识别') : ''}` : '等待识别';
  const localizationState = $('crucible-localization-state');
  const localization = status.crucible_localization;
  if (localizationState) {
    if (!dualMode) {
      localizationState.textContent = '当前模式：固定相机全局定位';
    } else if (localization && localization.state === 'observing') {
      const fixedXYZ = localization.fixed_xyz_m?.map(value =>
        (value * 1000).toFixed(1)).join(' / ');
      const preObservationXYZ = localization.pre_observation_xyz_m?.map(value =>
        (value * 1000).toFixed(1)).join(' / ');
      localizationState.textContent = fixedXYZ && preObservationXYZ ?
        `固定相机粗定位 ID #${localization.fixed_target_id} · ${fixedXYZ} mm · ` +
          `预观察 TCP XYZ ${preObservationXYZ} mm（Z+200 mm，沿用初始目标姿态）` :
        '双相机定位：正在移动到预观察位置';
    } else if (localization && localization.state === 'refined') {
      const target = localization.objects.find(item => item.number === task.a?.targetNumber);
      const circleQuality = target?.multiframe_quality?.circle_quality_by_frame || [];
      const radialRmse = circleQuality.length ?
        circleQuality.reduce((sum, quality) => sum + (quality.radial_rmse_m || 0), 0) /
          circleQuality.length * 1000 : null;
      const matchInfo = target ?
        ` · 腕部检测 ID #${target.wrist_id} · 匹配XY ${target.match_distance_mm.toFixed(1)} mm · ` +
          `匹配代价 位置/邻锅/总计 ${target.position_cost.toFixed(2)}/` +
          `${target.neighbor_cost.toFixed(2)}/${target.total_cost.toFixed(2)} · ` +
          `桌面基准偏差固定/腕部 ${target.fixed_table_reference_delta_mm.toFixed(1)}/` +
          `${target.wrist_table_reference_delta_mm.toFixed(1)} mm` : '';
      const tableQuality = localization.table_reference_quality;
      const wristObstacleCount = localization.objects.filter(item =>
        item.camera === 'wrist' && item.number === null).length;
      const neighborSummary = ` · 腕部相机障碍物 ${wristObstacleCount} 个，直接用于避碰`;
      localizationState.textContent = target ?
        `双相机定位完成 · 固定相机 ${target.coarse_xyz.map(value => (value * 1000).toFixed(1)).join(' / ')} mm · ` +
          `腕部相机 ${target.refined_xyz.map(value => (value * 1000).toFixed(1)).join(' / ')} mm · ` +
          `差值 ${target.delta_xyz_mm.map(value => value.toFixed(1)).join(' / ')} mm · ` +
          `最终抓取采用腕部中位数 XYZ${matchInfo}` +
          (tableQuality ? ` · 腕部桌面基准偏差 ${(tableQuality.delta_m * 1000).toFixed(1)} mm` : '') +
          neighborSummary +
          (target.std_xyz_mm ? ` · ${target.frame_count}帧标准差 ${target.std_xyz_mm.map(value => value.toFixed(2)).join(' / ')} mm` : '') +
          (radialRmse !== null ? ` · 圆拟合平均RMSE ${radialRmse.toFixed(2)} mm` : '') :
        '双相机定位完成，邻锅碰撞场景已更新';
    } else if (localization && localization.state === 'failed') {
      localizationState.textContent = `腕部精定位失败 · ${localization.error}`;
    } else if (localization && localization.state === 'completed') {
      localizationState.textContent = localization.objects?.length ?
        '双相机定位完成，抓取任务已结束' : '固定相机抓取任务已结束';
    } else {
      localizationState.textContent = '当前模式：固定相机粗定位 + 腕部相机精定位';
    }
  }
  const poseState = $('crucible-pose-state');
  if (poseState) poseState.textContent = task.a && task.a.xyz ?
    `检测位置 A · ${task.a.xyz.map(value => (value * 1000).toFixed(1)).join(' / ')} mm · ${selected}` :
    '请选择坩埚序号或在画面中点选目标';
  const start = $('crucible-start');
  if (start) {
    const missing = taskMode.points.some(mode => !task[mode] || !task[mode].xyz);
    const phase = status.crucible_task && status.crucible_task.phase;
    const notReady = !status.arm || !status.moveit || !status.gripper ||
      !status.crucible_executor_ready || status.task_active ||
      status.target_motion_active || status.pickplace_active ||
      emergencyStopBlocksMotion() ||
      (phase && !['WAIT_POSES', 'DONE', 'FAILED'].includes(phase));
    start.disabled = missing || (unresolved && (!dualMode || unresolvedWithoutPosition)) || !scanMatches ||
      !task.a?.targetNumber || crucibleScanPending || notReady;
    start.textContent = '启动';
  }
}

async function startCrucibleTask() {
  const task = tasks.crucible;
  const taskMode = crucibleOperations[task.operation];
  if (taskMode.points.some(mode => !task[mode] || !task[mode].xyz)) {
    message('请先选择坩埚并设置所选任务需要的点位', true);
    return;
  }
  const targetLabel = task.a && task.a.targetNumber ? `坩埚 #${task.a.targetNumber}` : '画面点选的坩埚';
  const selectedAngle = $('crucible-grasp-angle').value;
  const angleLabel = selectedAngle === 'auto' ? '自动优选抓取方向' : `固定抓取方向 ${selectedAngle}°（fr3_link0 +X起算）`;
  if (!window.confirm(`启动“${taskMode.label}”，目标为${targetLabel}，${angleLabel}？`)) return;
  const start = $('crucible-start');
  start.disabled = true;
  try {
    await request('/api/crucible/start', {
      target: 'crucible',
      task_mode: task.operation,
      crucible_size: $('crucible-size').value,
      target_number: task.a && task.a.targetNumber || null,
      grasp_angle_deg: selectedAngle === 'auto' ? null : Number(selectedAngle),
      image_frame: task.textResult?.id,
      placement_xyz: task.b && task.b.xyz || null,
    });
  } catch (error) {
    message(error.message, true);
  } finally {
    renderCruciblePage();
  }
}

async function scanCrucibles() {
  if (crucibleScanPending || !status.camera) return;
  const version = viewVersion;
  crucibleScanPending = true;
  const button = $('crucible-scan');
  button.disabled = true;
  $('crucible-size').disabled = true;
  $('crucible-scan-state').textContent = '正在识别坩埚…';
  try {
    const result = await request('/api/crucible/scan', {
      crucible_size: tasks.crucible.size,
    });
    if (version !== viewVersion) return;
    const task = tasks.crucible;
    task.pickSequence++;
    task.frame = result;
    task.textResult = result;
    task.detection = null;
    task.a = null;
    task.b = null;
    renderPoints();
    renderCruciblePage();
    refreshFrame();
    overlay();
    message(result.message || '坩埚识别完成，请选择序号');
  } catch (error) {
    if (version === viewVersion) {
      $('crucible-scan-state').textContent = error.message;
      message(error.message, true);
    }
  } finally {
    crucibleScanPending = false;
    $('crucible-size').disabled = false;
    if (version === viewVersion) button.disabled = false;
  }
}

function refreshFrame() {
  if (!$('camera-image')) return;
  const role = currentCamera();
  const frame = tasks[page].frame || (status.cameras || {})[role] ||
    (role === 'fixed' ? status.camera : null);
  if (!frame) {
    $('camera-empty').hidden = false;
    $('frame-wrap').hidden = true;
    displayedFrame = null;
    return;
  }
  if (loadingFrame || (displayedFrame && displayedFrame.id === frame.id)) return;
  const image = $('camera-image');
  const version = viewVersion;
  loadingFrame = frame.id;
  image.onload = () => {
    if (version !== viewVersion) return;
    displayedFrame = frame;
    loadingFrame = null;
    $('camera-empty').hidden = true;
    $('frame-wrap').hidden = false;
    overlay();
  };
  image.onerror = () => {
    if (version !== viewVersion) return;
    loadingFrame = null;
    displayedFrame = null;
    $('frame-wrap').hidden = true;
    $('camera-empty').hidden = false;
  };
  image.src = frame.jpeg;
}

function overlay() {
  const frame = displayedFrame;
  if (!frame || !$('overlay')) return;
  const canvas = $('overlay');
  const task = tasks[page];
  canvas.width = frame.width;
  canvas.height = frame.height;
  const ctx = canvas.getContext('2d');
  function annotations() {
    if (task.detection && task.detection.id === frame.id) {
      ctx.strokeStyle = '#bce4c8';
      ctx.lineWidth = 2;
      ctx.strokeRect(...task.detection.box);
    }
    const taskModes = page === 'crucible' ? crucibleOperations : operations;
    const modes = $('task-modes') ? taskModes[task.operation].points : ['a', 'b'];
    if (task.textResult && task.textResult.id === frame.id) {
      ctx.font = 'bold 17px sans-serif';
      for (const target of task.textResult.targets) {
        const [x, y, w, h] = target.box;
        const selected = modes.find(mode => task[mode] && task[mode].targetNumber === target.number);
        const color = selected === 'b' ? '#ffd18b' : selected === 'a' ? '#91e5bd' : '#d1e1dc';
        const name = `#${target.number}`;
        const tagWidth = ctx.measureText(name).width + 12;
        const labelX = Math.min(x, canvas.width - tagWidth);
        const labelY = Math.max(0, y - 23);
        ctx.strokeStyle = color;
        ctx.lineWidth = selected ? 3 : 1.5;
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = color;
        ctx.fillRect(labelX, labelY, tagWidth, 23);
        ctx.fillStyle = '#19241d';
        ctx.fillText(name, labelX + 6, labelY + 17);
      }
    }
    for (const mode of modes) {
      const point = task[mode];
      const label = mode.toUpperCase();
      if (!point || point.image_frame !== frame.id) continue;
      if (point.box) {
        ctx.strokeStyle = mode === 'a' ? '#91e5bd' : '#ffd18b';
        ctx.lineWidth = 2;
        ctx.strokeRect(point.box[0], point.box[1], point.box[2] - point.box[0], point.box[3] - point.box[1]);
      }
      if (!point.xyz) continue;
      ctx.beginPath();
      ctx.arc(point.u, point.v, 8, 0, 2 * Math.PI);
      ctx.fillStyle = mode === 'a' ? '#91e5bd' : '#ffd18b';
      ctx.fill();
      ctx.strokeStyle = '#19241d';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.font = 'bold 15px sans-serif';
      ctx.strokeText(label, point.u + 12, point.v - 9);
      ctx.fillText(label, point.u + 12, point.v - 9);
    }
    if (selectionDrag && selectionDrag.frame === frame) {
      const [x0, y0, x1, y1] = selectionDrag.box;
      ctx.strokeStyle = '#ffe579';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([]);
    }
  }
  if (task.detection && task.detection.id === frame.id) {
    const mask = new Image();
    const detection = task.detection;
    mask.onload = () => {
      if (displayedFrame !== frame || task.detection !== detection || $('overlay') !== canvas) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.save();
      ctx.globalAlpha = 0.26;
      ctx.globalCompositeOperation = 'screen';
      ctx.drawImage(mask, 0, 0);
      ctx.restore();
      annotations();
    };
    mask.src = 'data:image/png;base64,' + detection.mask;
  }
  annotations();
}

function pickPixel(event, frame = displayedFrame) {
  const rect = event.currentTarget.getBoundingClientRect();
  return [Math.floor((event.clientX - rect.left) * frame.width / rect.width),
          Math.floor((event.clientY - rect.top) * frame.height / rect.height)];
}

function beginPick(event) {
  const frame = displayedFrame;
  if (!frame || loadingFrame || (event.button !== 0 && event.button !== 1)) return;
  const [u, v] = pickPixel(event, frame);
  selectionDrag = {pointerId: event.pointerId, start: [u, v], box: [u, v, u, v],
                   screen: [event.clientX, event.clientY], frame, mode: tasks[page].mode};
  event.currentTarget.setPointerCapture(event.pointerId);
  overlay();
}

function updatePick(event) {
  if (!selectionDrag || event.pointerId !== selectionDrag.pointerId) return;
  const [u, v] = pickPixel(event, selectionDrag.frame);
  selectionDrag.box = [Math.min(selectionDrag.start[0], u), Math.min(selectionDrag.start[1], v),
                       Math.max(selectionDrag.start[0], u), Math.max(selectionDrag.start[1], v)];
  overlay();
}

function finishPick(event) {
  if (!selectionDrag || event.pointerId !== selectionDrag.pointerId) return;
  const selection = selectionDrag;
  const moved = Math.hypot(event.clientX - selection.screen[0], event.clientY - selection.screen[1]);
  let box = selection.box;
  if (moved < 5) {
    const [u, v] = pickPixel(event, selection.frame);
    box = [Math.max(0, u - 10), Math.max(0, v - 10),
           Math.min(selection.frame.width - 1, u + 11),
           Math.min(selection.frame.height - 1, v + 11)];
  } else {
    box = [box[0], box[1], Math.max(box[0] + 1, box[2]), Math.max(box[1] + 1, box[3])];
  }
  selectionDrag = null;
  overlay();
  requestPoint(selection.frame, selection.mode, box);
}

function cancelPick(event) {
  if (!selectionDrag || event.pointerId !== selectionDrag.pointerId) return;
  selectionDrag = null;
  overlay();
}

async function requestPoint(frame, mode, box) {
  const task = tasks[page];
  const textFrame = task.textResult && task.textResult.id === frame.id;
  const source = task.textSource || 'rs';
  const version = viewVersion;
  const sequence = ++task.pickSequence;
  if (page === 'crucible' && mode === 'a') {
    const u = (box[0] + box[2]) * 0.5;
    const v = (box[1] + box[3]) * 0.5;
    const target = textFrame && task.textResult.targets.filter(item => {
      const [x, y, width, height] = item.box;
      return u >= x && u <= x + width && v >= y && v <= y + height;
    }).sort((a, b) => Math.hypot(u - a.u, v - a.v) - Math.hypot(u - b.u, v - b.v))[0];
    if (!target) return message('请在识别画面中选择坩埚，或用编号选择', true);
    $('target-a').value = String(target.number);
    selectTarget('a');
    return;
  }
  try {
    const point = await request('/api/point', {frame: frame.id, camera: frame.camera || task.camera,
                                                box, source,
                                                text_frame: Boolean(textFrame)});
    if (version !== viewVersion || sequence !== task.pickSequence) return;
    const selectedPoint = {...point, camera: frame.camera || task.camera, source};
    task[mode] = selectedPoint;
    delete task.drafts[mode];
    task.frame = frame;
    renderPoints();
    if (page === 'crucible') renderCruciblePage();
    refreshFrame();
    overlay();
    message(point.xyz ? (mode === 'b' ? '放置中心 B 已设置' : '已读取框选中心坐标') :
      '所选深度源没有足够的有效深度，可切换来源');
  } catch (error) {
    if (version === viewVersion && sequence === task.pickSequence) message(error.message, true);
  }
}

async function readDetection() {
  const target = $('cup-target') ? $('cup-target').value : 'cup';
  const targetLabel = target === 'chips' ? '薯片' : '杯子';
  const version = viewVersion;
  const task = tasks[page];
  const sequence = ++task.pickSequence;
  let scanRequestId = null;
  cupScanPending = true;
  task.frame = task.detection = task.a = null;
  for (const axis of ['x', 'y', 'z']) {
    const field = $(`cup-place-${axis}`);
    if (field) field.value = cupPlacementDefaults[axis];
  }
  refreshFrame();
  if ($('cup-scan')) renderCupGrasp();
  if ($('read-detection')) $('read-detection').disabled = true;
  try {
    message(`正在准备${targetLabel}识别…`);
    message(`正在刷新并识别${targetLabel}…`);
    const requestResult = await request('/api/cup-grasp/scan', {target});
    if (requestResult.request_id == null) {
      throw new Error(requestResult.scan_error || '任务已复位，但未能自动识别目标');
    }
    scanRequestId = requestResult.request_id;
    let scanResult = null;
    for (let attempt = 0; attempt < 120; attempt++) {
      if (version !== viewVersion || sequence !== task.pickSequence) return;
      scanResult = await request(`/api/cup-grasp/scan-status?target=${target}`);
      if (scanResult.request_id === scanRequestId &&
          ['detected', 'not_found', 'error'].includes(scanResult.state)) break;
      if (attempt === 0) message(`已请求识别${targetLabel}，等待下一帧相机图像…`);
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    if (!scanResult || scanResult.request_id !== scanRequestId ||
        !['detected', 'not_found', 'error'].includes(scanResult.state)) {
      throw new Error(`${targetLabel}检测等待超时，请检查检测服务和相机`);
    }
    if (scanResult.state !== 'detected') {
      throw new Error(scanResult.message || '没有检测到杯子');
    }
    message(`${targetLabel}已识别，正在准备抓取位姿…`);
    let data;
    for (let attempt = 0; attempt < 32; attempt++) {
      if (version !== viewVersion || sequence !== task.pickSequence) return;
      try {
        data = await request(`/api/detection?target=${target}`);
        break;
      } catch (error) {
        if (attempt === 31) throw error;
        await new Promise(resolve => setTimeout(resolve, 250));
      }
    }
    if (version !== viewVersion || sequence !== task.pickSequence) return;
    task.frame = data;
    task.detection = data;
    task.a = {...data.point, source: target === 'cup' ? 'cup-fit' : 'chips-mask',
      coordinates: {[target === 'cup' ? 'cupFit' : 'detected']: true, xyz: data.point.xyz}};
    renderPoints();
    refreshFrame();
    overlay();
    renderCupGrasp();
    message(`${targetLabel}已识别，检查画面与目标后点击“抓取${targetLabel}”`);
  } catch (error) {
    if (version === viewVersion && sequence === task.pickSequence) message(error.message, true);
  } finally {
    cupScanPending = false;
    if ($('read-detection')) $('read-detection').disabled = false;
    if ($('cup-scan')) renderCupGrasp();
  }
}

function mountSnapshotPage(showCloud) {
  $('inspector').innerHTML = `
    <h2>${showCloud ? '单视角点云' : '深度快照'}</h2>
    <div class="button-row" id="snapshot-cameras" role="group" aria-label="采集相机">
      ${Object.entries(cameraLabels).map(([camera, label]) =>
        `<button type="button" value="${camera}">${label}</button>`).join('')}
    </div>
    <label class="check-field"><input type="checkbox" id="snapshot-diagnostic"> 诊断原始输出（仅供查看）</label>
    ${showCloud ? '<div class="button-row"><button id="rescan-cloud">重采</button><button id="download-cloud" disabled>导出 PLY</button></div>' : ''}
    <p class="metadata text-hint" id="snapshot-summary" role="status"></p>
    ${showCloud ? '<p class="metadata text-hint">PLY 使用相机光学坐标系，单位为米。</p>' + cloudReadout : ''}`;
  if (showCloud) {
    mountCloudViewer();
    $('rescan-cloud').onclick = () => takeSnapshot(cameraByPage.cloud, true);
    $('download-cloud').onclick = () => downloadCloud(cloud.camera_points, cloud.camera_frame,
      `vggt_cloud_${cameraByPage.cloud}.ply`);
  } else {
    $('stage').innerHTML = '<div class="viewer"><div class="empty">选择相机采集同一帧的彩色与深度</div></div>';
  }
  $('snapshot-diagnostic').checked = diagnostic;
  $('snapshot-diagnostic').onchange = event => {
    diagnostic = event.target.checked;
    takeSnapshot(cameraByPage[page], true);
  };
  for (const button of $('snapshot-cameras').querySelectorAll('button')) {
    button.onclick = () => takeSnapshot(button.value, !showCloud);
  }
  if (showCloud || depthCaptured) takeSnapshot(cameraByPage[page], false);
}

async function takeSnapshot(camera, fresh) {
  const activePage = page;
  const version = viewVersion;
  const key = `${camera}:${diagnostic}`;
  cameraByPage[activePage] = camera;
  const controls = [...$('snapshot-cameras').querySelectorAll('button'), $('snapshot-diagnostic')];
  if ($('rescan-cloud')) controls.push($('rescan-cloud'));
  for (const button of $('snapshot-cameras').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.value === camera));
  }
  if (activePage === 'cloud') {
    $('download-cloud').disabled = true;
    setCloud(null);
  }
  controls.forEach(control => { control.disabled = true; });
  $('snapshot-summary').textContent = `正在采集${cameraLabels[camera]}…`;
  try {
    let data = fresh ? null : snapshots.get(key);
    if (!data) {
      data = await request(`/api/snapshot?cam=${camera}&diag=${diagnostic ? 1 : 0}`);
      if (!data.model_error) snapshots.set(key, data);
    }
    if (version !== viewVersion) return;
    if (activePage === 'depth') {
      depthCaptured = true;
      renderDepthSnapshot(data);
    } else if (data.cloud && data.cloud.points.length) {
      setCloud({...data.cloud, view: camera});
      $('download-cloud').disabled = false;
    }
    const depthStatus = data.model_error || (data.cloud && !data.cloud.points.length && activePage === 'cloud' ?
      '该深度范围没有点云' : '');
    $('snapshot-summary').textContent = activePage === 'depth' ? depthSummary(data) :
      `${cameraLabels[camera]} · ${data.cloud ? data.cloud.frame + ' · ' + data.cloud.points.length + ' 点' : '无点云'} · 有效深度 ${percent(data.valid_ratio)} · 尺度 ${data.scale} · ${data.time}`;
    if (data.diagnostic) $('snapshot-summary').textContent += ' · 原始深度诊断';
    message(depthStatus, Boolean(depthStatus));
  } catch (error) {
    if (version === viewVersion) {
      $('snapshot-summary').textContent = '';
      message(error.message, true);
    }
  } finally {
    controls.forEach(control => { control.disabled = false; });
  }
}

function percent(value) {
  return value == null ? '—' : `${Math.round(value * 100)}%`;
}

function depthSummary(data) {
  const mm = value => value == null ? '—' : `${value} mm`;
  return `延迟 ${data.latency_s}s · 模型中位 ${mm(data.median_mm)} · RealSense 中位 ${mm(data.sensor_median_mm)}
` +
    `带内覆盖 ${percent(data.coverage)} · 有效深度 ${percent(data.valid_ratio)} · 模型状态 ${data.model_status || '—'} · 尺度 ${data.scale}`;
}

function renderDepthSnapshot(data) {
  const grid = document.createElement('div');
  grid.className = 'depth-grid';
  const modelLabel = data.diagnostic ? 'VGGT 原始深度（仅供诊断）' : 'VGGT 估计';
  for (const [name, key] of [['彩色原图', 'rgb'], [modelLabel, 'model'], ['RealSense 对照', 'measured']]) {
    const figure = document.createElement('figure');
    const caption = document.createElement('figcaption');
    caption.textContent = name;
    figure.append(caption);
    if (data[key]) {
      const image = new Image();
      image.src = 'data:image/jpeg;base64,' + data[key];
      image.alt = name;
      figure.append(image);
    } else {
      const empty = document.createElement('p');
      empty.className = 'metadata empty-depth';
      empty.textContent = '模型深度不可用';
      figure.append(empty);
    }
    grid.append(figure);
  }
  $('stage').replaceChildren(grid);
}

async function commandHand(command, label, positionMm = null, forceN = null) {
  const version = viewVersion;
  if (gripperPending) return;
  gripperPending = true;
  renderStatus();
  try {
    message(`夹爪正在${label}…`);
    const result = await request('/api/gripper', {command, position_mm: positionMm, force_n: forceN});
    lastGripperWidth = result.width_mm;
    renderStatus();
    if (version === viewVersion) message(result.stalled ?
      `夹爪在 ${result.width_mm.toFixed(1)} mm 处受阻` : `夹爪开口 ${result.width_mm.toFixed(1)} mm`);
  } catch (error) {
    if (version === viewVersion) message(error.message, true);
  } finally {
    gripperPending = false;
    renderStatus();
  }
}

async function previewHover() {
  const version = viewVersion;
  const point = tasks.motion.a;
  const height = hoverHeight;
  const heightMm = Number(height);
  const isCurrent = () => version === viewVersion && point === tasks.motion.a && height === hoverHeight;
  if ($('check-hover').disabled) return;
  hoverPending = true;
  updatePointActions();
  $('hover-status').textContent = '正在规划…';
  try {
    const result = await request('/api/hover', {...point, height_mm: heightMm});
    if (isCurrent()) {
      $('hover-status').textContent = `选中点上方 ${heightMm} mm · ${result.points} 个轨迹点 · ${result.seconds.toFixed(1)} s`;
    }
  } catch (error) {
    if (isCurrent()) $('hover-status').textContent = error.message;
  } finally {
    hoverPending = false;
    updatePointActions();
  }
}

const cloudReadout = `<div class="side-section"><h2>选中位置</h2>
  <p class="metadata">左键拖动旋转，右键拖动平移，滚轮缩放，单击读取坐标。</p>
  <div id="cloud-point" class="metadata">等待点选</div></div>`;
let projection = [];

function mountCloudViewer() {
  $('stage').innerHTML = '<div class="viewer"><canvas id="cloud-canvas" aria-label="点云视图"></canvas></div>';
  bindCloud();
  setCloud(null);
}

function setCloud(data) {
  cloud = data;
  cloudSelection = null;
  panX = panY = 0;
  zoom = 1;
  if (data) {
    data.center = [0, 1, 2].map(axis =>
      data.points.reduce((sum, point) => sum + point[axis], 0) / data.points.length);
    let radius = 0.01;
    for (const [x, y, z] of data.points) {
      radius = Math.max(radius, Math.hypot(x - data.center[0], y - data.center[1], z - data.center[2]));
    }
    data.radius = 2 * radius;
  }
  coordinates($('cloud-point'), null);
  drawCloud();
}

function drawCloud() {
  const canvas = $('cloud-canvas');
  if (!canvas) return;
  const box = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(box.width));
  canvas.height = Math.max(1, Math.round(box.height));
  const ctx = canvas.getContext('2d');
  if (!cloud) {
    projection = [];
    ctx.fillStyle = '#c5cdc5';
    ctx.textAlign = 'center';
    ctx.font = '15px sans-serif';
    ctx.fillText('采集后显示点云', canvas.width / 2, canvas.height / 2);
    return;
  }
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const scale = Math.min(canvas.width, canvas.height) * zoom / cloud.radius;
  const project = ([x, y, z]) => {
    x -= cloud.center[0]; y -= cloud.center[1]; z -= cloud.center[2];
    const rx = cy * x - sy * y;
    const ry = sy * x + cy * y;
    return {x: canvas.width / 2 + panX + rx * scale,
            y: canvas.height / 2 + panY - (cp * z - sp * ry) * scale,
            depth: cp * ry + sp * z};
  };
  const line = (start, end, color) => {
    const a = project(start);
    const b = project(end);
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  };
  projection = cloud.points.map((point, index) => ({...project(point), index})).sort((a, b) => a.depth - b.depth);
  if (cloud.frame === baseFrame) {
    for (let i = -10; i <= 10; i++) {
      line([-2, i * .2, 0], [2, i * .2, 0], '#303b33');
      line([i * .2, -2, 0], [i * .2, 2, 0], '#303b33');
    }
  }
  for (const p of projection) {
    ctx.fillStyle = `rgb(${cloud.colors[p.index].join(',')})`;
    ctx.fillRect(p.x, p.y, 2, 2);
  }
  if (cloud.frame === baseFrame) {
    ctx.font = '12px sans-serif';
    for (const [axis, color, label] of [[[.4, 0, 0], '#ff6767', 'X'],
      [[0, .4, 0], '#6be58a', 'Y'], [[0, 0, .4], '#77aaff', 'Z']]) {
      line([0, 0, 0], axis, color);
      const end = project(axis);
      ctx.fillStyle = color;
      ctx.fillText(label, end.x + 3, end.y);
    }
  }
  for (const [role, transform] of Object.entries(cloud.view_frames || {})) {
    const origin = transform.slice(0, 3).map(row => row[3] / 1000);
    const corners = [[-.032,-.024,.1],[.032,-.024,.1],[.032,.024,.1],[-.032,.024,.1]]
      .map(point => transform.slice(0, 3).map((row, axis) =>
        origin[axis] + point.reduce((sum, value, i) => sum + row[i] * value, 0)));
    const color = role === 'fixed' ? '#ff6767' : '#6be58a';
    corners.forEach((corner, i) => {
      line(origin, corner, color);
      line(corner, corners[(i + 1) % corners.length], color);
    });
  }
  if (cloudSelection) {
    const marker = project(cloudSelection);
    ctx.fillStyle = '#ffd18b';
    ctx.beginPath();
    ctx.arc(marker.x, marker.y, 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.font = '12px sans-serif';
    ctx.fillText(cloudSelection.map(value => (value * 1000).toFixed(0)).join(', ') + ' mm', marker.x + 8, marker.y - 6);
  }
}

function bindCloud() {
  const canvas = $('cloud-canvas');
  let drag = null;
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 && event.button !== 2) return;
    drag = {x: event.clientX, y: event.clientY, dx: event.clientX, dy: event.clientY, button: event.button};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (drag.button === 2) {
      panX += dx;
      panY += dy;
    } else {
      yaw += dx * 0.009;
      pitch += dy * 0.009;
    }
    drag.x = event.clientX;
    drag.y = event.clientY;
    drawCloud();
  });
  canvas.addEventListener('pointerup', event => {
    if (cloud && drag && drag.button === 0 && Math.hypot(event.clientX - drag.dx, event.clientY - drag.dy) <= 5) {
      selectCloudPoint(event, canvas);
    }
    drag = null;
  });
  canvas.addEventListener('pointercancel', () => { drag = null; });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    zoom = Math.max(0.2, Math.min(8, zoom * Math.exp(-event.deltaY * 0.001)));
    drawCloud();
  }, {passive: false});
}

async function selectCloudPoint(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * canvas.width / rect.width;
  const y = (event.clientY - rect.top) * canvas.height / rect.height;
  const scale = Math.min(canvas.width, canvas.height) * zoom / cloud.radius;
  let point;
  for (const distance of [.04, .1, .25]) {
    point = projection.slice().reverse().find(p => Math.hypot(p.x - x, p.y - y) < distance * scale);
    if (point) break;
  }
  if (!point) {
    coordinates($('cloud-point'), null, '点击未命中点云，请重试');
    return;
  }
  cloudSelection = cloud.points[point.index];
  coordinates($('cloud-point'), {xyz: cloudSelection, frame: cloud.frame});
  drawCloud();
  const version = viewVersion;
  try {
    await request('/api/cloudclick', {xyz: cloudSelection, frame: cloud.frame, view: cloud.view});
  } catch (error) {
    if (version === viewVersion) message(error.message, true);
  }
}

function mountMultiPage() {
  mountCloudViewerPanel();
  mountCloudViewer();
  $('multi-run').onsubmit = takeMulti;
  $('multi-download').onclick = () => downloadCloud(multi.world_points, 'vggt_world', 'vggt_mv_world.ply');
  if (multi) {
    renderMulti(multi);
  } else {
    const version = viewVersion;
    request('/api/mv/last').then(data => {
      if (version === viewVersion && !$('capture-multi').disabled && !multi && data.result) renderMulti(data.result);
    }).catch(error => { if (version === viewVersion) message(error.message, true); });
  }
}

function mountCloudViewerPanel() {
  $('inspector').innerHTML = `<h2>多视角重建</h2>
    <form id="multi-run">
      <div class="button-row">
        ${Object.entries(cameraLabels).map(([camera, label]) => `<label class="check-field">
          <input type="checkbox" name="camera" value="${camera}" ${multiOptions.cams.includes(camera) ? 'checked' : ''}> ${label}
        </label>`).join('')}
      </div>
      <div class="coordinate-fields">
        <label class="field">采样步长<input id="multi-stride" type="number" required min="1" step="1" value="${multiOptions.stride}"></label>
        <label class="field">最小深度（m）<input id="multi-min" type="number" required min="0" step="any" value="${multiOptions.z_min_m}"></label>
        <label class="field">最大深度（m）<input id="multi-max" type="number" required min="0" step="any" value="${multiOptions.z_max_m}"></label>
      </div>
      <div class="button-row text-hint"><button class="primary" id="capture-multi">采集</button>
        <button type="button" id="multi-download" disabled>导出 PLY</button></div>
    </form>
    <p class="metadata text-hint" id="multi-summary" role="status"></p>
    <p class="metadata text-hint">相机视锥：固定为红色，腕部为绿色。PLY 使用 VGGT 世界坐标（米）。</p>
    ${cloudReadout}`;
}

function renderMulti(data) {
  multi = data;
  setCloud({...data, view: 'multi'});
  $('multi-download').disabled = false;
  const anchor = data.anchor.view == null ? '无 RealSense 锚定' :
    `锚定 ${cameraLabels[data.cams[data.anchor.view]]}（k=${data.anchor.k}）`;
  const consistency = data.consistency_mm == null || Object.keys(data.view_frames).length < 2 ?
    '' : ` · 一致性偏差 ${data.consistency_mm} mm`;
  const missing = data.cams.filter(camera => !data.view_frames[camera]).map(camera => cameraLabels[camera]);
  $('multi-summary').textContent = `${data.cams.map(cam => cameraLabels[cam]).join(' + ')} · ${data.points.length} 点
` +
    `${data.frame} · ${anchor}${consistency}` + (missing.length ? `\n基座变换不可用：${missing.join('、')}` : '');
}

async function takeMulti(event) {
  event.preventDefault();
  const version = viewVersion;
  const options = {cams: [...$('multi-run').querySelectorAll('[name=camera]:checked')].map(input => input.value),
    stride: $('multi-stride').valueAsNumber, z_min_m: $('multi-min').valueAsNumber, z_max_m: $('multi-max').valueAsNumber};
  if (!options.cams.length) return message('请至少选择一个相机', true);
  if (options.z_min_m >= options.z_max_m) return message('最小深度应小于最大深度', true);
  Object.assign(multiOptions, options);
  const button = $('capture-multi');
  button.disabled = true;
  message('正在采集并运行 VGGT 多视角重建…');
  try {
    const result = await request('/api/mv/capture', options);
    if (version !== viewVersion) return;
    renderMulti(result);
    message('');
  } catch (error) {
    if (version === viewVersion) message(error.message, true);
  } finally {
    button.disabled = false;
  }
}

function downloadCloud(points, frame, filename) {
  const header = ['ply', 'format ascii 1.0', `comment ${frame} coordinates in meters`,
    `element vertex ${points.length}`, 'property float x', 'property float y',
    'property float z', 'property uchar red', 'property uchar green', 'property uchar blue',
    'end_header'].join('\n');
  const data = points.map((point, index) =>
    [...point.map(axis => axis.toFixed(4)), ...cloud.colors[index]].join(' '));
  const url = URL.createObjectURL(new Blob([header, '\n', data.join('\n'), '\n']));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function poll() {
  try {
    status = await request('/api/status');
  } catch {
    status = {};
  } finally {
    renderStatus();
    refreshFrame();
    setTimeout(poll, 550);
  }
}

for (const [id, [, , label]] of Object.entries(pages)) {
  if (id === 'deformable') continue;
  const link = document.createElement('a');
  link.href = '#' + id;
  link.textContent = label;
  $('navigation').append(link);
}
window.addEventListener('hashchange', mount);
window.addEventListener('resize', drawCloud);
$('clear-event-log').onclick = () => $('event-log').replaceChildren();
$('global-estop').onclick = emergencyStopAll;
$('global-estop-reset').onclick = resetEmergencyStop;
$('restore-initial-pose').onclick = restoreInitialRobotPose;
mount();
poll();
refreshEventLog();
eventLogTimer = setInterval(refreshEventLog, 750);
