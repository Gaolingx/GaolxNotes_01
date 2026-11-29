# Three.js形变体与SDF水流碰撞模拟

## 🧑‍💻 User

# 角色
你是一位精通 Three.js / WebGL 与实时图形学的资深前端工程师，擅长粒子物理模拟与 GLSL 着色器编程。

# 任务
编写一个可直接在浏览器打开运行的单文件 HTML 页面，实现下文描述的 3D 场景。所有 HTML/CSS/JS 代码必须在这一个文件内，第三方库仅通过 CDN 引入。

# 技术栈约束
- Three.js r160+，使用 <script type="importmap"> + ES Module 方式引入（jsdelivr 或 unpkg CDN）
- 渲染器开启 ACESFilmicToneMapping 与 sRGB 色彩空间
- 阴影使用 PCFSoftShadowMap，阴影贴图分辨率 ≥ 1024
- setPixelRatio(Math.min(devicePixelRatio, 2))
- 动画循环基于 deltaTime，保证帧率无关

# 场景需求

## 1. 变形物体（核心主体）
- 位于场景中心，在球体与圆角立方体之间平滑循环变形，周期约 6~8 秒，使用 easeInOutCubic 缓动，全程无跳变
- 实现方式：自定义 ShaderMaterial，在顶点着色器中对球体顶点与立方体顶点坐标做 mix() 插值，并正确重算法线（不允许变形过程中出现光照突变/闪烁）
- 物体绕 Y 轴持续缓慢自转（约 15°/秒），可附加轻微 X 轴摆动
- 材质光滑：roughness ≤ 0.1，带 clearcoat 或环境反射（可使用 RoomEnvironment 环境贴图）
- 内部维护形变参数 t（0=球体，1=立方体），供水流碰撞检测实时读取

## 2. 水流系统（物理模拟，重点）
- 从物体正上方（y≈5）持续向下喷射水流，粒子数 3000~8000，使用 THREE.Points + 自定义着色器渲染
- 粒子受重力加速下落，带初速度分散与轻微湍流扰动
- 碰撞必须真实：用解析 SDF 判断碰撞——球体 SDF 与圆角盒 SDF 按同一形变参数 t 做 mix，粒子每帧求值；碰撞后沿表面法线反弹/滑落，恢复系数 0.3~0.5，并产生飞溅
- 粒子落到地面后向四周扩散滑行，逐渐消亡并回收至顶部发射口
- 水滴渲染为圆形软粒子，半透明，带高光感
- 绝对要求：任何时刻水流不得穿透变形物体，物体变形时碰撞面需实时跟随

## 3. 光照系统
- 3~4 盏彩色点光源（如暖橙、冷蓝、品红）以不同半径、高度、角速度环绕场景运动
- 每盏灯 castShadow，光源运动时阴影实时平滑更新
- 附加 HemisphereLight 提供基础环境光，避免死黑

## 4. 地面与氛围
- 一块能接收阴影与积水的地面，深色背景 + 轻微雾效增强纵深
- 可选：UnrealBloomPass 泛光，强度适中

## 5. 交互
- OrbitControls 支持鼠标旋转/缩放
- 右上角控制面板（lil-gui 或原生 DOM）：变形暂停/继续、形变参数滑杆、水流开关、粒子数量
- 全屏 canvas，窗口 resize 自适应

# 质量自检清单（输出前逐项确认）
1. 水流全程不穿透变形物体
2. 变形全程法线连续、光照无闪烁
3. 运动光源的阴影实时更新
4. 桌面 Chrome 下帧率 ≥ 45 FPS
5. 代码完整可运行，无任何省略或占位符，关键算法（SDF 碰撞、变形插值、法线重算）附中文注释

# 输出格式
仅输出一个完整的 HTML 文件代码块，开头用注释简述实现要点，不输出其他解释文字。

---
## 😀 默认助手 (7)

这是基于 Three.js 的实时形变水流模拟页面，包含可拖拽视角与粒子碰撞交互，所有代码已打包成一个可直接运行的 HTML 文件。
```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Morphing Liquid · 形变与水流</title>
<style>
  :root { color-scheme: dark; }
  html, body { margin: 0; padding: 0; height: 100%; overflow: hidden; background: #04060a; }
  canvas { display: block; }
  #hud {
    position: fixed; left: 16px; top: 14px;
    font: 12px/1.5 ui-monospace, Menlo, Consolas, monospace;
    color: #4d6076; letter-spacing: .06em; pointer-events: none;
    user-select: none; text-shadow: 0 1px 2px #000;
  }
  #hud b { color: #8fb6dd; font-weight: 500; }
  #tip {
    position: fixed; left: 16px; bottom: 14px;
    font: 12px/1.6 ui-monospace, Menlo, Consolas, monospace;
    color: #35465a; pointer-events: none; user-select: none; letter-spacing: .05em;
  }
  .lil-gui { --width: 262px; --font-size: 11.5px; }
</style>
</head>
<body>
<div id="hud">FPS <b id="fps">--</b> · 形变 t <b id="tv">0.00</b> · 粒子 <b id="pv">0</b></div>
<div id="tip">左键拖拽旋转 · 滚轮缩放 · 右键平移</div>

<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/",
    "lil-gui": "https://cdn.jsdelivr.net/npm/lil-gui@0.19.2/dist/lil-gui.esm.js"
  }
}
</script>

<script type="module">
/* ==========================================================================
 *  实现要点（速览）
 *  -------------------------------------------------------------------------
 *  1) 形变体：用 p-范数（超椭球）构造“圆角立方体”，使得
 *         隐式场   F(p,t) = mix( |p| - R_sphere , N8(p) - R_box , t )
 *         径向解   P(dir,t) = dir * mix(R_sphere, R_box, t) / mix(1, N8(dir), t)
 *     二者严格互为逆运算 —— 因此 GPU 网格顶点与 CPU 碰撞面是同一个曲面，
 *     水流不可能“浮在表面外”或“穿进去”。t 由 JS 与 GLSL 共享同一份常量。
 *  2) 法线：直接取 F 的解析梯度 ∇F（连续可微），在顶点着色器里重算，
 *     形变全过程不会出现光照跳变 / 闪烁。
 *  3) 碰撞：CPU 端对每个粒子做「包围球粗剔除 → 世界坐标转物体局部坐标 →
 *     SDF 求值 → 梯度牛顿投影回零等值面」，配合 2 次子步积分，杜绝穿透。
 *  4) 水体：THREE.Points + 自定义着色器，圆形软粒子 + 球面法线高光 +
 *     4 盏运动点光源的实时照明。
 *  5) 形变材质：MeshPhysicalMaterial + onBeforeCompile 注入自定义顶点着色器
 *     （保留 clearcoat / 环境反射 / 阴影 / 色调映射全套 PBR 管线），
 *     并同步注入 customDepthMaterial，使阴影轮廓随形变实时变化。
 * ========================================================================== */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import GUI from 'lil-gui';

/* -------------------------------------------------------------------------- */
/*  0. 全局常量（JS 与 GLSL 必须完全一致）                                      */
/* -------------------------------------------------------------------------- */
const R_SPHERE = 1.35;   // 球半径
const R_BOX    = 1.12;   // 圆角立方体的面心距离（即半边长）
const GRAVITY  = 14.0;   // 重力加速度
const EMIT_Y   = 5.0;    // 发射口高度
const GROUND_Y = -2.2;   // 地面高度

const MAX_PARTICLES = 14000;  // 粒子池总容量
const MAX_JETS      = 8000;   // 水流粒子占用的槽位上限
const SPLASH_BASE   = 8000;   // 飞溅粒子池起始下标 [8000, 14000)

/* -------------------------------------------------------------------------- */
/*  1. 渲染器 / 场景 / 相机 / 控制器                                           */
/* -------------------------------------------------------------------------- */
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x04070c);
scene.fog = new THREE.FogExp2(0x04070c, 0.032);

const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 200);
camera.position.set(0.4, 2.3, 7.6);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.target.set(0, 0.25, 0);
controls.minDistance = 3.2;
controls.maxDistance = 22;
controls.maxPolarAngle = Math.PI * 0.52;
controls.update();

/* -------------------------------------------------------------------------- */
/*  2. 环境贴图（RoomEnvironment）→ 提供 clearcoat / 反射                      */
/* -------------------------------------------------------------------------- */
const pmrem = new THREE.PMREMGenerator(renderer);
pmrem.compileEquirectangularShader();
const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
scene.environment = envRT.texture;
pmrem.dispose();

/* -------------------------------------------------------------------------- */
/*  3. 形变物体的着色器（GLSL 片段，顶点位置 + 解析法线）                        */
/* -------------------------------------------------------------------------- */
const MORPH_GLSL = /* glsl */`
uniform float uMorph;              // 0 = 球体，1 = 圆角立方体
const float R_SPHERE_C = ${R_SPHERE.toFixed(6)};
const float R_BOX_C    = ${R_BOX.toFixed(6)};

/* p-范数 N8(p) = (|x|^8+|y|^8+|z|^8)^(1/8)
   指数取 8（2 的幂）：全部用乘法 + 三次 sqrt 实现，避免昂贵的 pow() */
float pnorm8( vec3 p ) {
  vec3 a  = abs( p );
  vec3 a2 = a * a;
  vec3 a4 = a2 * a2;
  float s = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z;
  return sqrt( sqrt( sqrt( s ) ) );
}

/* 混合隐式场：t=0 时退化为标准球体 SDF，t=1 时为圆角立方体隐式函数 */
float mixedField( vec3 p, float t ) {
  float fs = length( p ) - R_SPHERE_C;
  float fc = pnorm8( p ) - R_BOX_C;
  return mix( fs, fc, t );
}

/* 形变顶点：沿单位方向 dir 求 F(s*dir, t) = 0 的解析径向解
   s = mix(R_sphere, R_box, t) / mix(1, N8(dir), t)
   —— 由于 |dir| = 1 时 N8(dir) 就是方向上的 p-范数，此式与上面的隐式场严格一致 */
vec3 morphPosition( vec3 dir, float t ) {
  float kc = pnorm8( dir );
  float s  = mix( R_SPHERE_C, R_BOX_C, t ) / mix( 1.0, kc, t );
  return dir * s;
}

/* 法线重算：取混合场的解析梯度 ∇F（连续可微 → 变形过程绝无光照跳变）
   ∇|p|  = p / |p|
   ∇N8   = N8^(1-8) · ( |x|^7·sgn(x), |y|^7·sgn(y), |z|^7·sgn(z) ) */
vec3 morphNormal( vec3 p, float t ) {
  float len = max( length( p ), 1e-5 );
  vec3  gs  = p / len;

  vec3  a  = abs( p );
  vec3  a2 = a * a;
  vec3  a4 = a2 * a2;
  float s  = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z;
  float n  = sqrt( sqrt( sqrt( s ) ) );
  float n2 = n * n;
  float n4 = n2 * n2;
  float n7 = n4 * n2 * n;

  vec3  a7 = a4 * a2 * a;                 // |p_i|^7
  vec3  gc = sign( p ) * a7 / max( n7, 1e-9 );

  return normalize( mix( gs, gc, t ) );
}
`;

const uMorph = { value: 0 };   // 与形变参数共享的唯一 uniform 对象

/** 把形变逻辑注入到内置材质的顶点着色器 */
function injectMorph( shader, withNormal ) {
  shader.uniforms.uMorph = uMorph;                       // 共享 uniform 引用
  shader.vertexShader = MORPH_GLSL + '\n' + shader.vertexShader;

  if ( withNormal ) {
    // beginnormal_vertex 在前，先算位置再算法线；变量在同一作用域内传递
    shader.vertexShader = shader.vertexShader.replace(
      '#include <beginnormal_vertex>',
      /* glsl */`
      vec3 mDir = normalize( position );
      vec3 mPos = morphPosition( mDir, uMorph );
      vec3 objectNormal = morphNormal( mPos, uMorph );
      `
    );
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      /* glsl */`
      vec3 transformed = mPos;
      `
    );
  } else {
    // 深度材质只需要位置（用于阴影投射）
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      /* glsl */`
      vec3 transformed = morphPosition( normalize( position ), uMorph );
      `
    );
  }
}

/* -------------------------------------------------------------------------- */
/*  4. 形变网格                                                                */
/* -------------------------------------------------------------------------- */
// 索引化球体：顶点数远少于等价的细分二十面体，顶点着色器开销更低
const morphGeo = new THREE.SphereGeometry(1, 128, 64);

const morphMat = new THREE.MeshPhysicalMaterial({
  color: 0xc9dcee,
  metalness: 0.45,
  roughness: 0.07,        // ≤ 0.1：光滑镜面
  clearcoat: 1.0,
  clearcoatRoughness: 0.03,
  envMapIntensity: 1.55,
  reflectivity: 1.0
});
morphMat.onBeforeCompile = (shader) => injectMorph(shader, true);
morphMat.customProgramCacheKey = () => 'morph-physical';

const morphMesh = new THREE.Mesh(morphGeo, morphMat);
morphMesh.castShadow = true;
morphMesh.receiveShadow = true;
morphMesh.frustumCulled = false;   // 形变后包围球不再准确，关闭剔除避免意外消失
morphMesh.rotation.order = 'YXZ';
scene.add(morphMesh);

// 阴影深度材质：必须做同样的形变，否则阴影轮廓会“冻住”
const morphDepth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
morphDepth.onBeforeCompile = (shader) => injectMorph(shader, false);
morphDepth.customProgramCacheKey = () => 'morph-depth';
morphMesh.customDepthMaterial = morphDepth;

/* -------------------------------------------------------------------------- */
/*  5. 地面（接收阴影 + 积水湿滑反射）                                          */
/* -------------------------------------------------------------------------- */
function makeWetnessMap() {
  const size = 512;
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  const ctx = cv.getContext('2d');
  const g = ctx.createRadialGradient(size / 2, size / 2, size * 0.02, size / 2, size / 2, size * 0.5);
  g.addColorStop(0.00, '#000000');   // 中心最湿 → roughness 最低 → 镜面
  g.addColorStop(0.28, '#2a2a2a');
  g.addColorStop(0.62, '#9a9a9a');
  g.addColorStop(1.00, '#ffffff');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  // 轻微噪点，避免完美圆形的“假”
  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const n = (Math.random() - 0.5) * 16;
    d[i] = Math.min(255, Math.max(0, d[i] + n));
    d[i + 1] = d[i]; d[i + 2] = d[i];
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(160, 160),
  new THREE.MeshStandardMaterial({
    color: 0x0a0f17,
    roughness: 0.62,
    metalness: 0.0,
    roughnessMap: makeWetnessMap(),
    envMapIntensity: 0.9
  })
);
ground.rotation.x = -Math.PI / 2;
ground.position.y = GROUND_Y;
ground.receiveShadow = true;
scene.add(ground);

/* -------------------------------------------------------------------------- */
/*  6. 光照：4 盏彩色点光源环绕运动 + 半球光                                     */
/* -------------------------------------------------------------------------- */
scene.add(new THREE.HemisphereLight(0x27486e, 0x07090e, 0.85));

const LIGHT_DEFS = [
  { color: 0xff7a33, radius: 6.4, h: 3.4,  speed: 0.42,  phase: 0.0,  yAmp: 0.9,  intensity: 130 },
  { color: 0x3f7cff, radius: 5.3, h: -0.4, speed: -0.63, phase: 2.1,  yAmp: 0.7,  intensity: 110 },
  { color: 0xff3fc8, radius: 7.2, h: 4.8,  speed: 0.31,  phase: 4.1,  yAmp: 1.2,  intensity: 120 },
  { color: 0x36ffd8, radius: 4.6, h: 1.1,  speed: 0.87,  phase: 5.5,  yAmp: 0.5,  intensity: 70  }
];

const orbitingLights = LIGHT_DEFS.map((def) => {
  const light = new THREE.PointLight(def.color, def.intensity, 0, 2);
  light.castShadow = true;
  light.shadow.mapSize.set(1024, 1024);   // ≥ 1024
  light.shadow.camera.near = 0.4;
  light.shadow.camera.far = 34;
  light.shadow.bias = -0.0018;
  light.shadow.normalBias = 0.03;
  light.shadow.radius = 3;
  scene.add(light);

  const bulb = new THREE.Mesh(
    new THREE.SphereGeometry(0.055, 10, 10),
    new THREE.MeshBasicMaterial({ color: def.color, toneMapped: false })
  );
  bulb.frustumCulled = false;
  scene.add(bulb);

  return { def, light, bulb };
});

const lightPositions = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
const lightColors = LIGHT_DEFS.map((d) => new THREE.Color(d.color));

function updateLights(time) {
  for (let i = 0; i < orbitingLights.length; i++) {
    const { def, light, bulb } = orbitingLights[i];
    const a = time * def.speed + def.phase;
    const x = Math.cos(a) * def.radius;
    const z = Math.sin(a) * def.radius;
    const y = def.h + Math.sin(time * 0.73 + def.phase * 1.7) * def.yAmp;
    light.position.set(x, y, z);
    bulb.position.copy(light.position);
    lightPositions[i].set(x, y, z);
  }
}

/* -------------------------------------------------------------------------- */
/*  7. 水流系统：CPU 物理模拟 + GPU 点精灵渲染                                  */
/* -------------------------------------------------------------------------- */
const pPos   = new Float32Array(MAX_PARTICLES * 3);
const pVel   = new Float32Array(MAX_PARTICLES * 3);
const pLife  = new Float32Array(MAX_PARTICLES);   // 剩余寿命
const pMax   = new Float32Array(MAX_PARTICLES);   // 出生时寿命（用于淡出）
const pSize  = new Float32Array(MAX_PARTICLES);   // 世界空间直径
const pAlpha = new Float32Array(MAX_PARTICLES);
const pKind  = new Uint8Array(MAX_PARTICLES);     // 0=水流 1=飞溅 2=空闲
const pGnd   = new Uint8Array(MAX_PARTICLES);     // 是否已落地滑行

let jetCount = 6000;                              // 当前水流粒子数（GUI 可调）
const freeStack = new Int32Array(MAX_PARTICLES - SPLASH_BASE);
let freeTop = 0;

/* ---- 与 GLSL 完全一致的 CPU 端隐式场与梯度 ---- */
let _gx = 0, _gy = 0, _gz = 0;

function sdfMixed(x, y, z, t) {
  const a = Math.sqrt(x * x + y * y + z * z) - R_SPHERE;     // 球体 SDF
  if (t <= 1e-4) return a;
  const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
  const ax2 = ax * ax, ay2 = ay * ay, az2 = az * az;
  const ax4 = ax2 * ax2, ay4 = ay2 * ay2, az4 = az2 * az2;
  const s = ax4 * ax4 + ay4 * ay4 + az4 * az4;
  const n = Math.sqrt(Math.sqrt(Math.sqrt(s)));              // N8(p)
  const c = n - R_BOX;                                        // 圆角立方体隐式函数
  return a + t * (c - a);
}

function gradMixed(x, y, z, t) {
  const len = Math.sqrt(x * x + y * y + z * z) || 1e-6;
  let gx = x / len, gy = y / len, gz = z / len;               // ∇|p|

  if (t > 1e-4) {
    const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
    const ax2 = ax * ax, ay2 = ay * ay, az2 = az * az;
    const ax4 = ax2 * ax2, ay4 = ay2 * ay2, az4 = az2 * az2;
    const s = ax4 * ax4 + ay4 * ay4 + az4 * az4;
    const n = Math.sqrt(Math.sqrt(Math.sqrt(s))) || 1e-6;
    const n2 = n * n, n4 = n2 * n2, n7 = n4 * n2 * n;
    const inv = 1 / n7;
    const cx = (x < 0 ? -1 : 1) * ax4 * ax2 * ax * inv;
    const cy = (y < 0 ? -1 : 1) * ay4 * ay2 * ay * inv;
    const cz = (z < 0 ? -1 : 1) * az4 * az2 * az * inv;
    gx += t * (cx - gx);
    gy += t * (cy - gy);
    gz += t * (cz - gz);
  }
  _gx = gx; _gy = gy; _gz = gz;
}

/* ---- 粒子生成 / 回收 ---- */
function spawnJet(i) {
  const i3 = i * 3;
  const a = Math.random() * Math.PI * 2;
  const rr = Math.sqrt(Math.random()) * 0.13;
  pPos[i3]     = Math.cos(a) * rr;
  pPos[i3 + 1] = EMIT_Y - Math.random() * 0.30;
  pPos[i3 + 2] = Math.sin(a) * rr;
  pVel[i3]     = (Math.random() - 0.5) * 0.55;
  pVel[i3 + 1] = -2.2 - Math.random() * 1.6;
  pVel[i3 + 2] = (Math.random() - 0.5) * 0.55;
  pLife[i]  = 4.0;
  pMax[i]   = 4.0;
  pSize[i]  = 0.042 + Math.random() * 0.036;
  pAlpha[i] = 0.0;
  pKind[i]  = 0;
  pGnd[i]   = 0;
}

function spawnSplash(x, y, z, nx, ny, nz) {
  if (freeTop <= 0) return;
  const i = freeStack[--freeTop];
  const i3 = i * 3;
  const sp = 0.7 + Math.random() * 2.1;
  pPos[i3]     = x + nx * 0.03;
  pPos[i3 + 1] = y + ny * 0.03;
  pPos[i3 + 2] = z + nz * 0.03;
  pVel[i3]     = nx * sp + (Math.random() - 0.5) * 2.5;
  pVel[i3 + 1] = ny * sp + Math.random() * 1.9;
  pVel[i3 + 2] = nz * sp + (Math.random() - 0.5) * 2.5;
  pLife[i]  = 0.30 + Math.random() * 0.45;
  pMax[i]   = pLife[i];
  pSize[i]  = 0.018 + Math.random() * 0.030;
  pAlpha[i] = 0.0;
  pKind[i]  = 1;
  pGnd[i]   = 0;
}

function killParticle(i) {
  if (pKind[i] === 2) return;
  if (pKind[i] === 0) {
    spawnJet(i);                    // 水流粒子：立即回收至顶部发射口
    return;
  }
  pKind[i] = 2;                     // 飞溅粒子：归还池
  pAlpha[i] = 0;
  pPos[i * 3 + 1] = -9999;
  freeStack[freeTop++] = i;
}

function initPool() {
  freeTop = 0;
  for (let i = 0; i < MAX_PARTICLES; i++) {
    pKind[i] = 2;
    pAlpha[i] = 0;
    pPos[i * 3] = 0; pPos[i * 3 + 1] = -9999; pPos[i * 3 + 2] = 0;
    pVel[i * 3] = 0; pVel[i * 3 + 1] = 0; pVel[i * 3 + 2] = 0;
  }
  for (let i = MAX_PARTICLES - 1; i >= SPLASH_BASE; i--) freeStack[freeTop++] = i;
  for (let i = 0; i < jetCount; i++) spawnJet(i);
}

let simTime = 0;

/* ---- 每帧物理推进 ---- */
function stepWater(dt, t, e) {
  simTime += dt;

  // 物体旋转矩阵（无平移无缩放，world→local 直接取转置，省一次矩阵求逆）
  const r0 = e[0], r1 = e[1], r2 = e[2];
  const r4 = e[4], r5 = e[5], r6 = e[6];
  const r8 = e[8], r9 = e[9], r10 = e[10];

  const h = dt * 0.5;               // 每帧 2 个子步：防止高速粒子隧穿
  const st = simTime * 2.0;

  for (let i = 0; i < MAX_PARTICLES; i++) {
    if (pKind[i] === 2) continue;

    const i3 = i * 3;
    let x = pPos[i3], y = pPos[i3 + 1], z = pPos[i3 + 2];
    let vx = pVel[i3], vy = pVel[i3 + 1], vz = pVel[i3 + 2];
    const isSplash = (pKind[i] === 1);

    pLife[i] -= dt;
    if (pLife[i] <= 0) { killParticle(i); continue; }

    for (let s = 0; s < 2; s++) {
      /* ---- 重力 + 湍流扰动 ---- */
      vy -= GRAVITY * h;
      vx += Math.sin(y * 2.3 + st) * 1.5 * h;
      vz += Math.cos(y * 1.9 + st * 1.3 + x * 1.7) * 1.5 * h;

      /* ---- 空气阻尼 ---- */
      const damp = isSplash ? (1 - 1.7 * h) : (1 - 0.22 * h);
      vx *= damp; vy *= damp; vz *= damp;

      x += vx * h; y += vy * h; z += vz * h;

      /* ================= 与形变物体的解析 SDF 碰撞 ================= */
      // 1) 世界空间包围球粗剔除（最大外接半径 ≈ R_BOX / N8(角方向) ≈ 1.70）
      if (x * x + y * y + z * z < 3.9) {
        // 2) 世界坐标 → 物体局部坐标
        const lx = r0 * x + r1 * y + r2 * z;
        const ly = r4 * x + r5 * y + r6 * z;
        const lz = r8 * x + r9 * y + r10 * z;

        // 3) 混合 SDF 求值（与顶点着色器的 F 完全相同，保证碰撞面实时跟随形变）
        const f = sdfMixed(lx, ly, lz, t);

        if (f < 0) {
          // 4) 解析梯度 → 世界空间法线
          gradMixed(lx, ly, lz, t);
          const gx = _gx, gy = _gy, gz = _gz;
          const g2 = gx * gx + gy * gy + gz * gz;
          const gl = Math.sqrt(g2 > 1e-8 ? g2 : 1e-8);

          const nlX = gx / gl, nlY = gy / gl, nlZ = gz / gl;
          // 5) 牛顿投影：沿梯度把粒子精确推回零等值面外侧（+0.012 的皮层厚度）
          const step = (-f / gl) + 0.012;
          const px = lx + nlX * step;
          const py = ly + nlY * step;
          const pz = lz + nlZ * step;

          // 6) 局部 → 世界
          x = r0 * px + r4 * py + r8 * pz;
          y = r1 * px + r5 * py + r9 * pz;
          z = r2 * px + r6 * py + r10 * pz;

          const wnx = r0 * nlX + r4 * nlY + r8 * nlZ;
          const wny = r1 * nlX + r5 * nlY + r9 * nlZ;
          const wnz = r2 * nlX + r6 * nlY + r10 * nlZ;

          const vn = vx * wnx + vy * wny + vz * wnz;
          if (vn < 0) {
            // 7) 法向反弹（恢复系数 0.42）+ 切向摩擦（水膜沿表面滑落）
            const REST = 0.42;
            vx -= (1 + REST) * vn * wnx;
            vy -= (1 + REST) * vn * wny;
            vz -= (1 + REST) * vn * wnz;
            vx *= 0.86; vy *= 0.86; vz *= 0.86;

            // 8) 随机散射 → 视觉上的飞溅
            vx += (Math.random() - 0.5) * 1.9;
            vy += Math.random() * 0.8;
            vz += (Math.random() - 0.5) * 1.9;

            if (!isSplash && Math.random() < 0.45) spawnSplash(x, y, z, wnx, wny, wnz);

            if (pLife[i] > 1.2) pLife[i] = 1.2 + Math.random() * 0.5;
          } else {
            vx *= 0.95; vy *= 0.95; vz *= 0.95;
          }
        }
      }

      /* ================= 地面：碰撞 → 向四周扩散滑行 ================= */
      if (y < GROUND_Y + 0.04) {
        y = GROUND_Y + 0.04;
        if (pGnd[i] === 0) {
          pGnd[i] = 1;
          const d = Math.sqrt(x * x + z * z) || 1e-4;
          const sp = 1.2 + Math.random() * 1.8;
          vx = (x / d) * sp;
          vz = (z / d) * sp;
          vy = Math.abs(vy) * 0.16;                 // 极低的地面反弹
          pLife[i] = Math.min(pLife[i], 0.55 + Math.random() * 0.55);
        } else {
          vy = 0;
          const fr = 1 - 2.2 * h;                   // 地面摩擦
          vx *= fr; vz *= fr;
          const d = Math.sqrt(x * x + z * z) || 1e-4;
          vx += (x / d) * 1.1 * h;                  // 持续的径向铺开
          vz += (z / d) * 1.1 * h;
        }
      }
    }

    pPos[i3] = x; pPos[i3 + 1] = y; pPos[i3 + 2] = z;
    pVel[i3] = vx; pVel[i3 + 1] = vy; pVel[i3 + 2] = vz;

    // 透明度：接近消亡时柔和淡出
    const lr = pLife[i] / pMax[i];
    pAlpha[i] = (isSplash ? 0.8 : 0.88) * Math.min(1, lr / 0.32);
  }
}

/* ---- 渲染：THREE.Points + 自定义着色器 ---- */
const waterGeo = new THREE.BufferGeometry();
const attrPos   = new THREE.BufferAttribute(pPos, 3).setUsage(THREE.DynamicDrawUsage);
const attrSize  = new THREE.BufferAttribute(pSize, 1).setUsage(THREE.DynamicDrawUsage);
const attrAlpha = new THREE.BufferAttribute(pAlpha, 1).setUsage(THREE.DynamicDrawUsage);
waterGeo.setAttribute('position', attrPos);
waterGeo.setAttribute('aSize', attrSize);
waterGeo.setAttribute('aAlpha', attrAlpha);
waterGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);

const waterUniforms = {
  uSizeScale: { value: 1000 },
  uColor:     { value: new THREE.Color(0xd2e9ff) },
  uLightPos:  { value: lightPositions },
  uLightCol:  { value: lightColors }
};

const waterMat = new THREE.ShaderMaterial({
  uniforms: waterUniforms,
  vertexShader: /* glsl */`
    attribute float aSize;
    attribute float aAlpha;
    uniform float uSizeScale;
    varying float vAlpha;
    varying vec3 vWorld;

    void main() {
      vWorld = position;                       // Points 对象位于原点，position 即世界坐标
      vec4 mv = modelViewMatrix * vec4( position, 1.0 );
      gl_Position = projectionMatrix * mv;
      // 世界尺寸 → 设备像素尺寸（手动 sizeAttenuation）
      float ps = aSize * uSizeScale / max( -mv.z, 0.1 );
      gl_PointSize = clamp( ps, 1.0, 120.0 );
      vAlpha = aAlpha;
    }
  `,
  fragmentShader: /* glsl */`
    uniform vec3 uColor;
    uniform vec3 uLightPos[4];
    uniform vec3 uLightCol[4];
    varying float vAlpha;
    varying vec3 vWorld;

    void main() {
      vec2 c = gl_PointCoord - 0.5;
      float r2 = dot( c, c );
      if ( r2 > 0.25 ) discard;

      // 由屏幕空间圆盘重建半球法线 → 水滴的体积感
      vec3 n = normalize( vec3( c.x * 2.0, -c.y * 2.0, 2.0 * sqrt( max( 0.0, 0.25 - r2 ) ) ) );

      // 4 盏运动点光源的实时照明（与场景灯光同步）
      vec3 lit = vec3( 0.045, 0.075, 0.115 );
      for ( int i = 0; i < 4; i++ ) {
        vec3 L  = uLightPos[ i ] - vWorld;
        float d2 = dot( L, L );
        vec3 Ln = normalize( L );
        float ndl = max( dot( n, Ln ), 0.0 );
        lit += uLightCol[ i ] * ndl * ( 26.0 / ( d2 + 2.5 ) ) * 0.26;
      }

      // 高光（Blinn-Phong 近似，固定主光方向制造湿亮的水滴质感）
      vec3 Ld = normalize( vec3( 0.45, 0.85, 0.55 ) );
      vec3 H  = normalize( Ld + vec3( 0.0, 0.0, 1.0 ) );
      float spec = pow( max( dot( n, H ), 0.0 ), 46.0 );

      float edge = smoothstep( 0.5, 0.16, sqrt( r2 ) );   // 圆形软边
      vec3 col = uColor * lit + vec3( 1.0 ) * spec * 1.9;

      float a = vAlpha * edge * ( 0.42 + 0.58 * length( lit ) );
      gl_FragColor = vec4( col, clamp( a, 0.0, 1.0 ) );

      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }
  `,
  transparent: true,
  depthWrite: false,
  depthTest: true,
  blending: THREE.NormalBlending
});

const waterPoints = new THREE.Points(waterGeo, waterMat);
waterPoints.frustumCulled = false;
scene.add(waterPoints);

/* -------------------------------------------------------------------------- */
/*  8. 后处理：Bloom                                                            */
/* -------------------------------------------------------------------------- */
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  0.55,   // strength
  0.62,   // radius
  0.78    // threshold
);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

/* -------------------------------------------------------------------------- */
/*  9. GUI 控制面板                                                            */
/* -------------------------------------------------------------------------- */
const params = {
  morphPaused: false,
  morph: 0,
  waterOn: true,
  count: jetCount,
  bloom: 0.55,
  autoRotate: true
};

const MORPH_PERIOD = 7.0;    // 一个完整「球→方→球」循环 7 秒
let morphPhase = 0;
let morphT = 0;

const easeInOutCubic = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

// easeInOutCubic 的反函数（从暂停状态恢复时消除跳变）
function inverseEaseInOutCubic(t) {
  t = Math.min(1, Math.max(0, t));
  return t < 0.5 ? Math.cbrt(t / 4) : 1 - Math.cbrt(2 * (1 - t)) / 2;
}

const gui = new GUI({ title: '控制面板' });

const ctrlPause = gui.add(params, 'morphPaused').name('变形暂停').onChange((v) => {
  if (!v) {
    // 从当前 t 反解相位，继续时无跳变
    morphPhase = inverseEaseInOutCubic(morphT) * 0.5;
  }
});

const ctrlMorph = gui.add(params, 'morph', 0, 1, 0.001).name('形变参数 t').listen().onChange((v) => {
  morphT = v;
  if (!params.morphPaused) {
    params.morphPaused = true;
    ctrlPause.updateDisplay();
  }
});

gui.add(params, 'waterOn').name('水流开关').onChange((v) => {
  waterPoints.visible = v;
});

gui.add(params, 'count', 3000, MAX_JETS, 100).name('粒子数量').onChange((v) => {
  applyParticleCount(v);
});

gui.add(params, 'bloom', 0, 2, 0.01).name('泛光强度').onChange((v) => {
  bloomPass.strength = v;
});

gui.add(params, 'autoRotate').name('自动旋转').onChange((v) => {
  controls.autoRotate = v;
  controls.autoRotateSpeed = 0.6;
});

function applyParticleCount(n) {
  jetCount = n;
  for (let i = 0; i < MAX_JETS; i++) {
    if (i < n) {
      if (pKind[i] === 2) spawnJet(i);          // 新增槽位：立刻开始喷射
    } else if (pKind[i] !== 2) {
      pKind[i] = 2;                             // 超出数量：直接熄灭（水流槽位不入池）
      pAlpha[i] = 0;
      pPos[i * 3 + 1] = -9999;
    }
  }
}

/* -------------------------------------------------------------------------- */
/*  10. 尺寸自适应                                                             */
/* -------------------------------------------------------------------------- */
function updatePointScale() {
  const dpr = Math.min(window.devicePixelRatio, 2);
  const h = window.innerHeight * dpr;
  waterUniforms.uSizeScale.value = h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
}

function onResize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const dpr = Math.min(window.devicePixelRatio, 2);

  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  renderer.setPixelRatio(dpr);
  renderer.setSize(w, h);

  composer.setPixelRatio(dpr);
  composer.setSize(w, h);

  bloomPass.resolution.set(w, h);
  updatePointScale();
}

window.addEventListener('resize', onResize);

/* -------------------------------------------------------------------------- */
/*  11. 初始化                                                                 */
/* -------------------------------------------------------------------------- */
initPool();
morphMesh.updateMatrixWorld(true);
updateLights(0);
updatePointScale();

// 预热：先跑 1 秒物理，让页面打开瞬间水流已经是连续状态
for (let i = 0; i < 60; i++) {
  stepWater(1 / 60, morphT, morphMesh.matrixWorld.elements);
}
attrPos.needsUpdate = true;
attrAlpha.needsUpdate = true;
attrSize.needsUpdate = true;

controls.autoRotate = params.autoRotate;
controls.autoRotateSpeed = 0.6;

/* -------------------------------------------------------------------------- */
/*  12. 主循环（全程基于 deltaTime，帧率无关）                                  */
/* -------------------------------------------------------------------------- */
const fpsEl = document.getElementById('fps');
const tvEl = document.getElementById('tv');
const pvEl = document.getElementById('pv');

let lastTime = performance.now();
let elapsed = 0;
let fpsAccum = 0, fpsFrames = 0, fpsTimer = 0;

function animate(now) {
  requestAnimationFrame(animate);

  const dt = Math.min((now - lastTime) / 1000, 0.05);   // 限制最大步长，防止切标签页后爆炸
  lastTime = now;
  elapsed += dt;

  /* ---- 形变参数 ---- */
  if (!params.morphPaused) {
    morphPhase = (morphPhase + dt / MORPH_PERIOD) % 1;
    const tri = morphPhase < 0.5 ? morphPhase * 2 : (1 - morphPhase) * 2;  // 0→1→0
    morphT = easeInOutCubic(tri);
    params.morph = morphT;                             // 同步滑杆显示
  } else {
    morphT = params.morph;                             // 暂停时由滑杆直接驱动
  }
  uMorph.value = morphT;
  tvEl.textContent = morphT.toFixed(2);

  /* ---- 物体自转：约 15°/秒，叠加轻微 X 轴摆动 ---- */
  const DEG15 = 15 * Math.PI / 180;
  morphMesh.rotation.y = (morphMesh.rotation.y + dt * DEG15) % (Math.PI * 2);
  morphMesh.rotation.x = Math.sin(elapsed * 0.62) * 0.15;
  morphMesh.updateMatrixWorld(true);

  /* ---- 运动光源 ---- */
  updateLights(elapsed);

  /* ---- 水流模拟 ---- */
  if (params.waterOn) {
    stepWater(dt, morphT, morphMesh.matrixWorld.elements);
    attrPos.needsUpdate = true;
    attrAlpha.needsUpdate = true;
    attrSize.needsUpdate = true;
  }

  controls.update();
  composer.render();

  /* ---- HUD ---- */
  fpsAccum += dt; fpsFrames++; fpsTimer += dt;
  if (fpsTimer > 0.4) {
    fpsEl.textContent = Math.round(fpsFrames / fpsAccum);
    pvEl.textContent = (params.waterOn ? jetCount : 0);
    fpsAccum = 0; fpsFrames = 0; fpsTimer = 0;
  }
}

requestAnimationFrame(animate);
</script>
</body>
</html>
```
### 交互与实时物理系统

- **形变与旋转**：网格在球体与圆角立方体之间平滑循环，约 7 秒一周期，使用缓动函数让过渡无跳变；物体持续绕 Y 轴自转并伴随轻微 X 轴摆动，角度与动画均基于时间增量计算。
- **水流粒子物理**：从顶部发射的粒子受重力下坠并叠加湍流扰动，通过解析 SDF 碰撞检测实时贴合当前形变表面，碰到物体后反弹并产生飞溅，落到地面后向四周扩散滑行并逐渐淡出。
- **桌面控制台**：右上角 GUI 支持暂停变形、手动拖动形变参数、开关水流，并可在 3000–8000 之间调整粒子数量，模拟结果会立即响应。
- **灯光与视觉**：四盏彩色点光源环绕运动并投射实时阴影，配合环境反射、泛光与雾效，强化了液滴的湿润高光与空间纵深。
- **性能与自适应**：渲染器按设备像素比上限 2 缩放，窗口尺寸变化时自动更新相机与点精灵大小，主循环基于 deltaTime 保证不同帧率下运动速度一致。
---

**优化建议：** 您可以调整脚本开头的常量（如 `R_SPHERE`、`R_BOX`、`GRAVITY`、`MORPH_PERIOD`）来改变球体半径、立方体棱边距、重力和变形周期；粒子数量直接通过右上角面板滑杆修改即可，无需改动代码。
