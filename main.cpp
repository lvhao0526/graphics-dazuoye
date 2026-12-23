// ============================================================
//  toon_player —— 三渲二 + 骨骼动画
//  读 glTF(.glb) -> 节点树/骨骼层级 -> 逆绑定矩阵 -> 逐帧采样动画
//  -> GPU 四骨蒙皮 -> 两阶卡通色阶 + 边缘光 -> 反向外扩描边 -> 逐帧存 PNG
//
//  单文件分区（README 第 4 节有模块边界）：
//    着色器 / 工具基本体 / 骨骼动画 / 网格纹理 / 参数 / 布景 / 演员主循环
//  依赖: GLFW3 / GLAD / glm / tinygltf / stb
//  用法: ./toon_player model.glb -o frames --fps 24 --dur 4 --size 960
// ============================================================
#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <tiny_gltf.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

// 骨骼上限。Mixamo 系角色常见 45~67 根，64 这个数是不够用的，
// 之前就栽在 Xbot(67 骨) 上，直接拉高到 128。
static const int MAX_JOINTS = 128;

// ======================= 着色器 =======================

// ---- 蒙皮 + 卡通光照 ----
static const char* VS_SKIN = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
layout(location=3) in ivec4 aJoints;   // 整数属性必须用 ivec4 接，写 vec4 会整片绑到 0 号骨
layout(location=4) in vec4 aWeights;

uniform mat4 uModel;                     // 网格节点本帧的全局变换
uniform mat4 uViewProj;
uniform mat4 uJoints[128];
uniform float uSkinOn;                   // 0 = 跳过骨骼加权，只用于性能对比

out vec3 vNormalWS;
out vec3 vPosWS;
out vec2 vUV;

void main()
{
    // 四骨加权得到该顶点的骨骼矩阵
    mat4 skin = mat4(1.0);
    if (uSkinOn > 0.5) {
        skin = uJoints[aJoints.x] * aWeights.x
             + uJoints[aJoints.y] * aWeights.y
             + uJoints[aJoints.z] * aWeights.z
             + uJoints[aJoints.w] * aWeights.w;
    }

    vec4 posLocal = skin * vec4(aPos, 1.0);
    vec3 nrmLocal = mat3(skin) * aNormal;

    vec4 posWS = uModel * posLocal;
    vPosWS     = posWS.xyz;
    vNormalWS  = normalize(mat3(uModel) * nrmLocal);
    vUV        = aUV;

    gl_Position = uViewProj * posWS;
}
)";

static const char* VS_DEPTH = R"(
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uViewProj;
void main() { gl_Position = uViewProj * vec4(aPos, 1.0); }
)";

static const char* FS_NONE = R"(
#version 330 core
void main() {}
)";

static const char* FS_TOON = R"(
#version 330 core
in vec3 vNormalWS;
in vec3 vPosWS;
in vec2 vUV;

uniform vec3      uLightDir;      // 光传播方向，指向场景内部
uniform vec3      uBaseColor;     // 没有贴图时的固有色
uniform vec3      uShadowTint;    // 阴影不是压黑，是乘一层冷色
uniform vec3      uRimColor;
uniform vec3      uCamPos;
uniform sampler2D uTex;
uniform float     uHasTex;
uniform float     uSpec;
uniform float     uBands;      // 色阶数：2 = 经典两阶，3 = 多一档中间调
uniform mat4      uLightVP;    // 光源正交投影
uniform sampler2D uShadowMap;
uniform float     uShadowOn;
uniform float     uCrease;     // 内部结构线强度
uniform vec3      uShadowLift; // 暗面额外抬的色相偏移，暗部才不会是一块死蓝
uniform vec3      uBounceColor;// 地面反上来的暖色
uniform float     uBounce;
uniform vec3      uPLpos[8];   // 舞台实灯：六盏脚灯 + 两台吊灯
uniform vec3      uPLcol[8];
uniform int       uPLn;
uniform float     uPLgain;
uniform vec3      uBLpos[2];   // 后侧逆光：身后两侧勾轮廓的冷光
uniform vec3      uBLcol[2];
uniform int       uBLn;
uniform float     uGroundY;    // 台面高度，用来压接地暗部
uniform float     uRimK;       // 轮廓光强度
uniform float     uExpose;     // 最终曝光

out vec4 FragColor;

void main()
{
    vec3 N = normalize(vNormalWS);
    vec3 L = normalize(-uLightDir);
    vec3 V = normalize(uCamPos - vPosWS);

    // 固有色不再整体抬亮：浅色角色会被抬到 1 以上，暗面再乘个大于 1 的色相就成了粉斑
    vec3 albedo = uBaseColor;
    if (uHasTex > 0.5) {
        vec3 t = texture(uTex, vUV).rgb;
        // 贴图往中间调拉一点，别让渐变图集盖过色阶
        t = mix(t, vec3(dot(t, vec3(0.299, 0.587, 0.114))), 0.15) * 1.04;
        albedo *= t;
    }
    albedo = min(albedo, vec3(1.0));

    // half-lambert 把 [-1,1] 折到 [0,1]，背光面不会全黑
    float hl = dot(N, L) * 0.5 + 0.5;

    // 三档量化：smoothstep 而不是 step，边界留一两个像素过渡，动起来不闪
    float band = smoothstep(0.42, 0.45, hl) * 0.5
               + smoothstep(0.68, 0.71, hl) * 0.5;
    if (uBands < 0.5)
        band = clamp(hl, 0.0, 1.0);                   // 连续照明，不量化：只用于出对比图，不是成片风格
    else if (uBands < 2.5)
        band = smoothstep(0.47, 0.50, hl);            // 只有亮面和暗面两阶，边界一刀切

    // 角色只投阴影，不接收阴影。
    // 硬边二值采样没有 PCF 去平均，低模大曲面（裤腿那种圆柱）上的 acne 不会被抹成细条纹，
    // 而是被量化成一整块暗斑，看着像布料沾了污渍。把法线抬升从 1cm 加到 2.8cm、polygon
    // offset 加大，只能压小压不干净。而卡通角色身上的体积感本来就该由色阶负责，
    // 接受实时阴影只会把画好的色块弄脏——所以这一支整个去掉。地面的投影仍由 FS_PROP 接收。

    // 暗面不是把固有色压暗，而是把色相拧一下：蓝色往紫偏，靠这层色相错位拉开冷暖
    vec3 shadowCol = min(albedo * uShadowTint + uShadowLift, vec3(1.0));

    vec3 col = mix(shadowCol, albedo, band);


    // 边缘光也阈值化，才有赛璐璐那圈亮边
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    col = mix(col, uRimColor, smoothstep(0.46, 0.56, fres) * uRimK);

    // 一块硬高光，金属感靠它，宽了就变成塑料
    vec3  H   = normalize(L + V);
    // 反弹光：不走明暗交界线，走暗面那一侧的轮廓边——贴着暗部外缘的一圈暖边。
    // 交界线在分块模型上会被一块块法线打断成碎线，看着像裂了；落在轮廓边上永远是连续的一条。
    float dv   = 1.0 - max(dot(N, V), 0.0);
    float rimW = smoothstep(0.34, 0.62, pow(dv, 2.2)) * (1.0 - band);
    col = mix(col, uBounceColor, rimW * 0.78 * uBounce);
    // 高光的强度要按固有色亮度反向衰减：深肤色需要一点亮来提轮廓，
    // 而明黄裤子本身已经很亮，再给同样强度就是塑料反光。越亮越少给，越高光越像布
    float spec = smoothstep(0.900, 0.922, dot(N, H));   // 收窄一档，高光变小、成形
    vec3  specCol = min(albedo * 1.55 + 0.06, vec3(1.0));
    float specLum = dot(albedo, vec3(0.299, 0.587, 0.114));
    col = mix(col, specCol, spec * uSpec * (1.0 - 0.35 * specLum));

    // 舞台实灯：脚灯从下往上打，下巴、膝弯、手臂内侧会翻出暖光。
    // 和主光走同一套量化，才不会一边写实一边卡通，看着像贴了两张图
    vec3 plum = vec3(0.0);
    for (int i = 0; i < 8; ++i) {
        if (i >= uPLn) break;
        vec3 d   = uPLpos[i] - vPosWS;
        float d2 = dot(d, d);
        vec3 l   = d * inversesqrt(max(d2, 1e-4));
        plum += uPLcol[i] * max(dot(N, l), 0.0) / (1.0 + 0.08 * d2);
    }
    // 亮度量化成两档，方向保留：卡通里灯光也是有边界的，不是一层柔光
    // 脚灯不能直接往暗面上加橙色：紫暗面 + 橙 = 品红，会出现一块像贴了胶布的粉斑。
    // 改成"把固有色往暖里推一档"再混过去，蓝色衣服在暖光下偏青，色相是连着的
    // 脚灯装在台口地面，光只能往上掠；高度衰减是这类灯的物理特征，
    // 顺带把效果压回下半身——小腿暖、脸冷，正是一台戏该有的层次
    // 脚灯只烧到小腿：1.15 米以上完全收掉。整身都吃这层光，人就从蓝变成一条青鱼
    float hFac = smoothstep(1.15, 0.10, vPosWS.y - uGroundY);
    float pm   = length(plum) * hFac;
    float upq  = smoothstep(0.05, 0.08, pm);
    col += vec3(1.00, 0.52, 0.24) * upq * 0.22 * (1.0 - band * 0.6) * uPLgain;

    // 后侧逆光：从身后两侧打上来，在肩、头、轮廓勾一层冷边，把人和红幕分开。
    // 只抬暗面那一侧（1-band），亮面不再叠冷光，免得整个人发蓝。
    vec3 bl = vec3(0.0);
    for (int i = 0; i < 2; ++i) {
        if (i >= uBLn) break;
        vec3 d  = uBLpos[i] - vPosWS;
        float d2 = dot(d, d);
        vec3 l  = d * inversesqrt(max(d2, 1e-4));
        bl += uBLcol[i] * max(dot(N, l), 0.0) / (1.0 + 0.10 * d2);
    }
    float bm  = length(bl);
    float bq  = smoothstep(0.08, 0.18, bm);
    col += bl / max(bm, 1e-4) * bq * 0.45 * (1.0 - band);

    // 接地暗部：贴近台面的地方压暗，人不会像贴纸一样浮在地板上
    col *= mix(0.70, 1.0, smoothstep(0.0, 0.62, vPosWS.y - uGroundY));

    // 内部结构线：屏幕空间法线变化快的地方压一条暗线，相当于线稿里的转折笔。
    // 阈值必须跟画幅/距离挂钩：近景时 fwidth(N) 整体变大，原来的 0.45–0.85 会满屏超限，
    // 整片裤子被涂成脏褐色。抬到 0.70–1.30 只留真正的折角，再乘 (1-band) 限定在暗面，
    // 亮面上不该有线——线稿的内线也不会画在受光面
    float cr = length(fwidth(N));
    float creaseK = smoothstep(0.70, 1.30, cr) * 0.34 * uCrease * (1.0 - band * 0.75);
    col = mix(col, vec3(0.09, 0.08, 0.13), creaseK);

    // 收尾分级：饱和度轻推、对比压一道、暗部再带一点冷。
    // 对比的锚点放在 0.68 而不是 0.5：以中灰为锚时，比中灰亮的全被推向 1，
    // 浅色布料和脚灯照到的地方整片 clamp 成白。锚点抬高后只压暗部，亮部保住层次
    col *= uExpose;
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(lum), col, 1.05);
    col = (col - 0.68) * 1.04 + 0.68;
    col += vec3(-0.010, -0.004, 0.022) * (1.0 - smoothstep(0.0, 0.55, lum));

    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
)";

// ---- 描边：反向外扩 ----
static const char* VS_OUTLINE = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=3) in ivec4 aJoints;   // 整数属性必须用 ivec4 接，写 vec4 会整片绑到 0 号骨
layout(location=4) in vec4 aWeights;

uniform mat4  uModel;
uniform mat4  uViewProj;
uniform mat4  uJoints[128];
uniform float uSkinOn;         // 0 = 跳过骨骼加权，只用于性能对比
uniform vec2  uViewport;
uniform float uWidthPx;        // 目标线宽（像素）
uniform vec3  uCamPos;
uniform float uRefDist;        // 参考距离：机位到这个距离时按原线宽画

void main()
{
    mat4 skin = mat4(1.0);
    if (uSkinOn > 0.5) {
        skin = uJoints[aJoints.x] * aWeights.x
             + uJoints[aJoints.y] * aWeights.y
             + uJoints[aJoints.z] * aWeights.z
             + uJoints[aJoints.w] * aWeights.w;
    }

    vec4 posWS = uModel * skin * vec4(aPos, 1.0);
    vec3 nWS   = normalize(mat3(uModel * skin) * aNormal);

    vec4 clip  = uViewProj * posWS;
    vec4 nClip = uViewProj * vec4(nWS, 0.0);

    vec2 dir = nClip.xy;
    float len = max(length(dir), 1e-6);
    dir /= len;

    // 偏移乘 clip.w 抵消透视除法，屏幕上线宽就恒为 uWidthPx 像素
    // 但恒定像素宽在远景里会显得比近景粗一圈：按机位距离开一次根号缩放，
    // 远处收细、近处略撑，线宽看起来才是"跟着形体走"的
    float distK = clamp(pow(uRefDist / max(length(uCamPos - posWS.xyz), 0.10), 0.55), 0.55, 1.35);
    clip.xy += dir * (uWidthPx * distK * 2.0 / uViewport.y) * clip.w;

    gl_Position = clip;
}
)";

static const char* FS_OUTLINE = R"(
#version 330 core
uniform vec3 uOutlineColor;
out vec4 FragColor;
void main() { FragColor = vec4(uOutlineColor, 1.0); }
)";

// ---- 背景渐变（一个全屏三角形就够）----
static const char* VS_BG = R"(
#version 330 core
out vec2 vUV;
void main()
{
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUV = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

static const char* FS_BG = R"(
#version 330 core
in vec2 vUV;
uniform vec3  uTop;
uniform vec3  uBottom;
uniform mat4  uInvVP;
uniform vec3  uCamPos;
out vec4 FragColor;

float hash21(vec2 p)
{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main()
{
    vec3 c = mix(uBottom, uTop, smoothstep(0.0, 1.0, vUV.y));

    // 星星按世界方向撒，镜头一动它们钉在天上而不是跟着屏幕走
    vec4 wp  = uInvVP * vec4(vUV * 2.0 - 1.0, 1.0, 1.0);
    vec3 dir = normalize(wp.xyz / wp.w - uCamPos);
    vec2 sph = vec2(atan(dir.z, dir.x), asin(clamp(dir.y, -1.0, 1.0)));
    vec2 cell = sph * vec2(38.0, 26.0);
    vec2 id   = floor(cell);
    vec2 f    = fract(cell) - 0.5;
    float rnd = hash21(id);
    float d   = length(f - (vec2(hash21(id + 3.7), hash21(id + 9.1)) - 0.5) * 0.5);
    float star = smoothstep(0.13, 0.0, d) * step(0.945, rnd);
    star *= smoothstep(-0.02, 0.10, dir.y);          // 地平线附近压掉
    c += vec3(0.80, 0.86, 1.0) * star * (0.30 + 0.70 * (rnd - 0.945) / 0.055);

    // 月亮：一个硬边圆盘加一圈光晕，位置钉在世界方向
    vec3  moonDir = normalize(vec3(-0.52, 0.255, 0.815));
    float md   = dot(dir, moonDir);
    float disc = smoothstep(0.99978, 0.99986, md);
    float glow = pow(max(md, 0.0), 1200.0) * 0.55 + pow(max(md, 0.0), 90.0) * 0.05;
    c += vec3(0.90, 0.93, 1.0) * (disc * 1.25 + glow * 0.8);

    FragColor = vec4(c, 1.0);
}
)";

// ---- 脚下的接触阴影：一张贴地的椭圆，跟着胯骨走 ----
static const char* VS_SHADOW = R"(
#version 330 core
layout(location=0) in vec2 aXZ;          // 单位方片 [-1,1]
uniform mat4 uViewProj;
uniform vec3 uCenter;
uniform vec2 uRadius;
out vec2 vUV;
void main()
{
    vUV = aXZ;
    vec3 p = uCenter + vec3(aXZ.x * uRadius.x, 0.0, aXZ.y * uRadius.y);
    gl_Position = uViewProj * vec4(p, 1.0);
}
)";

static const char* FS_SHADOW = R"(
#version 330 core
in vec2 vUV;
uniform float uAlpha;
out vec4 FragColor;
void main()
{
    float r = length(vUV);
    float a = (1.0 - smoothstep(0.40, 1.0, r)) * uAlpha;
    FragColor = vec4(0.30, 0.34, 0.50, a);
}
)";

// ---- 地面：一块远景化开的大平面，给角色一个"站的地方" ----
static const char* VS_GROUND = R"(
#version 330 core
layout(location=0) in vec2 aXZ;
uniform mat4  uViewProj;
uniform vec3  uCenter;
uniform float uSize;
out vec3 vWorld;
void main()
{
    vec3 p = uCenter + vec3(aXZ.x * uSize, 0.0, aXZ.y * uSize);
    vWorld = p;
    gl_Position = uViewProj * vec4(p, 1.0);
}
)";

static const char* FS_GROUND = R"(
#version 330 core
in vec3 vWorld;
uniform vec3  uNear;      // 脚下的色
uniform vec3  uFar;       // 远处，取背景色才接得上
uniform vec2  uCenterXZ;
uniform float uRadius;
out vec4 FragColor;
void main()
{
    float d = length(vWorld.xz - uCenterXZ) / uRadius;
    vec3 c = mix(uNear, uFar, smoothstep(0.35, 2.8, d));
    float a = 1.0 - smoothstep(1.9, 3.4, d);
    FragColor = vec4(c, a);
}
)";

// ---- 暗角：乘法混合，把注意力收到中间 ----
static const char* FS_VIGNETTE = R"(
#version 330 core
in vec2 vUV;
uniform float uStrength;
out vec4 FragColor;
void main()
{
    float r = length(vUV - vec2(0.5)) * 1.42;
    float v = 1.0 - uStrength * smoothstep(0.55, 1.02, r);
    FragColor = vec4(vec3(v), 1.0);
}
)";

// ======================= 工具 =======================

// ---- 舞台布景：同一个卡通光照下的一批基本体 ----
static const char* VS_PROP = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec4 aColor;   // rgb + 材质标记(0 素面 / 1 木地板 / 2 幕布)

uniform mat4 uViewProj;
uniform float uTime;      // 秒。布景不是石头，布要呼吸

out vec3 vN;
out vec3 vP;
out vec4 vC;

void main()
{
    vec3 p = aPos;

    // 只动布料（垂幔、侧翼、彩旗、顶帘，材质标记 2）：按高度和横向相位错开摆动，
    // 顶部固定、下摆最松，幅度压到 2 厘米级——看得出在动，但不至于像旗子被风撕
    if (aColor.w > 1.5 && aColor.w < 2.5) {
        float hang = smoothstep(4.35, 0.30, aPos.y);
        float ph   = aPos.x * 1.15 + aPos.z * 0.65;
        float sway = sin(uTime * 1.35 + ph) * 0.021
                   + sin(uTime * 2.30 + ph * 1.7) * 0.008;
        p.x += sway * hang;
        p.z += sway * 0.45 * hang;
    }

    vN = aNormal;
    vP = p;
    vC = aColor;
    gl_Position = uViewProj * vec4(p, 1.0);
}
)";

static const char* FS_PROP = R"(
#version 330 core
in vec3 vN;
in vec3 vP;
in vec4 vC;

uniform vec3  uLightDir;
uniform vec3  uCamPos;
uniform vec3  uRimColor;
uniform vec3  uShadowTint;
uniform vec3  uFogColor;
uniform float uFogNear;
uniform float uFogFar;
uniform mat4  uLightVP;
uniform sampler2D uShadowMap;
uniform float uShadowOn;
uniform vec3  uPLpos[8];
uniform vec3  uPLcol[8];
uniform int   uPLn;
uniform float uPLgain;

out vec4 FragColor;

float hash11(float n) { return fract(sin(n * 127.1) * 43758.5453); }

void main()
{
    vec3 N = normalize(vN);
    vec3 L = normalize(-uLightDir);
    vec3 V = normalize(uCamPos - vP);

    if (vC.w > 3.5) {                 // 自发光：灯箱、灯泡，跟着 uPLgain 一起亮起来
        FragColor = vec4(vC.rgb * mix(0.10, 1.0, uPLgain), 1.0);
        return;
    }

    vec3 albedo = vC.rgb;
    if (vC.w > 1.4 && vC.w < 1.9) albedo *= 0.80;   // 观众剪影压暗，只留轮廓

    // 木地板：按世界 x 分板，每块深浅不同，板缝压一条暗线
    if (vC.w > 0.5 && vC.w < 1.5) {
        float idx  = floor(vP.x / 0.34);
        float tone = 0.74 + 0.34 * hash11(idx);
        float u    = fract(vP.x / 0.34);
        float seam = smoothstep(0.02, 0.07, u) * smoothstep(0.98, 0.93, u);
        float grain = 0.93 + 0.07 * sin(vP.z * 9.0 + idx * 2.3) * sin(vP.z * 2.1);
        albedo *= tone * mix(0.58, 1.0, seam) * grain;
        // 顶灯只照舞台中间那一圈，四角往黑里掉，画面才有聚光
        float dp = length(vP.xz - vec2(0.0, 0.6));
        float pool = smoothstep(5.6, 0.9, dp);
        // 聚光池整体压到 0.86：地板是全场面积最大的亮面，峰值压在人物之下，
        // 视线才落在人身上而不是空台上。保留池形，只降高度
        albedo *= mix(0.20, 1.0, pool) * 0.72;
        albedo *= mix(0.35, 1.0, smoothstep(7.6, 4.4, vP.z));   // 幕布根部的接地暗角
    }
    // 观众席：纯剪影会糊成一条黑带，压一条冷色边缘让头和肩分得开
    if (vC.w > 1.4 && vC.w < 1.9)
        albedo += vec3(0.55, 0.72, 1.00) * pow(1.0 - max(dot(N, V), 0.0), 2.5) * 0.35;

    // 幕布：上亮下暗，竖向褶皱靠法线自己出明暗
    if (vC.w > 1.5 && vC.w < 2.5) {
        albedo *= mix(0.52, 1.0, smoothstep(0.0, 3.4, vP.y));
    }

    float hl = dot(N, L) * 0.5 + 0.5;
    float band = smoothstep(0.47, 0.50, hl);          // 布景也两阶，和角色同一个语言

    // 地面接人物投影：木地板上出现一块硬边影子，人和台面才咬合
    // 只让朝上的面（地面、台面）接收；红幕是立面，接了会糊出一团脏影子
    if (uShadowOn > 0.5 && N.y > 0.55) {
        vec3 wp = vP + N * 0.010;
        vec4 lp = uLightVP * vec4(wp, 1.0);
        vec3 pc = lp.xyz / lp.w * 0.5 + 0.5;
        float inside = (pc.x > 0.0 && pc.x < 1.0 && pc.y > 0.0 && pc.y < 1.0 && pc.z < 1.0) ? 1.0 : 0.0;
        float lit = (pc.z - 0.0016 > texture(uShadowMap, pc.xy).r) ? 0.0 : 1.0;
        band *= mix(1.0, lit, inside);
    }

    vec3 col = mix(albedo * uShadowTint, albedo, band);

    if (vC.w > 0.5 && vC.w < 1.5) {
        float dp = length(vP.xz - vec2(0.0, 1.2));
        col += vec3(0.16, 0.11, 0.05) * smoothstep(5.0, 0.6, dp);
    }

    // 台面被脚灯照亮：离灯近的地方一层暖色，舞台前沿才有"灯亮着"的实感
    {
        vec3 plum = vec3(0.0);
        for (int i = 0; i < 8; ++i) {
            if (i >= uPLn) break;
            vec3 d   = uPLpos[i] - vP;
            float d2 = dot(d, d);
            vec3 l   = d * inversesqrt(max(d2, 1e-4));
            plum += uPLcol[i] * max(dot(N, l), 0.0) / (1.0 + 0.08 * d2);
        }
        float pm = length(plum);
        float upq = smoothstep(0.14, 0.20, pm) * 0.55 + smoothstep(0.50, 0.62, pm) * 0.45;
        // 只有台面接脚灯；幕布是立面，接了会整片发橙，舞台就没有夜的感觉了
        // 台面：乘 band，被角色挡住的地面不该被补光照亮，否则影子发灰；
        // 观众席：不乘 band，否则只有被平行光照到的那半张脸会亮，看着像反了
        // 观众只吃"打在脸上"的那部分：脚灯在台口地面，照不到头顶，头皮该是黑的
        float gate = ((vC.w > 0.4 && vC.w < 1.5) ? band : 0.0)
                   + ((vC.w > 1.5 && vC.w < 1.9) ? (1.0 - smoothstep(0.15, 0.75, N.y)) * 0.28 : 0.0);
        col += plum / max(pm, 1e-4) * upq * 0.38 * gate * uPLgain;
    }

    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    col = mix(col, uRimColor, smoothstep(0.62, 0.72, fres) * 0.35);

    // 远处的布景化到夜色里，别让人看出几何体的边
    float d = length(uCamPos - vP);
    col = mix(col, uFogColor, smoothstep(uFogNear, uFogFar, d));

    // 和角色用同一道分级，前景和布景才是同一张画里的东西
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(lum), col, 1.05);
    col = (col - 0.68) * 1.04 + 0.68;
    col += vec3(-0.010, -0.004, 0.022) * (1.0 - smoothstep(0.0, 0.55, lum));

    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
)";

static GLuint compile(GLenum type, const char* src)
{
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(s, 4096, nullptr, log);
        std::fprintf(stderr, "[shader] %s\n", log);
    }
    return s;
}

static GLuint program(const char* vs, const char* fs)
{
    GLuint p = glCreateProgram();
    glAttachShader(p, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(p, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetProgramInfoLog(p, 4096, nullptr, log);
        std::fprintf(stderr, "[link] %s\n", log);
    }
    return p;
}

// accessor 的一个"视图"：起始地址 + 元素步长(byte) + 分量数
struct AccView
{
    const unsigned char* base = nullptr;
    size_t stride = 0;   // 一个元素的字节数（含 0 步长时按紧密排列补上）
    int    comps  = 0;
    int    ctype  = 0;
};

static int compCount(int t)
{
    switch (t) {
        case TINYGLTF_TYPE_SCALAR: return 1;
        case TINYGLTF_TYPE_VEC2:   return 2;
        case TINYGLTF_TYPE_VEC3:   return 3;
        case TINYGLTF_TYPE_VEC4:   return 4;
        case TINYGLTF_TYPE_MAT4:   return 16;
        default:                   return 0;
    }
}

static int compSize(int ct)
{
    switch (ct) {
        case TINYGLTF_COMPONENT_TYPE_BYTE:           return 1;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:  return 1;
        case TINYGLTF_COMPONENT_TYPE_SHORT:          return 2;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: return 2;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:   return 4;
        case TINYGLTF_COMPONENT_TYPE_FLOAT:          return 4;
        default:                                     return 0;
    }
}

// 取 accessor；sparse 这种就不做了，直接报错，免得读出一堆垃圾还以为是自己算错了
static bool accView(const tinygltf::Model& m, int idx, AccView& v)
{
    if (idx < 0 || idx >= int(m.accessors.size())) return false;
    const auto& a = m.accessors[idx];
    if (a.bufferView < 0) return false;                       // 没有 bufferView 就是全 0，按不支持处理
    if (a.sparse.isSparse) {
        std::fprintf(stderr, "[warn] accessor %d 是 sparse，未支持\n", idx);
        return false;
    }
    const auto& bv  = m.bufferViews[a.bufferView];
    const auto& buf = m.buffers[bv.buffer];
    v.base  = buf.data.data() + bv.byteOffset + a.byteOffset;
    v.comps = compCount(a.type);
    v.ctype = a.componentType;
    // 关键：byteStride 缺省时必须按"分量数 * 分量大小"补齐，
    // 不能想当然塞个固定值，VEC3 的动画数据就是这么被读歪的。
    v.stride = bv.byteStride ? size_t(bv.byteStride)
                             : size_t(v.comps) * size_t(compSize(a.componentType));
    return v.comps > 0 && v.stride > 0;
}

static float accFloat(const AccView& v, int i, int c)
{
    const unsigned char* p = v.base + size_t(i) * v.stride;
    switch (v.ctype) {
        case TINYGLTF_COMPONENT_TYPE_FLOAT: {
            float f; std::memcpy(&f, p + c * 4, 4); return f;
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
            unsigned short u; std::memcpy(&u, p + c * 2, 2); return float(u);
        }
        default: return 0.0f;
    }
}

static int accUInt(const AccView& v, int i, int c)
{
    const unsigned char* p = v.base + size_t(i) * v.stride;
    switch (v.ctype) {
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
            unsigned char u; std::memcpy(&u, p + c, 1); return int(u);
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
            unsigned short u; std::memcpy(&u, p + c * 2, 2); return int(u);
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
            unsigned int u; std::memcpy(&u, p + c * 4, 4); return int(u);
        }
        default: return 0;
    }
}

// ======================= 骨骼 / 动画 =======================

struct NodeTRS
{
    glm::vec3 T{0.f};
    glm::quat R{1.f, 0.f, 0.f, 0.f};
    glm::vec3 S{1.f};

    glm::mat4 local() const
    {
        return glm::translate(glm::mat4(1.f), T)
             * glm::mat4_cast(R)
             * glm::scale(glm::mat4(1.f), S);
    }
};

struct AnimChannel
{
    int  node = -1;
    int  path = 0;                   // 0=T 1=R 2=S
    std::vector<float>     time;
    std::vector<glm::vec4> value;    // 平移/缩放塞 xyz，旋转存四元数(xyzw)
};

struct SkinData
{
    std::vector<int>       jointNode;   // 关节下标 -> 节点下标
    std::vector<glm::mat4> ibm;
    std::vector<glm::mat4> mats;        // 本帧结果
};

struct Scene
{
    std::vector<NodeTRS>     rest;
    std::vector<int>         parent;
    std::vector<int>         topo;      // 拓扑序，父一定在子前面
    std::vector<AnimChannel> channels;
    std::vector<SkinData>    skins;
    std::vector<std::string> nodeName;   // 重定向按名字对骨，得留一份
    float duration = 1.0f;
};

// 四元数 -> vec4，省一份结构
static glm::vec4 quatToVec4(const glm::quat& q) { return glm::vec4(q.x, q.y, q.z, q.w); }

static glm::vec4 sampleChannel(const AnimChannel& c, float t)
{
    if (c.time.empty()) return glm::vec4(0);
    if (t <= c.time.front()) return c.value.front();
    if (t >= c.time.back())  return c.value.back();

    // 通道一般就几十个关键帧，线性扫，不值得上二分
    for (size_t i = 0; i + 1 < c.time.size(); ++i) {
        if (t < c.time[i + 1]) {
            float dt = c.time[i + 1] - c.time[i];
            float k  = dt > 1e-6f ? (t - c.time[i]) / dt : 0.0f;
            if (c.path == 1) {
                glm::quat a(c.value[i].w,     c.value[i].x,     c.value[i].y,     c.value[i].z);
                glm::quat b(c.value[i + 1].w, c.value[i + 1].x, c.value[i + 1].y, c.value[i + 1].z);
                return quatToVec4(glm::slerp(a, b, k));
            }
            return glm::mix(c.value[i], c.value[i + 1], k);
        }
    }
    return c.value.back();
}

// 递归求全局变换；glTF 不保证父节点下标小于子节点，不能顺着数组下标签算
static glm::mat4 nodeGlobal(const Scene& sc, const std::vector<NodeTRS>& trs,
                            int i, std::vector<glm::mat4>& memo, std::vector<char>& done)
{
    if (done[i]) return memo[i];
    glm::mat4 local = trs[i].local();
    int p = sc.parent[i];
    memo[i] = (p >= 0) ? nodeGlobal(sc, trs, p, memo, done) * local : local;
    done[i] = 1;
    return memo[i];
}


// ================= 程序化舞蹈层 =================
// Mixamo 那套舞段搬到这套骨架上对不上（绑定姿态和坐标系都不同），
// 与其硬做重定向，不如直接把动作叠在 Idle 上：按节拍改几根骨的局部旋转，
// 这套骨架的局部轴是 X 前后摆、Z 左右摆，够拼出一段摇摆舞
static float gDanceBPM = 0.0f;   // 0 = 关闭

static void applyDance(Scene& sc, std::vector<NodeTRS>& trs, float t)
{
    if (gDanceBPM <= 0.0f) return;
    const float beat = 6.2831853f * (gDanceBPM / 60.0f) * t;

    auto bone = [&](const char* name) {
        for (int i = 0; i < int(sc.nodeName.size()); ++i)
            if (sc.nodeName[i] == name) return i;
        return -1;
    };

    // 直接改局部旋转看不出效果——每根骨的局部轴朝向都不一样。
    // 把"绕世界轴转多少度"换算到父空间：父空间里转 = R' * R，其中 R' = P⁻¹·Rw·P
    std::vector<glm::mat3> parRot(sc.rest.size(), glm::mat3(1.f));
    {
        std::vector<glm::mat4> memo(sc.rest.size(), glm::mat4(1.f));
        std::vector<char> done(sc.rest.size(), 0);
        for (int i = 0; i < int(sc.rest.size()); ++i) {
            int p = sc.parent[i];
            if (p >= 0) {
                glm::mat4 g = nodeGlobal(sc, sc.rest, p, memo, done);
                for (int c = 0; c < 3; ++c) g[c] = glm::vec4(glm::normalize(glm::vec3(g[c])), 0.f);
                parRot[i] = glm::mat3(g);
            }
        }
    }
    auto rot = [&](int i, glm::vec3 axis, float ang) {
        if (i < 0 || std::fabs(ang) < 1e-5f) return;
        glm::mat3 P = parRot[i];
        glm::mat3 Rw(glm::mat4(glm::rotate(glm::mat4(1.f), ang, axis)));
        glm::quat dq(glm::transpose(P) * Rw * P);
        trs[i].R = glm::normalize(dq * trs[i].R);
    };

    const int hips = bone("hips"), spine = bone("spine"), chest = bone("chest"), head = bone("head");
    const int ua[2] = { bone("upperarm.l"), bone("upperarm.r") };
    const int la[2] = { bone("lowerarm.l"), bone("lowerarm.r") };
    const int ul[2] = { bone("upperleg.l"), bone("upperleg.r") };
    const int ll[2] = { bone("lowerleg.l"), bone("lowerleg.r") };

    const glm::vec3 X(1,0,0), Y(0,1,0), Z(0,0,1);

    // 胯：左右摆 + 上下颠，颠的相位是摆动的一半
    rot(hips, Y, 0.24f * std::sin(beat));
    rot(hips, Z, 0.18f * std::sin(beat));
    if (hips >= 0) trs[hips].T.y += 0.12f * std::fabs(std::sin(beat));

    rot(spine, Z, -0.16f * std::sin(beat));
    rot(chest, Y, 0.10f * std::sin(beat + 0.6f));
    rot(head,  Z, 0.10f * std::sin(beat + 1.1f));

    // 抬手/抬腿别猜局部轴：骨骼在世界空间里指向哪，就绕"指向 × 上方向"这根轴转，
    // 正角度一定是往上抬。左右两侧的叉乘符号自然相反，一套代码管两边
    // 骨骼的局部轴朝向不统一，靠"这根骨到末端的方向"算抬升轴最稳
    std::vector<glm::vec3> restPos(sc.rest.size(), glm::vec3(0.f));
    {
        std::vector<glm::mat4> memo(sc.rest.size(), glm::mat4(1.f));
        std::vector<char> done(sc.rest.size(), 0);
        for (int i = 0; i < int(sc.rest.size()); ++i)
            restPos[i] = glm::vec3(nodeGlobal(sc, sc.rest, i, memo, done)[3]);
    }
    auto lift = [&](int i, int tip, float ang) {
        if (i < 0 || tip < 0 || std::fabs(ang) < 1e-5f) return;
        glm::vec3 d = restPos[tip] - restPos[i];
        if (glm::length(d) < 1e-4f) return;
        glm::vec3 ax = glm::cross(glm::normalize(d), glm::vec3(0,1,0));
        if (glm::length(ax) < 1e-4f) ax = glm::vec3(1,0,0);
        rot(i, glm::normalize(ax), ang);
    };
    const int hand[2] = { bone("hand.l"), bone("hand.r") };
    const int foot[2] = { bone("foot.l"), bone("foot.r") };

    for (int k = 0; k < 2; ++k) {
        float ph = beat + k * 3.14159265f;
        // 大头小人的手臂短，角度就要给大：一只举到头顶，另一只压到腰，来回换
        lift(ua[k], hand[k], 1.85f + 0.90f * std::sin(ph));
        lift(la[k], hand[k], 0.70f * std::max(0.0f, std::sin(ph + 0.9f)));
    }
    for (int k = 0; k < 2; ++k) {
        float ph = beat + k * 3.14159265f;
        lift(ul[k], foot[k], -0.20f * std::max(0.0f, std::sin(ph)));   // 腿只抬一点点，多了像蹲
        lift(ll[k], foot[k], -0.28f * std::max(0.0f, std::sin(ph)));
    }
}

// 本帧所有蒙皮的关节矩阵
static void finishSkins(Scene& sc, std::vector<NodeTRS>& trs, std::vector<glm::mat4>& nodeGlobals);

static void computeSkins(Scene& sc, float t, std::vector<glm::mat4>& nodeGlobals)
{
    std::vector<NodeTRS> trs = sc.rest;

    for (const auto& c : sc.channels) {
        if (c.node < 0 || c.node >= int(trs.size())) continue;
        glm::vec4 v = sampleChannel(c, t);
        if (c.path == 0)      trs[c.node].T = glm::vec3(v);
        else if (c.path == 1) trs[c.node].R = glm::quat(v.w, v.x, v.y, v.z);
        else                  trs[c.node].S = glm::vec3(v);
    }

    applyDance(sc, trs, t);
    finishSkins(sc, trs, nodeGlobals);
}

// 同上，但算完动作后往某根骨（通常是 head）的局部姿态上再叠一个旋转。
// 转头必须作用在局部 R 上再重算整棵子树，直接改节点的世界矩阵会把脖子拉断。
static void computeSkinsTurn(Scene& sc, float t, std::vector<glm::mat4>& nodeGlobals,
                             int bone, glm::quat addRot)
{
    if (bone < 0 || addRot == glm::quat(1, 0, 0, 0)) { computeSkins(sc, t, nodeGlobals); return; }

    std::vector<NodeTRS> trs = sc.rest;
    for (const auto& c : sc.channels) {
        if (c.node < 0 || c.node >= int(trs.size())) continue;
        glm::vec4 v = sampleChannel(c, t);
        if (c.path == 0)      trs[c.node].T = glm::vec3(v);
        else if (c.path == 1) trs[c.node].R = glm::quat(v.w, v.x, v.y, v.z);
        else                  trs[c.node].S = glm::vec3(v);
    }
    applyDance(sc, trs, t);
    if (bone < int(trs.size())) trs[bone].R = trs[bone].R * addRot;
    finishSkins(sc, trs, nodeGlobals);
}

static void finishSkins(Scene& sc, std::vector<NodeTRS>& trs, std::vector<glm::mat4>& nodeGlobals)
{
    nodeGlobals.assign(trs.size(), glm::mat4(1.f));
    std::vector<glm::mat4> memo(trs.size(), glm::mat4(1.f));
    std::vector<char>      done(trs.size(), 0);
    for (int i = 0; i < int(trs.size()); ++i)
        nodeGlobals[i] = nodeGlobal(sc, trs, i, memo, done);

    for (auto& sk : sc.skins) {
        sk.mats.resize(sk.jointNode.size());
        for (size_t j = 0; j < sk.jointNode.size(); ++j) {
            // 世界空间蒙皮矩阵；uModel 那边传单位阵，最后再乘到网格节点上
            sk.mats[j] = nodeGlobals[sk.jointNode[j]] * sk.ibm[j];
        }
    }
}

// ======================= 网格 =======================

struct GPUMesh
{
    GLuint vao = 0, ebo = 0;
    int    indexCount = 0;
};


// 额外想藏掉的节点名片段，--hideitem 往里加（比如书）
static std::vector<std::string> gHideSubstr;

// 兵器/盾牌这类挂件按节点名筛掉，头盔披风不在此列
static bool isWeaponNode(const std::string& n)
{
    std::string s;
    s.reserve(n.size());
    for (char c : n) s += char(std::tolower((unsigned char)c));
    static const char* kw[] = {"sword","shield","axe","bow","spear","dagger","staff","knife","arrow","wand"};
    for (const char* k : kw) if (s.find(k) != std::string::npos) return true;
    for (const auto& k : gHideSubstr) if (s.find(k) != std::string::npos) return true;
    return false;
}

struct DrawItem
{
    GPUMesh gpu;
    int     material = -1;
    int     skin     = -1;      // -1 表示静态网格
    int     node     = -1;      // 挂在哪个节点上，用来取该帧全局变换
    std::string name;           // 网格节点名，用来按类别隐藏道具
    glm::vec3 aabbMin{0.f}, aabbMax{0.f};

    // 蒙皮网格留一份 CPU 顶点。取景必须按"蒙皮之后"的位置来算，
    // 光用网格局部包围盒会差一个坐标系（Michelle 就是这么被框成 2 厘米的）
    std::vector<float> px, pw;
    std::vector<int>   pj;
};

// ======================= 纹理 =======================

static GLuint makeTexture(const tinygltf::Model& m, int imageIndex)
{
    if (imageIndex < 0 || imageIndex >= int(m.images.size())) return 0;
    const auto& img = m.images[imageIndex];
    if (img.image.empty()) return 0;

    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);

    GLenum fmt = (img.component == 4) ? GL_RGBA : GL_RGB;
    // glTF 纹理原点在左上，GL 默认左下，不翻转采样坐标就对不上，所以按行翻转上传
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, fmt, img.width, img.height, 0, fmt, GL_UNSIGNED_BYTE, img.image.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    return tex;
}

// ======================= 参数 =======================

// 材质只留渲染要用的两样：固有色和贴图
struct MatInfo
{
    glm::vec4 base{0.78f, 0.78f, 0.78f, 1.f};
    GLuint    tex = 0;
};

struct Options
{
    std::string model;
    std::string outDir = "frames";
    int   width  = 1080;
    int   height = 1080;
    int   fps    = 24;
    float dur    = 4.0f;
    float start  = 0.0f;   // 从动画的第几秒开始跳
    std::vector<std::string> actors;   // 额外演员：file:key=val,...
    float yawD   = 22.9f;  // 机位水平角（度），默认 3/4 侧
    float elevD  = 6.6f;   // 机位仰角（度）
    float follow = 0.0f;   // 镜头跟随目标骨的比例，0 = 死机位
    std::string followBone = "hips"; // 跟随哪根骨：hips/spine/head
    float zoom   = 1.0f;   // 机位距离倍率，有布景时要拉开才看得见台
    float aimy   = -999.f; // 视线落点高度，缺省用人物包围盒中心
    float aimx   = -9999.f;// 视线落点 x/z，缺省用人物位置；拍观众席时要把镜头甩过去
    float aimz   = -9999.f;
    float zoomEnd = -1.0f; // 终点机位倍率，给了就在镜头里匀推
    float hold    = -1.0f; // 定格在动画第几秒，用来看"人还站着"的开场
    float rotY    = 0.0f;  // 整体绕 Y 转，让舞者一开始面向观众席
    int   bands  = 2;      // 色阶数
    int   shadow = 1;      // 硬投影开关
    int   bench  = 0;      // 性能模式：不写 PNG，只统计每帧耗时
    int   skinOn = 1;      // 蒙皮开关，0 = 跳过骨骼加权（只用于测 VS 开销）
    float crease = 0.8f;   // 结构线强度
    float bounce = 0.9f;   // 反弹光强度
    glm::vec3 mainPos{0.f, 0.f, 0.f};
    bool  hideItems = false;           // 不画挂在手上的兵器盾牌
    bool  hideWeapons = false;         // 只藏兵器盾牌，头盔披风留着
    bool  cup      = false;            // 主角手上挂杯子
    float cupScale = 1.00f;            // 杯子大小微调
    glm::vec3 cupOff{0.0f, -0.16f, 0.0f}; // 杯子相对挂点的偏移（挂点局部坐标）
    glm::vec3 cupRot{0.0f, 0.0f, 0.0f};   // 杯子姿态修正（度）
    std::string cupBone = "handslot.r";
    float modelYaw = 180.0f;           // 主角朝向：180 是面向机位   // 主角位置（坐椅子时要抬到座面高度）
    std::string setName = "tavern";  // 布景：tavern（酒馆）/ stage（旧舞台）
    float expose = 1.0f;   // 最终曝光
    float rimK   = 0.55f;  // 轮廓光强度
    glm::vec3 shadowTint{0.62f, 0.66f, 0.90f};   // 暗面色相（必须 <=1，乘出来才不会翻白）
    glm::vec3 shadowLift{0.020f, 0.020f, 0.045f};
    float distOver = -1.0f;
    int   kfSet    = 1;  // 直接给定机位距离（米），优先于 zoom
    float plT0   = -1.0f;  // 舞台灯渐亮：起止（秒），缺省常亮
    float plT1   = -1.0f;
    float holdT   = -1.0f; // 开场先定格在动作的第几秒，到 holdUntil 那一秒才开始走
    float holdUntil = 0.0f;
    float blendT0 = -1.0f; // 从站立过渡到起舞：起止（秒）
    float blendT1 = -1.0f;
    float rotDeg = 0.0f;   // 重定向时的骨骼朝向修正（绕 X 轴度）
    // 下面这些是"让动作看起来像有事发生"那批开关
    bool  once    = false; // 动作只走一遍，走完停在最后一帧，不再 fmod 循环
    float freeze  = -1.0f; // 主角定格在动作的第几秒
    glm::vec3 lookAt{0.f}; bool lookOn = false; // 所有人把头转向这个点
    float lookK   = 1.0f;  // 转头强度
    float lookMax = 32.0f; // 单次最多转多少度
    float lookFlip = 1.0f; // 骨骼朝向猜错时用 -1 翻过来
    std::string retarget;  // 从哪个 glb 借动作
    int  retargetAnim = 0;
    int   anim   = 0;
    std::string animName;
    float linePx = 1.6f;
    std::string cam = "static";      // static / pushin / pullout / orbit / crane / drift
    float scale  = 1.0f;
    bool  flipTexV = false;
};

static void mkdirp(const char* p)
{
#ifdef _WIN32
    _mkdir(p);
#else
    mkdir(p, 0755);
#endif
}

// 两套姿势按权重混合：直接 lerp 矩阵会把旋转插成缩放，必须拆成四元数走 slerp
static glm::mat4 blendMat(const glm::mat4& a, const glm::mat4& b, float w)
{
    // 先把缩放拆出去：带缩放的 3x3 直接 quat_cast 出来的是垃圾四元数，
    // 混完再乘回去，不然中间几帧的关节会飞出去（Mixamo 的关节球最明显）
    glm::vec3 sa(glm::length(glm::vec3(a[0])), glm::length(glm::vec3(a[1])), glm::length(glm::vec3(a[2])));
    glm::vec3 sb(glm::length(glm::vec3(b[0])), glm::length(glm::vec3(b[1])), glm::length(glm::vec3(b[2])));
    glm::mat3 ra(glm::vec3(a[0]) / sa.x, glm::vec3(a[1]) / sa.y, glm::vec3(a[2]) / sa.z);
    glm::mat3 rb(glm::vec3(b[0]) / sb.x, glm::vec3(b[1]) / sb.y, glm::vec3(b[2]) / sb.z);
    glm::mat4 R = glm::mat4_cast(glm::slerp(glm::quat_cast(ra), glm::quat_cast(rb), w));
    glm::vec3 sc = glm::mix(sa, sb, w);
    R[0] *= sc.x; R[1] *= sc.y; R[2] *= sc.z;
    return glm::translate(glm::mat4(1.0f), glm::mix(glm::vec3(a[3]), glm::vec3(b[3]), w)) * R;
}

// ---------------- 动作重定向：把 A 的动画套到 B 的骨架上 ----------------
// 所有 Mixamo 导出的角色骨头都叫 mixamorig:Xxx，按名字对上就能互换动作
struct SrcPose
{
    std::vector<std::string> names;
    std::vector<NodeTRS>     rest;
    struct Ch { int node; int path; std::vector<float> times; std::vector<glm::vec4> vals; };
    std::vector<Ch> chans;
    float duration = 1.f;
};


// Mixamo 那套骨头名字（mixamorig:LeftArm）和 KayKit 的（upperarm.l）对不上，
// 这里做一张最小映射表：只保留能动起来的那十几根，其余（手指、IK、道具）丢掉
static std::string retargetAlias(std::string n)
{
    auto cut = n.find(':');
    if (cut != std::string::npos) n = n.substr(cut + 1);
    std::string k;
    for (char c : n) if (c != ' ' && c != '_') k += char(std::tolower((unsigned char)c));

    struct M { const char* src; const char* dst; };
    static const M tab[] = {
        {"hips","hips"}, {"spine","spine"}, {"spine1","chest"}, {"head","head"},
        {"leftarm","upperarm.l"}, {"leftforearm","lowerarm.l"}, {"lefthand","hand.l"},
        {"rightarm","upperarm.r"}, {"rightforearm","lowerarm.r"}, {"righthand","hand.r"},
        {"leftupleg","upperleg.l"}, {"leftleg","lowerleg.l"}, {"leftfoot","foot.l"}, {"lefttoebase","toes.l"},
        {"rightupleg","upperleg.r"}, {"rightleg","lowerleg.r"}, {"rightfoot","foot.r"}, {"righttoebase","toes.r"},
    };
    for (const auto& m : tab) if (k == m.src) return m.dst;
    return std::string();
}

static bool loadPoseGltf(const char* path, int animIndex, SrcPose& out)
{
    tinygltf::TinyGLTF loader;
    tinygltf::Model m;
    std::string err, warn;
    bool ok = (strstr(path, ".gltf") && !strstr(path, ".glb"))
            ? loader.LoadASCIIFromFile(&m, &err, &warn, path)
            : loader.LoadBinaryFromFile(&m, &err, &warn, path);
    if (!ok || m.animations.empty()) { std::printf("重定向源打不开: %s\n", path); return false; }
    if (animIndex < 0 || animIndex >= int(m.animations.size())) animIndex = 0;

    out.names.resize(m.nodes.size());
    out.rest.resize(m.nodes.size());
    for (size_t i = 0; i < m.nodes.size(); ++i) {
        const auto& n = m.nodes[i];
        out.names[i] = n.name;
        glm::vec3 T(0.f); glm::quat R(1, 0, 0, 0); glm::vec3 S(1.f);
        if (n.matrix.size() == 16) {
            glm::mat4 M = glm::make_mat4(n.matrix.data());
            T = glm::vec3(M[3]);
            S = glm::vec3(glm::length(glm::vec3(M[0])), glm::length(glm::vec3(M[1])), glm::length(glm::vec3(M[2])));
            glm::mat3 rot(glm::normalize(glm::vec3(M[0])), glm::normalize(glm::vec3(M[1])), glm::normalize(glm::vec3(M[2])));
            R = glm::quat_cast(rot);
        } else {
            if (n.translation.size() == 3) T = glm::vec3(glm::make_vec3(n.translation.data()));
            if (n.rotation.size() == 4)    R = glm::quat(float(n.rotation[3]), float(n.rotation[0]), float(n.rotation[1]), float(n.rotation[2]));
            if (n.scale.size() == 3)       S = glm::vec3(glm::make_vec3(n.scale.data()));
        }
        out.rest[i] = NodeTRS{T, R, S};
    }

    const auto& anim = m.animations[animIndex];
    for (const auto& ch : anim.channels) {
        int node = ch.target_node, path = (ch.target_path == "translation") ? 0
                 : (ch.target_path == "rotation") ? 1
                 : (ch.target_path == "scale") ? 2 : -1;
        if (path < 0 || node < 0 || ch.sampler < 0) continue;
        const auto& sm = anim.samplers[ch.sampler];
        AccView tv, vv;
        if (!accView(m, sm.input, tv) || !accView(m, sm.output, vv)) continue;

        SrcPose::Ch c; c.node = node; c.path = path;
        int n = int(m.accessors[sm.input].count);
        c.times.resize(n);
        c.vals.resize(n);
        for (int i = 0; i < n; ++i) {
            c.times[i] = accFloat(tv, i, 0);
            if (path == 1) c.vals[i] = glm::vec4(accFloat(vv, i, 0), accFloat(vv, i, 1), accFloat(vv, i, 2), accFloat(vv, i, 3));
            else           c.vals[i] = glm::vec4(accFloat(vv, i, 0), accFloat(vv, i, 1), accFloat(vv, i, 2), 0.f);
        }
        out.duration = std::max(out.duration, c.times.empty() ? 0.f : c.times.back());
        out.chans.push_back(std::move(c));
    }
    std::printf("重定向源: %d 节点, %d 通道, %.2fs\n", int(out.names.size()), int(out.chans.size()), out.duration);
    return true;
}

static glm::vec4 samplePose(const SrcPose::Ch& c, float t)
{
    const int n = int(c.times.size());
    if (n == 0) return glm::vec4(0.f);
    if (n == 1 || t <= c.times[0]) return c.vals[0];
    if (t >= c.times[n - 1])       return c.vals[n - 1];
    int i = 0;
    while (i + 1 < n && c.times[i + 1] < t) ++i;
    float dt = c.times[i + 1] - c.times[i];
    float a  = (dt > 1e-6f) ? (t - c.times[i]) / dt : 0.f;
    if (c.path == 1) {                                  // 四元数走最短弧
        glm::quat q0(c.vals[i].w, c.vals[i].x, c.vals[i].y, c.vals[i].z);
        glm::quat q1(c.vals[i + 1].w, c.vals[i + 1].x, c.vals[i + 1].y, c.vals[i + 1].z);
        glm::quat q = glm::slerp(q0, q1, a);
        return glm::vec4(q.x, q.y, q.z, q.w);
    }
    return glm::mix(c.vals[i], c.vals[i + 1], a);
}

static void computeSkinsRetarget(Scene& sc, const SrcPose& src, const std::vector<int>& map,
                                 float kT, float t, std::vector<glm::mat4>& nodeGlobals,
                                 int hipsNode = -1, float rotDeg = 0.f)
{
    std::vector<NodeTRS> trs = sc.rest;
    for (const auto& c : src.chans) {
        if (c.node < 0 || c.node >= int(map.size())) continue;
        int d = map[c.node];
        if (d < 0) continue;
        glm::vec4 v = samplePose(c, t);
        if (c.path == 0) {
            // 位移通道只认髋骨（根运动）。每根骨都搬位移会把目标骨架的骨长再叠一遍，人就塌了。
            // 参考点取源动画第 0 帧，避免源文件的静止姿势和动画首帧不一致时整体平移。
            if (d != hipsNode) continue;
            glm::vec4 v0 = samplePose(c, 0.f);
            trs[d].T = sc.rest[d].T + (glm::vec3(v) - glm::vec3(v0)) * kT;
        }
        else if (c.path == 1) {
            // 两套骨架的静止姿势不一样（一个 Z-up 一个 Y-up），所以只搬"相对静止姿势的旋转增量"，
            // 再乘回目标自己的静止旋转，姿势才不会整体翻过去
            glm::quat qSrc(v.w, v.x, v.y, v.z);
            glm::quat delta = glm::inverse(src.rest[c.node].R) * qSrc;
            trs[d].R = sc.rest[d].R * delta;
        }
    }
    // 源骨架若是 Z-up 导出，整套动作会躺倒，在髋关节上补一个绕 X 的修正
    if (hipsNode >= 0 && hipsNode < int(trs.size()) && std::abs(rotDeg) > 0.01f)
        trs[hipsNode].R = glm::quat(glm::radians(glm::vec3(rotDeg, 0, 0))) * trs[hipsNode].R;
    finishSkins(sc, trs, nodeGlobals);
}

// ---------------- 布景几何：全部是手搓基本体，一个 VBO 一次画完 ----------------
struct PropVert
{
    glm::vec3 p;
    glm::vec3 n;
    glm::vec4 c;      // rgb + 材质标记（0 素面 / 1 木地板 / 2 幕布）
};

static std::vector<PropVert> props;

// 顶点顺序按给定的法线纠正，省得每个面单独推敲朝向
static void pushQuad(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d,
                     glm::vec3 n, glm::vec4 col)
{
    glm::vec3 g = glm::cross(b - a, d - a);
    if (glm::dot(g, n) < 0.f) { std::swap(b, d); }
    n = glm::normalize(n);
    PropVert v[4] = { {a,n,col}, {b,n,col}, {c,n,col}, {d,n,col} };
    props.push_back(v[0]); props.push_back(v[1]); props.push_back(v[2]);
    props.push_back(v[0]); props.push_back(v[2]); props.push_back(v[3]);
}

// 单面三角片：彩旗、三角挂帘用，法线朝向按给定方向纠正
static void pushTri(glm::vec3 a, glm::vec3 b, glm::vec3 c,
                    glm::vec3 n, glm::vec4 col)
{
    glm::vec3 g = glm::cross(b - a, c - a);
    if (glm::dot(g, n) < 0.f) std::swap(b, c);
    n = glm::normalize(n);
    PropVert v[3] = { {a,n,col}, {b,n,col}, {c,n,col} };
    props.push_back(v[0]); props.push_back(v[1]); props.push_back(v[2]);
}

static void pushBox(glm::vec3 lo, glm::vec3 hi, glm::vec4 col)
{
    glm::vec3 p000(lo.x,lo.y,lo.z), p100(hi.x,lo.y,lo.z), p010(lo.x,hi.y,lo.z), p110(hi.x,hi.y,lo.z);
    glm::vec3 p001(lo.x,lo.y,hi.z), p101(hi.x,lo.y,hi.z), p011(lo.x,hi.y,hi.z), p111(hi.x,hi.y,hi.z);
    glm::vec3 X(1,0,0), Y(0,1,0), Z(0,0,1), NX(-1,0,0), NY(0,-1,0), NZ(0,0,-1);
    pushQuad(p001, p101, p111, p011,  Z, col);   // 朝 +z
    pushQuad(p100, p000, p010, p110, NZ, col);  // 朝 -z
    pushQuad(p101, p100, p110, p111,  X, col);   // 朝 +x
    pushQuad(p000, p001, p011, p010, NX, col);   // 朝 -x
    pushQuad(p011, p111, p110, p010,  Y, col);   // 朝 +y
    pushQuad(p000, p100, p101, p001, NY, col);   // 朝 -y
}

// 幕布：一串竖直褶皱。轴向参数化，法线用相邻点的差分推
static void pushCloth(bool alongX, float fixed, float a0, float a1,
                      float y0, float y1, float amp, float colR, float colG, float colB)
{
    const int NA = 110, NY = 18;
    glm::vec4 col(colR, colG, colB, 2.0f);
    auto wave = [&](float u) { return amp * (std::sin(u * 2.9f) * 0.7f + std::sin(u * 7.1f + 1.3f) * 0.3f); };
    auto at   = [&](float u, float y) {
        float w = wave(u);
        return alongX ? glm::vec3(u, y, fixed + w) : glm::vec3(fixed + w, y, u);
    };
    for (int i = 0; i < NA; ++i) {
        for (int j = 0; j < NY; ++j) {
            float u0 = a0 + (a1 - a0) * float(i) / NA;
            float u1 = a0 + (a1 - a0) * float(i + 1) / NA;
            float v0 = y0 + (y1 - y0) * float(j) / NY;
            float v1 = y0 + (y1 - y0) * float(j + 1) / NY;
            float du = (a1 - a0) / NA * 0.01f;
            glm::vec3 pa = at(u0, v0), pb = at(u1, v0), pc = at(u1, v1), pd = at(u0, v1);
            glm::vec3 tu = glm::normalize(at(u0 + du, v0) - at(u0 - du, v0));
            glm::vec3 tv(0, 1, 0);
            glm::vec3 n = glm::normalize(glm::cross(tu, tv));   // 朝观众一侧
            if (alongX) { if (n.z > 0) n = -n; } else { if ((fixed > 0 ? n.x : -n.x) > 0) n = -n; }
            pushQuad(pa, pb, pc, pd, n, col);
        }
    }
}

// 圆柱/圆台，给灯杆和灯罩用
static void pushEllipsoid(glm::vec3 c, glm::vec3 rad, glm::vec4 col, int seg, int rings)
{
    for (int j = 0; j < rings; ++j) {
        float v0 = 3.14159f * j / rings, v1 = 3.14159f * (j + 1) / rings;
        for (int i = 0; i < seg; ++i) {
            float u0 = 6.2831853f * i / seg, u1 = 6.2831853f * (i + 1) / seg;
            auto P = [&](float u, float v) {
                return c + rad * glm::vec3(std::sin(v) * std::cos(u), std::cos(v), std::sin(v) * std::sin(u));
            };
            glm::vec3 p0 = P(u0, v0), p1 = P(u1, v0), p2 = P(u1, v1), p3 = P(u0, v1);
            auto N = [&](glm::vec3 q) { return glm::normalize((q - c) / (rad * rad)); };
            glm::vec3 n0 = N(p0), n1 = N(p1), n2 = N(p2), n3 = N(p3);
            props.push_back({p0, n0, col}); props.push_back({p1, n1, col}); props.push_back({p2, n2, col});
            props.push_back({p0, n0, col}); props.push_back({p2, n2, col}); props.push_back({p3, n3, col});
        }
    }
}

static void pushSphere(glm::vec3 c, float r, glm::vec4 col, int seg, int rings)
{
    for (int j = 0; j < rings; ++j) {
        float v0 = 3.14159f * j / rings, v1 = 3.14159f * (j + 1) / rings;
        for (int i = 0; i < seg; ++i) {
            float u0 = 6.2831853f * i / seg, u1 = 6.2831853f * (i + 1) / seg;
            auto P = [&](float u, float v) {
                return c + r * glm::vec3(std::sin(v) * std::cos(u), std::cos(v), std::sin(v) * std::sin(u));
            };
            glm::vec3 p0 = P(u0, v0), p1 = P(u1, v0), p2 = P(u1, v1), p3 = P(u0, v1);
            glm::vec3 n0 = glm::normalize(p0 - c);
            glm::vec3 n1 = glm::normalize(p1 - c);
            glm::vec3 n2 = glm::normalize(p2 - c);
            glm::vec3 n3 = glm::normalize(p3 - c);
            props.push_back({p0, n0, col}); props.push_back({p1, n1, col}); props.push_back({p2, n2, col});
            props.push_back({p0, n0, col}); props.push_back({p2, n2, col}); props.push_back({p3, n3, col});
        }
    }
}

static void pushCone(glm::vec3 base, float r0, float r1, float h, int seg, glm::vec4 col)
{
    for (int i = 0; i < seg; ++i) {
        float a0 = 6.2831853f * i / seg, a1 = 6.2831853f * (i + 1) / seg;
        glm::vec3 p0 = base + glm::vec3(std::cos(a0) * r0, 0, std::sin(a0) * r0);
        glm::vec3 p1 = base + glm::vec3(std::cos(a1) * r0, 0, std::sin(a1) * r0);
        glm::vec3 p2 = base + glm::vec3(std::cos(a1) * r1, h, std::sin(a1) * r1);
        glm::vec3 p3 = base + glm::vec3(std::cos(a0) * r1, h, std::sin(a0) * r1);
        glm::vec3 n(std::cos((a0 + a1) * 0.5f), 0.12f, std::sin((a0 + a1) * 0.5f));
        pushQuad(p0, p1, p2, p3, n, col);
    }
}


// 圆柱/圆台：杯子、桶、烛台都用它，不用另写一套盒子的代码
static void pushCylinder(glm::vec3 base, float r, float h, int seg, glm::vec4 col)
{
    for (int i = 0; i < seg; ++i) {
        float a0 = 6.2831853f * i / seg, a1 = 6.2831853f * (i + 1) / seg;
        glm::vec3 p0 = base + glm::vec3(std::cos(a0) * r, 0, std::sin(a0) * r);
        glm::vec3 p1 = base + glm::vec3(std::cos(a1) * r, 0, std::sin(a1) * r);
        glm::vec3 p2 = base + glm::vec3(std::cos(a1) * r, h, std::sin(a1) * r);
        glm::vec3 p3 = base + glm::vec3(std::cos(a0) * r, h, std::sin(a0) * r);
        glm::vec3 n(std::cos((a0 + a1) * 0.5f), 0.0f, std::sin((a0 + a1) * 0.5f));
        pushQuad(p0, p1, p2, p3, n, col);
        // 顶盖：给杯子一点厚度感，从上往下看不会是个洞
        pushQuad(base + glm::vec3(std::cos(a0) * r, h, std::sin(a0) * r),
                 base + glm::vec3(std::cos(a1) * r, h, std::sin(a1) * r),
                 base + glm::vec3(0, h, 0), base + glm::vec3(0, h, 0), glm::vec3(0, 1, 0), col);
    }
}

// 露天舞台：台面、红幕、台口、脚灯、吊灯
static size_t gFloorBegin = 0, gFloorCount = 0;   // 地板不进阴影贴图，否则自己遮自己
static size_t gLampBegin = 0;                     // 灯具本身也不投影：灯罩在台中间投一块黑斑，像脏了

static void buildStage()
{
    props.clear();
    const glm::vec4 wood   (0.34f, 0.23f, 0.19f, 1.0f);
    const glm::vec4 woodSide(0.17f, 0.12f, 0.10f, 0.0f);
    const glm::vec4 red    (0.50f, 0.10f, 0.12f, 2.0f);
    const glm::vec4 redDark(0.34f, 0.07f, 0.09f, 2.0f);
    const glm::vec4 iron   (0.13f, 0.13f, 0.16f, 0.0f);
    const glm::vec4 lamp   (1.00f, 0.82f, 0.52f, 0.0f);

    // 台面：一块厚板，顶面单独铺木地板材质
    pushBox(glm::vec3(-7.0f, -0.45f, -4.6f), glm::vec3(7.0f, -0.004f, 8.0f), woodSide);
    gFloorBegin = props.size();
    pushQuad(glm::vec3(-7.0f, 0.0f, -4.6f), glm::vec3(7.0f, 0.0f, -4.6f),
             glm::vec3(7.0f, 0.0f, 8.0f),   glm::vec3(-7.0f, 0.0f, 8.0f),
             glm::vec3(0, 1, 0), wood);
    gFloorCount = props.size() - gFloorBegin;

    // 台口：前沿一条深色收边，让台面有个"厚度"
    pushBox(glm::vec3(-7.0f, -0.52f, -4.9f), glm::vec3(7.0f, 0.02f, -4.5f), woodSide);

    // 后幕 + 两侧内幕 + 顶幕
    pushCloth(true,  8.0f, -7.2f, 7.2f, 0.0f, 4.45f, 0.42f, red.r, red.g, red.b);
    pushCloth(false, -6.9f, -1.2f, 8.0f, 0.0f, 4.30f, 0.30f, redDark.r, redDark.g, redDark.b);
    pushCloth(false,  6.9f, -1.2f, 8.0f, 0.0f, 4.30f, 0.30f, redDark.r, redDark.g, redDark.b);
    // 两侧收拢的垂幔：挂在后幕前方左右两段，把中间舞者的位置让出来
    pushCloth(true, 7.70f, -7.20f, -3.30f, 0.0f, 4.30f, 0.26f, redDark.r, redDark.g, redDark.b);
    pushCloth(true, 7.70f,  3.30f,  7.20f, 0.0f, 4.30f, 0.26f, redDark.r, redDark.g, redDark.b);
    // 顶幕：一条横贯的帘，垂到 4.7 米
    for (int i = 0; i < 24; ++i) {
        float x0 = -7.2f + 14.4f * i / 24.0f, x1 = -7.2f + 14.4f * (i + 1) / 24.0f;
        float sag = 0.30f * std::sin(3.14159f * (i + 0.5f) / 24.0f * 24.0f / 24.0f);
        pushQuad(glm::vec3(x0, 3.86f - sag, 7.55f), glm::vec3(x1, 3.86f - sag, 7.55f),
                 glm::vec3(x1, 4.45f, 7.55f),       glm::vec3(x0, 4.45f, 7.55f),
                 glm::vec3(0, 0, -1), redDark);
    }

    // 台口两根立柱 + 上沿横梁，把画面框住
    pushBox(glm::vec3(-7.45f, 0.0f, 7.4f), glm::vec3(-7.00f, 4.55f, 8.1f), woodSide);
    pushBox(glm::vec3( 7.00f, 0.0f, 7.4f), glm::vec3( 7.45f, 4.55f, 8.1f), woodSide);
    pushBox(glm::vec3(-7.45f, 4.45f, 7.4f), glm::vec3( 7.45f, 4.75f, 8.1f), woodSide);

    // 台口彩旗：一排水三角旗挂在横梁内侧，沿下垂弧线排开
    {
        const int N = 18;
        const float span = 6.6f;
        glm::vec4 flagCol[4] = {
            glm::vec4(0.95f, 0.74f, 0.32f, 2.0f),   // 金
            glm::vec4(0.93f, 0.87f, 0.70f, 2.0f),   // 米
            glm::vec4(0.30f, 0.55f, 0.50f, 2.0f),   // 青
            glm::vec4(0.72f, 0.25f, 0.22f, 2.0f)    // 砖红
        };
        auto yTop = [&](float x) {
            return 3.35f - 0.25f * (1.0f - (x / span) * (x / span));
        };
        const float w = 2.0f * span / N;
        for (int i = 0; i < N; ++i) {
            float xL = -span + i * w, xR = xL + w, xM = (xL + xR) * 0.5f;
            glm::vec3 a(xL, yTop(xL), 7.70f), b(xR, yTop(xR), 7.70f);
            glm::vec3 tip(xM, yTop(xM) - 0.38f, 7.70f);
            pushTri(a, b, tip, glm::vec3(0, 0, -1), flagCol[i % 4]);
        }
    }

    // 两侧幕布往中间收拢：前角挂一束斜折边，叠两层褶
    for (int s = -1; s <= 1; s += 2) {
        glm::vec4 fold(0.55f, 0.14f, 0.16f, 2.0f);
        glm::vec3 top(s * 4.70f, 3.30f, 6.00f);
        glm::vec3 outer(s * 4.70f, 3.30f, 5.20f);
        glm::vec3 mid(s * 4.00f, 2.55f, 5.60f);
        glm::vec3 inner(s * 4.00f, 2.55f, 4.80f);
        glm::vec3 bot(s * 3.30f, 1.60f, 5.20f);
        pushTri(top, outer, mid, glm::vec3(0, 0, -1), fold);
        pushTri(mid, inner, bot, glm::vec3(0, 0, -1), fold);
    }

    // A1 垂幔收口结：布结 + 两翼蝴蝶结 + 下垂流苏
    for (int s = -1; s <= 1; s += 2) {
        glm::vec4 bow(0.55f, 0.14f, 0.16f, 2.0f);
        glm::vec4 tass(0.40f, 0.08f, 0.10f, 2.0f);
        pushBox(glm::vec3(s * 3.30f - 0.18f, 1.99f, 7.52f),
                glm::vec3(s * 3.30f + 0.18f, 2.31f, 7.72f), bow);
        pushTri(glm::vec3(s * 3.30f, 2.28f, 7.55f), glm::vec3(s * 3.62f, 2.36f, 7.55f),
                glm::vec3(s * 3.55f, 2.06f, 7.55f), glm::vec3(0, 0, -1), bow);
        pushTri(glm::vec3(s * 3.30f, 2.22f, 7.55f), glm::vec3(s * 3.05f, 2.30f, 7.55f),
                glm::vec3(s * 3.12f, 2.02f, 7.55f), glm::vec3(0, 0, -1), bow);
        pushBox(glm::vec3(s * 3.30f - 0.035f, 1.45f, 7.58f),
                glm::vec3(s * 3.30f + 0.035f, 1.99f, 7.64f), tass);
        pushBox(glm::vec3(s * 3.30f + s * 0.10f - 0.03f, 1.55f, 7.58f),
                glm::vec3(s * 3.30f + s * 0.10f + 0.03f, 1.99f, 7.64f), tass);
    }

    // A2 顶部幔头：一排向下的三角锯齿，把横梁和彩旗之间的空缝填上
    {
        const int VN = 18;
        glm::vec4 vred(0.46f, 0.09f, 0.11f, 2.0f);
        for (int i = 0; i < VN; ++i) {
            float xL = -7.0f + 14.0f * i / VN, xR = -7.0f + 14.0f * (i + 1) / VN;
            float xM = (xL + xR) * 0.5f;
            pushTri(glm::vec3(xL, 4.28f, 7.50f), glm::vec3(xR, 4.28f, 7.50f),
                    glm::vec3(xM, 3.86f, 7.50f), glm::vec3(0, 0, -1),
                    (i % 2 == 0) ? vred : redDark);
        }
    }

    // A3 脚下椭圆地毯：贴地一片暗红色，收住舞者的活动范围
    {
        const int EG = 28;
        glm::vec3 c(0.0f, 0.008f, 1.0f);
        glm::vec4 rug(0.46f, 0.24f, 0.22f, 0.0f);
        glm::vec3 prev(c + glm::vec3(1.70f, 0.0f, 0.0f));
        for (int i = 1; i <= EG; ++i) {
            float a = 6.2831853f * i / EG;
            glm::vec3 p(c.x + 1.70f * std::cos(a), c.y, c.z + 1.15f * std::sin(a));
            pushTri(c, prev, p, glm::vec3(0, 1, 0), rug);
            prev = p;
        }
    }

    // A4 两侧花篮：桶身 + 一圈花球，填掉台口两角的空
    {
        glm::vec4 basket(0.20f, 0.14f, 0.10f, 0.0f);
        glm::vec4 flower[4] = {
            glm::vec4(0.95f, 0.74f, 0.32f, 0.0f), glm::vec4(0.93f, 0.87f, 0.70f, 0.0f),
            glm::vec4(0.30f, 0.55f, 0.50f, 0.0f), glm::vec4(0.72f, 0.25f, 0.22f, 0.0f)
        };
        for (int s = -1; s <= 1; s += 2) {
            glm::vec3 b(s * 3.75f, 0.0f, 6.80f);
            pushCylinder(b, 0.40f, 0.55f, 12, basket);
            pushCylinder(glm::vec3(b.x, 0.55f, b.z), 0.44f, 0.08f, 12, woodSide);
            pushSphere(glm::vec3(b.x, 0.72f, b.z), 0.19f, glm::vec4(1.00f, 0.84f, 0.52f, 4.0f), 10, 6);
            glm::vec3 off[4] = { {-0.20f, 0.66f, 0.05f}, {0.20f, 0.66f, 0.05f},
                                 {0.05f, 0.66f, -0.18f}, {-0.05f, 0.66f, -0.18f} };
            for (int k = 0; k < 4; ++k)
                pushSphere(glm::vec3(b.x + off[k].x, off[k].y, b.z + off[k].z), 0.15f,
                           flower[k], 10, 6);
        }
    }

    // B6 侧翼幕：垂幔前方再挂一层深红旗片，把开口框窄、拉出纵深
    pushCloth(true, 5.00f, -5.60f, -3.70f, 0.0f, 3.60f, 0.18f, redDark.r, redDark.g, redDark.b);
    pushCloth(true, 5.00f,  3.70f,  5.60f, 0.0f, 3.60f, 0.18f, redDark.r, redDark.g, redDark.b);

    // B7 串灯：侧翼内侧竖排小发光球，只自发光，不新增点光源
    for (int s = -1; s <= 1; s += 2) {
        for (int k = 0; k < 6; ++k) {
            float y = 1.15f + 0.43f * k;
            bool warm = (k % 2 == 0);
            glm::vec4 lc = warm ? glm::vec4(1.00f, 0.82f, 0.50f, 4.0f)
                                : glm::vec4(0.55f, 0.85f, 0.78f, 4.0f);
            pushSphere(glm::vec3(s * 3.70f, y, 4.95f), 0.06f, lc, 8, 5);
        }
    }

    // B8 台口花环：横梁下沿一圈连续花球，和彩旗上下错开
    {
        glm::vec4 garland[4] = {
            glm::vec4(0.95f, 0.74f, 0.32f, 0.0f), glm::vec4(0.93f, 0.87f, 0.70f, 0.0f),
            glm::vec4(0.30f, 0.55f, 0.50f, 0.0f), glm::vec4(0.72f, 0.25f, 0.22f, 0.0f)
        };
        for (int i = 0; i < 16; ++i) {
            float x = -5.40f + 10.80f * i / 15.0f;
            pushSphere(glm::vec3(x, 3.55f, 7.55f), 0.10f, garland[i % 4], 8, 5);
        }
    }

    // 脚灯：舞台前沿六个小灯箱
    for (int i = 0; i < 6; ++i) {
        float x = -3.0f + 1.2f * i;
        pushBox(glm::vec3(x - 0.11f, 0.0f, -4.52f), glm::vec3(x + 0.11f, 0.12f, -4.30f), glm::vec4(0.98f, 0.72f, 0.38f, 4.0f));
    }

    // 吊灯：两根杆、两个灯罩
    gLampBegin = props.size();
    for (int i = 0; i < 2; ++i) {
        float x = (i == 0 ? -3.4f : 3.4f);
        pushCone(glm::vec3(x, 4.10f, 2.6f), 0.05f, 0.05f, 1.5f, 10, iron);
        pushCone(glm::vec3(x, 3.85f, 2.6f), 0.62f, 0.16f, 0.30f, 16, iron);
        pushCone(glm::vec3(x, 3.80f, 2.6f), 0.15f, 0.15f, 0.06f, 12, glm::vec4(1.00f, 0.86f, 0.62f, 4.0f));
    }

    std::printf("布景顶点 %d 个\n", int(props.size()));
}

// 观众席：四排人头剪影。夜景里认轮廓就够了，但必须是"人形"的轮廓——
// 方块堆在一起像仓库货架，椭球才会读成一排排坐着的观众




// ============ 酒馆布景：一间方屋子，门在里侧，窗在右侧，炉子在左墙 ============
// 坐标系和舞台一致：+z 朝观众（机位在这一侧），-z 是屋子深处，y=0 是地面
static void buildTavern()
{
    props.clear();
    const glm::vec4 plankT (0.44f, 0.32f, 0.22f, 1.0f);   // 地板（走木纹分支）
    const glm::vec4 plankS (0.20f, 0.14f, 0.10f, 0.0f);   // 地板侧面
    const glm::vec4 wallCol(0.40f, 0.30f, 0.24f, 0.0f);   // 灰泥墙
    const glm::vec4 wallDark(0.26f, 0.19f, 0.15f, 0.0f);
    const glm::vec4 beam   (0.24f, 0.16f, 0.11f, 0.0f);   // 梁柱
    const glm::vec4 woodMid(0.46f, 0.31f, 0.19f, 0.0f);   // 家具
    const glm::vec4 woodDark(0.30f, 0.19f, 0.12f, 0.0f);
    const glm::vec4 iron   (0.15f, 0.15f, 0.17f, 0.0f);
    const glm::vec4 glow   (1.00f, 0.78f, 0.46f, 4.0f);   // 自发光
    const glm::vec4 fire   (1.00f, 0.52f, 0.18f, 4.0f);
    const glm::vec4 rainBlue(0.55f, 0.72f, 0.95f, 4.0f);

    const float W = 4.2f, D = 4.0f, H = 3.4f;

    // ---- 地板 ----
    pushBox(glm::vec3(-W, -0.30f, -D), glm::vec3(W, -0.004f, D), plankS);
    gFloorBegin = props.size();
    pushQuad(glm::vec3(-W, 0.0f, -D), glm::vec3(W, 0.0f, -D),
             glm::vec3(W, 0.0f,  D),  glm::vec3(-W, 0.0f, D),
             glm::vec3(0, 1, 0), plankT);
    gFloorCount = props.size() - gFloorBegin;

    // ---- 三面墙 + 天花（正面敞开给机位）----
    pushBox(glm::vec3(-W, 0.0f, -D - 0.25f), glm::vec3(W, H, -D), wallCol);          // 后墙
    pushBox(glm::vec3(-W - 0.25f, 0.0f, -D), glm::vec3(-W, H, D), wallCol);          // 左墙
    pushBox(glm::vec3( W, 0.0f, -D), glm::vec3(W + 0.25f, H, D), wallCol);           // 右墙
    pushBox(glm::vec3(-W, H, -D), glm::vec3(W, H + 0.22f, D), wallDark);             // 天花

    // 墙裙一圈，屋子看起来有底
    pushBox(glm::vec3(-W, 0.0f, -D + 0.01f), glm::vec3(W, 0.42f, -D + 0.06f), woodDark);
    pushBox(glm::vec3(-W + 0.01f, 0.0f, -D), glm::vec3(-W + 0.06f, 0.42f, D), woodDark);
    pushBox(glm::vec3( W - 0.06f, 0.0f, -D), glm::vec3( W - 0.01f, 0.42f, D), woodDark);

    // ---- 天花横梁：三根，压住上半空，画面不会飘 ----
    for (int i = 0; i < 3; ++i) {
        float z = -3.0f + 2.2f * i;
        pushBox(glm::vec3(-W, H - 0.24f, z), glm::vec3(W, H, z + 0.18f), beam);
    }

    // ---- 后墙上的门（偏左），门框 + 门板 + 门把 ----
    {
        float dx = -1.55f;
        pushBox(glm::vec3(dx - 0.62f, 0.0f, -D + 0.02f), glm::vec3(dx - 0.48f, 2.12f, -D + 0.16f), beam);
        pushBox(glm::vec3(dx + 0.48f, 0.0f, -D + 0.02f), glm::vec3(dx + 0.62f, 2.12f, -D + 0.16f), beam);
        pushBox(glm::vec3(dx - 0.62f, 2.12f, -D + 0.02f), glm::vec3(dx + 0.62f, 2.26f, -D + 0.16f), beam);
        pushBox(glm::vec3(dx - 0.48f, 0.0f, -D + 0.06f), glm::vec3(dx + 0.48f, 2.12f, -D + 0.10f), woodDark);
        pushBox(glm::vec3(dx + 0.34f, 1.00f, -D + 0.10f), glm::vec3(dx + 0.42f, 1.12f, -D + 0.16f), iron);
    }

    // ---- 后墙右侧的窗：夜里下着雨，玻璃是冷光 ----
    {
        float wx = 2.05f, wy = 1.72f;
        pushBox(glm::vec3(wx - 0.62f, wy - 0.62f, -D + 0.02f), glm::vec3(wx + 0.62f, wy + 0.62f, -D + 0.10f), beam);
        pushBox(glm::vec3(wx - 0.54f, wy - 0.54f, -D + 0.10f), glm::vec3(wx + 0.54f, wy + 0.54f, -D + 0.12f), rainBlue);
        pushBox(glm::vec3(wx - 0.03f, wy - 0.54f, -D + 0.12f), glm::vec3(wx + 0.03f, wy + 0.54f, -D + 0.15f), beam);
        pushBox(glm::vec3(wx - 0.54f, wy - 0.03f, -D + 0.12f), glm::vec3(wx + 0.54f, wy + 0.03f, -D + 0.15f), beam);
        pushBox(glm::vec3(wx - 0.70f, wy - 0.66f, -D + 0.02f), glm::vec3(wx + 0.70f, wy - 0.60f, -D + 0.24f), woodDark); // 窗台
    }

    // ---- 左墙的壁炉：石框 + 火膛 + 柴 ----
    {
        float fz = 0.60f;
        pushBox(glm::vec3(-W + 0.02f, 0.0f, fz - 0.80f), glm::vec3(-W + 0.40f, 1.30f, fz + 0.80f), wallDark);
        pushBox(glm::vec3(-W + 0.02f, 0.0f, fz - 0.52f), glm::vec3(-W + 0.36f, 0.78f, fz + 0.52f), fire);
        pushBox(glm::vec3(-W + 0.02f, 1.30f, fz - 0.90f), glm::vec3(-W + 0.55f, 1.42f, fz + 0.90f), beam); // 炉台板
        pushBox(glm::vec3(-W + 0.55f, 1.42f, fz - 0.42f), glm::vec3(-W + 0.70f, 1.52f, fz + 0.42f), woodMid); // 台上摆的板
    }

    // ---- 吧台：靠后墙，从门右边一直拉到窗下 ----
    pushBox(glm::vec3(0.55f, 0.00f, -D + 0.18f), glm::vec3(3.10f, 1.04f, -D + 0.86f), woodMid);
    pushBox(glm::vec3(0.48f, 1.04f, -D + 0.10f), glm::vec3(3.17f, 1.12f, -D + 0.94f), woodDark);
    // 吧台后的酒架
    pushBox(glm::vec3(1.00f, 1.70f, -D + 0.06f), glm::vec3(2.80f, 1.78f, -D + 0.34f), woodDark);
    pushBox(glm::vec3(1.00f, 2.30f, -D + 0.06f), glm::vec3(2.80f, 2.38f, -D + 0.34f), woodDark);
    for (int i = 0; i < 7; ++i) {
        float x = 1.10f + 0.24f * i;
        pushCylinder(glm::vec3(x, 1.78f, -D + 0.20f), 0.055f, 0.22f, 8, glm::vec4(0.55f, 0.42f, 0.22f, 0.0f));
    }

    // ---- 主桌：三个人围着坐的那张，桌面 2.6 x 1.4 ----
    {
        float tz = 0.20f;
        // 桌面压到 0.60：角色是大头小人，桌面太高会把肩膀全挡住，只剩三个头在桌上
        pushBox(glm::vec3(-1.30f, 0.56f, tz - 0.70f), glm::vec3(1.30f, 0.60f, tz + 0.70f), woodMid);
        pushBox(glm::vec3(-1.34f, 0.60f, tz - 0.74f), glm::vec3(1.34f, 0.63f, tz + 0.74f), woodDark);
        for (int sx = -1; sx <= 1; sx += 2)
            for (int sz = -1; sz <= 1; sz += 2)
                pushBox(glm::vec3(sx * 1.18f - 0.07f, 0.0f, tz + sz * 0.60f - 0.07f),
                        glm::vec3(sx * 1.18f + 0.07f, 0.56f, tz + sz * 0.60f + 0.07f), woodDark);
        // 桌上：一只杯、一只壶、一盏烛
        pushCylinder(glm::vec3(-0.30f, 0.63f, tz + 0.20f), 0.075f, 0.14f, 10, glm::vec4(0.60f, 0.62f, 0.68f, 0.0f));
        pushCylinder(glm::vec3( 0.42f, 0.63f, tz - 0.22f), 0.115f, 0.24f, 12, woodDark);
        pushCylinder(glm::vec3( 0.00f, 0.63f, tz - 0.42f), 0.045f, 0.11f, 8, glow);
    }

    // ---- 三把椅子：椅面 0.46 高，正好让人坐下时大腿平 ----
    // 位置和后面 --actor 的坐标要一起改，别只动一边
    const float seatY = 0.46f;
    const float chairZ[3] = {-0.95f, -0.95f, -0.95f};
    const float chairX[3] = {-0.95f,  0.00f,  0.95f};
    for (int i = 0; i < 3; ++i) {
        float cx = chairX[i], cz = chairZ[i];
        pushBox(glm::vec3(cx - 0.26f, seatY - 0.06f, cz - 0.26f), glm::vec3(cx + 0.26f, seatY, cz + 0.26f), woodMid);
        pushBox(glm::vec3(cx - 0.26f, seatY, cz - 0.28f), glm::vec3(cx + 0.26f, seatY + 0.46f, cz - 0.22f), woodMid); // 靠背（在 z 镜像后要落在人背后）
        for (int sx = -1; sx <= 1; sx += 2)
            for (int sz = -1; sz <= 1; sz += 2)
                pushBox(glm::vec3(cx + sx * 0.22f - 0.035f, 0.0f, cz + sz * 0.22f - 0.035f),
                        glm::vec3(cx + sx * 0.22f + 0.035f, seatY - 0.06f, cz + sz * 0.22f + 0.035f), woodDark);
    }

    // ---- 背景里的第二张桌（空的，给纵深）、几个桶、一只箱子 ----
    {
        float tz = -2.05f, tx = -2.55f;
        pushBox(glm::vec3(tx - 0.55f, 0.72f, tz - 0.55f), glm::vec3(tx + 0.55f, 0.78f, tz + 0.55f), woodMid);
        pushCylinder(glm::vec3(tx, 0.0f, tz), 0.12f, 0.72f, 8, woodDark);
    }
    pushCylinder(glm::vec3(-3.35f, 0.0f, -2.85f), 0.30f, 0.86f, 12, woodDark);
    pushCylinder(glm::vec3(-2.90f, 0.0f, -2.35f), 0.26f, 0.74f, 12, woodMid);
    pushBox(glm::vec3(3.35f, 0.0f, 1.55f), glm::vec3(3.95f, 0.62f, 2.20f), woodMid);

    // ---- 两盏吊灯：主桌正上方，灯罩 + 灯泡 + 吊杆 ----
    gLampBegin = props.size();
    for (int i = 0; i < 2; ++i) {
        float lx = (i == 0 ? -0.95f : 0.95f), lz = 0.15f;
        pushCone(glm::vec3(lx, H - 0.24f, lz), 0.03f, 0.03f, 0.55f, 8, iron);
        pushCone(glm::vec3(lx, 2.52f, lz), 0.46f, 0.12f, 0.26f, 16, iron);
        pushCone(glm::vec3(lx, 2.48f, lz), 0.13f, 0.13f, 0.05f, 10, glow);
    }
    // 壁炉台上两支蜡烛，抬头能看见一点暖点
    pushCylinder(glm::vec3(-W + 0.62f, 1.42f, 0.28f), 0.035f, 0.16f, 8, glow);
    pushCylinder(glm::vec3(-W + 0.62f, 1.42f, 0.92f), 0.035f, 0.13f, 8, glow);

    // 这套坐标是按"屋子往 +z 开"写的，但机位永远在 -z 一侧往里看，所以统一镜像一次。
    // 只在最后翻，写造型的时候脑子里还是正常的房间朝向
    // 造型按真人尺度写，角色是 3.4 单位高的大头人：整体放大 1.9 倍才坐得下去
    // 机位固定在 -z 一侧，所以最后把 z 翻一次
    const float K = 1.90f;
    for (auto& v : props) { v.p = glm::vec3(v.p.x * K, v.p.y * K, -v.p.z * K); v.n.z = -v.n.z; }

    std::printf("布景顶点 %d 个（酒馆）\n", int(props.size()));
}

static void buildHouse()
{
    const glm::vec4 body  (0.030f, 0.027f, 0.038f, 1.60f);
    const glm::vec4 bench (0.045f, 0.030f, 0.032f, 0.0f);
    const glm::vec4 floorC(0.050f, 0.046f, 0.050f, 0.0f);

    pushQuad(glm::vec3(-10.0f, -0.05f, -13.0f), glm::vec3(10.0f, -0.05f, -13.0f),
             glm::vec3( 10.0f, -0.05f, -4.55f), glm::vec3(-10.0f, -0.05f, -4.55f),
             glm::vec3(0, 1, 0), floorC);

    for (int r = 0; r < 4; ++r) {
        float z  = -6.2f - 1.05f * r;
        float y0 = 0.06f * r;
        pushBox(glm::vec3(-7.6f, y0 + 0.38f, z - 0.34f),
                glm::vec3( 7.6f, y0 + 0.50f, z + 0.30f), bench);     // 坐板
        pushBox(glm::vec3(-7.6f, y0 + 0.50f, z + 0.30f),
                glm::vec3( 7.6f, y0 + 0.95f, z + 0.42f), bench);     // 靠背，有这一条才读得出是"剧院座椅"
        for (int i = 0; i < 17; ++i) {
            float x = -7.4f + 0.90f * i + 0.10f * std::sin(3.7f * i + 2.1f * r);
            float h = 0.03f * std::sin(7.3f * i + 1.9f * r);          // 高矮参差，剪影才不呆板
            float dz = 0.06f * std::sin(5.1f * i + 0.7f * r);         // 别坐得跟钉子一样齐
            if (i % 5 == 3) { h -= 0.10f; }                           // 零星矮个子，大合唱别一排等高
            pushEllipsoid(glm::vec3(x, y0 + 0.86f + h, z + dz), glm::vec3(0.30f, 0.235f, 0.21f), body, 9, 5);
            pushEllipsoid(glm::vec3(x, y0 + 1.14f + h, z - 0.03f + dz), glm::vec3(0.084f, 0.100f, 0.088f), body, 8, 5);
        }
    }
    std::printf("观众席顶点 %d 个\n", int(props.size()));
}

// ======================= 演员 =======================
// 一个 glb 就是一个演员：场景数据 + 绘制项 + 材质 + 时间偏移。
// 多演员共用同一套管线和同一套灯光，各自的蒙皮矩阵单独上传

// 按名字找骨节点：KayKit 的挂点叫 handslot.l / handslot.r
static int findNodeByName(const Scene& sc, const std::string& want)
{
    auto low = [](const std::string& s) {
        std::string r; r.reserve(s.size());
        for (char c : s) r += char(std::tolower((unsigned char)c));
        return r;
    };
    const std::string w = low(want);
    for (int i = 0; i < int(sc.nodeName.size()); ++i)
        if (low(sc.nodeName[i]) == w) return i;
    return -1;
}

// 手上一只小陶杯：锥台杯身 + 杯底，14 段，两百来个三角形
// 顶点格式要对齐 VS_SKIN：权重固定挂在 0 号骨上，画之前把 uJoints[0] 传单位阵
static void buildCupMesh(GPUMesh& gm)
{
    const int   SEG  = 14;
    const float rTop = 0.115f, rBot = 0.082f, hgt = 0.22f, y0 = -0.03f;
    std::vector<float> pos, nrm, uv, wgt;
    std::vector<int>   jnt;
    std::vector<unsigned int> idx;

    auto push = [&](float x, float y, float z, float nx, float ny, float nz) {
        pos.insert(pos.end(), {x, y, z});
        nrm.insert(nrm.end(), {nx, ny, nz});
        uv.insert(uv.end(), {0.f, 0.f});
        jnt.insert(jnt.end(), {0, 0, 0, 0});
        wgt.insert(wgt.end(), {1.f, 0.f, 0.f, 0.f});
    };

    for (int i = 0; i <= SEG; ++i) {
        const float a = float(i) / float(SEG) * 6.28318531f;
        const float cx = std::cos(a), cz = std::sin(a);
        push(cx * rBot, y0, cz * rBot, cx, 0.18f, cz);        // 下沿
        push(cx * rTop, y0 + hgt, cz * rTop, cx, 0.18f, cz);  // 上沿
    }
    for (int i = 0; i < SEG; ++i) {
        const unsigned int b = unsigned(i) * 2u;
        idx.insert(idx.end(), {b, b + 1u, b + 2u, b + 1u, b + 3u, b + 2u});
    }

    const unsigned int cBot = unsigned(pos.size() / 3);
    push(0.f, y0, 0.f, 0.f, -1.f, 0.f);
    for (int i = 0; i <= SEG; ++i) {
        const float a = float(i) / float(SEG) * 6.28318531f;
        push(std::cos(a) * rBot, y0, std::sin(a) * rBot, 0.f, -1.f, 0.f);
    }
    for (int i = 0; i < SEG; ++i)
        idx.insert(idx.end(), {cBot, cBot + 1u + unsigned(i), cBot + 2u + unsigned(i)});

    glGenVertexArrays(1, &gm.vao);
    glBindVertexArray(gm.vao);
    auto upF = [&](GLint loc, const std::vector<float>& d, int comps) {
        GLuint vbo = 0;
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(d.size() * sizeof(float)), d.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(loc);
        glVertexAttribPointer(loc, comps, GL_FLOAT, GL_FALSE, 0, nullptr);
    };
    upF(0, pos, 3);
    upF(1, nrm, 3);
    upF(2, uv,  2);
    {
        GLuint vbo = 0;
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(jnt.size() * sizeof(int)), jnt.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(3);
        glVertexAttribIPointer(3, 4, GL_INT, 0, nullptr);
    }
    upF(4, wgt, 4);
    {
        GLuint ebo = 0;
        glGenBuffers(1, &ebo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(idx.size() * sizeof(unsigned int)), idx.data(), GL_STATIC_DRAW);
        gm.indexCount = int(idx.size());
    }
}

struct Actor
{
    std::string            name;
    Scene                  sc;
    std::vector<DrawItem>  items;
    std::vector<MatInfo>   mats;
    std::vector<glm::mat4> ng;      // 本帧节点全局矩阵
    glm::mat4 place{1.f};           // 世界放置（含缩放）
    float tOff = 0.f;               // 动画时间偏移
    glm::vec3 hips{0.f};            // 胯骨本地坐标，摆位时对齐椅面
    int   attach = -1;              // 挂件挂到哪根骨（默认 handslot.r）
    bool  cup = false;              // 这只手上要不要有杯子
    float freeze = -1.f;            // 定格在动作第几秒；-1 表示照常播
    bool  look = true;              // 要不要跟着 --lookat 转头
};

// 摆位以胯骨为准：先按给定坐标摆一遍，再量出胯骨的实际世界位置，差多少补多少。
// （站位 y=0 就是脚踩地面；坐姿要给椅面高度）
static void pinActorToBox(Actor& A, glm::vec3 target)
{
    computeSkins(A.sc, 0.0f, A.ng);
    int hi = -1;
    for (int k = 0; k < int(A.sc.nodeName.size()); ++k)
        if (A.sc.nodeName[k] == "hips") { hi = k; break; }
    if (hi < 0) return;
    glm::vec3 cur = glm::vec3(A.place * A.ng[hi] * glm::vec4(0,0,0,1));
    A.place = glm::translate(glm::mat4(1.f), target - cur) * A.place;
}

// 模型原点不在胯上（在脚底偏下 1.1），直接按原点摆放，坐姿就会浮在半空。
// 先把第 0 帧的胯骨位置量出来，摆位时让胯落在给定的 x/y/z 上，
// 这样 --actor 的坐标就是"坐在哪"，不用再试数值
static glm::vec3 actorHipsLocal(Actor& A)
{
    computeSkins(A.sc, 0.0f, A.ng);
    for (int k = 0; k < int(A.sc.nodeName.size()); ++k)
        if (A.sc.nodeName[k] == "hips")
            return glm::vec3(A.ng[k] * glm::vec4(0,0,0,1));
    return glm::vec3(0.f);
}

static bool loadActor(const std::string& path, int animIdx, const std::string& animName, Actor& A)
{
    // ---------- 读模型 ----------
    tinygltf::Model    model;
    tinygltf::TinyGLTF loader;
    std::string err, warn;
    bool isGlb = path.size() > 4 &&
                 (path.substr(path.size() - 4) == ".glb" ||
                  path.substr(path.size() - 5) == ".gltf");
    std::string ext = path.substr(path.find_last_of('.') + 1);
    bool ok = (ext == "glb")
            ? loader.LoadBinaryFromFile(&model, &err, &warn, path)
            : loader.LoadASCIIFromFile(&model, &err, &warn, path);
    (void)isGlb;
    if (!ok) { std::fprintf(stderr, "加载失败: %s\n", err.c_str()); return false; }
    if (!warn.empty()) std::fprintf(stderr, "[gltf warn] %s\n", warn.c_str());

    const int nNode = int(model.nodes.size());
    std::printf("模型: %d 节点, %d 网格, %d 蒙皮, %d 动画, %d 材质\n",
                nNode, int(model.meshes.size()), int(model.skins.size()),
                int(model.animations.size()), int(model.materials.size()));

    // ---------- 节点父子关系 + 静止 TRS ----------
    Scene& sc = A.sc;
    sc.parent.assign(nNode, -1);
    sc.rest.resize(nNode);
    sc.nodeName.resize(nNode);
    for (int i = 0; i < nNode; ++i) {
        const auto& nd = model.nodes[i];
        sc.nodeName[i] = nd.name;
        if (nd.matrix.size() == 16) {
            // 直接给了矩阵：老老实实分解成 T/R/S，只取平移会把旋转丢掉
            glm::mat4 m = glm::make_mat4(nd.matrix.data());
            glm::vec3 sx = glm::vec3(m[0]);
            glm::vec3 sy = glm::vec3(m[1]);
            glm::vec3 sz = glm::vec3(m[2]);
            glm::vec3 s(sx.length(), sy.length(), sz.length());
            glm::mat3 rot(sx / s.x, sy / s.y, sz / s.z);
            sc.rest[i].T = glm::vec3(m[3]);
            sc.rest[i].R = glm::quat_cast(rot);
            sc.rest[i].S = s;
        } else {
            if (nd.translation.size() == 3) sc.rest[i].T = glm::make_vec3(nd.translation.data());
            if (nd.rotation.size()    == 4) sc.rest[i].R = glm::quat(nd.rotation[3], nd.rotation[0],
                                                                     nd.rotation[1], nd.rotation[2]);
            if (nd.scale.size()       == 3) sc.rest[i].S = glm::make_vec3(nd.scale.data());
        }
        for (int c : nd.children) if (c >= 0 && c < nNode) sc.parent[c] = i;
    }

    // 拓扑序：用 DFS 出栈序，保证父在子前
    {
        std::vector<int> color(nNode, 0);
        std::vector<int> roots;
        for (int i = 0; i < nNode; ++i) if (sc.parent[i] < 0) roots.push_back(i);
        // 环形父链的兜底：剩下的节点也当成根
        std::vector<int> stack;
        for (int r : roots) {
            stack.push_back(r);
            while (!stack.empty()) {
                int u = stack.back(); stack.pop_back();
                if (color[u]) continue;
                color[u] = 2;
                sc.topo.push_back(u);
                for (int c : model.nodes[u].children)
                    if (c >= 0 && c < nNode && !color[c]) stack.push_back(c);
            }
        }
        std::printf("拓扑序: %d / %d 节点可达\n", int(sc.topo.size()), nNode);
    }

    // ---------- 蒙皮 ----------
    for (const auto& skin : model.skins) {
        SkinData sd;
        sd.jointNode = skin.joints;
        sd.ibm.assign(skin.joints.size(), glm::mat4(1.f));
        if (skin.inverseBindMatrices >= 0) {
            AccView v;
            if (accView(model, skin.inverseBindMatrices, v)) {
                for (size_t j = 0; j < skin.joints.size(); ++j) {
                    glm::mat4 m(1.f);
                    float* dst = glm::value_ptr(m);       // 矩阵按列主序平铺，直接铺 16 个 float
                    for (int k = 0; k < 16; ++k) dst[k] = accFloat(v, int(j), k);
                    sd.ibm[j] = m;
                }
            }
        } else {
            std::fprintf(stderr, "[warn] skin 没有逆绑定矩阵，按单位阵处理(会歪)\n");
        }
        if (int(sd.jointNode.size()) > MAX_JOINTS)
            std::fprintf(stderr, "[warn] 该蒙皮 %d 根骨，超过上限 %d，会被截断\n",
                         int(sd.jointNode.size()), MAX_JOINTS);
        sc.skins.push_back(std::move(sd));
    }

    // ---------- 动画 ----------
    int animIndex = animIdx;
    if (!animName.empty()) {
        animIndex = -1;
        for (int i = 0; i < int(model.animations.size()); ++i)
            if (model.animations[i].name.find(animName) != std::string::npos) { animIndex = i; break; }
        if (animIndex < 0) {
            std::fprintf(stderr, "找不到名为 '%s' 的动画，可用的有:\n", animName.c_str());
            for (auto& a : model.animations) std::fprintf(stderr, "  - %s\n", a.name.c_str());
            return false;
        }
    }
    if (model.animations.empty()) {
        std::fprintf(stderr, "[warn] 模型没有动画，只渲染静止姿势\n");
    } else {
        const auto& anim = model.animations[std::clamp(animIndex, 0, int(model.animations.size()) - 1)];
        std::printf("播放动画 [%d] '%s'\n", animIndex, anim.name.c_str());
        for (const auto& ch : anim.channels) {
            if (ch.target_path != "translation" && ch.target_path != "rotation" &&
                ch.target_path != "scale") continue;
            const auto& smp = anim.samplers[ch.sampler];

            AnimChannel c;
            c.node = ch.target_node;
            c.path = (ch.target_path == "translation") ? 0
                   : (ch.target_path == "rotation")    ? 1 : 2;

            AccView tv, vv;
            if (!accView(model, smp.input, tv) || !accView(model, smp.output, vv)) continue;

            const auto& tAcc = model.accessors[smp.input];
            for (int i = 0; i < int(tAcc.count); ++i) {
                float tt = accFloat(tv, i, 0);
                c.time.push_back(tt);
                sc.duration = std::max(sc.duration, tt);
            }
            const auto& vAcc = model.accessors[smp.output];
            for (int i = 0; i < int(vAcc.count); ++i) {
                c.value.push_back(glm::vec4(accFloat(vv, i, 0),
                                            accFloat(vv, i, 1),
                                            accFloat(vv, i, 2),
                                            c.path == 1 ? accFloat(vv, i, 3) : 0.0f));
            }
            sc.channels.push_back(std::move(c));
        }
        std::printf("动画通道 %d 条, 时长 %.2f s\n", int(sc.channels.size()), sc.duration);
    }


    // ---------- 网格上传 ----------
    std::vector<DrawItem>& items = A.items;
    int totalVerts = 0;

    for (int ni = 0; ni < nNode; ++ni) {
        const auto& node = model.nodes[ni];
        if (node.mesh < 0) continue;
        const auto& mesh = model.meshes[node.mesh];

        for (const auto& prim : mesh.primitives) {
            if (prim.mode != TINYGLTF_MODE_TRIANGLES) continue;
            auto itPos = prim.attributes.find("POSITION");
            auto itNrm = prim.attributes.find("NORMAL");
            if (itPos == prim.attributes.end()) continue;    // 没顶点就没法画

            AccView aPos, aNrm, aJnt, aWgt, aUV;
            if (!accView(model, itPos->second, aPos)) continue;
            bool hasNrm = itNrm != prim.attributes.end() && accView(model, itNrm->second, aNrm);
            bool hasUV  = prim.attributes.count("TEXCOORD_0") && accView(model, prim.attributes.at("TEXCOORD_0"), aUV);
            bool hasJnt = prim.attributes.count("JOINTS_0") && accView(model, prim.attributes.at("JOINTS_0"), aJnt);
            bool hasWgt = prim.attributes.count("WEIGHTS_0") && accView(model, prim.attributes.at("WEIGHTS_0"), aWgt);

            // 没有法线的模型，这里补一个朝上的假法线，至少别让光照算出 NaN
            if (!hasNrm) std::fprintf(stderr, "[warn] 节点 %d 的 primitive 没有法线，用平面法线兜底\n", ni);

            const int vCount = int(model.accessors[itPos->second].count);
            std::vector<float> pos(size_t(vCount) * 3), nrm(size_t(vCount) * 3, 0.f),
                               wgt(size_t(vCount) * 4, 0.f), uv(size_t(vCount) * 2, 0.f);
            std::vector<int>   jnt(size_t(vCount) * 4, 0);

            glm::vec3 mn(1e30f), mx(-1e30f);
            for (int i = 0; i < vCount; ++i) {
                for (int k = 0; k < 3; ++k) pos[size_t(i) * 3 + k] = accFloat(aPos, i, k);
                glm::vec3 p(pos[size_t(i) * 3], pos[size_t(i) * 3 + 1], pos[size_t(i) * 3 + 2]);
                mn = glm::min(mn, p);
                mx = glm::max(mx, p);
                if (hasNrm) for (int k = 0; k < 3; ++k) nrm[size_t(i) * 3 + k] = accFloat(aNrm, i, k);
                else        nrm[size_t(i) * 3 + 1] = 1.0f;
                if (hasUV)  for (int k = 0; k < 2; ++k) uv[size_t(i) * 2 + k] = accFloat(aUV, i, k);
                if (hasWgt) for (int k = 0; k < 4; ++k) wgt[size_t(i) * 4 + k] = accFloat(aWgt, i, k);
                if (hasJnt) for (int k = 0; k < 4; ++k) jnt[size_t(i) * 4 + k] = accUInt(aJnt, i, k);
            }
            // 权重归一化，导出器偶尔给的和不等于 1
            for (int i = 0; i < vCount; ++i) {
                float s = wgt[size_t(i) * 4] + wgt[size_t(i) * 4 + 1]
                        + wgt[size_t(i) * 4 + 2] + wgt[size_t(i) * 4 + 3];
                if (s > 1e-5f) for (int k = 0; k < 4; ++k) wgt[size_t(i) * 4 + k] /= s;
                else           { wgt[size_t(i) * 4] = 1.0f; jnt[size_t(i) * 4] = 0; }
            }
            // 关节下标越界会让着色器读到未定义的 uniform，直接夹住
            const int jmax = prim.attributes.count("JOINTS_0") && node.skin >= 0
                           ? int(model.skins[node.skin].joints.size()) : 1;
            for (int i = 0; i < vCount; ++i)
                for (int k = 0; k < 4; ++k)
                    jnt[size_t(i) * 4 + k] = std::min(std::max(jnt[size_t(i) * 4 + k], 0), jmax - 1);

            std::vector<unsigned int> idx;
            if (prim.indices >= 0) {
                AccView ai;
                if (accView(model, prim.indices, ai)) {
                    const auto& ia = model.accessors[prim.indices];
                    for (int i = 0; i < int(ia.count); ++i) idx.push_back(unsigned(accUInt(ai, i, 0)));
                }
            } else {
                for (int i = 0; i < vCount; ++i) idx.push_back(unsigned(i));
            }
            if (idx.empty()) continue;
            totalVerts += vCount;

            GPUMesh gm;
            glGenVertexArrays(1, &gm.vao);
            glBindVertexArray(gm.vao);

            auto uploadF = [&](GLuint& vbo, GLint loc, const void* data, size_t bytes, int comps) {
                glGenBuffers(1, &vbo);
                glBindBuffer(GL_ARRAY_BUFFER, vbo);
                glBufferData(GL_ARRAY_BUFFER, bytes, data, GL_STATIC_DRAW);
                glEnableVertexAttribArray(loc);
                glVertexAttribPointer(loc, comps, GL_FLOAT, GL_FALSE, 0, nullptr);
            };
            GLuint dummy = 0;
            uploadF(dummy, 0, pos.data(), pos.size() * sizeof(float), 3);
            uploadF(dummy, 1, nrm.data(), nrm.size() * sizeof(float), 3);
            uploadF(dummy, 2, uv.data(),  uv.size()  * sizeof(float), 2);
            {
                glGenBuffers(1, &dummy);
                glBindBuffer(GL_ARRAY_BUFFER, dummy);
                glBufferData(GL_ARRAY_BUFFER, jnt.size() * sizeof(int), jnt.data(), GL_STATIC_DRAW);
                glEnableVertexAttribArray(3);
                glVertexAttribIPointer(3, 4, GL_INT, 0, nullptr);
            }
            uploadF(dummy, 4, wgt.data(), wgt.size() * sizeof(float), 4);

            glGenBuffers(1, &gm.ebo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gm.ebo);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(unsigned int), idx.data(), GL_STATIC_DRAW);
            gm.indexCount = int(idx.size());

            DrawItem it;
            it.gpu      = gm;
            if (node.skin >= 0) { it.px = pos; it.pw = wgt; it.pj = jnt; }
            it.material = prim.material;
            it.skin     = node.skin;
            it.node     = ni;
            it.name     = node.name;
            it.aabbMin  = mn;
            it.aabbMax  = mx;
            items.push_back(it);
        }
    }
    if (items.empty()) { std::fprintf(stderr, "没找到可画的三角网格\n"); return false; }
    std::printf("draw item %d 个, 顶点合计 %d\n", int(items.size()), totalVerts);

    // ---------- 纹理 ----------
    std::vector<MatInfo>& texOfMaterial = A.mats;
    texOfMaterial.assign(model.materials.size(), MatInfo{});
    for (size_t mi = 0; mi < model.materials.size(); ++mi) {
        const auto& mat = model.materials[mi];
        if (mat.pbrMetallicRoughness.baseColorTexture.index >= 0) {
            int ti = mat.pbrMetallicRoughness.baseColorTexture.index;
            if (ti < int(model.textures.size())) {
                int ii = model.textures[ti].source;
                texOfMaterial[mi].tex = makeTexture(model, ii);
                std::printf("材质[%zu] '%s' 贴图 %dx%d\n", mi, mat.name.c_str(),
                            ii >= 0 ? model.images[ii].width : 0,
                            ii >= 0 ? model.images[ii].height : 0);
            }
        }
    }


    // 固有色也一起存下来，绘制时不用再回头翻 glTF
    for (size_t mi = 0; mi < model.materials.size(); ++mi) {
        const auto& pbr = model.materials[mi].pbrMetallicRoughness;
        if (pbr.baseColorFactor.size() == 4)
            texOfMaterial[mi].base = glm::make_vec4(pbr.baseColorFactor.data());
    }
    return true;
}

int main(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](int dflt) { return (i + 1 < argc) ? std::atoi(argv[++i]) : dflt; };
        if      (a == "-o")     { if (i + 1 < argc) opt.outDir = argv[++i]; }
        else if (a == "--fps")  opt.fps = next(opt.fps);
        else if (a == "--dur")  { if (i + 1 < argc) opt.dur = float(std::atof(argv[++i])); }
        else if (a == "--start"){ if (i + 1 < argc) opt.start = float(std::atof(argv[++i])); }
        else if (a == "--yaw")  { if (i + 1 < argc) opt.yawD  = float(std::atof(argv[++i])); }
        else if (a == "--elev") { if (i + 1 < argc) opt.elevD = float(std::atof(argv[++i])); }
        else if (a == "--follow"){ if (i + 1 < argc) opt.follow = float(std::atof(argv[++i])); }
        else if (a == "--followbone"){ if (i + 1 < argc) opt.followBone = argv[++i]; }
        else if (a == "--zoom")  { if (i + 1 < argc) opt.zoom   = float(std::atof(argv[++i])); }
        else if (a == "--aimx")  { if (i + 1 < argc) opt.aimx   = float(std::atof(argv[++i])); }
        else if (a == "--aimz")  { if (i + 1 < argc) opt.aimz   = float(std::atof(argv[++i])); }
        else if (a == "--zoomend"){ if (i + 1 < argc) opt.zoomEnd = float(std::atof(argv[++i])); }
        else if (a == "--holduntil") { if (i + 2 < argc) { opt.holdUntil = float(std::atof(argv[++i]));
                                                        opt.holdT     = float(std::atof(argv[++i])); } }
        else if (a == "--hold")  { if (i + 1 < argc) opt.hold   = float(std::atof(argv[++i])); }
        else if (a == "--rotate"){ if (i + 1 < argc) opt.rotY   = float(std::atof(argv[++i])); }
        else if (a == "--aimy")  { if (i + 1 < argc) opt.aimy   = float(std::atof(argv[++i])); }
        else if (a == "--retarget") { if (i + 1 < argc) opt.retarget = argv[++i]; }
        else if (a == "--bands")  opt.bands = next(opt.bands);
        else if (a == "--shadow") opt.shadow = next(opt.shadow);
        else if (a == "--bench")  opt.bench  = next(opt.bench);
        else if (a == "--noskin") opt.skinOn = 0;
        else if (a == "--crease") opt.crease = std::atof(argv[++i]);
        else if (a == "--bounce") opt.bounce = std::atof(argv[++i]);
        else if (a == "--kfset") { if (i+1 < argc) opt.kfSet = std::atoi(argv[++i]); }
        else if (a == "--dist") opt.distOver = float(std::atof(argv[++i]));
        else if (a == "--plramp") { if (i + 2 < argc) { opt.plT0 = float(std::atof(argv[++i]));
                                                       opt.plT1 = float(std::atof(argv[++i])); } }
        else if (a == "--blend")  { if (i + 2 < argc) { opt.blendT0 = float(std::atof(argv[++i]));
                                                       opt.blendT1 = float(std::atof(argv[++i])); } }
        else if (a == "--retarget-anim") opt.retargetAnim = next(opt.retargetAnim);
        else if (a == "--retarget-rot")  { if (i + 1 < argc) opt.rotDeg = float(std::atof(argv[++i])); }
        else if (a == "--size") opt.width = opt.height = next(opt.width);
        else if (a == "--anim") { if (i + 1 < argc) opt.anim = std::atoi(argv[++i]); }
        else if (a == "--anim-name") { if (i + 1 < argc) opt.animName = argv[++i]; }
        else if (a == "--actor") { if (i + 1 < argc) opt.actors.push_back(argv[++i]); }
        else if (a == "--pos") { if (i + 3 < argc) {
            float px = float(std::atof(argv[++i]));   // 分开取，别把三个 ++i 塞进一个表达式
            float py = float(std::atof(argv[++i]));
            float pz = float(std::atof(argv[++i]));
            opt.mainPos = glm::vec3(px, py, pz); } }
        else if (a == "--noitems") opt.hideItems = true;
        else if (a == "--noweapons") opt.hideWeapons = true;
        else if (a == "--cup") opt.cup = true;
        else if (a == "--hideitem") { if (i + 1 < argc) {
            std::string w = argv[++i], lw;
            for (char c : w) lw += char(std::tolower((unsigned char)c));
            gHideSubstr.push_back(lw); } }
        else if (a == "--cupscale") { if (i + 1 < argc) opt.cupScale = float(std::atof(argv[++i])); }
        else if (a == "--cupbone") { if (i + 1 < argc) opt.cupBone = argv[++i]; }
        else if (a == "--cuprot") { if (i + 3 < argc) {
            float rx = float(std::atof(argv[++i])), ry = float(std::atof(argv[++i])), rz = float(std::atof(argv[++i]));
            opt.cupRot = glm::vec3(rx, ry, rz); } }
        else if (a == "--cupoff") { if (i + 3 < argc) {
            float ox = float(std::atof(argv[++i])), oy = float(std::atof(argv[++i])), oz = float(std::atof(argv[++i]));
            opt.cupOff = glm::vec3(ox, oy, oz); } }
        else if (a == "--once") opt.once = true;
        else if (a == "--freeze") { if (i + 1 < argc) opt.freeze = float(std::atof(argv[++i])); }
        else if (a == "--lookat") { if (i + 3 < argc) {
            float lx = float(std::atof(argv[++i])), ly = float(std::atof(argv[++i])), lz = float(std::atof(argv[++i]));
            opt.lookAt = glm::vec3(lx, ly, lz); opt.lookOn = true; } }
        else if (a == "--lookk")   { if (i + 1 < argc) opt.lookK   = float(std::atof(argv[++i])); }
        else if (a == "--lookmax") { if (i + 1 < argc) opt.lookMax = float(std::atof(argv[++i])); }
        else if (a == "--lookflip"){ if (i + 1 < argc) opt.lookFlip= float(std::atof(argv[++i])); }
        else if (a == "--dance") { if (i + 1 < argc) gDanceBPM = float(std::atof(argv[++i])); }
        else if (a == "--set") { if (i + 1 < argc) opt.setName = argv[++i]; }
        else if (a == "--expose") { if (i + 1 < argc) opt.expose = float(std::atof(argv[++i])); }
        else if (a == "--rimk")   { if (i + 1 < argc) opt.rimK   = float(std::atof(argv[++i])); }
        else if (a == "--shadowtint") { if (i + 3 < argc) {
            float r = float(std::atof(argv[++i])), g = float(std::atof(argv[++i])), b = float(std::atof(argv[++i]));
            opt.shadowTint = glm::vec3(r, g, b); } }
        else if (a == "--lift") { if (i + 3 < argc) {
            float r = float(std::atof(argv[++i])), g = float(std::atof(argv[++i])), b = float(std::atof(argv[++i]));
            opt.shadowLift = glm::vec3(r, g, b); } }
        else if (a == "--line") { if (i + 1 < argc) opt.linePx = float(std::atof(argv[++i])); }
        else if (a == "--scale"){ if (i + 1 < argc) opt.scale = float(std::atof(argv[++i])); }
        else if (a == "--cam")  { if (i + 1 < argc) opt.cam = argv[++i]; }
        else if (a == "--flipv") opt.flipTexV = true;
        else if (a.size() && a[0] != '-') opt.model = a;
    }
    if (opt.model.empty()) {
        std::fprintf(stderr,
            "用法: toon_player model.glb [选项]\n"
            "  -o DIR          输出目录 (默认 frames)\n"
            "  --fps N         帧率 (默认 24)\n"
            "  --dur SEC       时长秒 (默认 4)\n"
            "  --start SEC     从动画第几秒起跳 (默认 0)\n"
            "  --yaw DEG       机位水平角 (默认 22.9)\n"
            "  --elev DEG      机位仰角 (默认 6.6)\n"
            "  --follow K      镜头跟随目标骨比例 0~1 (默认 0)\n"
            "  --followbone S  跟随骨: hips/spine/head (默认 hips)\n"
            "  --size N        正方形边长 (默认 1080)\n"
            "  --anim N        第几段动画 (默认 0)\n"
            "  --anim-name S   按名字选动画\n"
            "  --line PX       描边宽度像素 (默认 2)\n"
            "  --scale S       整体缩放\n"
            "  --cam NAME      机位运动: static/pushin/pullout/orbit/crane/drift\n"
            "  --flipv         纹理 V 轴翻转(导出器差异时用)\n");
        return 1;
    }

    // ---------- 窗口 ----------
    if (!glfwInit()) { std::fprintf(stderr, "glfwInit 失败\n"); return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);                 // 不弹窗，纯离屏
    const int W = opt.width, H = opt.height;
    GLFWwindow* win = glfwCreateWindow(W, H, "toon", nullptr, nullptr);
    if (!win) { std::fprintf(stderr, "创建窗口失败(需要 GL 3.3)\n"); glfwTerminate(); return 1; }
    glfwMakeContextCurrent(win);
    if (!gladLoadGL((GLADloadfunc)glfwGetProcAddress)) { std::fprintf(stderr, "glad 初始化失败\n"); return 1; }
    std::printf("GL: %s | %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
    // ---------- 管线 ----------
    GLuint progToon    = program(VS_SKIN,    FS_TOON);
    GLuint progDepth   = program(VS_SKIN,    FS_NONE);   // 只写深度，角色阴影 pass 用
    GLuint progDepthP  = program(VS_DEPTH,   FS_NONE);   // 布景阴影 pass，只有位置
    GLuint progOutline = program(VS_OUTLINE, FS_OUTLINE);
    GLuint progBg      = program(VS_BG,      FS_BG);
    GLuint progShadow  = program(VS_SHADOW,  FS_SHADOW);
    GLuint progGround  = program(VS_GROUND,  FS_GROUND);
    GLuint progProp    = program(VS_PROP,    FS_PROP);

    // ---------- 演员 ----------
    std::vector<Actor> actors;
    {
        Actor A;
        if (!loadActor(opt.model, opt.anim, opt.animName, A))
        { std::fprintf(stderr, "加载失败: %s\n", opt.model.c_str()); return 1; }
        A.name  = "主";
        A.cup   = opt.cup;
        A.freeze = opt.freeze;
        A.attach = opt.cup ? findNodeByName(A.sc, opt.cupBone) : -1;
        if (opt.cup && A.attach < 0) std::fprintf(stderr, "[warn] 主角找不到挂点 %s\n", opt.cupBone.c_str());
        A.hips  = actorHipsLocal(A);
        A.place = glm::translate(glm::mat4(1.f), glm::vec3(opt.mainPos.x, opt.mainPos.y, opt.mainPos.z))
                * glm::rotate(glm::mat4(1.f), glm::radians(opt.modelYaw), glm::vec3(0,1,0))
                * glm::scale(glm::mat4(1.f), glm::vec3(opt.scale))
                * glm::translate(glm::mat4(1.f), -A.hips);
        pinActorToBox(A, glm::vec3(opt.mainPos.x, opt.mainPos.y, opt.mainPos.z));
        A.tOff = opt.start;   // --start 之前解析了但没接进时间轴，这里补上
        actors.push_back(std::move(A));
    }
    for (const auto& spec : opt.actors)
    {
        auto c1 = spec.find(':');
        if (c1 == std::string::npos) { std::fprintf(stderr, "演员格式错误: %s\n", spec.c_str()); return 1; }
        std::string file = spec.substr(0, c1), rest = spec.substr(c1 + 1);
        float x = 0.f, z = 0.f, y = 0.f, yaw = 0.f, tOff = 0.f;
        float frz = -1.f; bool lookOnA = true;
        bool  cup = false;
        std::string hand = opt.cupBone;
        int   ai = opt.anim; std::string an;
        size_t pos = 0;
        while (pos <= rest.size())
        {
            auto c2 = rest.find(',', pos);
            std::string kv = rest.substr(pos, c2 == std::string::npos ? std::string::npos : c2 - pos);
            auto eq = kv.find('=');
            if (eq != std::string::npos)
            {
                std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                if      (k == "x")    x    = float(std::atof(v.c_str()));
                else if (k == "z")    z    = float(std::atof(v.c_str()));
                else if (k == "yaw")  yaw  = float(std::atof(v.c_str()));
                else if (k == "t")    tOff = float(std::atof(v.c_str()));
                else if (k == "y")    y    = float(std::atof(v.c_str()));
                else if (k == "anim") an   = v;
                else if (k == "cup")  cup  = (v == "1" || v == "true" || v == "yes");
                else if (k == "hold") frz  = float(std::atof(v.c_str()));
                else if (k == "look") lookOnA = (v != "0");
                else if (k == "hand") hand = (v == "l") ? "handslot.l" : "handslot.r";
            }
            if (c2 == std::string::npos) break;
            pos = c2 + 1;
        }
        Actor A;
        if (!loadActor(file, ai, an, A))
        { std::fprintf(stderr, "演员加载失败: %s\n", file.c_str()); return 1; }
        A.tOff  = tOff;
        A.cup   = cup;
        A.freeze = frz;
        A.look  = lookOnA;
        A.attach = cup ? findNodeByName(A.sc, hand) : -1;
        if (cup && A.attach < 0) std::fprintf(stderr, "[warn] %s 里找不到挂点 %s\n", file.c_str(), hand.c_str());
        A.name  = file.substr(file.find_last_of("/\\") + 1);
        A.hips  = actorHipsLocal(A);
        A.place = glm::translate(glm::mat4(1.f), glm::vec3(x, y, z))
                * glm::rotate(glm::mat4(1.f), glm::radians(yaw), glm::vec3(0, 1, 0))
                * glm::scale(glm::mat4(1.f), glm::vec3(opt.scale))
                * glm::translate(glm::mat4(1.f), -A.hips);
        pinActorToBox(A, glm::vec3(x, y, z));
        actors.push_back(std::move(A));
    }
    std::printf("演员 %d 人\n", int(actors.size()));
    Scene& sc = actors[0].sc;                 // 下面的老代码还是单数写法，给个别名
    std::vector<DrawItem>& items = actors[0].items;

    // 跟随机位盯的那根骨。模型骨名带前缀（mixamorig:Hips），用包含匹配；
    // 指定的骨找不到时按 hips → spine → head 的顺序兜底
    int followNode = -1;
    {
        auto low = [](const std::string& s) {
            std::string r; for (char c : s) r += char(std::tolower((unsigned char)c)); return r;
        };
        const std::string w = low(opt.followBone);
        for (int i = 0; i < int(sc.nodeName.size()); ++i)
            if (low(sc.nodeName[i]).find(w) != std::string::npos) { followNode = i; break; }
        if (followNode < 0)
            for (const char* fb : {"hips", "spine", "head"}) {
                for (int i = 0; i < int(sc.nodeName.size()); ++i)
                    if (low(sc.nodeName[i]).find(fb) != std::string::npos) { followNode = i; break; }
                if (followNode >= 0) break;
            }
    }


    // ---- 布景上传，整个舞台一次 draw ----
    if (opt.setName == "stage") { buildStage(); buildHouse(); }
    else if (opt.setName == "none") { props.clear(); }
    else                          { buildTavern(); }
    GPUMesh cupMesh;
    buildCupMesh(cupMesh);

    GLuint propVao = 0, propVbo = 0;
    glGenVertexArrays(1, &propVao);
    glGenBuffers(1, &propVbo);
    glBindVertexArray(propVao);
    glBindBuffer(GL_ARRAY_BUFFER, propVbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(props.size() * sizeof(PropVert)), props.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(PropVert), (void*)offsetof(PropVert, p));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(PropVert), (void*)offsetof(PropVert, n));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(PropVert), (void*)offsetof(PropVert, c));
    glBindVertexArray(0);
    GLuint progVig     = program(VS_BG,      FS_VIGNETTE);
    GLuint shadowVao = 0, shadowVbo = 0;
    {
        const float quad[] = { -1, -1,  1, -1,  1, 1,   -1, -1,  1, 1,  -1, 1 };
        glGenVertexArrays(1, &shadowVao);
        glBindVertexArray(shadowVao);
        glGenBuffers(1, &shadowVbo);
        glBindBuffer(GL_ARRAY_BUFFER, shadowVbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    }
    GLuint emptyVao = 0;
    glGenVertexArrays(1, &emptyVao);

    // ---------- 相机：按第 0 帧"蒙皮后"的包围盒自动取景 ----------
    glm::vec3 bmin(1e30f), bmax(-1e30f);
    for (auto& A : actors) {
        std::vector<glm::mat4> ng0;
        computeSkins(A.sc, 0.f, ng0);
        const int nNodeA = int(A.sc.rest.size());
        for (const auto& it : A.items) {
            if (opt.hideItems && it.skin < 0) continue;   // 只有蒙皮的身体，兵器/盾牌/披挂全不要
            if (opt.hideWeapons && isWeaponNode(it.name)) continue;
            if (it.skin >= 0 && !it.px.empty()) {
                const auto& sk = A.sc.skins[it.skin];
                const int n = int(it.px.size() / 3);
                const int step = std::max(1, n / 3000);
                for (int i = 0; i < n; i += step) {
                    glm::mat4 m(0.f);
                    for (int k = 0; k < 4; ++k) {
                        float w = it.pw[size_t(i) * 4 + k];
                        if (w > 0.f) m += sk.mats[it.pj[size_t(i) * 4 + k]] * w;
                    }
                    glm::vec3 p(it.px[size_t(i) * 3], it.px[size_t(i) * 3 + 1], it.px[size_t(i) * 3 + 2]);
                    glm::vec3 w3 = glm::vec3(A.place * m * glm::vec4(p, 1.f));
                    bmin = glm::min(bmin, w3);
                    bmax = glm::max(bmax, w3);
                }
            } else {
                std::vector<glm::mat4> memo(nNodeA, glm::mat4(1.f));
                std::vector<char>      done(nNodeA, 0);
                glm::mat4 gm = A.place * nodeGlobal(A.sc, A.sc.rest, it.node, memo, done);
                for (int c = 0; c < 8; ++c) {
                    glm::vec3 p((c & 1) ? it.aabbMax.x : it.aabbMin.x,
                                (c & 2) ? it.aabbMax.y : it.aabbMin.y,
                                (c & 4) ? it.aabbMax.z : it.aabbMin.z);
                    glm::vec3 w = glm::vec3(gm * glm::vec4(p, 1.f));
                    bmin = glm::min(bmin, w);
                    bmax = glm::max(bmax, w);
                }
            }
        }
    }

    // 有的导出器不做 Y-up 转换，人躺在地上。沿 z 明显比 y 长就判定为 Z-up，
    // 统一绕 X 转 -90 度扶正（(x,y,z) -> (x,z,-y)）
    glm::mat4 worldFix(1.0f);
    if ((bmax.z - bmin.z) > 1.6f * (bmax.y - bmin.y)) {
        worldFix = glm::rotate(glm::mat4(1.0f), glm::radians(-90.0f), glm::vec3(1, 0, 0));
        glm::vec3 a(bmin.x, bmin.z, -bmax.y), b(bmax.x, bmax.z, -bmin.y);
        bmin = a; bmax = b;
        std::printf("检测到 Z-up，已扶正\n");
    }

    // 站位朝向：舞者默认背对观众席，转 180 度让他正面朝着台下
    if (opt.rotY != 0.0f) {
        worldFix = glm::rotate(glm::mat4(1.0f), glm::radians(opt.rotY), glm::vec3(0, 1, 0)) * worldFix;
        glm::vec3 lo(1e9f), hi(-1e9f);
        for (int c = 0; c < 8; ++c) {
            glm::vec3 corner((c & 1) ? bmax.x : bmin.x, (c & 2) ? bmax.y : bmin.y, (c & 4) ? bmax.z : bmin.z);
            glm::vec3 q(worldFix * glm::vec4(corner, 1.0f));
            lo = glm::min(lo, q); hi = glm::max(hi, q);
        }
        bmin = lo; bmax = hi;
    }

    if (getenv("TOON_DUMPHAND")) {
        for (auto& A : actors) {
            for (int i = 0; i < int(A.sc.nodeName.size()); ++i) {
                std::string n = A.sc.nodeName[i];
                if (n.find("hand") == std::string::npos && n.find("wrist") == std::string::npos) continue;
                glm::vec3 wp = glm::vec3(A.place * worldFix * A.ng[i] * glm::vec4(0,0,0,1));
                glm::vec3 sc = glm::vec3(glm::length(glm::vec3(A.ng[i][0])), glm::length(glm::vec3(A.ng[i][1])), glm::length(glm::vec3(A.ng[i][2])));
                std::printf("  [%s] %-14s world(%.2f,%.2f,%.2f) scale(%.2f,%.2f,%.2f)\n",
                            A.name.c_str(), n.c_str(), wp.x, wp.y, wp.z, sc.x, sc.y, sc.z);
            }
        }
    }
    glm::vec3 center = (bmin + bmax) * 0.5f;
    if (opt.aimy > -900.f)  center.y = opt.aimy;
    if (opt.aimx > -9998.f) center.x = opt.aimx;
    if (opt.aimz > -9998.f) center.z = opt.aimz;
    // 按"高度/宽度里更吃画面的那个"当半径，用对角线会把人物框得太小
    float hgt = bmax.y - bmin.y;
    float wid = std::max(bmax.x - bmin.x, bmax.z - bmin.z);
    float radius = 0.5f * std::max(hgt, wid);
    float fov    = 38.0f;
    float dist0  = radius / std::tan(glm::radians(fov) * 0.5f) * 1.32f;

    // 基础机位：右前方 3/4 侧，略高于胸口
    const float yaw0  = glm::radians(opt.yawD);
    const float elev0 = glm::radians(opt.elevD);
    const glm::vec3 fwd0(std::sin(yaw0), 0.f, -std::cos(yaw0));
    const glm::vec3 right0 = glm::normalize(glm::cross(fwd0, glm::vec3(0, 1, 0)));

    std::printf("包围盒 [%.2f %.2f %.2f] ~ [%.2f %.2f %.2f], 基础景距 %.2f, 机位 %s\n",
                bmin.x, bmin.y, bmin.z, bmax.x, bmax.y, bmax.z, dist0, opt.cam.c_str());

    glm::mat4 proj = glm::perspective(glm::radians(fov), float(W) / float(H),
                                      dist0 * 0.05f, dist0 * 8.0f);

    // ---------- 离屏 MSAA 目标 ----------
    // 直接读窗口缓冲在多采样下行为不保证，走 FBO + Blit 解析，稳一点
    const int SAMPLES = 4;
    GLuint fboMS = 0, rbColor = 0, rbDepth = 0, fboRes = 0, rbOut = 0;
    glGenFramebuffers(1, &fboMS);
    glBindFramebuffer(GL_FRAMEBUFFER, fboMS);
    glGenRenderbuffers(1, &rbColor);
    glBindRenderbuffer(GL_RENDERBUFFER, rbColor);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, SAMPLES, GL_RGBA8, W, H);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbColor);
    glGenRenderbuffers(1, &rbDepth);
    glBindRenderbuffer(GL_RENDERBUFFER, rbDepth);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, SAMPLES, GL_DEPTH24_STENCIL8, W, H);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rbDepth);

    glGenFramebuffers(1, &fboRes);
    glBindFramebuffer(GL_FRAMEBUFFER, fboRes);
    glGenRenderbuffers(1, &rbOut);
    glBindRenderbuffer(GL_RENDERBUFFER, rbOut);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbOut);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        std::fprintf(stderr, "[warn] 离屏 FBO 不完整，画面可能异常\n");

    // ---------- 阴影贴图 ----------
    // 只要深度，不挂颜色附件；采样时不做任何过滤，边缘越硬越像手绘
    const int SM = 4096;
    GLuint fboSM = 0, texSM = 0;
    glGenFramebuffers(1, &fboSM);
    glGenTextures(1, &texSM);
    glBindTexture(GL_TEXTURE_2D, texSM);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, SM, SM, 0,
                 GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    { float bc[4] = {1.f, 1.f, 1.f, 1.f};
      glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, bc); }
    glBindFramebuffer(GL_FRAMEBUFFER, fboSM);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, texSM, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glBindFramebuffer(GL_FRAMEBUFFER, fboMS);

    // 舞台实灯：六盏脚灯沿台口一字排开往上打，两台吊灯压顶。
    // 位置和 buildStage() 里的灯箱一致，改布景时记得同步
    std::vector<glm::vec3> plPos, plCol, blPos, blCol;
    if (opt.setName == "stage") {
        for (int i = 0; i < 6; ++i) {
            float x = -3.0f + 1.2f * i;
            plPos.push_back(glm::vec3(x, 0.16f, -4.34f));
            plCol.push_back(glm::vec3(1.00f, 0.52f, 0.22f));
        }
        plPos.push_back(glm::vec3(-3.4f, 3.72f, 2.6f)); plCol.push_back(glm::vec3(0.95f, 0.78f, 0.55f));
        plPos.push_back(glm::vec3( 3.4f, 3.72f, 2.6f)); plCol.push_back(glm::vec3(0.95f, 0.78f, 0.55f));
        // 后侧逆光：身后左右各一盏，高位打肩和头，冷色勾边
        blPos.push_back(glm::vec3(-2.3f, 2.40f, 2.60f)); blCol.push_back(glm::vec3(0.50f, 0.66f, 1.00f));
        blPos.push_back(glm::vec3( 2.3f, 2.40f, 2.60f)); blCol.push_back(glm::vec3(0.50f, 0.66f, 1.00f));
    } else {
        // 酒馆：两盏吊灯是主光，壁炉是副光，窗口补一点冷色，别让暗部发死
        const float K = 1.90f;
        plPos.push_back(glm::vec3(-0.95f, 2.30f, 0.15f) * K); plCol.push_back(glm::vec3(1.00f, 0.74f, 0.44f));
        plPos.push_back(glm::vec3( 0.95f, 2.30f, 0.15f) * K); plCol.push_back(glm::vec3(1.00f, 0.74f, 0.44f));
        plPos.push_back(glm::vec3(-4.05f, 0.55f, 0.60f) * K); plCol.push_back(glm::vec3(1.00f, 0.46f, 0.16f));
        plPos.push_back(glm::vec3( 2.05f, 1.72f, -3.85f) * K); plCol.push_back(glm::vec3(0.42f, 0.60f, 0.90f));
    }
    const int PLN = int(plPos.size());

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glEnable(GL_MULTISAMPLE);

    // ---------- 逐帧 ----------
    mkdirp(opt.outDir.c_str());
    const int TOTAL = std::max(1, int(opt.fps * opt.dur + 0.5f));
    float clipDur = (sc.duration > 1e-3f) ? sc.duration : 1.0f;

    // ---- 动作重定向：按骨头名字把源骨架的动作搬到目标骨架上 ----
    SrcPose srcPose;
    std::vector<int> srcToDst;
    float kT = 1.0f;
    bool retargeting = false;
    int  dstHipsNode = -1;
    if (!opt.retarget.empty() && loadPoseGltf(opt.retarget.c_str(), opt.retargetAnim, srcPose)) {
        std::unordered_map<std::string, int> dstByName;
        for (size_t i = 0; i < sc.nodeName.size(); ++i)
            if (!sc.nodeName[i].empty()) dstByName[sc.nodeName[i]] = int(i);

        srcToDst.assign(srcPose.names.size(), -1);
        int matched = 0;
        for (size_t i = 0; i < srcPose.names.size(); ++i) {
            auto it = dstByName.find(srcPose.names[i]);
            if (it == dstByName.end()) {
                std::string a = retargetAlias(srcPose.names[i]);
                if (!a.empty()) it = dstByName.find(a);
            }
            if (it != dstByName.end()) { srcToDst[i] = it->second; ++matched; }
        }
        // 两套骨架尺寸不同，髋部局部位移的比值拿来当位移缩放
        auto hipsT = [](const std::vector<std::string>& nm, const std::vector<NodeTRS>& tr) {
            for (size_t i = 0; i < nm.size(); ++i)
                if (nm[i].find("Hips") != std::string::npos) return glm::length(tr[i].T);
            return 0.f;
        };
        const auto& dstNames = sc.nodeName;
        float hyS = hipsT(srcPose.names, srcPose.rest), hyD = hipsT(dstNames, sc.rest);
        if (hyS > 1e-4f && hyD > 1e-4f) kT = hyD / hyS;

        for (size_t i = 0; i < srcPose.names.size(); ++i)
            if (srcPose.names[i].find("Hips") != std::string::npos && srcToDst[i] >= 0) { dstHipsNode = srcToDst[i]; break; }

        retargeting = (matched > 8);
        clipDur = (srcPose.duration > 1e-3f) ? srcPose.duration : clipDur;
        std::printf("重定向: 对上 %d/%d 根骨, 位移比例 %.3f, 时长 %.2fs\n",
                    matched, int(srcPose.names.size()), kT, clipDur);
    }
    std::vector<glm::mat4> nodeGlobals;
    std::vector<unsigned char> px(size_t(W) * H * 3);

    // 预取 uniform 位置，别在循环里反复查字符串
    struct Loc { GLint model, viewProj, joints, light, base, shadow, rim, cam, tex, hasTex; };
    Loc lt{}, lo{}, lb{};
    lt.model = glGetUniformLocation(progToon, "uModel");
    lt.viewProj = glGetUniformLocation(progToon, "uViewProj");
    lt.joints = glGetUniformLocation(progToon, "uJoints");
    GLint ltSkinOn = glGetUniformLocation(progToon, "uSkinOn");
    GLint loSkinOn = glGetUniformLocation(progOutline, "uSkinOn");
    lt.light = glGetUniformLocation(progToon, "uLightDir");
    lt.base = glGetUniformLocation(progToon, "uBaseColor");
    lt.shadow = glGetUniformLocation(progToon, "uShadowTint");
    lt.rim = glGetUniformLocation(progToon, "uRimColor");
    lt.cam = glGetUniformLocation(progToon, "uCamPos");
    lt.tex = glGetUniformLocation(progToon, "uTex");
    lt.hasTex = glGetUniformLocation(progToon, "uHasTex");

    lo.model = glGetUniformLocation(progOutline, "uModel");
    lo.viewProj = glGetUniformLocation(progOutline, "uViewProj");
    lo.joints = glGetUniformLocation(progOutline, "uJoints");

    lb.model = glGetUniformLocation(progBg, "uTop");
    lb.viewProj = glGetUniformLocation(progBg, "uBottom");

    // 侧上方 42°，光从镜头这一侧的右上方来，影子往左后方拉长铺在木地板上
    glm::vec3 lightDir = glm::normalize(glm::vec3(-0.55f, -0.70f, 0.48f));


    glm::vec3 followBase(0.f);
    bool      followInit = false;
    glm::vec3 followOff(0.f);

    double benchRender = 0.0, benchIO = 0.0;
    for (int f = 0; f < TOTAL; ++f) {
        auto tb0 = std::chrono::steady_clock::now();
        float st = float(f) / float(opt.fps);            // 镜头自己的计时，不受动画循环影响

        // 定格到 holdUntil 再起步：姿势就是动作自己的第一帧，所以起步那一瞬间是连续的，
        // 比拿另一个角色的 idle 去混合安全——混出来容易把手指/关节混飞
        // 每个演员各走自己的时间轴；只有第一个演员可能走重定向/混合那条老路
        float t = 0.f;
        float bwNow = 1.0f;
        for (size_t ai = 0; ai < actors.size(); ++ai) {
            Actor& A = actors[ai];
            float ta = A.tOff + st;
            if (opt.holdT >= 0.0f && st < opt.holdUntil) ta = A.tOff + opt.holdT;
            else if (opt.holdT >= 0.0f)                  ta = A.tOff + opt.holdT + (st - opt.holdUntil);
            float durA = (A.sc.duration > 1e-3f) ? A.sc.duration : 1.0f;
            float tt   = std::fmod(ta, durA);
            if (opt.hold >= 0.0f) tt = std::fmod(opt.hold, durA);
            // 一个人动、其余人定格：定在动作里的某一秒，姿势比 T-pose 自然得多
            if (A.freeze >= 0.0f) tt = std::fmod(A.freeze, durA);
            // 只走一遍：走到最后一帧就停住，不再从头再来。重复挥手基本都是这条引起的
            if (opt.once && A.freeze < 0.0f) tt = std::min(tt, durA * 0.998f);
            if (ai == 0) t = tt;

            if (ai == 0 && retargeting && opt.blendT0 >= 0.0f && opt.blendT1 > opt.blendT0) {
                float bw = glm::clamp((st - opt.blendT0) / (opt.blendT1 - opt.blendT0), 0.0f, 1.0f);
                bw = bw * bw * (3.0f - 2.0f * bw);
                if (bw < 0.999f) {
                    computeSkinsRetarget(A.sc, srcPose, srcToDst, kT, tt, A.ng, dstHipsNode, opt.rotDeg);
                    std::vector<std::vector<glm::mat4>> idleMat;
                    idleMat.reserve(A.sc.skins.size());
                    for (const auto& sk : A.sc.skins) idleMat.push_back(sk.mats);
                    computeSkins(A.sc, tt, A.ng);
                    for (size_t i = 0; i < A.sc.skins.size() && i < idleMat.size(); ++i)
                        for (size_t j = 0; j < A.sc.skins[i].mats.size(); ++j)
                            A.sc.skins[i].mats[j] = blendMat(idleMat[i][j], A.sc.skins[i].mats[j], bw);
                } else {
                    computeSkins(A.sc, tt, A.ng);
                }
            }
            else if (ai == 0 && retargeting) computeSkinsRetarget(A.sc, srcPose, srcToDst, kT, tt, A.ng, dstHipsNode, opt.rotDeg);
            else                             computeSkins(A.sc, tt, A.ng);

            // 转头：只有"有人在看另一个人"的时候，动作才有来由
            if (opt.lookOn && A.look) {
                int hb = findNodeByName(A.sc, "head");
                if (hb >= 0 && hb < int(A.ng.size())) {
                    glm::vec3 hp = glm::vec3(A.place * glm::vec4(glm::vec3(A.ng[hb][3]), 1.f));
                    glm::vec3 d  = opt.lookAt - hp;
                    float flat = glm::length(glm::vec2(d.x, d.z));
                    if (flat > 0.55f) {   // 目标贴脸时方向没意义，干脆不转
                        glm::vec3 fwd = glm::normalize(glm::vec3(A.place[2]));
                        float dif = std::atan2(d.x, d.z) - std::atan2(fwd.x, fwd.z);
                        while (dif >  3.14159265f) dif -= 6.28318531f;
                        while (dif < -3.14159265f) dif += 6.28318531f;
                        float lim = glm::radians(opt.lookMax);
                        dif = glm::clamp(dif * opt.lookK * opt.lookFlip, -lim, lim);
                        computeSkinsTurn(A.sc, tt, A.ng, hb, glm::angleAxis(dif, glm::vec3(0.f, 1.f, 0.f)));
                    }
                }
            }

            if (worldFix != glm::mat4(1.0f))
                for (auto& sk : A.sc.skins)
                    for (auto& m : sk.mats) m = worldFix * m;
        }
        nodeGlobals = actors[0].ng;      // 老代码仍按单数写法用这个

        if (f == 0 && std::getenv("TOON_DEBUG"))
        {
            const char* want[5] = {"hips", "foot.l", "foot.r", "head", "spine"};
            for (auto& A : actors)
            {
                std::printf("[%s] place(%.2f,%.2f,%.2f) hipsLocal(%.2f,%.2f,%.2f) ", A.name.c_str(), A.place[3][0], A.place[3][1], A.place[3][2],  A.name.c_str(), A.hips.x, A.hips.y, A.hips.z);
                for (int w = 0; w < 5; ++w)
                {
                    int ni = -1;
                    for (int k = 0; k < int(A.sc.nodeName.size()); ++k)
                        if (A.sc.nodeName[k] == want[w]) { ni = k; break; }
                    if (ni < 0) { std::printf("%s=? ", want[w]); continue; }
                    glm::vec3 p = glm::vec3(A.place * A.ng[ni] * glm::vec4(0,0,0,1));
                    std::printf("%s(%.2f,%.2f,%.2f) ", want[w], p.x, p.y, p.z);
                }
                std::printf("\n");
            }
        }

        // ---------- 本帧机位 ----------
        // 全部用 smoothstep 缓入缓出，匀速推轨看着像机器臂，不像摄影师
        float uu = (TOTAL > 1) ? float(f) / float(TOTAL - 1) : 0.0f;
        float e  = uu * uu * (3.0f - 2.0f * uu);

        float yaw  = yaw0, elev = elev0, dd = dist0;
        glm::vec3 aim = center;
        
        if      (opt.cam == "pushin") {                       // 缓推特写
            dd   = dist0 * (1.26f - 0.20f * e);
            aim += glm::vec3(0.0f, radius * 0.13f * e, 0.0f);
        } else if (opt.cam == "pullout") {                    // 拉远，交代空间
            dd   = dist0 * (0.86f + 0.28f * e);
        } else if (opt.cam == "orbit") {                      // 绕半个身位
            yaw  = yaw0 + (-0.38f + 0.76f * e);
            dd   = dist0 * (1.02f - 0.06f * e);
        } else if (opt.cam == "crane") {                       // 低机位升起
            elev = -0.09f + 0.20f * e;
            dd   = dist0 * (1.06f - 0.06f * e);
        } else if (opt.cam == "intro") {
            // 开场长镜头：先在台上侧后方回头拍观众席，再绕回舞台，最后慢慢推到人。
            // 关键帧按秒写死，中间用 smoothstep 过渡——匀速摇臂像机器,缓入缓出才像人扛着机器走
            struct CamK { float t, yaw, elev, dist, ax, ay, az; };
            // 1 = 台上回望观众席；2 = 从高处斜落到人身上，然后按住不动等他起舞
            static const CamK K1[] = {
                {0.0f, 2.322f, 0.078f,  9.6f, -1.20f, 1.30f, -7.9f},
                {3.4f, 2.269f, 0.096f,  8.9f, -1.60f, 1.34f, -8.0f},
            };
            static const CamK K2[] = {
                { 0.0f, 0.090f, 0.454f, 12.5f, 0.00f, 1.15f, 0.95f},
                { 4.7f, 0.105f, 0.096f,  5.0f, 0.00f, 1.05f, 0.55f},
                { 5.6f, 0.105f, 0.087f,  4.85f,0.00f, 1.05f, 0.55f},
                { 7.4f, 0.122f, 0.070f,  4.60f,0.00f, 1.05f, 0.50f},
                {13.4f,-0.240f, 0.105f,  6.20f,0.00f, 1.05f, 0.35f},
            };
            const CamK* KF = (opt.kfSet == 2) ? K2 : K1;
            const int NK = (opt.kfSet == 2) ? 5 : 2;
            int i0 = 0;
            while (i0 < NK - 2 && st > KF[i0 + 1].t) ++i0;
            float u = glm::clamp((st - KF[i0].t) / std::max(0.001f, KF[i0 + 1].t - KF[i0].t), 0.0f, 1.0f);
            u = u * u * (3.0f - 2.0f * u);
            const CamK& A = KF[i0];
            const CamK& B = KF[i0 + 1];
            yaw  = glm::mix(A.yaw,  B.yaw,  u);
            elev = glm::mix(A.elev, B.elev, u);
            dd   = glm::mix(A.dist, B.dist, u);
            aim  = glm::vec3(glm::mix(A.ax, B.ax, u), glm::mix(A.ay, B.ay, u), glm::mix(A.az, B.az, u));
        } else if (opt.cam == "drift") {                       // 极轻微的手持漂移，只有呼吸感
            yaw  = yaw0 + 0.035f * std::sin(uu * 6.2f);
            elev = elev0 + 0.012f * std::sin(uu * 4.1f + 1.0f);
            dd   = dist0 * (1.02f - 0.05f * e);
        }

        // 舞台灯渐亮：0 是黑场，1 是满亮
        float plGain = 1.0f;
        if (opt.plT0 >= 0.0f && opt.plT1 > opt.plT0) {
            float pg = glm::clamp((st - opt.plT0) / (opt.plT1 - opt.plT0), 0.0f, 1.0f);
            plGain = pg * pg * (3.0f - 2.0f * pg);
        }

        // 舞蹈有位移/起伏，机位跟目标骨平移，避免人物走出画框。
        // 跟的是骨头世界坐标，三轴都跟；低通平滑滤掉动作高频抖动，跟太快反而像机器臂。
        if (opt.follow > 0.0f && bwNow >= 0.999f && followNode >= 0) {
            Actor& M = actors[0];
            glm::vec3 bp = glm::vec3(M.place * glm::vec4(glm::vec3(M.ng[followNode][3]), 1.f));
            if (!followInit) { followBase = bp; followInit = true; }
            glm::vec3 want = (bp - followBase) * opt.follow;
            followOff += (want - followOff) * 0.28f;
            aim += followOff;
        }

        // 先认 --dist 给的实际米数，再叠推镜倍率；两个一起给时以前是 zoomend 把 dist 吃掉了
        if (opt.distOver > 0.0f) dd = opt.distOver;
        if (opt.zoomEnd > 0.0f) dd *= glm::mix(opt.zoom, opt.zoomEnd, e);
        else                    dd *= opt.zoom;

        glm::vec3 camDir(std::sin(yaw) * std::cos(elev), std::sin(elev), -std::cos(yaw) * std::cos(elev));
        glm::vec3 camPos = aim + camDir * dd;
        glm::mat4 view     = glm::lookAt(camPos, aim, glm::vec3(0, 1, 0));
        glm::mat4 viewProj = proj * view;

        // ---------- 阴影 pass ----------
        glm::vec3 Ldir = glm::normalize(-lightDir);
        float ext = 9.0f;                       // 整个台子都进阴影框，柱子才有长影子
        glm::vec3 sCenter(0.0f, bmin.y + 1.2f, 1.2f);
        glm::vec3 center_snapped = sCenter;
        glm::vec3 sEye = sCenter + Ldir * (ext * 4.0f);
        glm::mat4 lightView = glm::lookAt(sEye, sCenter, glm::vec3(0, 1, 0));
        // 阴影中心按纹素对齐，机位一动影子不会爬边
        {
            float texel = 2.0f * ext / float(SM);
            glm::vec3 cLS(lightView * glm::vec4(sCenter, 1.0f));
            cLS.x = std::floor(cLS.x / texel + 0.5f) * texel;
            cLS.y = std::floor(cLS.y / texel + 0.5f) * texel;
            center_snapped = glm::vec3(glm::inverse(lightView) * glm::vec4(cLS, 1.0f));
        }
        glm::mat4 lightProj = glm::ortho(-ext, ext, -ext, ext, 0.1f, ext * 8.0f);
        glm::mat4 lightVP   = lightProj * lightView;
        if (opt.shadow) {
            glBindFramebuffer(GL_FRAMEBUFFER, fboSM);
            glViewport(0, 0, SM, SM);
            glClear(GL_DEPTH_BUFFER_BIT);
            glUseProgram(progDepth);
            // 这一行漏了整整几版：uSkinOn 默认 0，阴影 pass 里 skin 就退化成单位阵，
            // 地面上的影子永远停在绑定姿势（T-pose 张手），完全不跟动作变。
            // 角色只投不接之后，这个 bug 只剩影子形状能暴露它。
            glUniform1f(glGetUniformLocation(progDepth, "uSkinOn"), float(opt.skinOn));
            glUniformMatrix4fv(glGetUniformLocation(progDepth, "uViewProj"), 1, GL_FALSE, glm::value_ptr(lightVP));
            glEnable(GL_POLYGON_OFFSET_FILL);
            glPolygonOffset(2.0f, 4.0f);
            for (auto& A : actors)
            for (const auto& it : A.items)
            {
                if (opt.hideItems && it.skin < 0) continue;
                if (opt.hideWeapons && isWeaponNode(it.name)) continue;
                // 蒙皮矩阵已经在世界空间里了，这里只叠演员的放置矩阵
                glm::mat4 gm = (it.skin >= 0) ? A.place : A.place * worldFix * A.ng[it.node];
                glUniformMatrix4fv(glGetUniformLocation(progDepth, "uModel"), 1, GL_FALSE, glm::value_ptr(gm));
                if (it.skin >= 0) {
                    const auto& sk = A.sc.skins[it.skin];
                    int n = std::min(int(sk.mats.size()), MAX_JOINTS);
                    if (n > 0) glUniformMatrix4fv(glGetUniformLocation(progDepth, "uJoints"), n, GL_FALSE, glm::value_ptr(sk.mats[0]));
                }
                glBindVertexArray(it.gpu.vao);
                glDrawElements(GL_TRIANGLES, it.gpu.indexCount, GL_UNSIGNED_INT, nullptr);
            }
            // 布景也进阴影贴图：立柱在木地板上拖出长影子，光才有来向
            glUseProgram(progDepthP);
            glUniformMatrix4fv(glGetUniformLocation(progDepthP, "uViewProj"), 1, GL_FALSE, glm::value_ptr(lightVP));
            glBindVertexArray(propVao);
            if (gFloorBegin > 0)
                glDrawArrays(GL_TRIANGLES, 0, GLsizei(gFloorBegin));
            size_t after = gFloorBegin + gFloorCount;
            if (gLampBegin > after)
                glDrawArrays(GL_TRIANGLES, GLint(after), GLsizei(gLampBegin - after));

            glDisable(GL_POLYGON_OFFSET_FILL);
        }

        glBindFramebuffer(GL_FRAMEBUFFER, fboMS);
        glViewport(0, 0, W, H);
        glDisable(GL_DEPTH_TEST);

        // Pass 0：背景渐变
        glUseProgram(progBg);
        glUniform3f(lb.model,    0.015f, 0.025f, 0.075f);   // 天顶
        glUniform3f(lb.viewProj, 0.10f, 0.13f, 0.24f);      // 地平线残光
        glm::mat4 invVP = glm::inverse(viewProj);
        glUniformMatrix4fv(glGetUniformLocation(progBg, "uInvVP"), 1, GL_FALSE, glm::value_ptr(invVP));
        glUniform3fv(glGetUniformLocation(progBg, "uCamPos"), 1, glm::value_ptr(camPos));
        glBindVertexArray(emptyVao);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        glEnable(GL_DEPTH_TEST);
        glClear(GL_DEPTH_BUFFER_BIT);

        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, texSM);

        // Pass 0.4：地面（远景化开，给角色一个落脚的空间）
        {
            glUseProgram(progGround);
            glUniformMatrix4fv(glGetUniformLocation(progGround, "uViewProj"), 1, GL_FALSE, glm::value_ptr(viewProj));
            glUniform3f(glGetUniformLocation(progGround, "uCenter"), center.x, bmin.y - 0.06f, center.z);
            glUniform1f(glGetUniformLocation(progGround, "uSize"), radius * 26.0f);
            glUniform3f(glGetUniformLocation(progGround, "uNear"), 0.13f, 0.15f, 0.24f);
            glUniform3f(glGetUniformLocation(progGround, "uFar"),  0.04f, 0.05f, 0.11f);
            glUniform2f(glGetUniformLocation(progGround, "uCenterXZ"), center.x, center.z);
            glUniform1f(glGetUniformLocation(progGround, "uRadius"), radius * 2.2f);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDisable(GL_CULL_FACE);
            glBindVertexArray(shadowVao);          // 复用那张单位方片
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glEnable(GL_CULL_FACE);
            glDisable(GL_BLEND);
        }

        // Pass 0.45：布景（舞台、红幕、灯具）
        {
            glUseProgram(progProp);
            glUniformMatrix4fv(glGetUniformLocation(progProp, "uViewProj"), 1, GL_FALSE, glm::value_ptr(viewProj));
            glUniform1f(glGetUniformLocation(progProp, "uTime"), st);
            glUniform3fv(glGetUniformLocation(progProp, "uLightDir"), 1, glm::value_ptr(lightDir));
            glUniform3fv(glGetUniformLocation(progProp, "uCamPos"), 1, glm::value_ptr(camPos));
            glUniform3f(glGetUniformLocation(progProp, "uRimColor"), 0.45f, 0.62f, 1.0f);
            glUniform3fv(glGetUniformLocation(progProp, "uShadowTint"), 1, glm::value_ptr(opt.shadowTint));
            glUniform3f(glGetUniformLocation(progProp, "uFogColor"), 0.05f, 0.06f, 0.12f);
            glUniform1f(glGetUniformLocation(progProp, "uFogNear"), dist0 * 3.4f);
            glUniform1f(glGetUniformLocation(progProp, "uFogFar"),  dist0 * 7.0f);
            glUniformMatrix4fv(glGetUniformLocation(progProp, "uLightVP"), 1, GL_FALSE, glm::value_ptr(lightVP));
            glUniform1i(glGetUniformLocation(progProp, "uShadowMap"), 1);
            glUniform1f(glGetUniformLocation(progProp, "uShadowOn"), opt.shadow ? 1.0f : 0.0f);
            glUniform3fv(glGetUniformLocation(progProp, "uPLpos[0]"), PLN, (const GLfloat*)plPos.data());
            glUniform3fv(glGetUniformLocation(progProp, "uPLcol[0]"), PLN, (const GLfloat*)plCol.data());
            glUniform1i(glGetUniformLocation(progProp, "uPLn"), PLN);
            glUniform1f(glGetUniformLocation(progProp, "uPLgain"), plGain);
            glBindVertexArray(propVao);
            glDrawArrays(GL_TRIANGLES, 0, GLsizei(props.size()));
        }

        // Pass 0.5：地面接触阴影（跟胯骨走，跑起来不会"飘"）
        {
            glm::vec3 hip = glm::vec3(nodeGlobals[sc.skins.empty() ? 0 : sc.skins[0].jointNode[0]][3]) * opt.scale;
            glUseProgram(progShadow);
            glUniformMatrix4fv(glGetUniformLocation(progShadow, "uViewProj"), 1, GL_FALSE, glm::value_ptr(viewProj));
            glUniform3f(glGetUniformLocation(progShadow, "uCenter"), hip.x, bmin.y + 0.004f, hip.z);
            glUniform2f(glGetUniformLocation(progShadow, "uRadius"), wid * 0.50f, wid * 0.50f);
            glUniform1f(glGetUniformLocation(progShadow, "uAlpha"), opt.shadow ? 0.18f : 0.42f);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthMask(GL_FALSE);
            glDisable(GL_CULL_FACE);
            glBindVertexArray(shadowVao);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glEnable(GL_CULL_FACE);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
        }

        // Pass 1：描边（只画背面外扩）
        glUseProgram(progOutline);
        glCullFace(GL_FRONT);
        glUniformMatrix4fv(lo.viewProj, 1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform2f(glGetUniformLocation(progOutline, "uViewport"), float(W), float(H));
        glUniform1f(glGetUniformLocation(progOutline, "uWidthPx"), opt.linePx);
        glUniform3fv(glGetUniformLocation(progOutline, "uCamPos"), 1, glm::value_ptr(camPos));
        glUniform1f(glGetUniformLocation(progOutline, "uRefDist"), 2.4f);
        glUniform1f(loSkinOn, opt.skinOn ? 1.0f : 0.0f);
        glUniform3f(glGetUniformLocation(progOutline, "uOutlineColor"), 0.10f, 0.09f, 0.14f);

        for (auto& A : actors)
        for (const auto& it : A.items) {
            if (opt.hideItems && it.skin < 0) continue;   // 只有蒙皮的身体，兵器/盾牌/披挂全不要
            if (opt.hideWeapons && isWeaponNode(it.name)) continue;
            glm::mat4 gm = (it.skin >= 0) ? A.place : A.place * worldFix * A.ng[it.node];
            glUniformMatrix4fv(lo.model, 1, GL_FALSE, glm::value_ptr(gm));
            if (it.skin >= 0) {
                const auto& sk = A.sc.skins[it.skin];
                int n = std::min(int(sk.mats.size()), MAX_JOINTS);
                if (n > 0) glUniformMatrix4fv(lo.joints, n, GL_FALSE, glm::value_ptr(sk.mats[0]));
            }
            glBindVertexArray(it.gpu.vao);
            glDrawElements(GL_TRIANGLES, it.gpu.indexCount, GL_UNSIGNED_INT, nullptr);
        }

        // Pass 2：主体
        glUseProgram(progToon);
        glCullFace(GL_BACK);
        glUniformMatrix4fv(lt.viewProj, 1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform3fv(lt.light, 1, glm::value_ptr(lightDir));
        glUniform1f(ltSkinOn, opt.skinOn ? 1.0f : 0.0f);
        glUniform3fv(lt.shadow, 1, glm::value_ptr(opt.shadowTint));
        glUniform3fv(glGetUniformLocation(progToon, "uShadowLift"), 1, glm::value_ptr(opt.shadowLift));
        glUniform1f(glGetUniformLocation(progToon, "uRimK"),   opt.rimK);
        glUniform1f(glGetUniformLocation(progToon, "uExpose"), opt.expose);
        glUniform3f(glGetUniformLocation(progToon, "uBounceColor"), 1.00f, 0.66f, 0.40f);
        glUniform1f(glGetUniformLocation(progToon, "uBounce"), opt.bounce);
        glUniform3f(lt.rim, 0.62f, 0.78f, 1.0f);
        glUniform1f(glGetUniformLocation(progToon, "uSpec"), 0.20f);
        glUniform1f(glGetUniformLocation(progToon, "uBands"), float(opt.bands));
        glUniformMatrix4fv(glGetUniformLocation(progToon, "uLightVP"), 1, GL_FALSE, glm::value_ptr(lightVP));
        glUniform1i(glGetUniformLocation(progToon, "uShadowMap"), 1);
        glUniform1f(glGetUniformLocation(progToon, "uShadowOn"), opt.shadow ? 1.0f : 0.0f);
        glUniform1f(glGetUniformLocation(progToon, "uCrease"), opt.crease);
        glUniform3fv(glGetUniformLocation(progToon, "uPLpos[0]"), PLN, (const GLfloat*)plPos.data());
        glUniform3fv(glGetUniformLocation(progToon, "uPLcol[0]"), PLN, (const GLfloat*)plCol.data());
        glUniform1i(glGetUniformLocation(progToon, "uPLn"), PLN);
        glUniform1f(glGetUniformLocation(progToon, "uPLgain"), plGain);
        glUniform3fv(glGetUniformLocation(progToon, "uBLpos[0]"), int(blPos.size()), (const GLfloat*)blPos.data());
        glUniform3fv(glGetUniformLocation(progToon, "uBLcol[0]"), int(blCol.size()), (const GLfloat*)blCol.data());
        glUniform1i(glGetUniformLocation(progToon, "uBLn"), int(blPos.size()));
        glUniform1f(glGetUniformLocation(progToon, "uGroundY"), bmin.y);
        glUniform3fv(lt.cam, 1, glm::value_ptr(camPos));
        glUniform1i(lt.tex, 0);

        for (auto& A : actors)
        for (const auto& it : A.items) {
            if (opt.hideItems && it.skin < 0) continue;   // 只有蒙皮的身体，兵器/盾牌/披挂全不要
            if (opt.hideWeapons && isWeaponNode(it.name)) continue;
            glm::mat4 gm = (it.skin >= 0) ? A.place : A.place * worldFix * A.ng[it.node];
            glUniformMatrix4fv(lt.model, 1, GL_FALSE, glm::value_ptr(gm));
            if (it.skin >= 0) {
                const auto& sk = A.sc.skins[it.skin];
                int n = std::min(int(sk.mats.size()), MAX_JOINTS);
                if (n > 0) glUniformMatrix4fv(lt.joints, n, GL_FALSE, glm::value_ptr(sk.mats[0]));
            }
            glm::vec4 base(0.78f, 0.78f, 0.78f, 1.f);
            GLuint tex = 0;
            if (it.material >= 0 && it.material < int(A.mats.size())) {
                base = A.mats[it.material].base;
                tex  = A.mats[it.material].tex;
            }
            glUniform3f(lt.base, base.r, base.g, base.b);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, tex);
            glUniform1f(lt.hasTex, tex ? 1.0f : 0.0f);
            glBindVertexArray(it.gpu.vao);
            glDrawElements(GL_TRIANGLES, it.gpu.indexCount, GL_UNSIGNED_INT, nullptr);
        }

        // 手上的杯子：挂到 handslot 骨上，权重压到 0 号骨，画之前把 0 号换成单位阵
        for (auto& A : actors) {
            if (!A.cup || A.attach < 0) continue;
            glm::mat4 gm = A.place * worldFix * A.ng[A.attach]
                         * glm::translate(glm::mat4(1.f), opt.cupOff)
                         * glm::rotate(glm::mat4(1.f), glm::radians(opt.cupRot.x), glm::vec3(1,0,0))
                         * glm::rotate(glm::mat4(1.f), glm::radians(opt.cupRot.y), glm::vec3(0,1,0))
                         * glm::rotate(glm::mat4(1.f), glm::radians(opt.cupRot.z), glm::vec3(0,0,1))
                         * glm::scale(glm::mat4(1.f), glm::vec3(opt.cupScale));
            glUniformMatrix4fv(lt.model, 1, GL_FALSE, glm::value_ptr(gm));
            {
                glm::mat4 I(1.f);
                glUniformMatrix4fv(lt.joints, 1, GL_FALSE, glm::value_ptr(I));
            }
            glUniform3f(lt.base, 0.40f, 0.31f, 0.23f);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, 0);
            glUniform1f(lt.hasTex, 0.0f);
            glDisable(GL_CULL_FACE);
            glBindVertexArray(cupMesh.vao);
            glDrawElements(GL_TRIANGLES, cupMesh.indexCount, GL_UNSIGNED_INT, nullptr);
            glEnable(GL_CULL_FACE);
        }

        // Pass 3：暗角（乘法混合，压边收视线）
        {
            glUseProgram(progVig);
            glUniform1f(glGetUniformLocation(progVig, "uStrength"), 0.16f);
            glDisable(GL_DEPTH_TEST);
            glEnable(GL_BLEND);
            glBlendFunc(GL_DST_COLOR, GL_ZERO);
            glBindVertexArray(emptyVao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_BLEND);
            glEnable(GL_DEPTH_TEST);
        }

        // 解析到单采样 FBO 再读回
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fboMS);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fboRes);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, fboRes);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, W, H, GL_RGB, GL_UNSIGNED_BYTE, px.data());
        glFinish();
        auto tb1 = std::chrono::steady_clock::now();
        benchRender += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
        stbi_flip_vertically_on_write(1);

        if (!opt.bench) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/frame_%04d.png", opt.outDir.c_str(), f);
            if (!stbi_write_png(path, W, H, 3, px.data(), W * 3))
                std::fprintf(stderr, "写 %s 失败\n", path);
        }
        auto tb2 = std::chrono::steady_clock::now();
        benchIO += std::chrono::duration<double, std::milli>(tb2 - tb1).count();

        if (f % 12 == 0 || f == TOTAL - 1)
            std::printf("  frame %d/%d  t=%.2fs\n", f, TOTAL, t);
    }

    if (opt.bench) {
        std::printf("\n[BENCH] %dx%d shadow=%d skin=%d  frame=%d\n", W, H, opt.shadow, opt.skinOn, TOTAL);
        std::printf("[BENCH] 渲染 %.3f ms/frame   写盘 %.3f ms/frame\n",
                    benchRender / TOTAL, benchIO / TOTAL);
    }
    std::printf("\n完成: %d 帧 -> %s\n合成视频:\n  ffmpeg -y -framerate %d -i %s/frame_%%04d.png "
                "-c:v libx264 -pix_fmt yuv420p -crf 18 out.mp4\n",
                TOTAL, opt.outDir.c_str(), opt.fps, opt.outDir.c_str());

    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
