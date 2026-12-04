# Unity6支持DispatchRaysIndex

## 🧑‍💻 User

DispatchRaysIndex unity6支持吗

---
## 😀 默认助手 (7)

## 结论

**支持。** Unity 6（6000.x）保留了 DXR 风格的光线追踪着色器管线，`DispatchRaysIndex()` 就是 DXR 标准内建函数，写在 `[shader("raygeneration")]` 里可以直接使用，它返回 `uint3`，即这次 `Dispatch` 的三维索引。

不过它**只在 Ray Generation 里有效**：在 compute、片元、closest-hit、miss 里使用会编译报错或结果未定义，这是 DXR 规范本身决定的，与 Unity 无关。

## 使用前提

| 项目 | 要求 |
|---|---|
| 图形 API | 仅 D3D12（Windows）、Xbox Series、PS5；**Metal / Vulkan / 移动端不支持** |
| 运行时检查 | `SystemInfo.supportsRayTracing == true` |
| 着色器入口 | `.raytrace` 资源文件与 `#pragma raytracing <平铺名>` |
| 调用方式 | 只能使用 `RayTracingShader.Dispatch(...)`，不能靠相机自动渲染 |
| C# API | `UnityEngine.Rendering` 下的 `RayTracingShader`、`RayTracingAccelerationStructure` |

## 最小示例

```hlsl
// RTTest.raytrace
#pragma raytracing Test          // 这个名字要和 C# 里 SetRayTracingShaderPass 一致

RaytracingAccelerationStructure _AccelStruct;

struct RayPayload { float4 color; };

[shader("raygeneration")]
void MyRayGen()
{
    uint3 idx = DispatchRaysIndex();       // 当前像素索引（uint3）
    uint3 dim = DispatchRaysDimensions();  // Dispatch 的总维度

    float2 uv = (idx.xy + 0.5) / float2(dim.xy);   // $uv \in (0,1)$
    float3 dir = normalize(float3(uv * 2 - 1, 1));

    RayDesc ray;
    ray.Origin    = _WorldSpaceCameraPos;
    ray.Direction = dir;
    ray.TMin      = 0.001;
    ray.TMax      = 1000.0;

    RayPayload payload = (RayPayload)0;
    TraceRay(_AccelStruct, RAY_FLAG_CULL_BACK_FACING_TRIANGLES,
             0xFF, 0, 1, 0, ray, payload);
}

[shader("miss")]
void MyMiss(inout RayPayload payload : SV_RayPayload) { payload.color = 0; }
```

```csharp
// C# 侧
if (!SystemInfo.supportsRay Tracing) { /* 提示不支持 */ }

var cmd = new CommandBuffer();
cmd.BuildRayTracingAccelerationStructure(rtAS);
cmd.SetRayTracingShaderPass(rtShader, "Test");
cmd.SetRayTracingAccelerationStructure(rtShader, "_AccelStruct", rtAS);
cmd.Dispatch(rtShader, "MyRayGen", width, height, 1);   // 这里的 width/height 就是 DispatchRaysDimensions
Graphics.ExecuteCommandBuffer(cmd);
```

## 常见注意事项

<details>
<summary>点开看容易失败的地方</summary>

1. **`SetRayTracingShaderPass` 的名字必须与 `#pragma raytracing` 后面的名字一致**：两边只要不一致，就会报“找不到 pass”或什么都不渲染。
2. **`Dispatch` 的宽高就是 `DispatchRaysDimensions()`**。它和 `_ScreenParams` 无关，也不代表屏幕分辨率；如果在 render scale 或超分链路里，会差一个比例。
3. **需要手动做 Dispatch**。Built-in 用 `CommandBuffer` 即可；URP 要放进 Renderer Feature；HDRP 走 Custom Pass，或干脆使用 HDRP 自带的 Ray Tracing 管线。Unity 不会把它自动挂到相机上。
4. **`_CameraDepthTexture`、`_ScreenParams` 等内置变量在 raygen 里不一定可靠**，需要手动 `SetRayTracingTextureParam` / `SetGlobalFloat` 传进去。
5. **需要通过 `RayTracingAccelerationStructure` 走 RTAS**，先执行 `BuildRayTracingAccelerationStructure`（每帧或几何变化时），直接传 mesh 不行。
6. **如果需要在 compute 或像素着色器里发射射线**，也就是 inline ray tracing / `RayQuery`，这条路不在 `DispatchRaysIndex` 的范畴里；Unity 6 的公开入口目前仍是 `.raytrace` 的 raygen→hit/miss 管线。若你的 6.x 版本已提供 inline RT，以该版本 Release Notes 为准。

</details>

如果你是在某个具体版本遇到**编译报错**，例如 `undeclared identifier 'DispatchRaysIndex'`，那通常不是不支持，而是：文件没有使用 `.raytrace` 扩展名、没有 `#pragma raytracing`，或者着色器被作为普通 shader 编译了。请把报错信息贴出来，我帮你定位。
