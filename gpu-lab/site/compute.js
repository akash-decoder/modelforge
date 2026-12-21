// One invocation per (query, reference) pair. Inputs contain 64 integer pixels per row.
export const N = 1437,
  M = 360,
  D = 64;
export function cpu(q, db) {
  const out = new Uint32Array((q.length / D) * N);
  for (let i = 0; i < q.length; i += D) {
    for (let j = 0; j < N; j++) {
      let sum = 0;
      for (let k = 0; k < D; k++) {
        const diff = q[i + k] - db[j * D + k];
        sum += diff * diff;
      }
      out[(i / D) * N + j] = sum;
    }
  }
  return out;
}
export function nearest(distances, k) {
  return Array.from(distances.keys())
    .sort((a, b) => distances[a] - distances[b] || a - b)
    .slice(0, k);
}
export function vote(indices, labels) {
  const tally = new Uint32Array(10);
  for (const j of indices) tally[labels[j]]++;
  const count = Math.max(...tally);
  return { value: tally.indexOf(count), count };
}
export const wgsl = `
@group(0) @binding(0) var<storage,read> queries:array<u32>;
@group(0) @binding(1) var<storage,read> refs:array<u32>;
@group(0) @binding(2) var<storage,read_write> outputD:array<u32>;
@compute @workgroup_size(16,8)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 if(gid.x>=1437u || gid.y>=360u){return;}
 var sum=0u;
 for(var k=0u;k<64u;k++){
   let diff=i32(queries[gid.y*64u+k])-i32(refs[gid.x*64u+k]);
   sum+=u32(diff*diff);
 }
 outputD[gid.y*1437u+gid.x]=sum;
}`;
export async function webgpu(q, db) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw Error("No WebGPU adapter");
  const device = await adapter.requestDevice();
  try {
    let lost = false;
    device.lost.then(() => {
      lost = true;
    });
    const mod = device.createShaderModule({ code: wgsl });
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: mod, entryPoint: "main" },
    });
    const U = GPUBufferUsage,
      size = M * N * 4;
    function input(arr) {
      const b = device.createBuffer({
        size: arr.length * 4,
        usage: U.STORAGE | U.COPY_DST,
      });
      device.queue.writeBuffer(b, 0, new Uint32Array(arr));
      return b;
    }
    const out = device.createBuffer({ size, usage: U.STORAGE | U.COPY_SRC });
    const read = device.createBuffer({ size, usage: U.MAP_READ | U.COPY_DST });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [input(q), input(db), out].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    return {
      name: "WebGPU",
      detail: adapter.info?.isFallbackAdapter
        ? "Fallback adapter · WGSL"
        : "WGSL compute",
      close: () => device.destroy(),
      run: async () => {
        if (lost) throw Error("WebGPU device lost");
        const encoder = device.createCommandEncoder(),
          pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 8));
        pass.end();
        encoder.copyBufferToBuffer(out, 0, read, 0, size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        try {
          return new Uint32Array(read.getMappedRange().slice(0));
        } finally {
          read.unmap();
        }
      },
    };
  } catch (e) {
    device.destroy();
    throw e;
  }
}
export const glsl = `#version 300 es
precision highp float;
precision highp int;
uniform highp usampler2D queries;
uniform highp usampler2D refs;
layout(location=0) out highp uint distance2;
void main(){
 ivec2 pos=ivec2(gl_FragCoord.xy);
 uint sum=0u;
 for(int k=0;k<64;k++){
  int diff=int(texelFetch(queries,ivec2(k,pos.y),0).r)
          -int(texelFetch(refs,ivec2(k,pos.x),0).r);
  sum+=uint(diff*diff);
 }
 distance2=sum;
}`;
export function webgl(q, db) {
  const canvas = document.createElement("canvas");
  const g = canvas.getContext("webgl2", { antialias: false, depth: false });
  if (!g) throw Error("WebGL 2 unavailable");
  const close = () => g.getExtension("WEBGL_lose_context")?.loseContext();
  try {
    const program = g.createProgram();
    function shader(type, src) {
      const s = g.createShader(type);
      g.shaderSource(s, src);
      g.compileShader(s);
      if (!g.getShaderParameter(s, g.COMPILE_STATUS))
        throw Error(g.getShaderInfoLog(s));
      g.attachShader(program, s);
    }
    shader(
      g.VERTEX_SHADER,
      `#version 300 es
 void main(){
 vec2 v=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 gl_Position=vec4(v*2.0-1.0,0,1);
 }`,
    );
    shader(g.FRAGMENT_SHADER, glsl);
    g.linkProgram(program);
    if (!g.getProgramParameter(program, g.LINK_STATUS))
      throw Error(g.getProgramInfoLog(program));
    g.useProgram(program);
    function tex(unit, w, h, bytes) {
      g.activeTexture(g.TEXTURE0 + unit);
      const t = g.createTexture();
      g.bindTexture(g.TEXTURE_2D, t);
      for (const f of [g.TEXTURE_MIN_FILTER, g.TEXTURE_MAG_FILTER])
        g.texParameteri(g.TEXTURE_2D, f, g.NEAREST);
      g.texImage2D(
        g.TEXTURE_2D,
        0,
        bytes ? g.R8UI : g.R32UI,
        w,
        h,
        0,
        g.RED_INTEGER,
        bytes ? g.UNSIGNED_BYTE : g.UNSIGNED_INT,
        bytes,
      );
      return t;
    }
    tex(0, D, M, q);
    tex(1, D, N, db);
    g.uniform1i(g.getUniformLocation(program, "queries"), 0);
    g.uniform1i(g.getUniformLocation(program, "refs"), 1);
    const out = tex(2, N, M, null);
    g.bindFramebuffer(g.FRAMEBUFFER, g.createFramebuffer());
    g.framebufferTexture2D(
      g.FRAMEBUFFER,
      g.COLOR_ATTACHMENT0,
      g.TEXTURE_2D,
      out,
      0,
    );
    if (g.checkFramebufferStatus(g.FRAMEBUFFER) !== g.FRAMEBUFFER_COMPLETE)
      throw Error("R32UI target unavailable");
    g.viewport(0, 0, N, M);
    // Read the implementation format on drivers that expose only RGBA integer reads.
    const single =
      g.getParameter(g.IMPLEMENTATION_COLOR_READ_FORMAT) === g.RED_INTEGER;
    const buffer = single ? null : new Uint32Array(M * N * 4);
    return {
      name: "WebGL 2",
      detail: "GLSL fragment",
      close,
      run() {
        const result = new Uint32Array(M * N);
        g.drawArrays(g.TRIANGLES, 0, 3);
        g.readPixels(
          0,
          0,
          N,
          M,
          single ? g.RED_INTEGER : g.RGBA_INTEGER,
          g.UNSIGNED_INT,
          buffer || result,
        );
        if (g.getError() !== g.NO_ERROR || g.isContextLost())
          throw Error("WebGL readback failed");
        if (buffer)
          for (let i = 0; i < result.length; i++) result[i] = buffer[i * 4];
        return result;
      },
    };
  } catch (e) {
    close();
    throw e;
  }
}
