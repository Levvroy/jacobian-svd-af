"""Stage 2d: the same LOD probe and blend probe through Direct3D 12 and Vulkan (wgpu-py).

The OpenGL probes (gpu_lod_probe.py, blend_probe.py) only test the OpenGL
driver. wgpu lists every GPU once per graphics API, so this script runs both
probes on every hardware adapter through D3D12 and Vulkan in one go, without
changing the Windows graphics settings.

  scene probe : same ground plane, homography and mip texture as gpu_lod_probe.py,
                sampled with textureSample at max anisotropy 1, 2, 4, 8, 16
                -> results/stage2/wgpu_<api>_<vendor>/roll{r}_af{n}.npz (lod, mask, J_gpu)
                   + meta.json, readable by compare_lod.py and blend_analysis.py
  quality     : the checkerboard scene of stage 3/4 (same box pyramid as filters.py)
                rendered through the same pipeline at 1x..16x
                -> results/stage4/wgpu_<api>_<vendor>/roll{r}_af{n}.npz (img, mask),
                   readable by gpu_quality_eval.py and tap_axis.py  (skip with --no-quality)
  blend probe : explicit LOD sweep with textureSampleLevel (and textureSampleGrad
                as a control), as in blend_probe.py
                -> results/blend/wgpu_<api>_<vendor>/

The mip texture is r32float when the adapter offers 'float32-filterable',
otherwise r16float (the stored values 0..10 are exact in both).

Run:   pip install wgpu
       python wgpu_probe.py                 # all D3D12 and Vulkan hardware adapters
       python wgpu_probe.py --list          # only list adapters
       python wgpu_probe.py --only=intel    # filter by name (e.g. intel, nvidia)
       python wgpu_probe.py --apis=Vulkan   # one API (D3D12, Vulkan, OpenGL)
"""
import os, sys, csv, json, platform
import numpy as np
import wgpu
from scene import homography
from filters import checkerboard, build_pyramid

W, H_PX = 640, 360
FOV_Y, PITCH, CAM_H, TEX_SCALE = 60.0, 15.0, 1.0, 512.0      # must match stage 1
TEX_SIZE, LEVELS = 1024, 11
ROLLS, AF_LEVELS = [0, 15, 30, 45], [1, 2, 4, 8, 16]
BW, BH = 1024, 32                                             # blend probe image
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')

SHADER = """
struct Params { h0: vec4<f32>, h1: vec4<f32>, h2: vec4<f32>, p: vec4<f32> };
// p = (tex_size, blend_width, max_lod, mode)
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = array<vec2<f32>, 4>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
    return vec4<f32>(xy[i], 0.0, 1.0);
}

struct SceneOut { @location(0) lod: vec4<f32>, @location(1) jac: vec4<f32> };

@fragment
fn fs_scene(@builtin(position) fc: vec4<f32>) -> SceneOut {
    // WebGPU framebuffer coordinates: origin top-left, y down, pixel centres at +0.5,
    // which is exactly the convention of scene.py
    let q = vec3<f32>(fc.x, fc.y, 1.0);
    let p = vec3<f32>(dot(P.h0.xyz, q), dot(P.h1.xyz, q), dot(P.h2.xyz, q));
    let uv = p.xy / p.z;                                   // texel units
    let dx = dpdxFine(uv);
    let dy = dpdyFine(uv);
    let r = textureSample(tex, smp, uv / P.p.x).r;
    var o: SceneOut;
    o.lod = vec4<f32>(r, select(0.0, 1.0, p.z < 0.0), 0.0, 1.0);
    o.jac = vec4<f32>(dx, dy);
    return o;
}

@fragment
fn fs_blend(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
    let lam = P.p.z * (fc.x - 0.5) / (P.p.y - 1.0);
    let uv = vec2<f32>(0.37 + 0.011 * fc.y, 0.61 + 0.007 * fc.y);
    let d = exp2(lam) / P.p.x;
    let a = textureSampleLevel(tex, smp, uv, lam).r;
    let b = textureSampleGrad(tex, smp, uv, vec2<f32>(d, 0.0), vec2<f32>(0.0, d)).r;
    return vec4<f32>(select(a, b, P.p.w > 0.5), lam, 0.0, 1.0);
}
"""

def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f'--{name}='):
            return a.split('=', 1)[1]
    return default

def vendor_tag(name):
    n = name.lower()
    return 'nvidia' if 'nvidia' in n else 'intel' if 'intel' in n else 'amd' if ('amd' in n or 'radeon' in n) \
        else 'llvmpipe' if 'llvmpipe' in n else 'other'

def make_lod_texture(device, fmt):
    tex = device.create_texture(size=(TEX_SIZE, TEX_SIZE, 1), mip_level_count=LEVELS, format=fmt, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
    dt, bpp = (np.float32, 4) if fmt == 'r32float' else (np.float16, 2)
    for k in range(LEVELS):
        s = TEX_SIZE >> k
        data = np.full((s, s), k, dtype=dt)
        device.queue.write_texture({'texture': tex, 'mip_level': k}, data.tobytes(), {'bytes_per_row': s * bpp, 'rows_per_image': s}, (s, s, 1))
    return tex

def make_checker_texture(device, fmt):
    pyr = build_pyramid(checkerboard())
    size = pyr[0].shape[0]
    tex = device.create_texture(size=(size, size, 1), mip_level_count=len(pyr), format=fmt, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
    dt, bpp = (np.float32, 4) if fmt == 'r32float' else (np.float16, 2)
    for k, lev in enumerate(pyr): # row index = v, column = u (as in filters.py)
        s = lev.shape[0]
        device.queue.write_texture({'texture': tex, 'mip_level': k}, lev.astype(dt).tobytes(), {'bytes_per_row': s * bpp, 'rows_per_image': s}, (s, s, 1))
    return tex

def read_rgba32(device, tex, w, h):
    half = tex.format == 'rgba16float'
    bpr = w * (8 if half else 16) # multiple of 256 for w = 640, 1024
    buf = device.create_buffer(size=bpr * h, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
    enc = device.create_command_encoder()
    enc.copy_texture_to_buffer({'texture': tex}, {'buffer': buf, 'bytes_per_row': bpr, 'rows_per_image': h}, (w, h, 1))
    device.queue.submit([enc.finish()])
    buf.map_sync(wgpu.MapMode.READ)
    out = np.frombuffer(buf.read_mapped(), dtype=np.float16 if half else np.float32).reshape(h, w, 4).astype(np.float32)
    buf.unmap()
    return out

def run_adapter(adapter):
    info = dict(adapter.info)
    api, name = info['backend_type'], info['device']
    tag = f'wgpu_{api.lower()}_{vendor_tag(name)}'
    feats = ['float32-filterable'] if 'float32-filterable' in adapter.features else []
    device = adapter.request_device_sync(required_features=feats)
    fmt = 'r32float' if feats else 'r16float'
    print(f'\n=== {name} via {api} -> {tag} (texture {fmt})')

    module = device.create_shader_module(code=SHADER)
    tex = make_lod_texture(device, fmt)
    view = tex.create_view()
    ubuf = device.create_buffer(size=64, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
    bgl = device.create_bind_group_layout(entries=[
        {'binding': 0, 'visibility': wgpu.ShaderStage.FRAGMENT, 'buffer': {'type': 'uniform'}},
        {'binding': 1, 'visibility': wgpu.ShaderStage.FRAGMENT, 'texture': {'sample_type': 'float', 'view_dimension': '2d'}},
        {'binding': 2, 'visibility': wgpu.ShaderStage.FRAGMENT, 'sampler': {'type': 'filtering'}}])
    layout = device.create_pipeline_layout(bind_group_layouts=[bgl])

    def pipeline(entry, n_targets, tfmt):
        return device.create_render_pipeline(
            layout=layout, vertex={'module': module, 'entry_point': 'vs'},
            primitive={'topology': 'triangle-strip'},
            fragment={'module': module, 'entry_point': entry, 'targets': [{'format': tfmt}] * n_targets})
    # rgba32float is renderable on D3D12 and Vulkan; only wgpu's OpenGL backend may refuse it.
    # rgba16float is a low-precision fallback for testing (J values above ~500 texels are coarse).
    tfmt = 'rgba32float'
    try:
        p_scene = pipeline('fs_scene', 2, tfmt)
    except Exception:
        tfmt = 'rgba16float'; print('  rgba32float not renderable here, falling back to rgba16float')
        p_scene = pipeline('fs_scene', 2, tfmt)
    p_blend = pipeline('fs_blend', 1, tfmt)

    def sampler(af):
        return device.create_sampler(address_mode_u='repeat', address_mode_v='repeat', mag_filter='linear', min_filter='linear', mipmap_filter='linear', max_anisotropy=af)

    def draw(pipe, targets, af, params, tex_view=None):
        device.queue.write_buffer(ubuf, 0, np.asarray(params, dtype=np.float32).tobytes())
        bg = device.create_bind_group(layout=bgl, entries=[
            {'binding': 0, 'resource': {'buffer': ubuf, 'offset': 0, 'size': 64}},
            {'binding': 1, 'resource': tex_view or view}, {'binding': 2, 'resource': sampler(af)}])
        enc = device.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[
            {'view': t.create_view(), 'load_op': 'clear', 'store_op': 'store', 'clear_value': (0, 0, 0, 0)}
            for t in targets])
        rp.set_pipeline(pipe); rp.set_bind_group(0, bg); rp.draw(4); rp.end()
        device.queue.submit([enc.finish()])

    rt = lambda w, h: device.create_texture(size=(w, h, 1), format=tfmt, usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
    meta = dict(adapter=name, api=api, adapter_description=info.get('description', ''),
                adapter_type=info.get('adapter_type', ''), vendor_id=info.get('vendor_id'),
                device_id=info.get('device_id'), texture_format=fmt, target_format=tfmt, wgpu=wgpu.__version__,
                platform=platform.platform(), python=sys.version.split()[0],
                W=W, H=H_PX, fov_y=FOV_Y, pitch=PITCH, cam_h=CAM_H, tex_scale=TEX_SCALE, tex_size=TEX_SIZE)

    # scene probe
    out = os.path.join(ROOT, 'stage2', tag); os.makedirs(out, exist_ok=True)
    t_lod, t_jac = rt(W, H_PX), rt(W, H_PX)
    for roll in ROLLS:
        Hm = homography(W, H_PX, FOV_Y, PITCH, roll, CAM_H, TEX_SCALE)
        params = np.zeros(16, np.float32)
        for i in range(3):
            params[4 * i:4 * i + 3] = Hm[i]
        params[12:16] = (TEX_SIZE, BW, LEVELS - 1, 0)
        for af in AF_LEVELS:
            draw(p_scene, [t_lod, t_jac], af, params)
            a, j = read_rgba32(device, t_lod, W, H_PX), read_rgba32(device, t_jac, W, H_PX)
            J_gpu = np.stack([j[..., 0], j[..., 2], j[..., 1], j[..., 3]], -1).reshape(H_PX, W, 2, 2)
            mask = a[..., 1] > 0.5
            np.savez_compressed(os.path.join(out, f'roll{roll}_af{af}.npz'), lod=a[..., 0], mask=mask, J_gpu=J_gpu)
            print(f'  scene roll {roll:2d} AF {af:2d}x  median LOD {np.median(a[..., 0][mask]):.3f}')
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=2)

    # quality render: same pipeline, checkerboard pyramid instead of the LOD texture
    if '--no-quality' not in sys.argv:
        qout = os.path.join(ROOT, 'stage4', tag); os.makedirs(qout, exist_ok=True)
        cview = make_checker_texture(device, fmt).create_view()
        for roll in ROLLS:
            Hm = homography(W, H_PX, FOV_Y, PITCH, roll, CAM_H, TEX_SCALE)
            params = np.zeros(16, np.float32)
            for i in range(3):
                params[4 * i:4 * i + 3] = Hm[i]
            params[12:16] = (TEX_SIZE, BW, LEVELS - 1, 0)
            for af in AF_LEVELS:
                draw(p_scene, [t_lod, t_jac], af, params, cview)
                a = read_rgba32(device, t_lod, W, H_PX)
                np.savez_compressed(os.path.join(qout, f'roll{roll}_af{af}.npz'), img=a[..., 0], mask=a[..., 1] > 0.5)
        json.dump(dict(meta, texture='checkerboard 1024, period 8, box pyramid'),
                  open(os.path.join(qout, 'meta.json'), 'w'), indent=2)
        print('  quality renders saved to', os.path.abspath(qout))

    # blend probe
    bout = os.path.join(ROOT, 'blend', tag); os.makedirs(bout, exist_ok=True)
    t_b = rt(BW, BH); summary = []
    for mode_i, mode in enumerate(['lod', 'grad']):
        draw(p_blend, [t_b], 1, [0] * 12 + [TEX_SIZE, BW, LEVELS - 1, mode_i])
        img = read_rgba32(device, t_b, BW, BH)
        r = np.median(img[..., 0], axis=0); lam = img[0, :, 1].astype(np.float64)
        with open(os.path.join(bout, f'blend_{fmt[:3]}_{mode}.csv'), 'w', newline='') as fh:
            wr = csv.writer(fh); wr.writerow(['lambda', 'readback'])
            wr.writerows([[f'{x:.5f}', f'{y:.5f}'] for x, y in zip(lam, r)])
        summary.append(blend_summary(lam, r, fmt[:3], mode)); print(' ', summary[-1])
    with open(os.path.join(bout, 'summary.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0])); wr.writeheader(); wr.writerows(summary)
    json.dump(meta, open(os.path.join(bout, 'meta.json'), 'w'), indent=2)
    print('  saved to', os.path.abspath(out), 'and', os.path.abspath(bout))

def blend_summary(lam, r, fmt, mode):
    """Plateau fit w(f) = clip((f - a)/(1 - 2a), 0, 1) away from the ends of the chain."""
    m = (lam > 0.01) & (lam < LEVELS - 1 - 0.01)
    k = np.floor(lam[m]); f = lam[m] - k; w = r[m] - k
    grid = np.arange(0.0, 0.45, 0.0025)
    err = [np.median(np.abs(w - np.clip((f - a) / (1 - 2 * a), 0, 1))) for a in grid]
    i = int(np.argmin(err))
    return dict(format=fmt, mode=mode, plateau_a=f'{grid[i]:.4f}', median_resid=f'{err[i]:.4f}',
                median_resid_plain=f'{np.median(np.abs(w - f)):.4f}',
                median_signed_plain=f'{np.median(r[m] - lam[m]):+.4f}',
                frac_integer=f'{np.mean(np.isclose(w % 1, 0, atol=1e-4)):.3f}')

def main():
    apis = arg('apis', 'D3D12,Vulkan').split(',')
    only = arg('only')
    adapters = wgpu.gpu.enumerate_adapters_sync()
    for a in adapters:
        print(f"{a.info['backend_type']:8s} {a.info['adapter_type']:14s} {a.info['device']}")
    if '--list' in sys.argv:
        return
    chosen = [a for a in adapters if a.info['backend_type'] in apis and (a.info['adapter_type'] != 'CPU' or '--allow-cpu' in sys.argv) and (only is None or only.lower() in a.info['device'].lower())]
    if not chosen:
        sys.exit('No matching adapter. Use --list to see what wgpu found.')
    for a in chosen:
        try:
            run_adapter(a)
        except Exception as e:          # keep going with the other adapters
            print(f"  FAILED on {a.info['device']} via {a.info['backend_type']}: {e!r}")

if __name__ == '__main__':
    main()
