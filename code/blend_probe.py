"""Stage 2c (OpenGL): measure the trilinear blend curve w(f) with a KNOWN LOD.

gpu_lod_probe.py reads back floor(lam) + w(frac(lam)) where lam is chosen by the
GPU, so w and the LOD rule have to be fitted together. Here the LOD is set by
the shader instead, so w(f) is measured directly:
  mode 'lod'  : textureLod(tex, uv, lam)                       (explicit LOD)
  mode 'grad' : textureGrad(tex, uv, d, d) with |d| = 2^lam texels, isotropic,
                i.e. the normal derivative-based LOD path with a controlled J
Each image column has its own lam in [0, 10]; rows only shift uv.
The same mip texture (level k holds the value k) is made in three formats:
  f32 = R32F, f16 = R16F, u8 = R8 (level k stores k*25/255, rescaled on readback)
A plateau parameter a is fitted per case: w(f) = clip((f - a) / (1 - 2a), 0, 1).
The 'grad' mode also contains the GPU's own LOD computation, so read its
median_signed_plain (readback - lam) as a control; the fit of a is meant for 'lod'.

Run: python blend_probe.py (whatever GPU the context lands on)
Output: ../results/blend/gl_<vendor>/blend_<fmt>_<mode>.csv, summary.csv, meta.json
"""
import os, sys, csv, json, platform
import numpy as np
import moderngl

TEX_SIZE, LEVELS = 1024, 11          # mip levels 0..10, as in gpu_lod_probe.py
W, H = 1024, 32                      # 1024 lam samples, 32 rows each
U8_SCALE = 25.0                      # u8: level k stores k*25/255

VS = """
#version 330
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }
"""
FS = """
#version 330
uniform sampler2D tex;
uniform float width;
uniform float max_lod;
uniform int mode;                    // 0 = textureLod, 1 = textureGrad
uniform float tex_size;
out vec4 color;
void main() {
    float lam = max_lod * (gl_FragCoord.x - 0.5) / (width - 1.0);
    vec2 uv = vec2(0.37 + 0.011 * gl_FragCoord.y, 0.61 + 0.007 * gl_FragCoord.y);
    float r;
    if (mode == 0) {
        r = textureLod(tex, uv, lam).r;
    } else {
        float d = exp2(lam) / tex_size;          // derivative length in normalised coords
        r = textureGrad(tex, uv, vec2(d, 0.0), vec2(0.0, d)).r;
    }
    color = vec4(r, lam, 0.0, 1.0);
}
"""

FORMATS = {'f32': ('f4', 'f4', 1.0), 'f16': ('f2', 'f2', 1.0), 'u8': ('f1', 'u1', 255.0 / U8_SCALE)}

def make_texture(ctx, fmt):
    dtype, npdt, _ = FORMATS[fmt]
    tex = ctx.texture((TEX_SIZE, TEX_SIZE), 1, dtype=dtype)
    tex.build_mipmaps(0, LEVELS - 1)
    for k in range(LEVELS):
        s = TEX_SIZE >> k
        val = k * U8_SCALE if fmt == 'u8' else k
        data = np.full((s, s), val, dtype={'f4': np.float32, 'f2': np.float16, 'u1': np.uint8}[npdt])
        tex.write(data.tobytes(), level=k)
    tex.repeat_x = tex.repeat_y = True
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    tex.anisotropy = 1.0
    return tex

def fit_plateau(lam, r):
    """Best a for r = floor(lam) + clip((f - a)/(1 - 2a), 0, 1), lam away from 0 and 10."""
    m = (lam > 0.01) & (lam < LEVELS - 1 - 0.01)
    k = np.floor(lam[m]); f = lam[m] - k; w = r[m] - k
    grid = np.arange(0.0, 0.45, 0.0025)
    err = [np.median(np.abs(w - np.clip((f - a) / (1 - 2 * a), 0, 1))) for a in grid]
    i = int(np.argmin(err))
    return (grid[i], err[i], np.median(np.abs(w - f)), float(np.mean(np.isclose(w % 1, 0, atol=1e-4))), np.median(r[m] - lam[m]))

def main():
    # headless Linux test: set MODERNGL_EGL=1 (not needed on Windows)
    ctx = moderngl.create_standalone_context(require=330, **({'backend': 'egl'} if os.environ.get('MODERNGL_EGL') else {}))
    info = {k: ctx.info.get(k) for k in ['GL_VENDOR', 'GL_RENDERER', 'GL_VERSION']}
    print(json.dumps(info, indent=2))
    rend = (info['GL_VENDOR'] or '') + ' ' + (info['GL_RENDERER'] or '')
    tag = 'gl_' + ('nvidia' if 'NVIDIA' in rend else 'intel' if 'Intel' in rend else 'llvmpipe' if 'llvmpipe' in rend else 'other')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'blend', tag)
    os.makedirs(out, exist_ok=True)

    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4').tobytes())
    vao = ctx.vertex_array(prog, [(quad, '2f', 'pos')])
    fbo = ctx.framebuffer(color_attachments=[ctx.texture((W, H), 4, dtype='f4')])
    prog['width'].value = float(W); prog['max_lod'].value = float(LEVELS - 1)
    prog['tex_size'].value = float(TEX_SIZE)

    summary = []
    for fmt in FORMATS:
        tex = make_texture(ctx, fmt)
        for mode_i, mode in enumerate(['lod', 'grad']):
            prog['mode'].value = mode_i
            fbo.use(); fbo.clear(); tex.use(0); prog['tex'].value = 0
            vao.render(moderngl.TRIANGLE_STRIP)
            img = np.frombuffer(fbo.read(components=4, dtype='f4'), dtype='f4').reshape(H, W, 4)
            r = np.median(img[..., 0], axis=0) * FORMATS[fmt][2]   # median over rows
            lam = img[0, :, 1].astype(np.float64)
            spread = float(np.max(np.ptp(img[..., 0], axis=0)) * FORMATS[fmt][2])
            with open(os.path.join(out, f'blend_{fmt}_{mode}.csv'), 'w', newline='') as fh:
                wr = csv.writer(fh); wr.writerow(['lambda', 'readback'])
                wr.writerows([[f'{a:.5f}', f'{b:.5f}'] for a, b in zip(lam, r)])
            a, e, e0, pint, sgn = fit_plateau(lam, r)
            row = dict(format=fmt, mode=mode, plateau_a=f'{a:.4f}', median_resid=f'{e:.4f}',
                       median_resid_plain=f'{e0:.4f}', median_signed_plain=f'{sgn:+.4f}',
                       frac_integer=f'{pint:.3f}',
                       row_spread=f'{spread:.4f}')
            summary.append(row); print(row)
        tex.release()

    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0])); wr.writeheader(); wr.writerows(summary)
    info.update(api='OpenGL', platform=platform.platform(), python=sys.version.split()[0],
                moderngl=moderngl.__version__, tex_size=TEX_SIZE, samples=W)
    with open(os.path.join(out, 'meta.json'), 'w') as fh:
        json.dump(info, fh, indent=2)
    print('saved to', os.path.abspath(out))

if __name__ == '__main__':
    main()
