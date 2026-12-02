"""Stage 2 (run on the RTX 5050 laptop): read back the mip LOD the GPU picks.

Trick: an R32F texture whose mip level k is filled with the constant value k.
With LINEAR_MIPMAP_LINEAR, the sampled value is the GPU's (clamped) LOD,
including the trilinear blend fraction. With anisotropic filtering all N taps
use the same LOD, so the average is still that LOD.

The texture coordinate is computed per pixel from the SAME homography H as
scene.py, so the GPU sees exactly the analytic mapping of stage 1. The shader
also writes dFdx/dFdy of the texel coordinate, i.e. the GPU's own Jacobian.

Output: ../results/stage2/<tag>/roll{r}_af{n}.npz (lod, J_gpu, mask) + meta.json
Run:  python gpu_lod_probe.py            (refuses to run on a non-NVIDIA GPU)
      python gpu_lod_probe.py --any-gpu  (for testing on other renderers)
      optional: --rolls=0,30 --af=1,16   (run a subset)
"""
import os, sys, json, platform
import numpy as np
import moderngl
from scene import homography

W, H_PX = 640, 360
FOV_Y, PITCH, CAM_H, TEX_SCALE = 60.0, 15.0, 1.0, 512.0     # must match stage 1
TEX_SIZE = 1024                                              # 11 mip levels: 0..10
ROLLS = [0, 15, 30, 45]
AF_LEVELS = [1, 2, 4, 8, 16]

VS = """
#version 330
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }
"""
FS = """
#version 330
uniform mat3 Hm;          // pixel (x right, y down) -> homogeneous texel coords
uniform float height;
uniform float tex_size;
uniform sampler2D tex;
layout(location = 0) out vec4 out_lod;
layout(location = 1) out vec4 out_jac;
void main() {
    // gl_FragCoord is bottom-left origin; scene.py uses top-left, y down
    vec3 p = Hm * vec3(gl_FragCoord.x, height - gl_FragCoord.y, 1.0);
    vec2 uv = p.xy / p.z;                       // texel units
    float valid = p.z < 0.0 ? 1.0 : 0.0;        // ray hits the ground
    vec2 dx = dFdx(uv);
    vec2 dy = -dFdy(uv);                         // flip back to y-down
    out_lod = vec4(texture(tex, uv / tex_size).r, valid, 0.0, 1.0);
    out_jac = vec4(dx, dy);                      // columns of J: (du/dx,dv/dx),(du/dy,dv/dy)
}
"""

def make_lod_texture(ctx):
    levels = int(np.log2(TEX_SIZE)) + 1
    tex = ctx.texture((TEX_SIZE, TEX_SIZE), 1, dtype='f4')
    tex.build_mipmaps(0, levels - 1)             # allocate the chain
    for k in range(levels):
        s = TEX_SIZE >> k
        tex.write(np.full((s, s), float(k), dtype='f4').tobytes(), level=k)
    tex.repeat_x = tex.repeat_y = True
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    return tex

def list_arg(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f'--{name}='):
            return [int(v) for v in a.split('=', 1)[1].split(',')]
    return default

def main():
    rolls, af_levels = list_arg('rolls', ROLLS), list_arg('af', AF_LEVELS)
    ctx = moderngl.create_standalone_context(require=330)
    info = {k: ctx.info.get(k) for k in ['GL_VENDOR', 'GL_RENDERER', 'GL_VERSION']}
    # moderngl does not report MAX_TEXTURE_MAX_ANISOTROPY; values above it are clamped by GL
    info['aniso_extension'] = ('GL_EXT_texture_filter_anisotropic' in ctx.extensions or 'GL_ARB_texture_filter_anisotropic' in ctx.extensions)
    print(json.dumps(info, indent=2))
    if 'NVIDIA' not in (info['GL_RENDERER'] or '') and '--any-gpu' not in sys.argv:
        sys.exit('Not running on the NVIDIA GPU. On Windows: Settings > System > Display > ' 'Graphics > add python.exe > High performance, then rerun.')

    rend = (info['GL_VENDOR'] or '') + ' ' + (info['GL_RENDERER'] or '')
    tag = 'nvidia' if 'NVIDIA' in rend else ('intel' if 'Intel' in rend else 'other')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'stage2', tag)
    os.makedirs(out, exist_ok=True)

    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4').tobytes())
    vao = ctx.vertex_array(prog, [(quad, '2f', 'pos')])
    tex = make_lod_texture(ctx)
    att = [ctx.texture((W, H_PX), 4, dtype='f4') for _ in range(2)]
    fbo = ctx.framebuffer(color_attachments=att)
    prog['height'].value = float(H_PX)
    prog['tex_size'].value = float(TEX_SIZE)

    for roll in rolls:
        Hm = homography(W, H_PX, FOV_Y, PITCH, roll, CAM_H, TEX_SCALE)
        prog['Hm'].write(Hm.T.astype('f4').tobytes())   # GLSL mat3 is column-major
        for af in af_levels:
            tex.anisotropy = float(af)
            fbo.use(); fbo.clear()
            tex.use(0); prog['tex'].value = 0
            vao.render(moderngl.TRIANGLE_STRIP)
            read = lambda i: np.frombuffer(fbo.read(components=4, attachment=i, dtype='f4'), dtype='f4').reshape(H_PX, W, 4)[::-1]  # to y-down
            a, j = read(0), read(1)
            J_gpu = np.stack([j[..., 0], j[..., 2], j[..., 1], j[..., 3]], -1).reshape(H_PX, W, 2, 2)
            np.savez_compressed(os.path.join(out, f'roll{roll}_af{af}.npz'), lod=a[..., 0], mask=a[..., 1] > 0.5, J_gpu=J_gpu)
            print(f'roll {roll:2d}  AF {af:2d}x  median LOD {np.median(a[..., 0][a[..., 1] > 0.5]):.3f}')

    info.update(platform=platform.platform(), python=sys.version.split()[0], moderngl=moderngl.__version__, W=W, H=H_PX, fov_y=FOV_Y, pitch=PITCH, cam_h=CAM_H, tex_scale=TEX_SCALE, tex_size=TEX_SIZE)
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(info, f, indent=2)
    print('saved to', os.path.abspath(out))

if __name__ == '__main__':
    main()
