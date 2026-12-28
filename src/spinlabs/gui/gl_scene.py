"""The phonon viewer's OpenGL renderer (moderngl): atoms as shaded spheres, bonds and vector shafts as cylinders,
vector heads as cones, the cell as lines, all drawn instanced so a large supercell animates at the display rate.

Opaque instances are drawn first with depth writes; the faded ones of the focus region after them, with no sorting
(a long bond passing behind an atom at one end and in front of it at the other is covered just where it is behind):
the nearest PEEL_LAYERS faded surfaces of each pixel are peeled off exactly (each pass keeps the nearest surface behind
the one the previous pass kept, in front of the opaque scene), and everything behind them goes in one weighted blended
pass (McGuire and Bavoil 2013: the opacity exact, the colours a depth-weighted mean, the nearer weighing more), seen
through the peeled layers. A fixed number of passes, so a cell full of faded atoms still draws at the display rate. The camera orbits a target about the z axis (the
C3 axis in the defect frame). No Tk here: the viewer's OpenGL frame owns the context and calls :meth:`draw`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OPAQUE = 0.995  # alpha at or above: drawn in the opaque pass
HIDDEN = 0.02  # alpha below: not drawn at all
STRIPES = 3.5  # a striped sphere (kind 4): stripes per unit of its radius along z (7 across it)
STRIPE_DUTY = 0.4  # ... the share of each period drawn; the rest is not drawn at all

_MESH_VS = """
#version 330
uniform mat4 view;
uniform mat4 proj;
uniform int kind;  // 0 sphere, 1 cylinder, 2 cone, 3 disc, 4 striped sphere, 5 surface (a mesh in place)
in vec3 in_pos;
in vec3 in_normal;
in vec3 i_a;
in vec3 i_b;  // the far end (cylinder, cone); unused by a sphere
in float i_radius;
in vec4 i_color;
out vec3 v_normal;
out vec3 v_view;
out vec4 v_color;
out vec3 v_local;  // the point on the unit mesh (a sphere's stripes)
void main() {
    vec3 world;
    vec3 normal;
    v_local = in_pos;
    if (kind == 0 || kind == 4 || kind == 5) {
        world = i_a + in_pos * i_radius;
        normal = in_normal;
    } else {
        vec3 axis = i_b - i_a;
        float len = length(axis);
        vec3 z = len > 1e-6 ? axis / len : vec3(0.0, 0.0, 1.0);
        vec3 helper = abs(z.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 x = normalize(cross(helper, z));
        vec3 y = cross(z, x);
        vec3 local = vec3(in_pos.xy * i_radius, in_pos.z * len);
        world = i_a + x * local.x + y * local.y + z * local.z;
        vec3 n = in_normal;
        if (kind == 2 && in_normal.z == 0.0) n.z = i_radius / max(len, 1e-6);  // the cone's slanted side
        normal = normalize(x * n.x + y * n.y + z * n.z);
    }
    vec4 viewed = view * vec4(world, 1.0);
    v_view = viewed.xyz;
    v_normal = mat3(view) * normal;
    v_color = i_color;
    gl_Position = proj * viewed;
}
"""

_MESH_FS = """
#version 330
uniform int peel;  // 0 a plain draw; 1 the first peel layer; 2 a later one; 3 the weighted rest behind them
uniform sampler2D opaque_depth;
uniform sampler2D prev_depth;
uniform vec2 depth_span;  // the scene's nearest and farthest view distance, for the rest's weights
uniform int kind;
uniform float stripes;
uniform float stripe_duty;
in vec3 v_normal;
in vec3 v_view;
in vec4 v_color;
in vec3 v_local;
layout(location = 0) out vec4 f_color;
layout(location = 1) out float f_cover;  // the rest: -log(1 - alpha), summed to the transmittance
void main() {
    f_cover = 0.0;
    if (kind == 4 && fract(v_local.z * stripes + 0.5 * stripe_duty) > stripe_duty) discard;  // between stripes
    if (peel > 0) {
        ivec2 at = ivec2(gl_FragCoord.xy);
        if (gl_FragCoord.z >= texelFetch(opaque_depth, at, 0).r) discard;  // behind the opaque scene
        if (peel >= 2 && gl_FragCoord.z <= texelFetch(prev_depth, at, 0).r) discard;  // peeled already
    }
    vec3 n = normalize(v_normal);
    vec3 v = normalize(-v_view);
    if (kind == 5 ? dot(n, v) < 0.0 : !gl_FrontFacing) n = -n;  // a surface: lit on the side seen
    vec3 l = normalize(v + vec3(-0.35, 0.45, 0.0));  // a headlight, a little above and to the left
    float diffuse = max(dot(n, l), 0.0);
    float specular = pow(max(dot(n, normalize(l + v)), 0.0), 48.0);
    vec3 rgb = v_color.rgb * (0.28 + 0.72 * diffuse) + 0.3 * specular;
    float a = v_color.a;
    if (peel == 3) {
        float d = clamp((-v_view.z - depth_span.x) / max(depth_span.y - depth_span.x, 1e-3), 0.0, 1.0);
        float w = a * max(1e-2, 3e3 * pow(1.0 - d, 3.0));
        f_color = vec4(rgb * a * w, a * w);
        f_cover = -log(max(1.0 - a, 1e-4));
    } else {
        f_color = peel > 0 ? vec4(rgb * a, a) : vec4(rgb, a);  // a layer: premultiplied
    }
}
"""

_QUAD_VS = """
#version 330
in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

_QUAD_FS = """
#version 330
uniform sampler2D layer;
out vec4 f_color;
void main() { f_color = texelFetch(layer, ivec2(gl_FragCoord.xy), 0); }
"""

_REST_FS = """
#version 330
uniform sampler2D weighted;
uniform sampler2D cover;
out vec4 f_color;
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec4 sum = texelFetch(weighted, at, 0);
    float alpha = 1.0 - exp(-texelFetch(cover, at, 0).r);
    f_color = vec4(sum.rgb / max(sum.a, 1e-5) * alpha, alpha);  // premultiplied
}
"""

SURFACE = 5  # the shader's kind of a surface mesh (Renderer.set_surface)

PEEL_LAYERS = 2  # faded surfaces per pixel peeled exactly, nearest first; those behind them blended by weight

_LINE_VS = """
#version 330
uniform mat4 view;
uniform mat4 proj;
in vec3 in_pos;
void main() { gl_Position = proj * view * vec4(in_pos, 1.0); }
"""

_LINE_FS = """
#version 330
uniform vec4 color;
out vec4 f_color;
void main() { f_color = color; }
"""


# ---------------------------------------------------------------------------------------------------- meshes


def icosphere(level: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles) of a unit sphere: an icosahedron subdivided ``level`` times."""
    t = (1 + 5**0.5) / 2
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(v, float) / np.linalg.norm(v) for v in verts]
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}

        def middle(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    return np.array(verts, "f4"), np.array(faces, "i4")


def _tube(segments: int, cone: bool) -> np.ndarray:
    """Interleaved (position, normal) triangles of a unit cylinder or cone along z from 0 to 1, radius 1 (the
    cone with its base disk; the cone's side normals get their slant in the shader)."""
    out = []
    angles = np.linspace(0, 2 * np.pi, segments + 1)
    for a0, a1 in zip(angles[:-1], angles[1:]):
        c0, s0, c1, s1 = np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)
        if cone:
            mid = 0.5 * (a0 + a1)
            out += [(c0, s0, 0, c0, s0, 0), (c1, s1, 0, c1, s1, 0), (0, 0, 1, np.cos(mid), np.sin(mid), 0)]
            out += [(0, 0, 0, 0, 0, -1), (c1, s1, 0, 0, 0, -1), (c0, s0, 0, 0, 0, -1)]  # the base
        else:
            out += [(c0, s0, 0, c0, s0, 0), (c1, s1, 0, c1, s1, 0), (c1, s1, 1, c1, s1, 0)]
            out += [(c0, s0, 0, c0, s0, 0), (c1, s1, 1, c1, s1, 0), (c0, s0, 1, c0, s0, 0)]
    return np.array(out, "f4")


def _disc(segments: int) -> np.ndarray:
    """Interleaved (position, normal) triangles of a unit disc in the xy plane (normal z): a mirror plane, its
    normal the instance's a -> b direction."""
    out = []
    angles = np.linspace(0, 2 * np.pi, segments + 1)
    for a0, a1 in zip(angles[:-1], angles[1:]):
        out += [(0, 0, 0, 0, 0, 1), (np.cos(a0), np.sin(a0), 0, 0, 0, 1), (np.cos(a1), np.sin(a1), 0, 0, 0, 1)]
    return np.array(out, "f4")


def cell_edges(lattice: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """(24, 3) line endpoints of the cell's 12 edges, the cell spanned by ``lattice`` rows from ``origin``."""
    a, b, c = np.asarray(lattice, float)
    corners = {(i, j, k): origin + i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    edges = []
    for (i, j, k), p in corners.items():
        for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            q = (i + d[0], j + d[1], k + d[2])
            if q in corners:
                edges += [p, corners[q]]
    return np.array(edges, "f4")


# ---------------------------------------------------------------------------------------------------- camera


@dataclass
class Camera:
    """An orbit camera about ``target``, z up: ``yaw``/``pitch`` in radians, ``distance`` in Angstrom."""

    target: np.ndarray
    distance: float
    yaw: float = np.radians(-60.0)
    pitch: float = np.radians(12.0)
    fov: float = np.radians(30.0)
    perspective: bool = True

    @property
    def eye(self) -> np.ndarray:
        cp = np.cos(self.pitch)
        return self.target + self.distance * np.array([cp * np.cos(self.yaw), cp * np.sin(self.yaw), np.sin(self.pitch)])

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(right, up, back) unit vectors of the view."""
        back = self.eye - self.target
        back /= np.linalg.norm(back)
        right = np.cross([0.0, 0.0, 1.0], back)
        if np.linalg.norm(right) < 1e-9:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        return right, np.cross(back, right), back

    def view(self) -> np.ndarray:
        right, up, back = self.basis()
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3] = right, up, back
        m[:3, 3] = -m[:3, :3] @ self.eye
        return m

    def projection(self, aspect: float, depth: float) -> np.ndarray:
        """``depth``: the scene's radius, for the clipping planes."""
        near = max(0.05, self.distance - 2.5 * depth) if self.perspective else 0.05
        far = self.distance + 2.5 * depth
        m = np.zeros((4, 4))
        if self.perspective:
            f = 1.0 / np.tan(self.fov / 2)
            m[0, 0], m[1, 1] = f / aspect, f
            m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
            m[3, 2] = -1.0
        else:
            half = self.distance * np.tan(self.fov / 2)
            m[0, 0], m[1, 1] = 1 / (half * aspect), 1 / half
            m[2, 2], m[2, 3] = -2 / (far - near), -(far + near) / (far - near)
            m[3, 3] = 1.0
        return m

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx
        self.pitch = float(np.clip(self.pitch + dy, -np.pi / 2 + 1e-3, np.pi / 2 - 1e-3))

    def pan(self, dx: float, dy: float) -> None:
        """Move the target by a fraction of the view height (``dx``, ``dy``)."""
        right, up, _ = self.basis()
        size = 2 * self.distance * np.tan(self.fov / 2)
        self.target = self.target - right * dx * size + up * dy * size

    def zoom(self, factor: float) -> None:
        self.distance = float(np.clip(self.distance * factor, 0.5, 1e4))

    def ray(self, x: float, y: float, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        """(origin, direction) of the pointer ray through normalized device coordinates (x, y) in [-1, 1]."""
        right, up, back = self.basis()
        half = np.tan(self.fov / 2)
        if self.perspective:
            d = -back + right * x * half * aspect + up * y * half
            return self.eye, d / np.linalg.norm(d)
        size = self.distance * half
        return self.eye + right * x * size * aspect + up * y * size, -back


def pick_sphere(origin: np.ndarray, direction: np.ndarray, centers: np.ndarray, radii: np.ndarray,
                visible: np.ndarray | None = None) -> int | None:
    """The nearest sphere the ray hits (index), or None."""
    oc = centers - origin
    along = oc @ direction
    miss = np.sum(oc**2, axis=1) - along**2
    hit = (miss <= radii**2) & (along > 0)
    if visible is not None:
        hit &= visible
    if not hit.any():
        return None
    candidates = np.flatnonzero(hit)
    return int(candidates[np.argmin(along[candidates])])


# ---------------------------------------------------------------------------------------------------- renderer


def sphere_instances(centers, radii, colors, alphas) -> np.ndarray:
    """(n, 11) instance rows: a (3), b (3, unused), radius, rgba."""
    n = len(centers)
    out = np.zeros((n, 11), "f4")
    out[:, 0:3] = centers
    out[:, 3:6] = centers
    out[:, 6] = radii
    out[:, 7:10] = colors
    out[:, 10] = alphas
    return out


def segment_instances(starts, ends, radii, colors, alphas) -> np.ndarray:
    n = len(starts)
    out = np.zeros((n, 11), "f4")
    out[:, 0:3] = starts
    out[:, 3:6] = ends
    out[:, 6] = radii
    out[:, 7:10] = colors
    out[:, 10] = alphas
    return out


class Renderer:
    """Draws instance rows (sphere_instances, segment_instances) and the cell lines with one moderngl context."""

    def __init__(self, ctx, background=(1.0, 1.0, 1.0)):
        self.ctx = ctx
        self.background = background
        self.mesh_prog = ctx.program(vertex_shader=_MESH_VS, fragment_shader=_MESH_FS)
        self.line_prog = ctx.program(vertex_shader=_LINE_VS, fragment_shader=_LINE_FS)
        self.quad_prog = ctx.program(vertex_shader=_QUAD_VS, fragment_shader=_QUAD_FS)
        self.mesh_prog["opaque_depth"].value = 1
        self.mesh_prog["stripes"].value = STRIPES
        self.mesh_prog["stripe_duty"].value = STRIPE_DUTY
        self.mesh_prog["prev_depth"].value = 2
        self.quad_prog["layer"].value = 3
        self.rest_prog = ctx.program(vertex_shader=_QUAD_VS, fragment_shader=_REST_FS)
        self.rest_prog["weighted"].value = 4
        self.rest_prog["cover"].value = 5
        self._quad_buffer = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes())  # one covering triangle
        self._quad = ctx.vertex_array(self.quad_prog, [(self._quad_buffer, "2f", "in_pos")])
        self._rest_quad = ctx.vertex_array(self.rest_prog, [(self._quad_buffer, "2f", "in_pos")])
        self._peel: dict | None = None
        verts, tris = icosphere(2)
        sphere = np.hstack([verts[tris.ravel()], verts[tris.ravel()]]).astype("f4")  # position = normal
        self._meshes = {0: ctx.buffer(sphere.tobytes()), 1: ctx.buffer(_tube(16, False).tobytes()),
                        2: ctx.buffer(_tube(16, True).tobytes()), 3: ctx.buffer(_disc(48).tobytes())}
        self._meshes[4] = self._meshes[0]  # the striped sphere: the same mesh, the gaps left out by the shader
        self._instances: dict[int, object] = {}
        self._vaos: dict[int, object] = {}
        self._lines = None
        self._line_vao = None
        self._line_count = 0
        self._surface_sizes: dict[str, int] = {}

    def set_surface(self, key: str, vertex_rows: np.ndarray | None) -> None:
        """Store (or with None drop) the surface mesh ``key``: (3 m, 6) rows of position and normal, three per
        triangle, in the scene's frame. Drawn by a batch (("surface", key), rows) of one instance row
        (sphere_instances at the origin with radius 1: the colour and opacity)."""
        kind = ("surface", key)
        for store in (self._vaos, self._instances, self._meshes):
            item = store.pop(kind, None)
            if item is not None:
                item.release()
        self._surface_sizes.pop(key, None)
        if vertex_rows is not None and len(vertex_rows):
            self._meshes[kind] = self.ctx.buffer(np.ascontiguousarray(vertex_rows, "f4").tobytes())
            self._surface_sizes[key] = len(vertex_rows)

    def surfaces(self) -> set[str]:
        return set(self._surface_sizes)

    def _vao(self, kind, rows: np.ndarray):
        """The kind's vertex array with ``rows`` written to its instance buffer (grown as needed)."""
        data = np.ascontiguousarray(rows, "f4").tobytes()
        buffer = self._instances.get(kind)
        if buffer is None or buffer.size < len(data):
            if buffer is not None:
                self._vaos[kind].release()
                buffer.release()
            buffer = self._instances[kind] = self.ctx.buffer(reserve=max(len(data), 11 * 4 * 64), dynamic=True)
            self._vaos[kind] = self.ctx.vertex_array(self.mesh_prog, [
                (self._meshes[kind], "3f 3f", "in_pos", "in_normal"),
                (buffer, "3f 3f 1f 4f/i", "i_a", "i_b", "i_radius", "i_color"),
            ])
        buffer.write(data)
        return self._vaos[kind]

    def _render(self, kind, rows: np.ndarray) -> None:
        import moderngl

        surface = isinstance(kind, tuple)
        if surface and kind not in self._meshes:
            return
        self.mesh_prog["kind"].value = SURFACE if surface else kind
        # a plane: both of its sides; a striped sphere: its far stripes in the gaps; a surface: open at the cell edge
        two_sided = surface or kind in (3, 4)
        if two_sided:
            self.ctx.disable(moderngl.CULL_FACE)
        self._vao(kind, rows).render(instances=len(rows))
        if two_sided:
            self.ctx.enable(moderngl.CULL_FACE)

    def _peel_targets(self, size: tuple[int, int]) -> dict:
        """The depth peeling's textures and framebuffers for ``size`` (made again when it changes)."""
        if self._peel is not None and self._peel["size"] == size:
            return self._peel
        if self._peel is not None:
            for item in self._peel["release"]:
                item.release()
        ctx = self.ctx

        def depth_texture():
            tex = ctx.depth_texture(size)
            tex.compare_func = ""  # read as a value, not compared
            tex.filter = (ctx.NEAREST, ctx.NEAREST)
            return tex

        opaque, depths = depth_texture(), [depth_texture(), depth_texture()]
        layer, accum = ctx.texture(size, 4), ctx.texture(size, 4)
        weighted, cover = ctx.texture(size, 4, dtype="f2"), ctx.texture(size, 1, dtype="f2")
        textures = [opaque, *depths, layer, accum, weighted, cover]
        for tex in textures[3:]:
            tex.filter = (ctx.NEAREST, ctx.NEAREST)
        fbos = {"opaque_fbo": ctx.framebuffer(depth_attachment=opaque),
                "layers": [ctx.framebuffer([layer], d) for d in depths],
                "accum_fbo": ctx.framebuffer([accum]),
                "rest_fbo": ctx.framebuffer([weighted, cover])}
        self._peel = {"size": size, "opaque": opaque, "depths": depths, "layer": layer, "accum": accum,
                      "weighted": weighted, "cover": cover, **fbos,
                      "release": [*fbos["layers"], fbos["opaque_fbo"], fbos["accum_fbo"], fbos["rest_fbo"], *textures]}
        return self._peel

    def _draw_faded(self, size: tuple[int, int], solid, faded, span: tuple[float, float]) -> None:
        """The faded items over the scene in the bound framebuffer (whose opaque items are ``solid``): PEEL_LAYERS
        exact layers and the weighted rest behind them, put together front to back into one premultiplied image
        (the under operator), then that over the scene. ``span``: the view distances the scene lies within."""
        import moderngl

        ctx = self.ctx
        target = ctx.fbo
        peel = self._peel_targets(size)
        prog = self.mesh_prog

        def render_faded():
            for kind, rows in faded:
                self._render(kind, rows)

        def under(quad):  # into the image so far, behind it: what is in front covers it by its opacity
            peel["accum_fbo"].use()
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE_MINUS_DST_ALPHA, moderngl.ONE
            quad.render()

        prog["peel"].value = 0
        peel["opaque_fbo"].use()  # the opaque scene's depth, as a texture to peel in front of
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        peel["opaque_fbo"].clear(depth=1.0)
        for kind, rows in solid:
            self._render(kind, rows)
        peel["opaque"].use(1)
        peel["accum_fbo"].clear(0.0, 0.0, 0.0, 0.0)
        for n in range(PEEL_LAYERS):
            fbo = peel["layers"][n % 2]
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            ctx.disable(moderngl.BLEND)
            ctx.enable(moderngl.DEPTH_TEST)
            prog["peel"].value = 1 if n == 0 else 2
            if n:
                peel["depths"][(n - 1) % 2].use(2)
            render_faded()
            peel["layer"].use(3)
            under(self._quad)
        # the rest, behind the last peeled layer: no depth test, summed (order independent)
        peel["depths"][(PEEL_LAYERS - 1) % 2].use(2)
        peel["rest_fbo"].use()
        peel["rest_fbo"].clear(0.0, 0.0, 0.0, 0.0)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        prog["peel"].value = 3
        prog["depth_span"].value = span
        render_faded()
        peel["weighted"].use(4)
        peel["cover"].use(5)
        under(self._rest_quad)
        prog["peel"].value = 0
        target.use()
        ctx.viewport = (0, 0, *size)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        peel["accum"].use(3)
        self._quad.render()
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)

    def set_lines(self, points: np.ndarray | None) -> None:
        if self._line_vao is not None:
            self._line_vao.release()
            self._lines.release()
            self._line_vao = self._lines = None
        if points is not None and len(points):
            self._lines = self.ctx.buffer(np.ascontiguousarray(points, "f4").tobytes())
            self._line_vao = self.ctx.vertex_array(self.line_prog, [(self._lines, "3f", "in_pos")])
            self._line_count = len(points)

    def draw(self, camera: Camera, size: tuple[int, int], depth: float, batches, *, lines: bool = True) -> None:
        """``batches``: [(kind, rows)] with kind 0 sphere, 1 cylinder, 2 cone, 3 disc (from its centre a along the
        normal towards b; seen from both sides), 4 striped sphere (sphere_instances; stripes across its z, the
        gaps not drawn), ("surface", key) a mesh of set_surface (one row: its colour and opacity), and rows from
        *_instances; each split into its opaque rows and its
        faded ones (depth peeled over the opaque scene)."""
        import moderngl

        ctx = self.ctx
        width, height = max(size[0], 1), max(size[1], 1)
        ctx.viewport = (0, 0, width, height)
        ctx.clear(*self.background, 1.0)
        view = camera.view()
        proj = camera.projection(width / height, depth)
        for prog in (self.mesh_prog, self.line_prog):
            prog["view"].write(view.T.astype("f4").tobytes())
            prog["proj"].write(proj.T.astype("f4").tobytes())
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)
        ctx.fbo.depth_mask = True  # depth writes belong to the framebuffer in moderngl (not the context)
        self.mesh_prog["peel"].value = 0
        opaque, faded = [], []
        for kind, rows in batches:
            rows = rows[rows[:, 10] >= HIDDEN]
            solid = rows[rows[:, 10] >= OPAQUE]
            if len(solid):
                self._render(kind, solid)
                opaque.append((kind, solid))
            soft = rows[rows[:, 10] < OPAQUE]
            if len(soft):
                faded.append((kind, soft))
        if lines and self._line_vao is not None:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            self.line_prog["color"].value = (0.45, 0.48, 0.55, 0.6)
            self._line_vao.render(moderngl.LINES, vertices=self._line_count)
        if faded:
            span = (max(camera.distance - depth, 0.0), camera.distance + depth)
            self._draw_faded((width, height), opaque, faded, span)
        ctx.disable(moderngl.BLEND)
