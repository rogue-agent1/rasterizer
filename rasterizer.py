#!/usr/bin/env python3
"""rasterizer.py — Software triangle rasterizer with z-buffer.

Renders 3D triangles to a framebuffer using scanline rasterization,
perspective projection, z-buffering, and flat shading. Outputs PPM.

One file. Zero deps. Does one thing well.
"""

import math
import sys


class Vec3:
    __slots__ = ('x', 'y', 'z')
    def __init__(self, x=0, y=0, z=0):
        self.x, self.y, self.z = x, y, z
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def cross(self, o): return Vec3(self.y*o.z-self.z*o.y, self.z*o.x-self.x*o.z, self.x*o.y-self.y*o.x)
    def length(self): return math.sqrt(self.dot(self))
    def normalize(self):
        l = self.length()
        return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else Vec3()


class Framebuffer:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.color = [(0, 0, 0)] * (w * h)
        self.zbuf = [float('inf')] * (w * h)

    def set_pixel(self, x: int, y: int, z: float, r: int, g: int, b: int):
        if 0 <= x < self.w and 0 <= y < self.h:
            idx = y * self.w + x
            if z < self.zbuf[idx]:
                self.zbuf[idx] = z
                self.color[idx] = (r, g, b)

    def to_ppm(self) -> str:
        lines = [f"P3\n{self.w} {self.h}\n255"]
        for y in range(self.h):
            row = []
            for x in range(self.w):
                r, g, b = self.color[y * self.w + x]
                row.append(f"{r} {g} {b}")
            lines.append(" ".join(row))
        return "\n".join(lines)

    def to_ascii(self, chars=" .:-=+*#%@") -> str:
        """Render as ASCII art using depth buffer."""
        lines = []
        min_z = min(z for z in self.zbuf if z < float('inf')) if any(z < float('inf') for z in self.zbuf) else 0
        max_z = max(z for z in self.zbuf if z < float('inf')) if any(z < float('inf') for z in self.zbuf) else 1
        rng = max_z - min_z if max_z > min_z else 1
        for y in range(self.h):
            row = []
            for x in range(self.w):
                idx = y * self.w + x
                r, g, b = self.color[idx]
                if self.zbuf[idx] == float('inf'):
                    row.append(' ')
                else:
                    brightness = (r + g + b) / (3 * 255)
                    ci = min(int(brightness * (len(chars) - 1)), len(chars) - 1)
                    row.append(chars[ci])
            lines.append("".join(row))
        return "\n".join(lines)


def project(v: Vec3, w: int, h: int, fov: float = 60) -> tuple[float, float, float]:
    """Perspective projection."""
    f = 1.0 / math.tan(math.radians(fov) / 2)
    aspect = w / h
    z = v.z if v.z != 0 else 0.001
    sx = (v.x * f / (z * aspect) + 1) * w / 2
    sy = (-v.y * f / z + 1) * h / 2
    return sx, sy, z


def edge_fn(a, b, c) -> float:
    """Edge function for point c relative to edge a→b."""
    return (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])


def rasterize_triangle(fb: Framebuffer, v0: Vec3, v1: Vec3, v2: Vec3, color: tuple[int, int, int], light_dir: Vec3 | None = None):
    """Rasterize a single triangle with flat shading."""
    # Compute face normal for lighting
    edge1 = v1 - v0
    edge2 = v2 - v0
    normal = edge1.cross(edge2).normalize()

    if light_dir:
        intensity = max(0.1, normal.dot(light_dir))
    else:
        intensity = 1.0

    r = min(255, int(color[0] * intensity))
    g = min(255, int(color[1] * intensity))
    b = min(255, int(color[2] * intensity))

    # Project to screen
    p0 = project(v0, fb.w, fb.h)
    p1 = project(v1, fb.w, fb.h)
    p2 = project(v2, fb.w, fb.h)

    # Bounding box
    min_x = max(0, int(min(p0[0], p1[0], p2[0])))
    max_x = min(fb.w - 1, int(max(p0[0], p1[0], p2[0])) + 1)
    min_y = max(0, int(min(p0[1], p1[1], p2[1])))
    max_y = min(fb.h - 1, int(max(p0[1], p1[1], p2[1])) + 1)

    area = edge_fn(p0, p1, p2)
    if abs(area) < 0.001:
        return  # Degenerate triangle

    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            px = (x + 0.5, y + 0.5)
            w0 = edge_fn(p1, p2, px)
            w1 = edge_fn(p2, p0, px)
            w2 = edge_fn(p0, p1, px)
            if (w0 >= 0 and w1 >= 0 and w2 >= 0) or (w0 <= 0 and w1 <= 0 and w2 <= 0):
                # Barycentric interpolation for z
                w0 /= area; w1 /= area; w2 /= area
                z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
                fb.set_pixel(x, y, z, r, g, b)


def make_cube(center: Vec3, size: float) -> list[tuple[Vec3, Vec3, Vec3, tuple]]:
    """Generate cube triangles."""
    s = size / 2
    cx, cy, cz = center.x, center.y, center.z
    verts = [
        Vec3(cx-s, cy-s, cz-s), Vec3(cx+s, cy-s, cz-s),
        Vec3(cx+s, cy+s, cz-s), Vec3(cx-s, cy+s, cz-s),
        Vec3(cx-s, cy-s, cz+s), Vec3(cx+s, cy-s, cz+s),
        Vec3(cx+s, cy+s, cz+s), Vec3(cx-s, cy+s, cz+s),
    ]
    faces = [
        (0,1,2,3, (200,50,50)),  (4,6,5,7, (50,200,50)),
        (0,4,5,1, (50,50,200)),  (2,6,7,3, (200,200,50)),
        (0,3,7,4, (200,50,200)), (1,5,6,2, (50,200,200)),
    ]
    tris = []
    for a,b,c,d,col in faces:
        tris.append((verts[a], verts[b], verts[c], col))
        tris.append((verts[a], verts[c], verts[d], col))
    return tris


def demo():
    print("=== Software Rasterizer ===\n")
    fb = Framebuffer(80, 40)
    light = Vec3(0.5, 0.8, -0.5).normalize()

    # Render a rotated cube
    angle = 0.5
    ca, sa = math.cos(angle), math.sin(angle)
    tris = make_cube(Vec3(0, 0, 4), 1.5)

    for v0, v1, v2, color in tris:
        # Rotate around Y
        def rot(v):
            x = v.x * ca + v.z * sa
            z = -v.x * sa + v.z * ca
            return Vec3(x, v.y, z)
        rasterize_triangle(fb, rot(v0), rot(v1), rot(v2), color, light)

    print(fb.to_ascii())
    print(f"\nRendered {len(tris)} triangles to {fb.w}x{fb.h} framebuffer")

    if '--ppm' in sys.argv:
        with open('output.ppm', 'w') as f:
            f.write(fb.to_ppm())
        print("Saved output.ppm")


if __name__ == '__main__':
    if '--test' in sys.argv:
        fb = Framebuffer(10, 10)
        fb.set_pixel(5, 5, 1.0, 255, 0, 0)
        assert fb.color[5 * 10 + 5] == (255, 0, 0)
        fb.set_pixel(5, 5, 0.5, 0, 255, 0)  # closer
        assert fb.color[5 * 10 + 5] == (0, 255, 0)
        fb.set_pixel(5, 5, 2.0, 0, 0, 255)  # further, should NOT overwrite
        assert fb.color[5 * 10 + 5] == (0, 255, 0)
        # Triangle
        fb2 = Framebuffer(20, 20)
        rasterize_triangle(fb2, Vec3(0, 0, 3), Vec3(1, 0, 3), Vec3(0, 1, 3), (255, 255, 255))
        filled = sum(1 for c in fb2.color if c != (0, 0, 0))
        assert filled > 0, "Triangle should have rasterized pixels"
        # PPM output
        ppm = fb.to_ppm()
        assert ppm.startswith("P3")
        print("All tests passed ✓")
    else:
        demo()
