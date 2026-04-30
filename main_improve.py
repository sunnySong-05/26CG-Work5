import taichi as ti
import math

ti.init(arch=ti.gpu)

res = (1200, 1200)
SAMPLES = 4

image = ti.Vector.field(3, dtype=ti.f32, shape=res)

camera_pos = ti.Vector([0.0, 1.0, 5.0])

light_pos = ti.Vector.field(3, dtype=ti.f32, shape=())
max_bounces = ti.field(dtype=ti.i32, shape=())

light_pos[None] = [2.0, 5.0, 2.0]
max_bounces[None] = 4

EPS = 1e-4
IOR = 1.5  # 折射率（玻璃）

# 求交函数
@ti.func
def intersect_sphere(ro, rd, center, radius):
    oc = ro - center
    b = oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    h = b * b - c

    t = -1.0
    if h >= 0:
        temp = -b - ti.sqrt(h)
        if temp > 0:
            t = temp
    return t


@ti.func
def intersect_plane(ro, rd):
    t = -1.0
    if abs(rd.y) >= 1e-6:
        temp = (-1.0 - ro.y) / rd.y
        if temp > 0:
            t = temp
    return t


# 折射计算（Snell's Law）
@ti.func
def refract(I, N, eta):
    cosi = -max(-1.0, min(1.0, I.dot(N)))
    sint2 = eta * eta * (1.0 - cosi * cosi)

    T = ti.Vector([0.0, 0.0, 0.0])
    tir = 0  # 是否全反射

    if sint2 > 1.0:
        tir = 1
    else:
        cost = ti.sqrt(1.0 - sint2)
        T = eta * I + (eta * cosi - cost) * N
        T = T.normalized()

    return T, tir


# 场景求交
@ti.func
def scene_intersect(ro, rd):
    t_min = 1e8
    hit_id = -1
    normal = ti.Vector([0.0, 0.0, 0.0])
    hit_point = ti.Vector([0.0, 0.0, 0.0])

    # 左球（玻璃）
    t = intersect_sphere(ro, rd, ti.Vector([-1.5, 0.0, 0.0]), 1.0)
    if 0 < t < t_min:
        t_min = t
        hit_id = 1
        hit_point = ro + rd * t
        normal = (hit_point - ti.Vector([-1.5, 0.0, 0.0])).normalized()

    # 右球（镜面）
    t = intersect_sphere(ro, rd, ti.Vector([1.5, 0.0, 0.0]), 1.0)
    if 0 < t < t_min:
        t_min = t
        hit_id = 2
        hit_point = ro + rd * t
        normal = (hit_point - ti.Vector([1.5, 0.0, 0.0])).normalized()

    # 地面
    t = intersect_plane(ro, rd)
    if 0 < t < t_min:
        t_min = t
        hit_id = 3
        hit_point = ro + rd * t
        normal = ti.Vector([0.0, 1.0, 0.0])

    return hit_id, hit_point, normal


# 阴影
@ti.func
def in_shadow(p, light_dir):
    ro = p + light_dir * EPS
    rd = light_dir

    hit_id, _, _ = scene_intersect(ro, rd)

    res = 0
    if hit_id != -1:
        res = 1
    return res


# 核心：单条光线追踪
@ti.func
def trace(ro, rd):
    throughput = ti.Vector([1.0, 1.0, 1.0])
    final_color = ti.Vector([0.0, 0.0, 0.0])

    for bounce in range(5):
        if bounce >= max_bounces[None]:
            break

        hit_id, p, n = scene_intersect(ro, rd)

        if hit_id == -1:
            break

        # 漫反射
        if hit_id == 3:
            light_dir = (light_pos[None] - p).normalized()
            shadow = in_shadow(p + n * EPS, light_dir)

            diff = max(n.dot(light_dir), 0.0)

            color = ti.Vector([1.0, 1.0, 1.0])
            if (int(ti.floor(p.x)) + int(ti.floor(p.z))) % 2 == 0:
                color = ti.Vector([0.1, 0.1, 0.1])

            if shadow == 1:
                diff *= 0.1

            final_color += throughput * color * diff
            break

        # 镜面
        if hit_id == 2:
            rd = rd - 2 * rd.dot(n) * n
            ro = p + n * EPS
            throughput *= 0.8

        # 玻璃
        if hit_id == 1:
            eta = 1.0 / IOR
            N = n

            if rd.dot(n) > 0:
                N = -n
                eta = IOR

            refr_dir, tir = refract(rd, N, eta)

            if tir == 1:
                # 全反射
                rd = rd - 2 * rd.dot(n) * n
            else:
                rd = refr_dir

            ro = p + rd.normalized() * EPS
            throughput *= 0.9

    return final_color


# 渲染（加入MSAA）
@ti.kernel
def render():
    for i, j in image:
        color = ti.Vector([0.0, 0.0, 0.0])

        for k in range(SAMPLES):
            # 随机采样（抗锯齿）
            u = (i + ti.random()) / res[0] * 2 - 1
            v = (j + ti.random()) / res[1] * 2 - 1

            ro = camera_pos
            rd = ti.Vector([u, v, -1.5]).normalized()

            color += trace(ro, rd)

        image[i, j] = color / SAMPLES


# UI
window = ti.ui.Window("Ray Tracing Advanced", res)
canvas = window.get_canvas()
gui = window.get_gui()

while window.running:
    lx = light_pos[None][0]
    ly = light_pos[None][1]
    lz = light_pos[None][2]

    lx = gui.slider_float("Light X", lx, -5, 5)
    ly = gui.slider_float("Light Y", ly, 0, 10)
    lz = gui.slider_float("Light Z", lz, -5, 5)

    light_pos[None] = [lx, ly, lz]

    b = max_bounces[None]
    b = gui.slider_int("Max Bounces", b, 1, 5)
    max_bounces[None] = b

    render()
    canvas.set_image(image)
    window.show()