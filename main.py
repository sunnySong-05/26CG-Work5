#采用Whitted-Style 光线追踪模型
import taichi as ti

#初始化taichi，优先使用CUDA
ti.init(arch=ti.gpu)

#创建图像缓冲区，设置分辨率和像素（RGB）
res = (1200, 1200)
image = ti.Vector.field(3, dtype=ti.f32, shape=res)
#相机位置
camera_pos = ti.Vector([0.0, 1.0, 5.0])

#设置光源位置和最大反射次数
light_pos = ti.Vector.field(3, dtype=ti.f32, shape=())
max_bounces = ti.field(dtype=ti.i32, shape=())

light_pos[None] = [2.0, 5.0, 2.0]
max_bounces[None] = 3

#设置防止自相交的偏移量
EPS = 1e-4

#核心：求交函数（单出口 return）
@ti.func
def intersect_sphere(ro, rd, center, radius):
    oc = ro - center #光线起点到球心的向量
    b = oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    h = b * b - c #解方程得光线与物体是否有交点，h>=0有，h<0没有

    t = -1.0
    if h >= 0:
        temp = -b - ti.sqrt(h) #计算最近的交点
        if temp > 0: #只保留在前方的交点
            t = temp
    return t

#平面求交
@ti.func
def intersect_plane(ro, rd):
    t = -1.0
    if abs(rd.y) >= 1e-6:
        temp = (-1.0 - ro.y) / rd.y
        if temp > 0:
            t = temp
    return t


#场景求交
@ti.func
def scene_intersect(ro, rd):
    t_min = 1e8
    hit_id = -1
    normal = ti.Vector([0.0, 0.0, 0.0])
    hit_point = ti.Vector([0.0, 0.0, 0.0])

    #计算击中的是哪个物体
    #红球
    t = intersect_sphere(ro, rd, ti.Vector([-1.5, 0.0, 0.0]), 1.0)
    if 0 < t < t_min:
        t_min = t
        hit_id = 1
        hit_point = ro + rd * t
        normal = (hit_point - ti.Vector([-1.5, 0.0, 0.0])).normalized()

    #镜面球
    t = intersect_sphere(ro, rd, ti.Vector([1.5, 0.0, 0.0]), 1.0)
    if 0 < t < t_min:
        t_min = t
        hit_id = 2
        hit_point = ro + rd * t
        normal = (hit_point - ti.Vector([1.5, 0.0, 0.0])).normalized()

    #地面
    t = intersect_plane(ro, rd)
    if 0 < t < t_min:
        t_min = t
        hit_id = 3
        hit_point = ro + rd * t
        normal = ti.Vector([0.0, 1.0, 0.0])

    return hit_id, hit_point, normal


#阴影检测
@ti.func
def in_shadow(p, light_dir):
    ro = p + light_dir * EPS #离开表面再发射光线，避免与自身相交
    rd = light_dir

    hit_id, _, _ = scene_intersect(ro, rd)

    res = 0
    if hit_id != -1: #若中途撞到物体则位于阴影中
        res = 1
    return res


#渲染
@ti.kernel
def render():
    for i, j in image:
        #生成光线
        uv = ti.Vector([
            (i + 0.5) / res[0] * 2 - 1,
            (j + 0.5) / res[1] * 2 - 1
        ])

        ro = camera_pos
        rd = ti.Vector([uv.x, uv.y, -1.5]).normalized()

        #初始化光线
        throughput = ti.Vector([1.0, 1.0, 1.0])
        final_color = ti.Vector([0.0, 0.0, 0.0])

        #光线弹射循环
        for bounce in range(5):
            if bounce >= max_bounces[None]:
                break

            hit_id, p, n = scene_intersect(ro, rd)

            #没打到，结束循环
            if hit_id == -1:
                break

            #漫反射
            if hit_id == 1 or hit_id == 3:
                light_dir = (light_pos[None] - p).normalized()
                shadow = in_shadow(p + n * EPS, light_dir)

                diff = n.dot(light_dir)
                if diff < 0:
                    diff = 0

                color = ti.Vector([1.0, 1.0, 1.0])

                #地面棋盘
                if hit_id == 3:
                    if (int(ti.floor(p.x)) + int(ti.floor(p.z))) % 2 == 0:
                        color = ti.Vector([0.1, 0.1, 0.1])

                #红球
                if hit_id == 1:
                    color = ti.Vector([1.0, 0.2, 0.2])

                if shadow == 1:
                    diff *= 0.1

                final_color += throughput * color * diff
                break

            #镜面反射
            if hit_id == 2:
                rd = rd - 2 * rd.dot(n) * n
                ro = p + n * EPS
                throughput *= 0.8

        image[i, j] = final_color


#UI
window = ti.ui.Window("Whitted Ray Tracing", res)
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