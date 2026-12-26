import time

import glfw
import mujoco
import numpy as np
from OpenGL.GL import glClear, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT

XML_PATH = "models/humanoid.xml"


class Viewer:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.paused = False
        self.button_left = self.button_right = self.button_middle = False
        self.last_x = self.last_y = 0.0

        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(1200, 900, "MuJoCo Humanoid", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("GLFW window creation failed")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        wx, wy, ww, wh = glfw.get_monitor_workarea(glfw.get_primary_monitor())
        glfw.set_window_size(self.window, min(1200, ww - 40), min(900, wh - 80))
        glfw.set_window_pos(self.window, wx + 20, wy + 20)

        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.scn = mujoco.MjvScene(model, maxgeom=2000)
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.distance = 6.0
        self.torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        if self.torso_id < 0:
            self.torso_id = next(
                (i for i in range(model.nbody)
                 if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").endswith("_torso")), 1)
        self.pan_offset = np.zeros(3)

        glfw.set_mouse_button_callback(self.window, self.on_mouse_button)
        glfw.set_cursor_pos_callback(self.window, self.on_cursor_pos)
        glfw.set_scroll_callback(self.window, self.on_scroll)
        glfw.set_key_callback(self.window, self.on_key)

    def on_mouse_button(self, window, button, action, mods):
        pressed = action == glfw.PRESS
        if button == glfw.MOUSE_BUTTON_LEFT:
            self.button_left = pressed
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self.button_right = pressed
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            self.button_middle = pressed
        self.last_x, self.last_y = glfw.get_cursor_pos(window)

    def on_cursor_pos(self, window, x, y):
        dx, dy = x - self.last_x, y - self.last_y
        self.last_x, self.last_y = x, y
        if self.button_left:
            self.cam.azimuth += 0.5 * dx
            self.cam.elevation = max(-89.0, min(89.0, self.cam.elevation + 0.5 * dy))
        elif self.button_right or self.button_middle:
            az, el = np.radians(self.cam.azimuth), np.radians(self.cam.elevation)
            right = np.array([-np.sin(az), np.cos(az), 0.0])
            forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            up = np.cross(right, forward)
            scale = 0.0015 * self.cam.distance
            self.pan_offset += (-right * dx + up * dy) * scale

    def on_scroll(self, window, x, y):
        self.cam.distance *= np.exp(-0.15 * y)
        self.cam.distance = max(0.5, min(50.0, self.cam.distance))

    def on_key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_R:
            mujoco.mj_resetData(self.model, self.data)
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)

    def run(self, step_fn=None):
        while not glfw.window_should_close(self.window):
            step_start = time.time()
            if step_fn is not None:
                step_fn()
            elif not self.paused:
                mujoco.mj_step(self.model, self.data)
            self.cam.lookat[:] = self.data.xpos[self.torso_id] + self.pan_offset
            mujoco.mjv_updateScene(self.model, self.data, self.opt, self.pert,
                                   self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
            fw, fh = glfw.get_framebuffer_size(self.window)
            rect = mujoco.MjrRect(0, 0, fw, fh)
            mujoco.mjr_render(rect, self.scn, self.con)
            status = "PAUSED" if self.paused else "running"
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               rect, f"t = {self.data.time:6.2f}  [{status}]", "", self.con)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                               rect, "drag: rotate | right-drag: pan | wheel: zoom\nspace: pause | R: reset | Esc: quit",
                               "", self.con)
            glfw.swap_buffers(self.window)
            glfw.poll_events()
            remaining = self.model.opt.timestep - (time.time() - step_start)
            if remaining > 0:
                time.sleep(remaining)
        self.con.free()
        glfw.destroy_window(self.window)
        glfw.terminate()


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    Viewer(model, data).run()