#!/usr/bin/env python3
"""Draw a binary PNG mask at the source image's resolution."""

import argparse
from collections import deque
import math
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk


DEFAULT_IMAGE_DIR = Path("/home/nvidia/colmap_data/DjiData_All/images")
AFFINE = getattr(Image, "Transform", Image).AFFINE
BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def draw_segment(mask, start, end, width, value):
    draw = ImageDraw.Draw(mask)
    draw.line((start, end), fill=value, width=width)
    if width > 1:
        x, y = end
        left, top = x - width // 2, y - width // 2
        draw.ellipse((left, top, left + width - 1, top + width - 1), fill=value)


def save_png(mask, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        mask.save(temporary, format="PNG")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class MaskEditor:
    def __init__(self, root, image_dir):
        self.root = root
        self.image_dir = image_dir
        self.image_path = None
        self.image = None
        self.mask = None
        self.save_dir = Path.cwd()
        self.history = deque(maxlen=12)
        self.revision = self.saved_revision = None
        self.stroke = None
        self.pan_start = None
        self.scale = 1.0
        self.offset = (0.0, 0.0)
        self.fitted = True
        self.preview_pending = False
        self.preview_key = None
        self.preview_background = None
        self.preview_tint = None
        self.photo = None

        root.title("2DGS 掩码绘制")
        root.geometry("1100x760")
        root.minsize(720, 360)

        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="打开图像…", command=self.open_image).pack(side=tk.LEFT)
        self.save_button = ttk.Button(toolbar, text="保存 PNG…", command=self.save_mask)
        self.save_button.pack(side=tk.LEFT, padx=(6, 16))

        self.brush_value = tk.IntVar(value=255)
        ttk.Radiobutton(toolbar, text="画笔", variable=self.brush_value, value=255).pack(side=tk.LEFT)
        ttk.Radiobutton(toolbar, text="橡皮", variable=self.brush_value, value=0).pack(side=tk.LEFT)
        ttk.Label(toolbar, text="笔宽（原图像素）").pack(side=tk.LEFT, padx=(14, 4))
        self.brush_width = tk.StringVar(value="48")
        ttk.Spinbox(toolbar, from_=1, to=1024, width=5, textvariable=self.brush_width).pack(side=tk.LEFT)

        self.undo_button = ttk.Button(toolbar, text="撤销", command=self.undo)
        self.undo_button.pack(side=tk.LEFT, padx=(16, 4))
        self.clear_button = ttk.Button(toolbar, text="清空", command=self.clear)
        self.clear_button.pack(side=tk.LEFT)
        self.fit_button = ttk.Button(toolbar, text="适合窗口", command=self.fit_image)
        self.fit_button.pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(root, background="#161c22", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor=tk.NW)

        footer = ttk.Frame(root, padding=(8, 6))
        footer.pack(fill=tk.X)
        self.status = tk.StringVar(value="请选择一张图像")
        ttk.Label(footer, textvariable=self.status).pack(side=tk.LEFT)
        ttk.Label(footer, text="左键绘制 · 滚轮缩放 · 右键拖动").pack(side=tk.RIGHT)

        self.canvas.bind("<Configure>", self.resize_canvas)
        self.canvas.bind("<ButtonPress-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.continue_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)
        self.canvas.bind("<ButtonPress-3>", self.start_pan)
        self.canvas.bind("<B3-Motion>", self.move_pan)
        self.canvas.bind("<ButtonRelease-3>", self.end_pan)
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Button-4>", self.zoom)
        self.canvas.bind("<Button-5>", self.zoom)
        root.bind("<Control-o>", lambda event: self.open_image())
        root.bind("<Control-s>", lambda event: self.save_mask())
        root.bind("<Control-z>", lambda event: self.undo())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.update_buttons()

    def open_image(self):
        filename = filedialog.askopenfilename(
            parent=self.root,
            title="选择图像",
            initialdir=self.image_path.parent if self.image_path else self.image_dir,
            filetypes=[("图像", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.JPG *.JPEG *.PNG"),
                       ("所有文件", "*")],
        )
        if not filename:
            return
        path = Path(filename).resolve()
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except (OSError, Image.DecompressionBombError) as error:
            messagebox.showerror("无法打开图像", str(error), parent=self.root)
            return
        if not self.confirm_switch():
            return
        self.image_path = path
        self.image = image
        self.mask = Image.new("L", image.size)
        self.history.clear()
        self.revision = self.saved_revision = object()
        self.stroke = self.pan_start = None
        self.preview_key = None
        self.status.set(f"{path.name}  {image.width} × {image.height}")
        self.fit_image()
        self.update_buttons()

    def save_mask(self):
        if self.mask is None:
            return False
        filename = filedialog.asksaveasfilename(
            parent=self.root,
            title="保存二值掩码",
            initialdir=self.save_dir,
            initialfile=self.image_path.stem + ".png",
            defaultextension=".png",
            filetypes=[("PNG 掩码", "*.png")],
        )
        if not filename:
            return False
        path = Path(filename)
        if path.suffix.lower() != ".png":
            messagebox.showerror("无法保存掩码", "请使用 .png 扩展名。", parent=self.root)
            return False
        if path.resolve() == self.image_path:
            messagebox.showerror("无法保存掩码", "请选择不同于原图的保存路径。", parent=self.root)
            return False
        try:
            save_png(self.mask, path)
        except OSError as error:
            messagebox.showerror("无法保存掩码", str(error), parent=self.root)
            return False
        self.saved_revision = self.revision
        self.save_dir = path.parent
        self.status.set(f"已保存 {path.name}  {self.mask.width} × {self.mask.height}")
        return True

    def confirm_switch(self):
        if self.revision is self.saved_revision:
            return True
        choice = messagebox.askyesnocancel("保存掩码", "保存当前掩码的修改吗？", parent=self.root)
        if choice is None:
            return False
        return self.save_mask() if choice else True

    def close(self):
        if self.confirm_switch():
            self.root.destroy()

    def update_buttons(self):
        state = tk.NORMAL if self.image is not None else tk.DISABLED
        for button in (self.save_button, self.clear_button, self.fit_button):
            button.configure(state=state)
        self.undo_button.configure(state=tk.NORMAL if self.history else tk.DISABLED)

    def remember_mask(self):
        self.history.append((self.mask.copy(), self.revision))
        self.revision = object()
        self.status.set(f"{self.image_path.name}  {self.mask.width} × {self.mask.height}  ·  未保存")
        self.update_buttons()

    def clear(self):
        if self.mask is not None and self.mask.getbbox():
            self.end_stroke()
            self.remember_mask()
            self.mask.paste(0, (0, 0, *self.mask.size))
            self.request_preview()

    def undo(self):
        if self.history:
            self.end_stroke()
            self.mask, self.revision = self.history.pop()
            status = f"{self.image_path.name}  {self.mask.width} × {self.mask.height}"
            if self.revision is not self.saved_revision:
                status += "  ·  未保存"
            self.status.set(status)
            self.update_buttons()
            self.request_preview()

    def source_pixel(self, event):
        x, y = self.offset
        return (math.floor((event.x + 0.5 - x) / self.scale),
                math.floor((event.y + 0.5 - y) / self.scale))

    def start_stroke(self, event):
        if self.mask is None or self.pan_start is not None:
            return
        point = self.source_pixel(event)
        if not (0 <= point[0] < self.mask.width and 0 <= point[1] < self.mask.height):
            return
        try:
            width = min(1024, max(1, int(self.brush_width.get())))
        except ValueError:
            width = 48
        self.brush_width.set(str(width))
        self.remember_mask()
        self.stroke = (point, width, self.brush_value.get())
        draw_segment(self.mask, point, point, width, self.stroke[2])
        self.request_preview()

    def continue_stroke(self, event):
        if self.stroke is not None:
            start, width, value = self.stroke
            end = self.source_pixel(event)
            if start != end:
                draw_segment(self.mask, start, end, width, value)
                self.stroke = (end, width, value)
                self.request_preview()

    def end_stroke(self, event=None):
        if event is not None:
            self.continue_stroke(event)
        self.stroke = None

    def canvas_size(self):
        return self.canvas.winfo_width(), self.canvas.winfo_height()

    def fit_scale(self):
        width, height = self.canvas_size()
        return min(width / self.image.width, height / self.image.height, 1.0)

    def fit_image(self):
        if self.image is not None:
            width, height = self.canvas_size()
            self.fitted = True
            self.scale = self.fit_scale()
            self.offset = ((width - self.image.width * self.scale) / 2,
                           (height - self.image.height * self.scale) / 2)
            self.request_preview()

    def resize_canvas(self, event):
        if self.fitted:
            self.fit_image()
        else:
            self.request_preview()

    def zoom(self, event):
        if self.image is None or self.stroke is not None or self.pan_start is not None:
            return
        factor = 1.2 if event.num == 4 or event.delta > 0 else 1 / 1.2
        new_scale = min(4.0, max(self.fit_scale(), self.scale * factor))
        if new_scale == self.scale:
            return
        x, y = self.offset
        cursor_x, cursor_y = event.x + 0.5, event.y + 0.5
        ratio = new_scale / self.scale
        self.offset = (cursor_x - (cursor_x - x) * ratio, cursor_y - (cursor_y - y) * ratio)
        self.scale = new_scale
        self.fitted = False
        self.request_preview()

    def start_pan(self, event):
        if self.image is not None and self.stroke is None:
            self.pan_start = (event.x, event.y, *self.offset)

    def move_pan(self, event):
        if self.pan_start is not None:
            start_x, start_y, x, y = self.pan_start
            self.offset = (x + event.x - start_x, y + event.y - start_y)
            self.fitted = False
            self.request_preview()

    def end_pan(self, event):
        self.move_pan(event)
        self.pan_start = None

    def request_preview(self):
        if not self.preview_pending:
            self.preview_pending = True
            self.root.after_idle(self.render_preview)

    def render_preview(self):
        self.preview_pending = False
        if self.image is None:
            return
        canvas_width, canvas_height = self.canvas_size()
        x, y = self.offset
        left = max(0, math.floor(x))
        top = max(0, math.floor(y))
        right = min(canvas_width, math.ceil(x + self.image.width * self.scale))
        bottom = min(canvas_height, math.ceil(y + self.image.height * self.scale))
        if right <= left or bottom <= top:
            self.canvas.itemconfigure(self.image_item, image="")
            self.photo = None
            return

        size = (right - left, bottom - top)
        inv = 1 / self.scale
        affine = (inv, 0, (left - x) * inv, 0, inv, (top - y) * inv)
        key = (size, affine)
        if key != self.preview_key:
            background = self.image.transform(size, AFFINE, affine, BILINEAR)
            self.preview_background = background
            self.preview_tint = Image.blend(background, Image.new("RGB", size, "#35e6a7"), 0.55)
            self.preview_key = key
        alpha = self.mask.transform(size, AFFINE, affine, BILINEAR)
        preview = Image.composite(self.preview_tint, self.preview_background, alpha)
        self.photo = ImageTk.PhotoImage(preview, master=self.root)
        self.canvas.coords(self.image_item, left, top)
        self.canvas.itemconfigure(self.image_item, image=self.photo)


def main():
    parser = argparse.ArgumentParser(description="手动绘制与原图同尺寸的二值 PNG 掩码。")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="选图窗口的初始目录")
    args = parser.parse_args()
    image_dir = args.image_dir.expanduser().resolve()
    if not image_dir.is_dir():
        parser.error(f"图像目录不存在：{image_dir}")
    try:
        root = tk.Tk()
    except tk.TclError as error:
        parser.exit(1, f"无法启动图形窗口，请在有桌面显示的会话中运行。\n{error}\n")
    editor = MaskEditor(root, image_dir)
    root.after_idle(editor.open_image)
    root.mainloop()


if __name__ == "__main__":
    main()
