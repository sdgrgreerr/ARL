# ARL (AudioRayLevel) v0.1.1
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import zlib
import cv2
import librosa
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import multiprocessing as mp

FFMPEG_PATH = r".\ffmpeg.exe"

if os.path.isfile(FFMPEG_PATH):
    ffmpeg_exec = FFMPEG_PATH
elif shutil.which("ffmpeg"):
    ffmpeg_exec = shutil.which("ffmpeg")
else:
    sys.exit("ffmpeg не найден!")
def detect_hw_encoder(ffmpeg_bin: str) -> str:
    """Тестирует аппаратные кодировщики (с приоритетом Intel Arc QSV)."""
    tests = [
        ("h264_qsv", ["-init_hw_device", "qsv=hw", "-filter_hw_device", "hw"]),
        ("h264_nvenc", []),
        ("h264_amf", []),
    ]
    for enc, extra_flags in tests:
        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error",
            *extra_flags,
            "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
            "-c:v", enc, "-f", "null", "-"
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0:
            return enc
    return "libx264"

class Utils:
    """Вспомогательные утилиты для работы с конфигурацией и цветами."""

    @staticmethod
    def decode_payload(raw_str: str) -> dict:
        raw_str = raw_str.strip()
        if raw_str.startswith("Z64:"):
            b64_data = raw_str[4:]
            compressed = base64.b64decode(b64_data)
            json_str = zlib.decompress(compressed).decode("utf-8")
            return json.loads(json_str)
        elif raw_str.startswith("{"):
            return json.loads(raw_str)
        elif os.path.isfile(raw_str):
            with open(raw_str, "r", encoding="utf-8") as f:
                return json.load(f)
        raise ValueError("Неизвестный формат строки! Ожидается JSON, Z64:... или путь к файлу.")

    @staticmethod
    def encode_payload(config_dict: dict) -> str:
        raw = json.dumps(config_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        compressed = zlib.compress(raw, level=9)
        return "Z64:" + base64.b64encode(compressed).decode("ascii")

    @staticmethod
    def hex_to_bgr(hex_str: str):
        h = hex_str.lstrip("#")
        r = int(h[0:2], 16)
        g = int(h[2:4], 16)
        b = int(h[4:6], 16)
        a = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
        return (b, g, r), a

    @staticmethod
    def hex_to_rgba(hex_str: str):
        h = hex_str.lstrip("#")
        r = int(h[0:2], 16)
        g = int(h[2:4], 16)
        b = int(h[4:6], 16)
        a = int(h[6:8], 16) if len(h) == 8 else 255
        return (r, g, b, a)

    @staticmethod
    def lerp_color(c1, c2, t: float):
        return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


class MotionController:
    """Математика плавных переходов (easing), движения и прозрачности."""

    @staticmethod
    def apply_easing(t: float, ease_type: str = "linear") -> float:
        t = max(0.0, min(1.0, t))
        if ease_type == "ease_in":
            return t * t * t
        elif ease_type == "ease_out":
            return 1.0 - pow(1.0 - t, 3)
        elif ease_type == "ease_in_out":
            return 4 * t * t * t if t < 0.5 else 1.0 - pow(-2 * t + 2, 3) / 2.0
        elif ease_type == "bounce":
            n1, d1 = 7.5625, 2.75
            if t < 1 / d1:
                return n1 * t * t
            elif t < 2 / d1:
                t -= 1.5 / d1
                return n1 * t * t + 0.75
            elif t < 2.5 / d1:
                t -= 2.25 / d1
                return n1 * t * t + 0.9375
            else:
                t -= 2.625 / d1
                return n1 * t * t + 0.984375
        return t  # linear

    @classmethod
    def get_alpha_multiplier(cls, t_sec: float, cfg: dict) -> float:
        start = cfg.get("start", 0.0)
        end = cfg.get("end", 999999.0)
        fi = cfg.get("fade_in", 0.0)
        fo = cfg.get("fade_out", 0.0)
        fi_type = cfg.get("fade_in_type", "linear")
        fo_type = cfg.get("fade_out_type", "linear")

        alpha = 1.0
        if fi > 0 and (t_sec - start) < fi:
            progress = (t_sec - start) / fi
            alpha *= cls.apply_easing(progress, fi_type)
        if fo > 0 and (end - t_sec) < fo:
            progress = (end - t_sec) / fo
            alpha *= cls.apply_easing(progress, fo_type)
        return max(0.0, min(1.0, alpha))

    @classmethod
    def get_position(cls, t_sec: float, cfg: dict) -> tuple:
        start = cfg.get("start", 0.0)
        end = cfg.get("end", 999999.0)

        x1 = cfg.get("x", cfg.get("x_start", 0))
        y1 = cfg.get("y", cfg.get("y_start", 0))
        x2 = cfg.get("x_end", x1)
        y2 = cfg.get("y_end", y1)

        if x1 == x2 and y1 == y2:
            return int(x1), int(y1)

        move_start = cfg.get("move_start", start)
        move_end = cfg.get("move_end", end)
        ease_type = cfg.get("move_ease", "linear")

        if t_sec <= move_start:
            progress = 0.0
        elif t_sec >= move_end:
            progress = 1.0
        else:
            raw_p = (t_sec - move_start) / max(0.0001, (move_end - move_start))
            progress = cls.apply_easing(raw_p, ease_type)

        cur_x = x1 + (x2 - x1) * progress
        cur_y = y1 + (y2 - y1) * progress
        return int(cur_x), int(cur_y)


class AudioAnalyzer:
    """Предварительный расчет спектра и энергетических огибающих трека."""

    def __init__(self, audio_path: str, fps: int):
        self.y, self.sr = librosa.load(audio_path, sr=22050)
        self.duration = librosa.get_duration(y=self.y, sr=self.sr)
        self.fps = fps
        self.total_frames = int(self.duration * fps)
        self.hop_length = int(self.sr / fps)
        self.n_fft = 4096

        self.stft = np.abs(librosa.stft(self.y, n_fft=self.n_fft, hop_length=self.hop_length))
        self.freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        self.num_frames = min(self.total_frames, self.stft.shape[1])

    def get_band_energy(self, f_min: float, f_max: float, smooth: float = 0.75, power: float = 1.0) -> np.ndarray:
        idx = np.where((self.freqs >= f_min) & (self.freqs <= f_max))[0]
        if len(idx) == 0:
            idx = [np.argmin(np.abs(self.freqs - (f_min + f_max) / 2.0))]
        raw = np.mean(self.stft[idx, :self.num_frames], axis=0)
        db = librosa.amplitude_to_db(raw, ref=np.max)
        norm = np.clip((db + 50.0) / 50.0, 0.0, 1.0)
        for t in range(1, len(norm)):
            norm[t] = max(norm[t], norm[t - 1] * smooth)
        return np.power(norm, power)

    def get_bars_matrix(self, freqs_list: list, smooth: float = 0.72, db_floor: float = 55.0) -> np.ndarray:
        n = len(freqs_list)
        target_freqs = np.array(freqs_list, dtype=float)
        sorted_idx = np.argsort(target_freqs)
        s_freqs = target_freqs[sorted_idx]

        edges = np.zeros(n + 1)
        if n == 1:
            edges[0] = max(20.0, s_freqs[0] * 0.85)
            edges[1] = s_freqs[0] * 1.15
        else:
            edges[1:-1] = (s_freqs[:-1] + s_freqs[1:]) / 2.0
            edges[0] = max(20.0, s_freqs[0] - (edges[1] - s_freqs[0]))
            edges[-1] = s_freqs[-1] + (s_freqs[-1] - edges[-2])

        data = np.zeros((n, self.num_frames))
        for rank, orig_i in enumerate(sorted_idx):
            idx = np.where((self.freqs >= edges[rank]) & (self.freqs <= edges[rank + 1]))[0]
            if len(idx) == 0:
                c = np.argmin(np.abs(self.freqs - s_freqs[rank]))
                data[orig_i, :] = self.stft[c, :self.num_frames]
            else:
                data[orig_i, :] = np.mean(self.stft[idx, :self.num_frames], axis=0)

        db = librosa.amplitude_to_db(data, ref=np.max)
        norm = np.clip((db + db_floor) / db_floor, 0.0, 1.0)
        for t in range(1, self.num_frames):
            norm[:, t] = np.maximum(norm[:, t], norm[:, t - 1] * smooth)
        return norm


class BaseElement:
    """Базовый класс для визуальных объектов (текст, фигуры)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.start = cfg.get("start", 0.0)
        self.end = cfg.get("end", 999999.0)

    def is_active(self, t_sec: float) -> bool:
        return self.start <= t_sec <= self.end

    def render(self, frame: np.ndarray, t_sec: float, energy: float = 1.0) -> np.ndarray:
        raise NotImplementedError


class TextElement(BaseElement):
    """Отрисовка текста с поддержкой шрифтов, кириллицы, обводки, движения и fade."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.text = cfg.get("text", "")
        self.font_size = int(cfg.get("font_size", 48))
        self.font_path = cfg.get("font", "arial.ttf")
        self.color = Utils.hex_to_rgba(cfg.get("color", "#FFFFFFFF"))
        self.stroke_width = int(cfg.get("stroke_width", 0))
        self.stroke_color = Utils.hex_to_rgba(cfg.get("stroke_color", "#000000FF"))
        self.align = cfg.get("align", "left")  # left, center, right
        self.react_scale = float(cfg.get("react_scale", 0.0))

        try:
            self.font = ImageFont.truetype(self.font_path, self.font_size)
        except IOError:
            self.font = ImageFont.load_default()

    def render(self, frame: np.ndarray, t_sec: float, energy: float = 1.0) -> np.ndarray:
        if not self.is_active(t_sec) or not self.text:
            return frame

        alpha_mult = MotionController.get_alpha_multiplier(t_sec, self.cfg)
        if alpha_mult <= 0.001:
            return frame

        x, y = MotionController.get_position(t_sec, self.cfg)

        # Динамический размер при аудио-реактивности
        cur_font = self.font
        if self.react_scale > 0:
            dyn_size = max(8, int(self.font_size * (1.0 + self.react_scale * energy)))
            try:
                cur_font = ImageFont.truetype(self.font_path, dyn_size)
            except IOError:
                pass

        # Перевод кадра в PIL RGBA для качественного рендеринга текста
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        txt_layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(txt_layer)

        bbox = draw.textbbox((0, 0), self.text, font=cur_font, stroke_width=self.stroke_width)
        text_w = bbox[2] - bbox[0]
        if self.align == "center":
            x -= text_w // 2
        elif self.align == "right":
            x -= text_w

        fill_col = (self.color[0], self.color[1], self.color[2], int(self.color[3] * alpha_mult))
        stroke_col = (
            self.stroke_color[0],
            self.stroke_color[1],
            self.stroke_color[2],
            int(self.stroke_color[3] * alpha_mult),
        )

        draw.text(
            (x, y),
            self.text,
            font=cur_font,
            fill=fill_col,
            stroke_width=self.stroke_width,
            stroke_fill=stroke_col,
        )

        combined = Image.alpha_composite(pil_img, txt_layer)
        return cv2.cvtColor(np.array(combined.convert("RGB")), cv2.COLOR_RGB2BGR)


class ShapeElement(BaseElement):
    """Отрисовка базовых и произвольных фигур с градиентами и эффектами области."""

    def render(self, frame: np.ndarray, t_sec: float, energy: float = 1.0) -> np.ndarray:
        if not self.is_active(t_sec):
            return frame

        alpha_mult = MotionController.get_alpha_multiplier(t_sec, self.cfg)
        if alpha_mult <= 0.001:
            return frame

        h, w = frame.shape[:2]
        dx, dy = MotionController.get_position(t_sec, self.cfg)
        shape_type = self.cfg.get("shape", "rect")  # rect, circle, ellipse, line, polygon

        # Реактивное масштабирование размеров
        react_scale = float(self.cfg.get("react_scale", 0.0))
        scale = 1.0 + react_scale * energy

        # 1. Создание маски фигуры
        mask = np.zeros((h, w), dtype=np.uint8)
        thickness = int(self.cfg.get("thickness", -1))  # -1 = заливка

        if shape_type == "rect":
            sw = int(self.cfg.get("width", 100) * scale)
            sh = int(self.cfg.get("height", 100) * scale)
            cv2.rectangle(mask, (dx, dy), (dx + sw, dy + sh), 255, thickness)

        elif shape_type == "circle":
            r = int(self.cfg.get("radius", 50) * scale)
            cv2.circle(mask, (dx, dy), r, 255, thickness, lineType=cv2.LINE_AA)

        elif shape_type == "ellipse":
            rx = int(self.cfg.get("rx", 80) * scale)
            ry = int(self.cfg.get("ry", 40) * scale)
            angle = float(self.cfg.get("angle", 0.0))
            cv2.ellipse(mask, (dx, dy), (rx, ry), angle, 0, 360, 255, thickness, lineType=cv2.LINE_AA)

        elif shape_type == "line":
            x2 = dx + int(self.cfg.get("dx_end", 100) * scale)
            y2 = dy + int(self.cfg.get("dy_end", 0) * scale)
            lt = max(1, int(self.cfg.get("thickness", 4)))
            cv2.line(mask, (dx, dy), (x2, y2), 255, lt, lineType=cv2.LINE_AA)

        elif shape_type == "polygon":
            raw_pts = self.cfg.get("points", [])
            if len(raw_pts) >= 3:
                pts = np.array([[int(px * scale + dx), int(py * scale + dy)] for px, py in raw_pts], np.int32)
                if thickness == -1:
                    cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA)
                else:
                    cv2.polylines(mask, [pts], isClosed=True, color=255, thickness=thickness, lineType=cv2.LINE_AA)

        if np.max(mask) == 0:
            return frame

        # 2. Применение фонового эффекта внутри маски (например, blur для матового стекла)
        fx_type = self.cfg.get("effect")
        if fx_type == "blur":
            k = int(self.cfg.get("blur_strength", 25))
            k = k if k % 2 == 1 else k + 1
            blurred = cv2.GaussianBlur(frame, (k, k), 0)
            frame = np.where(mask[:, :, None] > 0, blurred, frame)
        elif fx_type == "invert":
            inv = cv2.bitwise_not(frame)
            frame = np.where(mask[:, :, None] > 0, inv, frame)

        # 3. Заливка цветом или градиентом
        fill_layer = np.zeros_like(frame)
        c1_bgr, a1 = Utils.hex_to_bgr(self.cfg.get("color", "#FFFFFFFF"))

        if "color_end" in self.cfg:
            c2_bgr, a2 = Utils.hex_to_bgr(self.cfg["color_end"])
            grad_dir = self.cfg.get("gradient_dir", "vertical")  # vertical / horizontal
            ys, xs = np.where(mask > 0)
            if len(ys) > 0:
                if grad_dir == "horizontal":
                    min_v, max_v = xs.min(), max(xs.min() + 1, xs.max())
                    t_arr = (np.arange(w) - min_v) / (max_v - min_v)
                    t_arr = np.clip(t_arr, 0.0, 1.0)[:, None]
                    grad_row = (np.array(c1_bgr) * (1 - t_arr) + np.array(c2_bgr) * t_arr).astype(np.uint8)
                    fill_layer[:, :] = grad_row[None, :, :]
                else:
                    min_v, max_v = ys.min(), max(ys.min() + 1, ys.max())
                    t_arr = (np.arange(h) - min_v) / (max_v - min_v)
                    t_arr = np.clip(t_arr, 0.0, 1.0)[:, None]
                    grad_col = (np.array(c1_bgr) * (1 - t_arr) + np.array(c2_bgr) * t_arr).astype(np.uint8)
                    fill_layer[:, :] = grad_col[:, None, :]
            base_alpha = (a1 + a2) / 2.0
        else:
            fill_layer[:] = c1_bgr
            base_alpha = a1

        final_alpha = base_alpha * alpha_mult
        if final_alpha > 0.001:
            alpha_mask = (mask.astype(np.float32) / 255.0) * final_alpha
            alpha_mask = alpha_mask[:, :, None]
            frame = (frame * (1.0 - alpha_mask) + fill_layer * alpha_mask).astype(np.uint8)

        return frame


class EffectsProcessor:
    """Обработка полноэкранных эффектов CV2."""

    @staticmethod
    def apply(frame: np.ndarray, t_sec: float, frame_idx: int, fx_list: list, energy_cache: dict) -> np.ndarray:
        h, w = frame.shape[:2]
        for fx in fx_list:
            start = fx.get("start", 0.0)
            end = fx.get("end", 999999.0)
            if not (start <= t_sec <= end):
                continue

            fade = MotionController.get_alpha_multiplier(t_sec, fx)
            react_key = fx.get("react_id")
            energy = energy_cache[react_key][frame_idx] if react_key in energy_cache else 1.0
            strength = fx.get("strength", 1.0) * fade * energy
            ftype = fx["type"]

            if ftype == "zoom" and strength > 0.001:
                scale = 1.0 + strength
                nw, nh = int(w * scale), int(h * scale)
                zoomed = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                x0, y0 = (nw - w) // 2, (nh - h) // 2
                frame = zoomed[y0:y0 + h, x0:x0 + w]

            elif ftype == "shake" and strength > 0.5:
                dx = int(np.random.uniform(-strength, strength))
                dy = int(np.random.uniform(-strength, strength))
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)

            elif ftype == "chromatic" and strength >= 1.0:
                shift = int(strength)
                b, g, r = cv2.split(frame)
                b = np.roll(b, -shift, axis=1)
                r = np.roll(r, shift, axis=1)
                frame = cv2.merge([b, g, r])

            elif ftype == "glitch" and strength > 0.05:
                slices = int(fx.get("slices", 6))
                max_shift = int(w * 0.08 * strength)
                if max_shift > 1:
                    for _ in range(slices):
                        y1 = np.random.randint(0, h - 10)
                        y2 = min(h, y1 + np.random.randint(4, max(6, h // 15)))
                        shift = np.random.randint(-max_shift, max_shift)
                        frame[y1:y2, :] = np.roll(frame[y1:y2, :], shift, axis=1)

            elif ftype == "flash" and strength > 0.01:
                white = np.full_like(frame, 255)
                alpha = min(0.85, strength)
                frame = cv2.addWeighted(frame, 1.0 - alpha, white, alpha, 0)

            elif ftype == "hue_shift":
                speed = fx.get("speed", 30.0)
                shift = int((t_sec * speed + strength * 50) % 180)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + shift) % 180
                frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

            elif ftype == "invert" and strength > fx.get("threshold", 0.5):
                frame = cv2.bitwise_not(frame)

            elif ftype == "mirror_x" and strength > fx.get("threshold", 0.0):
                half = frame[:, :w // 2]
                frame[:, w - w // 2:] = cv2.flip(half, 1)

            elif ftype == "vignette":
                k = max(0.1, 1.0 - strength * 0.6)
                X = cv2.getGaussianKernel(w, w * k)
                Y = cv2.getGaussianKernel(h, h * k)
                mask = Y * X.T
                mask = mask / mask.max()
                frame = (frame * mask[:, :, np.newaxis]).astype(np.uint8)

        return frame


class EqualizerRenderer:
    """Подготовка и отрисовка блоков эквалайзера."""

    @staticmethod
    def resolve_blocks(eq_blocks: list) -> list:
        for eq in eq_blocks:
            default_min_h = eq.get("min_h", 4)
            default_max_h = eq.get("max_h", 250)
            default_start = eq.get("start", 0.0)
            default_end = eq.get("end", 999999.0)
            default_mode = eq.get("mode", "bottom")

            if "bars" in eq and eq["bars"]:
                resolved = []
                for b in eq["bars"]:
                    resolved.append({
                        "freq": float(b["freq"]),
                        "color": b.get("color", "#FFFFFFFF"),
                        "min_h": int(b.get("min_h", default_min_h)),
                        "max_h": int(b.get("max_h", default_max_h)),
                        "start": float(b.get("start", default_start)),
                        "end": float(b.get("end", default_end)),
                        "mode": b.get("mode", default_mode),
                    })
                eq["resolved_bars"] = resolved
            else:
                count = int(eq.get("count", 64))
                f_min = float(eq.get("freq_min", 80))
                f_max = float(eq.get("freq_max", 5000))
                freqs = np.logspace(np.log10(f_min), np.log10(f_max), count)

                c_start_bgr, a_start = Utils.hex_to_bgr(eq.get("color_start", eq.get("color", "#FFFFFFFF")))
                c_end_bgr, a_end = Utils.hex_to_bgr(eq.get("color_end", eq.get("color", "#FFFFFFFF")))

                resolved = []
                for i in range(count):
                    t = i / max(1, count - 1)
                    bgr = Utils.lerp_color(c_start_bgr, c_end_bgr, t)
                    alpha_hex = f"{int((a_start + (a_end - a_start) * t) * 255):02X}"
                    hex_col = f"#{bgr[2]:02X}{bgr[1]:02X}{bgr[0]:02X}{alpha_hex}"
                    resolved.append({
                        "freq": float(freqs[i]),
                        "color": hex_col,
                        "min_h": int(default_min_h),
                        "max_h": int(default_max_h),
                        "start": float(default_start),
                        "end": float(default_end),
                        "mode": default_mode,
                    })
                eq["resolved_bars"] = resolved
        return eq_blocks

    @staticmethod
    def render(frame: np.ndarray, t_sec: float, frame_idx: int, eq_blocks: list, bars_cache: dict) -> np.ndarray:
        h, w = frame.shape[:2]
        for idx, eq in enumerate(eq_blocks):
            start = eq.get("start", 0.0)
            end = eq.get("end", 999999.0)
            if not (start <= t_sec <= end):
                continue

            fade = MotionController.get_alpha_multiplier(t_sec, eq)
            bars_norm = bars_cache[idx]
            items = eq["resolved_bars"]
            num_bars = len(items)

            mode = eq.get("mode", "bottom")
            gap = eq.get("gap", 4)
            side_m = eq.get("side_margin", 20)
            edge_m = eq.get("edge_margin", 20)
            thickness = eq.get("thickness", 4)

            x_start = int(eq.get("x_start", side_m))
            x_end = int(eq.get("x_end", w - side_m))
            usable_w = max(10, x_end - x_start)
            bar_w = max(1.0, (usable_w - gap * (num_bars - 1)) / num_bars)

            overlay = frame.copy()
            max_alpha = 0.0

            if mode == "wave":
                pts = []
                cy = int(eq.get("center_y", h // 2))
                for i, b in enumerate(items):
                    val = bars_norm[i, frame_idx] * fade
                    bh = int(val * (b["max_h"] - b["min_h"])) + b["min_h"]
                    px = int(x_start + i * (bar_w + gap) + bar_w / 2)
                    py = cy - bh if i % 2 == 0 else cy + bh
                    pts.append([px, py])
                pts = np.array(pts, np.int32)
                col_bgr, alpha = Utils.hex_to_bgr(items[0]["color"])
                max_alpha = max(max_alpha, alpha * fade)
                cv2.polylines(overlay, [pts], isClosed=False, color=col_bgr, thickness=thickness, lineType=cv2.LINE_AA)

            elif mode == "circle":
                cx = int(eq.get("center_x", w // 2))
                cy = int(eq.get("center_y", h // 2))
                base_r = int(eq.get("radius", 120))
                for i, b in enumerate(items):
                    val = bars_norm[i, frame_idx] * fade
                    bh = int(val * (b["max_h"] - b["min_h"])) + b["min_h"]
                    angle = -math.pi / 2 + (i / num_bars) * 2 * math.pi
                    x1 = int(cx + math.cos(angle) * base_r)
                    y1 = int(cy + math.sin(angle) * base_r)
                    x2 = int(cx + math.cos(angle) * (base_r + bh))
                    y2 = int(cy + math.sin(angle) * (base_r + bh))
                    col_bgr, alpha = Utils.hex_to_bgr(b["color"])
                    max_alpha = max(max_alpha, alpha * fade)
                    cv2.line(overlay, (x1, y1), (x2, y2), col_bgr, thickness=max(1, int(bar_w)), lineType=cv2.LINE_AA)

            else:
                for i, b in enumerate(items):
                    if not (b["start"] <= t_sec <= b["end"]):
                        continue
                    val = bars_norm[i, frame_idx] * fade
                    bh = int(val * (b["max_h"] - b["min_h"])) + b["min_h"]

                    x1 = int(x_start + i * (bar_w + gap))
                    x2 = int(max(x1 + 1, x1 + bar_w))
                    col_bgr, alpha = Utils.hex_to_bgr(b["color"])
                    max_alpha = max(max_alpha, alpha * fade)

                    b_mode = b.get("mode", mode)
                    if b_mode == "bottom":
                        y2 = h - edge_m
                        y1 = max(0, y2 - bh)
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), col_bgr, -1)
                    elif b_mode == "top":
                        y1 = edge_m
                        y2 = min(h, y1 + bh)
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), col_bgr, -1)
                    elif b_mode == "center_both":
                        cy = int(eq.get("center_y", h // 2))
                        half = bh // 2
                        cv2.rectangle(overlay, (x1, max(0, cy - half)), (x2, min(h, cy + half)), col_bgr, -1)
                    elif b_mode == "edges_both":
                        cv2.rectangle(overlay, (x1, edge_m), (x2, min(h, edge_m + bh)), col_bgr, -1)
                        cv2.rectangle(overlay, (x1, max(0, h - edge_m - bh)), (x2, h - edge_m), col_bgr, -1)

            if max_alpha > 0.001:
                frame = cv2.addWeighted(overlay, max_alpha, frame, 1.0 - max_alpha, 0)
        return frame

_WORKER_CTX = {}


def _init_render_worker(base_bg, fps, cfg, energy_cache, eq_blocks, bars_cache):
    """Инициализация данных внутри каждого процесса-воркера (1 раз на ядро)."""
    _WORKER_CTX["base_bg"] = base_bg
    _WORKER_CTX["fps"] = fps
    _WORKER_CTX["shapes"] = [ShapeElement(s) for s in cfg.get("shapes", [])]
    _WORKER_CTX["texts"] = [TextElement(t) for t in cfg.get("texts", [])]
    _WORKER_CTX["eq_blocks"] = eq_blocks
    _WORKER_CTX["energy_cache"] = energy_cache
    _WORKER_CTX["bars_cache"] = bars_cache
    fx_list = cfg.get("cv2_fx", [])
    _WORKER_CTX["bg_fx"] = [fx for fx in fx_list if fx.get("target", "bg") == "bg"]
    _WORKER_CTX["all_fx"] = [fx for fx in fx_list if fx.get("target", "bg") == "all"]


def _render_single_frame(frame_idx: int) -> bytes:
    """Рендер одного кадра на отдельном ядре CPU и возврат сырых байтов для FFmpeg."""
    ctx = _WORKER_CTX
    fps = ctx["fps"]
    t_sec = frame_idx / fps
    frame = ctx["base_bg"].copy()
    energy_cache = ctx["energy_cache"]

    if ctx["bg_fx"]:
        frame = EffectsProcessor.apply(frame, t_sec, frame_idx, ctx["bg_fx"], energy_cache)

    for shp in ctx["shapes"]:
        if shp.cfg.get("layer", "back") == "back":
            rk = shp.cfg.get("react_id")
            en = energy_cache[rk][frame_idx] if rk in energy_cache else 0.0
            frame = shp.render(frame, t_sec, en)

    if ctx["eq_blocks"]:
        frame = EqualizerRenderer.render(frame, t_sec, frame_idx, ctx["eq_blocks"], ctx["bars_cache"])

    for shp in ctx["shapes"]:
        if shp.cfg.get("layer", "back") == "front":
            rk = shp.cfg.get("react_id")
            en = energy_cache[rk][frame_idx] if rk in energy_cache else 0.0
            frame = shp.render(frame, t_sec, en)

    for txt in ctx["texts"]:
        rk = txt.cfg.get("react_id")
        en = energy_cache[rk][frame_idx] if rk in energy_cache else 0.0
        frame = txt.render(frame, t_sec, en)

    if ctx["all_fx"]:
        frame = EffectsProcessor.apply(frame, t_sec, frame_idx, ctx["all_fx"], energy_cache)

    return frame.tobytes()

class ARLRenderer:
    """Главный управляющий класс конвейера сборки видео."""

    def __init__(self, audio_path: str, bg_path: str, payload_str: str):
        self.audio_path = str(audio_path).strip().strip('"')
        self.bg_path = str(bg_path).strip().strip('"')
        if not os.path.isfile(self.audio_path):
            raise FileNotFoundError(f"Аудио не найдено: {self.audio_path}")
        if not os.path.isfile(self.bg_path):
            raise FileNotFoundError(f"Фон не найден: {self.bg_path}")

        self.cfg = Utils.decode_payload(payload_str)
        self.out_video = self.cfg.get("output", "output.mp4")
        self.fps = int(self.cfg.get("fps", 30))
        self.crf = int(self.cfg.get("crf", 19))
        self.preset = self.cfg.get("preset", "fast")
        self.ffmpeg_vf = self.cfg.get("ffmpeg_vf", "")

    def _prepare_background(self):
        req_w = int(self.cfg.get("width", -1))
        req_h = int(self.cfg.get("height", -1))
        data = np.fromfile(self.bg_path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Не удалось прочитать изображение: {self.bg_path}")

        orig_h, orig_w = img.shape[:2]
        if req_w == -1 or req_h == -1:
            w = orig_w if orig_w % 2 == 0 else orig_w - 1
            h = orig_h if orig_h % 2 == 0 else orig_h - 1
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)
        else:
            w = req_w if req_w % 2 == 0 else req_w - 1
            h = req_h if req_h % 2 == 0 else req_h - 1
            scale = max(w / orig_w, h / orig_h)
            nw, nh = int(orig_w * scale), int(orig_h * scale)
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
            x0, y0 = (nw - w) // 2, (nh - h) // 2
            img = resized[y0:y0 + h, x0:x0 + w]

        bg_blur = int(self.cfg.get("bg_blur", 0))
        if bg_blur > 0:
            k = bg_blur if bg_blur % 2 == 1 else bg_blur + 1
            img = cv2.GaussianBlur(img, (k, k), 0)

        bg_dark = float(self.cfg.get("bg_darkness", 0.0))
        if bg_dark > 0:
            img = (img * (1.0 - min(0.95, bg_dark))).astype(np.uint8)

        return img, w, h

    def run(self):
        print(f"Используется ffmpeg: {ffmpeg_exec}")
        print("[1/4] Подготовка базового фона...")
        base_bg, width, height = self._prepare_background()
        print(f"Разрешение: {width}x{height} @ {self.fps} FPS")

        print("[2/4] Спектральный анализ аудио...")
        analyzer = AudioAnalyzer(self.audio_path, self.fps)

        energy_cache = {}
        for det in self.cfg.get("detectors", []):
            energy_cache[det["id"]] = analyzer.get_band_energy(
                f_min=det.get("freq_min", 40),
                f_max=det.get("freq_max", 130),
                smooth=det.get("smooth", 0.75),
                power=det.get("power", 1.5),
            )

        eq_blocks = EqualizerRenderer.resolve_blocks(self.cfg.get("equalizers", []))
        bars_cache = {}
        for idx, eq in enumerate(eq_blocks):
            freqs_list = [b["freq"] for b in eq["resolved_bars"]]
            bars_cache[idx] = analyzer.get_bars_matrix(
                freqs_list=freqs_list,
                smooth=eq.get("smooth", 0.72),
                db_floor=eq.get("db_floor", 55.0),
            )

        shapes = [ShapeElement(s) for s in self.cfg.get("shapes", [])]
        texts = [TextElement(t) for t in self.cfg.get("texts", [])]
        fx_list = self.cfg.get("cv2_fx", [])
        print("[3/4] Запуск конвейера FFmpeg...")
        encoder = self.cfg.get("encoder") or detect_hw_encoder(ffmpeg_exec)
        print(f"Выбран видеокодек: {encoder}")

        ffmpeg_cmd = [ffmpeg_exec, "-y", "-thread_queue_size", "1024"]

        # Для Intel Arc (QSV) обязательно инициализируем устройство до входов (-i)
        if encoder in ("h264_qsv", "hevc_qsv", "av1_qsv"):
            ffmpeg_cmd.extend(["-init_hw_device", "qsv=hw", "-filter_hw_device", "hw"])

        ffmpeg_cmd.extend([
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(self.fps),
            "-i", "-", "-i", self.audio_path,
        ])
        if self.ffmpeg_vf:
            ffmpeg_cmd.extend(["-vf", self.ffmpeg_vf])

        if encoder in ("h264_qsv", "hevc_qsv", "av1_qsv"):
            # Intel Arc A770 (Xe Media Engine)
            qsv_preset = self.preset if self.preset in ["veryfast", "faster", "fast", "medium", "slow"] else "fast"
            ffmpeg_cmd.extend([
                "-c:v", encoder,
                "-preset", qsv_preset,
                "-global_quality", str(self.crf),
                "-look_ahead", "1",  # Аппаратный анализ кадров Arc для лучшего качества
            ])
        elif encoder == "h264_nvenc":
            nv_preset = self.preset if self.preset in ["p1", "p2", "p3", "p4", "p5", "p6", "p7"] else "p4"
            ffmpeg_cmd.extend(
                ["-c:v", "h264_nvenc", "-preset", nv_preset, "-rc", "vbr", "-cq", str(self.crf), "-b:v", "0"])
        else:
            ffmpeg_cmd.extend(["-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf)])

        ffmpeg_cmd.extend([
            "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p", "-shortest", self.out_video,
        ])

        process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)  # <-- Вот эта строка пропала
        num_workers = int(self.cfg.get("workers", max(1, (os.cpu_count() or 4) - 1)))
        print(f"[4/4] Многопоточный рендеринг кадров ({num_workers} процессов)...")

        with mp.Pool(
            processes=num_workers,
            initializer=_init_render_worker,
            initargs=(base_bg, self.fps, self.cfg, energy_cache, eq_blocks, bars_cache),
        ) as pool:
            for frame_bytes in tqdm(
                pool.imap(_render_single_frame, range(analyzer.num_frames), chunksize=4),
                total=analyzer.num_frames,
            ):
                process.stdin.write(frame_bytes)

        process.stdin.close()
        process.wait()
        print(f"\nГотово! Видео собрано: {self.out_video}")

        process.stdin.close()
        process.wait()
        print(f"\nГотово! Видео собрано: {self.out_video}")

import os
import tempfile
import zipfile
from pathlib import Path

# Предполагается, что ARLRenderer импортирован или определен выше


def extract_save_zip(zip_path, temp_dir):
  """Распаковывает zip и находит пути к аудио, фону и конфигу."""
  audio_exts = {'.mp3', '.wav', '.ogg', '.flac', '.m4a', '.aac'}
  image_exts = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
  config_exts = {'.z64', '.json'}

  audio_path = None
  bg_path = None
  payload_str = None

  with zipfile.ZipFile(zip_path, 'r') as zf:
    zf.extractall(temp_dir)

  for root, _, files in os.walk(temp_dir):
    for file in files:
      ext = Path(file).suffix.lower()
      full_path = os.path.join(root, file)

      if ext in audio_exts and not audio_path:
        audio_path = full_path
      elif ext in image_exts and not bg_path:
        bg_path = full_path
      elif ext in config_exts and not payload_str:
        with open(full_path, 'r', encoding='utf-8') as f:
          payload_str = f.read().strip()

  if not all([audio_path, bg_path, payload_str]):
    missing = [
        name
        for name, val in [
            ('аудио', audio_path),
            ('фон', bg_path),
            ('конфиг (.z64/.json)', payload_str),
        ]
        if not val
    ]
    raise FileNotFoundError(
        f"В архиве не найдены обязательные файлы: {', '.join(missing)}"
    )

  return audio_path, bg_path, payload_str


def main(audio_path=None, bg_path=None, payload_str=None, zip_path=None):
  is_cli = __name__ == '__main__'
  temp_dir_obj = None

  try:
    if is_cli and not any([audio_path, bg_path, payload_str, zip_path]):
      zip_input = (
          input(
              '0. path for open saved file (.zip): '
          )
          .strip()
          .strip('"\'')
      )
      if zip_input:
        zip_path = zip_input

    if zip_path:
      temp_dir_obj = tempfile.TemporaryDirectory()
      audio_path, bg_path, payload_str = extract_save_zip(
          zip_path, temp_dir_obj.name
      )
    else:
      if audio_path is None:
        audio_path = (
            input('1. path to audio: ').strip().strip('"\'') if is_cli else None
        )
      if bg_path is None:
        bg_path = (
            input('2. path to background image: ').strip().strip('"\'')
            if is_cli
            else None
        )
      if payload_str is None:
        payload_str = (
            input('3. config string (JSON or Z64): ').strip()
            if is_cli
            else None
        )
    renderer = ARLRenderer(audio_path, bg_path, payload_str)
    renderer.run()
  finally:
    if temp_dir_obj:
      temp_dir_obj.cleanup()


if __name__ == '__main__':
  main()
