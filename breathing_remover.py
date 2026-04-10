#!/usr/bin/env python3
"""
Breathing Remover - Strip mic breathing from MP4 videos.

Controls:
  Noise Gate    - Silences audio that drops below a volume threshold.
                  Best for removing intermittent breathing bursts.
  Spectral NR   - Subtracts consistent background noise patterns.
                  Good as a secondary pass for residual breath hiss.
"""

import os
import sys
import threading
import tempfile
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np


# ---------------------------------------------------------------------------
# Audio processing
# ---------------------------------------------------------------------------

def apply_noise_gate(audio: np.ndarray, sample_rate: int,
                     threshold_db: float, attack_ms: float,
                     release_ms: float) -> np.ndarray:
    """Noise gate: mute audio that falls below threshold_db.

    Uses a short RMS envelope + smooth attack/release to avoid clicks.
    """
    # Recurse for each channel of stereo audio
    if audio.ndim == 2:
        out = np.zeros_like(audio)
        for ch in range(audio.shape[1]):
            out[:, ch] = apply_noise_gate(audio[:, ch], sample_rate,
                                          threshold_db, attack_ms, release_ms)
        return out

    threshold_lin = 10.0 ** (threshold_db / 20.0)
    attack_smp  = max(1, int(attack_ms  * sample_rate / 1000))
    release_smp = max(1, int(release_ms * sample_rate / 1000))

    # Build a peak-RMS envelope (10 ms frames)
    frame = max(1, int(sample_rate * 0.010))
    hop   = max(1, frame // 2)
    envelope = np.zeros(len(audio), dtype=np.float32)
    for i in range(0, len(audio) - hop, hop):
        rms = float(np.sqrt(np.mean(audio[i:i + frame] ** 2)))
        envelope[i:i + frame] = np.maximum(envelope[i:i + frame], rms)

    # Binary gate signal (1 = open, 0 = closed)
    gate_raw = (envelope >= threshold_lin).astype(np.float32)

    # Smooth with attack / release
    gate = np.zeros_like(gate_raw)
    level = 0.0
    for i in range(len(gate_raw)):
        target = gate_raw[i]
        if target > level:
            level = min(target, level + 1.0 / attack_smp)
        else:
            level = max(target, level - 1.0 / release_smp)
        gate[i] = level

    return (audio * gate).astype(audio.dtype)


def process_video(input_path: str, output_path: str, settings: dict,
                  on_progress, on_status) -> None:
    """Full pipeline: extract audio → process → remux."""
    import soundfile as sf  # imported here so the GUI still loads without them

    on_status("Extracting audio from video…")
    on_progress(5)

    with tempfile.TemporaryDirectory() as tmp:
        wav_in  = os.path.join(tmp, "audio_in.wav")
        wav_out = os.path.join(tmp, "audio_out.wav")

        # ── 1. Extract audio ──────────────────────────────────────────────
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", input_path,
             "-vn", "-acodec", "pcm_s16le", "-ar", "44100", wav_in],
            capture_output=True, text=True
        )
        if r.returncode != 0:
            raise RuntimeError(f"FFmpeg (extract) failed:\n{r.stderr[-800:]}")

        on_progress(20)
        on_status("Loading audio…")

        audio, sr = sf.read(wav_in, dtype="float32")

        # ── 2. Spectral noise reduction ───────────────────────────────────
        if settings["nr_enabled"]:
            on_status("Applying spectral noise reduction…")
            import noisereduce as nr
            strength = settings["nr_strength"] / 100.0
            if audio.ndim == 2:
                reduced = np.zeros_like(audio)
                for ch in range(audio.shape[1]):
                    reduced[:, ch] = nr.reduce_noise(
                        y=audio[:, ch], sr=sr,
                        prop_decrease=strength,
                        stationary=False,
                    )
                audio = reduced
            else:
                audio = nr.reduce_noise(
                    y=audio, sr=sr,
                    prop_decrease=strength,
                    stationary=False,
                )
            on_progress(55)

        # ── 3. Noise gate ─────────────────────────────────────────────────
        if settings["gate_enabled"]:
            on_status("Applying noise gate…")
            audio = apply_noise_gate(
                audio, sr,
                threshold_db=settings["gate_threshold"],
                attack_ms=settings["gate_attack"],
                release_ms=settings["gate_release"],
            )
            on_progress(75)

        # ── 4. Write processed audio ──────────────────────────────────────
        on_status("Writing processed audio…")
        sf.write(wav_out, audio, sr, subtype="PCM_16")
        on_progress(85)

        # ── 5. Remux video + cleaned audio ────────────────────────────────
        on_status("Remuxing video…")
        r = subprocess.run(
            ["ffmpeg", "-y",
             "-i", input_path,
             "-i", wav_out,
             "-c:v", "copy",
             "-c:a", "aac", "-b:a", "192k",
             "-map", "0:v:0", "-map", "1:a:0",
             output_path],
            capture_output=True, text=True
        )
        if r.returncode != 0:
            raise RuntimeError(f"FFmpeg (remux) failed:\n{r.stderr[-800:]}")

        on_progress(100)
        on_status("Done!")


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

PAD = {"padx": 10, "pady": 6}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Breathing Remover")
        self.resizable(False, False)

        self._input   = tk.StringVar()
        self._output  = tk.StringVar()

        self._nr_on       = tk.BooleanVar(value=True)
        self._nr_strength = tk.DoubleVar(value=65.0)

        self._gate_on        = tk.BooleanVar(value=True)
        self._gate_threshold = tk.DoubleVar(value=-34.0)
        self._gate_attack    = tk.DoubleVar(value=8.0)
        self._gate_release   = tk.DoubleVar(value=100.0)

        self._build()
        self._refresh_states()

    # ── Layout ──────────────────────────────────────────────────────────────

    def _build(self):
        # Files
        frm = ttk.LabelFrame(self, text=" Files ")
        frm.pack(fill="x", **PAD)

        self._add_file_row(frm, "Input video:", self._input,
                           self._browse_input, row=0)
        self._add_file_row(frm, "Output video:", self._output,
                           self._browse_output, row=1)

        # Noise gate (primary control)
        gf = ttk.LabelFrame(self, text=" Noise Gate  (main tool for breathing) ")
        gf.pack(fill="x", **PAD)

        ttk.Checkbutton(gf, text="Enable", variable=self._gate_on,
                        command=self._refresh_states).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=8, pady=(4, 0))

        self._gate_widgets = []
        self._gate_widgets += self._add_slider_row(
            gf, "Threshold:", self._gate_threshold, -60, -10,
            fmt=lambda v: f"{v:.0f} dB", row=1,
            tip="Lower = cut more; raise if speech gets cut too")
        self._gate_widgets += self._add_slider_row(
            gf, "Attack:", self._gate_attack, 1, 80,
            fmt=lambda v: f"{v:.0f} ms", row=2,
            tip="How fast the gate opens (higher = smoother but slower)")
        self._gate_widgets += self._add_slider_row(
            gf, "Release:", self._gate_release, 20, 600,
            fmt=lambda v: f"{v:.0f} ms", row=3,
            tip="How long the gate stays open after sound stops")

        # Spectral NR (secondary)
        nf = ttk.LabelFrame(self, text=" Spectral Noise Reduction  (optional, slower) ")
        nf.pack(fill="x", **PAD)

        ttk.Checkbutton(nf, text="Enable", variable=self._nr_on,
                        command=self._refresh_states).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=8, pady=(4, 0))

        self._nr_widgets = []
        self._nr_widgets += self._add_slider_row(
            nf, "Strength:", self._nr_strength, 0, 100,
            fmt=lambda v: f"{v:.0f}%", row=1,
            tip="Higher = more aggressive; above 80% may introduce artefacts")

        # Progress + button
        bf = ttk.Frame(self)
        bf.pack(fill="x", **PAD)

        self._progress = ttk.Progressbar(bf, length=490, mode="determinate")
        self._progress.pack(fill="x", padx=4, pady=(0, 4))

        self._status = ttk.Label(bf, text="Ready")
        self._status.pack(anchor="w", padx=4)

        btn_row = ttk.Frame(bf)
        btn_row.pack(fill="x")

        self._btn = ttk.Button(btn_row, text="Process Video",
                               command=self._start)
        self._btn.pack(side="right", padx=4, pady=6)

    def _add_file_row(self, parent, label, var, cmd, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w",
                                           padx=(8, 4), pady=3)
        ttk.Entry(parent, textvariable=var, width=48).grid(
            row=row, column=1, padx=4, pady=3)
        ttk.Button(parent, text="Browse…", command=cmd, width=9).grid(
            row=row, column=2, padx=(0, 8))

    def _add_slider_row(self, parent, label, var, lo, hi, fmt, row, tip=""):
        """Returns list of widgets that should be toggled with enable/disable."""
        lbl = ttk.Label(parent, text=label, width=11)
        lbl.grid(row=row, column=0, sticky="w", padx=(16, 4), pady=2)

        val_lbl = ttk.Label(parent, text=fmt(var.get()), width=8)

        slider = ttk.Scale(parent, from_=lo, to=hi, variable=var,
                           orient="horizontal", length=300)

        def _upd(*_):
            val_lbl.config(text=fmt(var.get()))

        var.trace_add("write", _upd)
        slider.grid(row=row, column=1, padx=4, pady=2)
        val_lbl.grid(row=row, column=2)

        if tip:
            tip_lbl = ttk.Label(parent, text=tip, font=("", 8),
                                foreground="#888888")
            tip_lbl.grid(row=row + 0, column=3, sticky="w", padx=(8, 4))
            return [slider, val_lbl, tip_lbl]
        return [slider, val_lbl]

    # ── State helpers ────────────────────────────────────────────────────────

    def _refresh_states(self):
        s_gate = "normal" if self._gate_on.get() else "disabled"
        for w in self._gate_widgets:
            try:
                w.configure(state=s_gate)
            except tk.TclError:
                pass

        s_nr = "normal" if self._nr_on.get() else "disabled"
        for w in self._nr_widgets:
            try:
                w.configure(state=s_nr)
            except tk.TclError:
                pass

    # ── File dialogs ─────────────────────────────────────────────────────────

    def _browse_input(self):
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[("Video files", "*.mp4 *.mov *.mkv *.avi *.webm"),
                       ("All files", "*.*")],
        )
        if path:
            self._input.set(path)
            base, ext = os.path.splitext(path)
            self._output.set(base + "_cleaned" + ext)

    def _browse_output(self):
        path = filedialog.asksaveasfilename(
            title="Save cleaned video as",
            defaultextension=".mp4",
            filetypes=[("MP4 files", "*.mp4"), ("All files", "*.*")],
        )
        if path:
            self._output.set(path)

    # ── Processing ───────────────────────────────────────────────────────────

    def _start(self):
        src = self._input.get().strip()
        dst = self._output.get().strip()

        if not src:
            messagebox.showerror("Error", "Please select an input video.")
            return
        if not dst:
            messagebox.showerror("Error", "Please specify an output path.")
            return
        if os.path.abspath(src) == os.path.abspath(dst):
            messagebox.showerror("Error",
                                 "Input and output must be different files.")
            return

        settings = {
            "nr_enabled":   self._nr_on.get(),
            "nr_strength":  self._nr_strength.get(),
            "gate_enabled":   self._gate_on.get(),
            "gate_threshold": self._gate_threshold.get(),
            "gate_attack":    self._gate_attack.get(),
            "gate_release":   self._gate_release.get(),
        }

        self._btn.configure(state="disabled")
        self._progress["value"] = 0

        def run():
            try:
                process_video(
                    src, dst, settings,
                    on_progress=lambda v: self.after(
                        0, lambda v=v: self._progress.configure(value=v)),
                    on_status=lambda s: self.after(
                        0, lambda s=s: self._status.configure(text=s)),
                )
                self.after(0, lambda: messagebox.showinfo(
                    "Done", f"Saved to:\n{dst}"))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Error", str(exc)))
                self.after(0, lambda: self._status.configure(text="Error — see dialog"))
            finally:
                self.after(0, lambda: self._btn.configure(state="normal"))

        threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------------------
# Entry point with dependency checks
# ---------------------------------------------------------------------------

def check_deps() -> list[str]:
    missing = []
    for pkg in ("soundfile", "noisereduce", "numpy"):
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5,
                       check=True)
    except (FileNotFoundError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired):
        missing.append("ffmpeg  (install from https://ffmpeg.org/download.html and add to PATH)")
    return missing


if __name__ == "__main__":
    problems = check_deps()
    if problems:
        print("Missing dependencies:\n")
        for p in problems:
            print(f"  • {p}")
        print("\nFor Python packages run:")
        print("  pip install soundfile noisereduce numpy")
        input("\nPress Enter to exit…")
        sys.exit(1)

    App().mainloop()
