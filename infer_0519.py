

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# =============================================================================
# Utilities
# =============================================================================


def clean_chunk(x: np.ndarray) -> np.ndarray:
    """Realtime-safe cleanup: remove NaN/Inf only, do not subtract chunk mean."""
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(x * x) + 1e-10)) if x.size else 0.0


def soft_clip_limiter(x: np.ndarray, peak: float = 0.98) -> np.ndarray:
    """Causal safety limiter for chunks."""
    x = clean_chunk(x)
    if x.size == 0:
        return x
    y = np.tanh(x / max(1e-6, peak)) * peak
    p = float(np.max(np.abs(y)) + 1e-9)
    if p > peak:
        y = y / p * peak
    return y.astype(np.float32)


def hz_to_midi(f0: float) -> float:
    if not np.isfinite(f0) or f0 <= 0:
        return float("nan")
    return float(69.0 + 12.0 * np.log2(f0 / 440.0))


def midi_to_note(m: float) -> str:
    if not np.isfinite(m):
        return ""
    q = int(round(float(m)))
    return f"{NOTE_NAMES[q % 12]}{q // 12 - 1}"


def pad_to_same_length(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = max(len(a), len(b))
    if len(a) < n:
        a = np.pad(a, (0, n - len(a)))
    if len(b) < n:
        b = np.pad(b, (0, n - len(b)))
    return a.astype(np.float32), b.astype(np.float32)


def load_mono(path: Path, sr: int) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    y = clean_chunk(y)
    p = float(np.max(np.abs(y)) + 1e-9) if y.size else 0.0
    if p > 0.98:
        y = y / p * 0.98
    return y.astype(np.float32)


# =============================================================================
# Causal F0 estimator
# =============================================================================


def causal_autocorr_f0(
    frame: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    rms_gate: float,
    min_confidence: float,
) -> Tuple[float, float, bool]:
    """Autocorrelation F0 from one past-only frame."""
    x = clean_chunk(frame)
    if len(x) < 64 or rms(x) < rms_gate:
        return float("nan"), 0.0, False

    x = x - float(np.mean(x))
    x = x * np.hanning(len(x)).astype(np.float32)
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    if ac[0] <= 1e-9:
        return float("nan"), 0.0, False
    ac = ac / (ac[0] + 1e-9)

    min_lag = max(2, int(sr / fmax))
    max_lag = min(len(ac) - 2, int(sr / fmin))
    if max_lag <= min_lag:
        return float("nan"), 0.0, False

    lag = int(np.argmax(ac[min_lag : max_lag + 1]) + min_lag)
    conf = float(ac[lag])

    # Parabolic peak refinement.
    if 1 <= lag < len(ac) - 1:
        y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            lag = float(lag + 0.5 * (y0 - y2) / denom)

    f0 = float(sr / max(float(lag), 1e-6))
    voiced = bool(conf >= min_confidence)
    return (f0 if voiced else float("nan")), conf, voiced


@dataclass
class FrameInfo:
    time: float
    bad_midi: float
    good_midi: float
    bad_conf: float
    good_conf: float
    bad_voiced: bool
    good_voiced: bool


# =============================================================================
# Realtime control: note tracking + reference-guided shift decision
# =============================================================================


@dataclass
class RTConfig:
    sr: int = 44100
    chunk_size: int = 512
    hop_length: int = 512
    frame_length: int = 2048
    fmin_hz: float = 65.4
    fmax_hz: float = 1046.5

    # Reference MIDI offset only. Good audio is never modified.
    reference_transpose_semitones: float = -11.0

    # F0 gates
    bad_rms_gate: float = 0.006
    good_rms_gate: float = 0.004
    min_bad_confidence: float = 0.35
    min_good_confidence: float = 0.30

    # Realtime note state
    note_change_threshold_semitones: float = 0.75
    note_change_confirm_ms: float = 70.0
    max_unvoiced_gap_ms: float = 80.0
    min_frames_for_note: int = 3
    history_ms: float = 450.0

    # Correction strength
    tiny_keep_cents: float = 8.0
    normal_pull_cents: float = 80.0
    wrong_note_cents: float = 350.0
    normal_strength: float = 0.90
    wrong_strength: float = 0.75
    large_gap_strength: float = 0.35
    max_normal_shift_cents: float = 110.0
    max_wrong_shift_cents: float = 240.0
    max_large_gap_shift_cents: float = 360.0
    absolute_max_shift_cents: float = 420.0

    # Control smoothing
    shift_attack_ms: float = 35.0
    shift_release_ms: float = 80.0

    # Streaming pitch shifter
    shifter_min_delay_ms: float = 12.0
    shifter_max_delay_ms: float = 55.0
    shifter_base_delay_ms: float = 35.0

    # Output
    output_peak: float = 0.98


@dataclass
class NoteTrackerState:
    active: bool = False
    current_note: Optional[int] = None
    pending_note: Optional[int] = None
    pending_count: int = 0
    unvoiced_count: int = 0
    bad_history: List[float] = field(default_factory=list)
    good_history: List[float] = field(default_factory=list)


class RealtimePitchController:
    """Causal note-level controller that returns one shift value per F0 frame."""

    def __init__(self, cfg: RTConfig):
        self.cfg = cfg
        self.st = NoteTrackerState()
        frame_ms = cfg.hop_length / cfg.sr * 1000.0
        self.confirm_frames = max(1, int(round(cfg.note_change_confirm_ms / frame_ms)))
        self.max_gap_frames = max(1, int(round(cfg.max_unvoiced_gap_ms / frame_ms)))
        self.max_history = max(3, int(round(cfg.history_ms / frame_ms)))
        self.smoothed_shift = 0.0
        self.debug_rows: List[str] = []

    def update(self, frame: FrameInfo) -> float:
        desired, action = self._desired_shift(frame)
        alpha = self._smooth_alpha(desired)
        self.smoothed_shift += alpha * (desired - self.smoothed_shift)
        if abs(self.smoothed_shift) < self.cfg.tiny_keep_cents:
            self.smoothed_shift = 0.0

        self.debug_rows.append(
            f"{frame.time:.4f},{frame.bad_midi:.3f},{frame.good_midi:.3f},"
            f"{desired:.2f},{self.smoothed_shift:.2f},{action},{self.note_name}"
        )
        return float(self.smoothed_shift)

    @property
    def note_name(self) -> str:
        return midi_to_note(float(self.st.current_note)) if self.st.current_note is not None else ""

    def _smooth_alpha(self, desired: float) -> float:
        moving_up = abs(desired) > abs(self.smoothed_shift)
        ms = self.cfg.shift_attack_ms if moving_up else self.cfg.shift_release_ms
        return float(np.clip((self.cfg.hop_length / self.cfg.sr * 1000.0) / max(ms, 1e-6), 0.02, 1.0))

    def _desired_shift(self, frame: FrameInfo) -> Tuple[float, str]:
        cfg, st = self.cfg, self.st

        if not frame.bad_voiced or not np.isfinite(frame.bad_midi):
            if st.active:
                st.unvoiced_count += 1
                if st.unvoiced_count >= self.max_gap_frames:
                    self.st = NoteTrackerState()
                    return 0.0, "reset_unvoiced"
                return self._shift_from_history("hold_through_short_gap")
            return 0.0, "dry_unvoiced"

        note = int(round(frame.bad_midi))
        if not st.active:
            st.active = True
            st.current_note = note
            st.pending_note = None
            st.pending_count = 0
            st.unvoiced_count = 0
            st.bad_history = []
            st.good_history = []

        st.unvoiced_count = 0
        assert st.current_note is not None

        if abs(note - st.current_note) >= cfg.note_change_threshold_semitones:
            if st.pending_note == note:
                st.pending_count += 1
            else:
                st.pending_note = note
                st.pending_count = 1

            if st.pending_count >= self.confirm_frames:
                st.current_note = note
                st.pending_note = None
                st.pending_count = 0
                st.bad_history = []
                st.good_history = []
        else:
            st.pending_note = None
            st.pending_count = 0

        st.bad_history.append(float(frame.bad_midi))
        if frame.good_voiced and np.isfinite(frame.good_midi):
            st.good_history.append(float(frame.good_midi))
        st.bad_history = st.bad_history[-self.max_history :]
        st.good_history = st.good_history[-self.max_history :]
        return self._shift_from_history("active")

    def _shift_from_history(self, action_prefix: str) -> Tuple[float, str]:
        cfg, st = self.cfg, self.st
        bad = np.array([x for x in st.bad_history if np.isfinite(x)], dtype=np.float64)
        good = np.array([x for x in st.good_history if np.isfinite(x)], dtype=np.float64)
        if bad.size < cfg.min_frames_for_note:
            return 0.0, action_prefix + "_warming"

        bad_center = float(np.median(bad))
        if good.size >= cfg.min_frames_for_note:
            target = float(round(float(np.median(good))))
            action = action_prefix + "_reference"
        else:
            target = float(round(bad_center))
            action = action_prefix + "_self"

        raw = (target - bad_center) * 100.0
        abs_raw = abs(raw)
        if abs_raw < cfg.tiny_keep_cents:
            shift = 0.0
            action += "_tiny"
        elif abs_raw <= cfg.normal_pull_cents:
            shift = raw * cfg.normal_strength
            shift = float(np.clip(shift, -cfg.max_normal_shift_cents, cfg.max_normal_shift_cents))
            action += "_normal"
        elif abs_raw <= cfg.wrong_note_cents:
            shift = raw * cfg.wrong_strength
            shift = float(np.clip(shift, -cfg.max_wrong_shift_cents, cfg.max_wrong_shift_cents))
            action += "_wrong"
        else:
            shift = math.copysign(min(cfg.max_large_gap_shift_cents, abs_raw * cfg.large_gap_strength), raw)
            action += "_safe_large_gap"

        shift = float(np.clip(shift, -cfg.absolute_max_shift_cents, cfg.absolute_max_shift_cents))
        return shift, action

    def save_debug_csv(self, path: Path) -> None:
        header = "time,bad_midi,good_ref_midi,desired_shift_cents,smoothed_shift_cents,action,note\n"
        path.write_text(header + "\n".join(self.debug_rows), encoding="utf-8")


# =============================================================================
# Fully streaming delay-line pitch shifter
# =============================================================================


class RealtimeDelayLinePitchShifter:
    """Simple dual-tap realtime pitch shifter.

    It never receives a complete segment. It keeps a circular delay buffer and
    produces one output sample per input sample. Delay ramps create pitch change;
    two half-offset taps crossfade at ramp wrap points.
    """

    def __init__(self, sr: int, min_delay_ms: float, max_delay_ms: float, base_delay_ms: float):
        self.sr = sr
        self.min_delay = max(4.0, min_delay_ms / 1000.0 * sr)
        self.max_delay = max(self.min_delay + 8.0, max_delay_ms / 1000.0 * sr)
        self.base_delay = float(np.clip(base_delay_ms / 1000.0 * sr, self.min_delay, self.max_delay))
        self.window = self.max_delay - self.min_delay
        self.buffer_len = int(math.ceil(self.max_delay + 8))
        self.buffer = np.zeros(self.buffer_len, dtype=np.float32)
        self.write_pos = 0
        self.phase = 0.0
        self.current_cents = 0.0

        # Small per-sample slew to avoid zipper noise when target changes.
        self.slew = 1.0 - math.exp(-1.0 / max(1.0, 0.015 * sr))

    @property
    def latency_samples(self) -> int:
        return int(math.ceil(self.max_delay))

    def process(self, x: np.ndarray, target_cents: float) -> np.ndarray:
        x = clean_chunk(x)
        y = np.zeros_like(x, dtype=np.float32)
        target_cents = float(np.clip(target_cents, -1200.0, 1200.0))

        for i, sample in enumerate(x):
            self.buffer[self.write_pos] = float(sample)
            self.current_cents += self.slew * (target_cents - self.current_cents)

            if abs(self.current_cents) < 1.0:
                out = self._read_delay(self.base_delay)
            else:
                out = self._pitch_sample(self.current_cents)

            y[i] = out
            self.write_pos = (self.write_pos + 1) % self.buffer_len

        return y

    def flush(self) -> np.ndarray:
        return self.process(np.zeros(self.latency_samples, dtype=np.float32), 0.0)

    def _pitch_sample(self, cents: float) -> float:
        ratio = 2.0 ** (cents / 1200.0)
        rate = abs(ratio - 1.0) / max(1.0, self.window)
        self.phase = (self.phase + rate) % 1.0

        p1 = self.phase
        p2 = (self.phase + 0.5) % 1.0
        d1 = self._delay_from_phase(p1, ratio)
        d2 = self._delay_from_phase(p2, ratio)
        w1 = math.sin(math.pi * p1) ** 2
        w2 = math.sin(math.pi * p2) ** 2
        denom = w1 + w2 + 1e-9
        return float((self._read_delay(d1) * w1 + self._read_delay(d2) * w2) / denom)

    def _delay_from_phase(self, phase: float, ratio: float) -> float:
        # For pitch-up ratio>1, decreasing delay makes the read pointer advance faster.
        if ratio >= 1.0:
            return self.max_delay - phase * self.window
        return self.min_delay + phase * self.window

    def _read_delay(self, delay: float) -> float:
        pos = self.write_pos - float(delay)
        while pos < 0:
            pos += self.buffer_len
        i0 = int(math.floor(pos)) % self.buffer_len
        i1 = (i0 + 1) % self.buffer_len
        frac = pos - math.floor(pos)
        return float((1.0 - frac) * self.buffer[i0] + frac * self.buffer[i1])


class RealtimeLeveler:
    """Causal active-region level stabilizer."""

    def __init__(self, sr: int, gate: float = 0.004):
        self.gate = gate
        self.in_env = 0.0
        self.out_env = 0.0
        self.gain = 1.0
        self.env_alpha = 1.0 - math.exp(-1.0 / max(1.0, 0.025 * sr))
        self.gain_alpha = 1.0 - math.exp(-1.0 / max(1.0, 0.080 * sr))

    def process(self, dry: np.ndarray, wet: np.ndarray, active: bool) -> np.ndarray:
        dry = clean_chunk(dry)
        wet = clean_chunk(wet)
        y = np.zeros_like(wet, dtype=np.float32)
        for i in range(len(wet)):
            self.in_env += self.env_alpha * (float(dry[i] * dry[i]) - self.in_env)
            self.out_env += self.env_alpha * (float(wet[i] * wet[i]) - self.out_env)
            if active and self.in_env > self.gate * self.gate and self.out_env > self.gate * self.gate:
                target = math.sqrt(self.in_env / max(self.out_env, 1e-12))
                target = float(np.clip(target, 0.75, 1.30))
            else:
                target = 1.0
            self.gain += self.gain_alpha * (target - self.gain)
            y[i] = wet[i] * self.gain
        return y


# =============================================================================
# Main fully realtime processor
# =============================================================================


class FullyRealtimePitchCorrector:
    """Strict realtime stream processor.

    process_chunk(bad_chunk, good_chunk) returns a corrected chunk immediately.
    It does not wait for a note to finish and never calls offline pitch shifting.
    """

    def __init__(self, cfg: RTConfig):
        self.cfg = cfg
        self.controller = RealtimePitchController(cfg)
        self.shifter = RealtimeDelayLinePitchShifter(
            sr=cfg.sr,
            min_delay_ms=cfg.shifter_min_delay_ms,
            max_delay_ms=cfg.shifter_max_delay_ms,
            base_delay_ms=cfg.shifter_base_delay_ms,
        )
        self.leveler = RealtimeLeveler(cfg.sr, gate=min(cfg.bad_rms_gate, cfg.good_rms_gate))

        self.bad_analysis = np.zeros(0, dtype=np.float32)
        self.good_analysis = np.zeros(0, dtype=np.float32)
        self.analysis_start_sample = 0
        self.total_received = 0
        self.next_frame_end = cfg.frame_length
        self.current_shift_cents = 0.0

    @property
    def latency_samples(self) -> int:
        return self.shifter.latency_samples

    def process_chunk(self, bad_chunk: np.ndarray, good_chunk: np.ndarray) -> np.ndarray:
        bad_chunk, good_chunk = pad_to_same_length(clean_chunk(bad_chunk), clean_chunk(good_chunk))
        n = len(bad_chunk)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        pieces: List[np.ndarray] = []
        i = 0
        while i < n:
            # Process until the next F0 frame boundary, then update control.
            samples_until_frame = self.next_frame_end - self.total_received
            take = n - i if samples_until_frame <= 0 else min(n - i, samples_until_frame)
            if take <= 0:
                self._update_control_frame()
                continue

            bad_part = bad_chunk[i : i + take]
            good_part = good_chunk[i : i + take]
            self._append_analysis(bad_part, good_part)

            shifted = self.shifter.process(bad_part, self.current_shift_cents)
            active = abs(self.current_shift_cents) >= self.cfg.tiny_keep_cents
            out = self.leveler.process(bad_part, shifted, active=active)
            pieces.append(out)

            i += take
            self.total_received += take

            while self.next_frame_end <= self.total_received:
                self._update_control_frame()

        self._trim_analysis_buffer()
        return soft_clip_limiter(np.concatenate(pieces), peak=self.cfg.output_peak)

    def flush(self) -> np.ndarray:
        # Flush delayed audio through the streaming shifter.
        z = np.zeros(self.latency_samples, dtype=np.float32)
        shifted = self.shifter.process(z, 0.0)
        out = self.leveler.process(z, shifted, active=False)
        return soft_clip_limiter(out, peak=self.cfg.output_peak)

    def save_debug_csv(self, path: Path) -> None:
        self.controller.save_debug_csv(path)

    def _append_analysis(self, bad: np.ndarray, good: np.ndarray) -> None:
        self.bad_analysis = np.concatenate([self.bad_analysis, bad])
        self.good_analysis = np.concatenate([self.good_analysis, good])

    def _update_control_frame(self) -> None:
        frame = self._make_frame(self.next_frame_end)
        self.current_shift_cents = self.controller.update(frame)
        self.next_frame_end += self.cfg.hop_length

    def _make_frame(self, frame_end_sample: int) -> FrameInfo:
        local_end = frame_end_sample - self.analysis_start_sample
        local_start = local_end - self.cfg.frame_length
        if local_start < 0 or local_end > len(self.bad_analysis):
            bad_frame = np.zeros(self.cfg.frame_length, dtype=np.float32)
            good_frame = np.zeros(self.cfg.frame_length, dtype=np.float32)
        else:
            bad_frame = self.bad_analysis[local_start:local_end]
            good_frame = self.good_analysis[local_start:local_end]

        bad_f0, bad_conf, bad_voiced = causal_autocorr_f0(
            bad_frame,
            self.cfg.sr,
            self.cfg.fmin_hz,
            self.cfg.fmax_hz,
            self.cfg.bad_rms_gate,
            self.cfg.min_bad_confidence,
        )
        good_f0, good_conf, good_voiced = causal_autocorr_f0(
            good_frame,
            self.cfg.sr,
            self.cfg.fmin_hz,
            self.cfg.fmax_hz,
            self.cfg.good_rms_gate,
            self.cfg.min_good_confidence,
        )
        bad_midi = hz_to_midi(bad_f0)
        good_midi = hz_to_midi(good_f0)
        if good_voiced and np.isfinite(good_midi):
            good_midi += self.cfg.reference_transpose_semitones
        else:
            good_midi = float("nan")

        return FrameInfo(
            time=frame_end_sample / float(self.cfg.sr),
            bad_midi=bad_midi,
            good_midi=good_midi,
            bad_conf=bad_conf,
            good_conf=good_conf,
            bad_voiced=bool(bad_voiced and np.isfinite(bad_midi)),
            good_voiced=bool(good_voiced and np.isfinite(good_midi)),
        )

    def _trim_analysis_buffer(self) -> None:
        keep_from = max(0, self.next_frame_end - self.cfg.frame_length)
        drop = keep_from - self.analysis_start_sample
        if drop <= 0:
            return
        self.bad_analysis = self.bad_analysis[drop:]
        self.good_analysis = self.good_analysis[drop:]
        self.analysis_start_sample = keep_from


# =============================================================================
# File demo: wav files are fed through the same realtime API chunk by chunk
# =============================================================================


def run_file_demo(args: argparse.Namespace) -> None:
    cfg = RTConfig(
        sr=args.sr,
        chunk_size=args.chunk_size,
        hop_length=args.hop_length,
        frame_length=args.frame_length,
        reference_transpose_semitones=args.reference_transpose,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bad = load_mono(Path(args.bad_vocal), cfg.sr)
    good = load_mono(Path(args.good_vocal), cfg.sr)
    bad, good = pad_to_same_length(bad, good)

    rt = FullyRealtimePitchCorrector(cfg)
    pieces: List[np.ndarray] = []
    for start in range(0, len(bad), cfg.chunk_size):
        end = min(len(bad), start + cfg.chunk_size)
        pieces.append(rt.process_chunk(bad[start:end], good[start:end]))
    tail = rt.flush()
    if tail.size:
        pieces.append(tail)

    corrected = np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, dtype=np.float32)
    corrected = soft_clip_limiter(corrected, peak=cfg.output_peak)

    # The output includes realtime pitch-shifter latency. Pad references for comparison.
    bad_pad = np.pad(bad, (rt.latency_samples, max(0, len(corrected) - len(bad) - rt.latency_samples)))
    good_pad = np.pad(good, (rt.latency_samples, max(0, len(corrected) - len(good) - rt.latency_samples)))
    bad_pad = bad_pad[: len(corrected)]
    good_pad = good_pad[: len(corrected)]

    sf.write(out_dir / "corrected_bad_fully_realtime.wav", corrected, cfg.sr)
    sf.write(out_dir / "compare_before_left_after_right.wav", np.column_stack([bad_pad, corrected]), cfg.sr)
    sf.write(out_dir / "compare_good_left_corrected_right.wav", np.column_stack([good_pad, corrected]), cfg.sr)
    rt.save_debug_csv(out_dir / "realtime_control_debug.csv")

    latency_ms = rt.latency_samples / cfg.sr * 1000.0
    print(f"Saved: {out_dir / 'corrected_bad_fully_realtime.wav'}")
    print(f"Debug: {out_dir / 'realtime_control_debug.csv'}")
    print(f"Output contains about {latency_ms:.1f} ms algorithmic latency.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fully streaming realtime reference-guided pitch corrector")
    p.add_argument("--bad_vocal", required=True, help="Input vocal to correct")
    p.add_argument("--good_vocal", required=True, help="Reference vocal; never modified")
    p.add_argument("--out_dir", default="out_fully_rt")
    p.add_argument("--sr", type=int, default=44100)
    p.add_argument("--chunk_size", type=int, default=512)
    p.add_argument("--hop_length", type=int, default=512)
    p.add_argument("--frame_length", type=int, default=2048)
    p.add_argument("--reference_transpose", type=float, default=-11.0)
    return p.parse_args()


if __name__ == "__main__":
    run_file_demo(parse_args())
