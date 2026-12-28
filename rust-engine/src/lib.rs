use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::VecDeque;
use std::time::{Duration, Instant};
use tract_onnx::prelude::*;

const FEATURE_DIM: usize = 122;
const TRAIL_MAX_POINTS: usize = 24;
const TRAIL_MAX_AGE_MS: u128 = 1100;
const DYNAMIC_HOLD_MS: u64 = 850;

const ANGLE_TRIPLETS: [(usize, usize, usize); 15] = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),         // Ibu jari
    (0, 5, 6), (5, 6, 7), (6, 7, 8),         // Telunjuk
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   // Tengah
    (0, 13, 14), (13, 14, 15), (14, 15, 16), // Manis
    (0, 17, 18), (17, 18, 19), (18, 19, 20), // Kelingking
];

type RunnableModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[inline]
fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Cek pose kelingking terangkat sendiri (kandidat I / J)
fn is_pinky_only(pts: &[(f32, f32)]) -> bool {
    let w = pts[0];
    let pinky_ext = dist(w, pts[20]) > dist(w, pts[18]) * 1.12;
    let index_fold = dist(w, pts[8]) < dist(w, pts[6]) * 1.18;
    let middle_fold = dist(w, pts[12]) < dist(w, pts[10]) * 1.18;
    let ring_fold = dist(w, pts[16]) < dist(w, pts[14]) * 1.18;
    pinky_ext && index_fold && middle_fold && ring_fold
}

/// Cek pose telunjuk terangkat sendiri (kandidat Z dinamis)
fn is_index_only(pts: &[(f32, f32)]) -> bool {
    let w = pts[0];
    let index_ext = dist(w, pts[8]) > dist(w, pts[6]) * 1.12;
    let middle_fold = dist(w, pts[12]) < dist(w, pts[10]) * 1.18;
    let ring_fold = dist(w, pts[16]) < dist(w, pts[14]) * 1.18;
    let pinky_fold = dist(w, pts[20]) < dist(w, pts[18]) * 1.18;
    index_ext && middle_fold && ring_fold && pinky_fold
}

/// Deteksi trajektori kait huruf 'J': turun vertikal lalu melengkung ke samping (kiri/kanan)
fn detect_j_trajectory(trail: &VecDeque<(f32, f32, Instant)>) -> bool {
    if trail.len() < 6 {
        return false;
    }
    let start = trail.front().unwrap();
    let end = trail.back().unwrap();

    // Cari titik terendah di layar (y terbesar karena sumbu Y mengarah ke bawah)
    let mut low_idx = 0;
    for (i, pt) in trail.iter().enumerate() {
        if pt.1 > trail[low_idx].1 {
            low_idx = i;
        }
    }
    if low_idx < 2 {
        return false;
    }

    let low = trail[low_idx];
    let dy_down = low.1 - start.1;
    let dx_total = (end.0 - start.0).abs();
    let dx_hook = (end.0 - low.0).abs();
    let dy_up_flick = low.1 - end.1;

    // Wajib turun jelas (>= 8% tinggi layar), lalu melengkung ke samping (bukan sekadar menurunkan tangan lurus)
    dy_down >= 0.08
        && dx_total >= 0.055
        && dx_total >= dy_down * 0.30
        && (dy_up_flick >= 0.012 || dx_hook >= 0.04)
}

/// Deteksi trajektori zig-zag 3 segmen huruf 'Z': mendatar -> serong turun berbalik -> mendatar
fn detect_z_trajectory(trail: &VecDeque<(f32, f32, Instant)>) -> bool {
    let n = trail.len();
    if n < 9 {
        return false;
    }
    let start = trail[0];
    let end = trail[n - 1];
    if end.1 - start.1 < 0.07 {
        return false;
    }

    for i in 2..(n - 4) {
        let p1 = trail[i];
        let dx1 = p1.0 - start.0;
        let dy1 = (p1.1 - start.1).abs();
        if dx1.abs() < 0.05 || dy1 > dx1.abs() * 0.75 {
            continue;
        }

        for j in (i + 2)..(n - 2) {
            let p2 = trail[j];
            let dx2 = p2.0 - p1.0;
            let dy2 = p2.1 - p1.1;
            if dx1 * dx2 >= 0.0 || dx2.abs() < 0.05 || dy2 < 0.05 {
                continue;
            }

            let dx3 = end.0 - p2.0;
            let dy3 = (end.1 - p2.1).abs();
            if dx1 * dx3 > 0.0 && dx3.abs() >= 0.045 && dy3 <= dx3.abs() * 0.85 {
                return true;
            }
        }
    }
    false
}

fn recent_displacement(trail: &VecDeque<(f32, f32, Instant)>) -> f32 {
    let n = trail.len();
    if n < 3 {
        return 0.0;
    }
    let a = trail[n - 3];
    let b = trail[n - 1];
    (b.0 - a.0).hypot(b.1 - a.1)
}

fn prune_trail(trail: &mut VecDeque<(f32, f32, Instant)>, now: Instant) {
    while let Some(&(_, _, ts)) = trail.front() {
        if now.duration_since(ts).as_millis() > TRAIL_MAX_AGE_MS || trail.len() > TRAIL_MAX_POINTS {
            trail.pop_front();
        } else {
            break;
        }
    }
}

fn normalize_hand(pts: &[(f32, f32)]) -> PyResult<([f32; 42], [f32; 15], (f32, f32), f32)> {
    if pts.len() != 21 {
        return Err(PyValueError::new_err("Setiap tangan wajib memiliki 21 landmark"));
    }

    let (wx, wy) = pts[0];
    let mut scale: f32 = 1e-6;
    for &(x, y) in pts {
        let d = (x - wx).hypot(y - wy);
        if d > scale {
            scale = d;
        }
    }

    let mut coords = [0.0f32; 42];
    for (i, &(x, y)) in pts.iter().enumerate() {
        coords[i * 2] = (x - wx) / scale;
        coords[i * 2 + 1] = (y - wy) / scale;
    }

    let mut angles = [0.0f32; 15];
    for (i, &(a, b, c)) in ANGLE_TRIPLETS.iter().enumerate() {
        let v1x = pts[b].0 - pts[a].0;
        let v1y = pts[b].1 - pts[a].1;
        let v2x = pts[c].0 - pts[b].0;
        let v2y = pts[c].1 - pts[b].1;
        let denom = (v1x.hypot(v1y) * v2x.hypot(v2y)).max(1e-6);
        angles[i] = ((v1x * v2x + v1y * v2y) / denom).clamp(-1.0, 1.0);
    }

    Ok((coords, angles, (wx, wy), scale))
}

#[pyfunction]
#[pyo3(signature = (left_hand=None, right_hand=None))]
fn extract_features(
    left_hand: Option<Vec<(f32, f32)>>,
    right_hand: Option<Vec<(f32, f32)>>,
) -> PyResult<Vec<f32>> {
    let mut l_coords = [0.0f32; 42];
    let mut l_angles = [0.0f32; 15];
    let mut r_coords = [0.0f32; 42];
    let mut r_angles = [0.0f32; 15];
    let mut inter = [0.0f32; 6];

    let mut has_left = 0.0f32;
    let mut has_right = 0.0f32;
    let mut l_meta: Option<((f32, f32), f32)> = None;
    let mut r_meta: Option<((f32, f32), f32)> = None;

    if let Some(ref pts) = left_hand {
        let (c, a, w, s) = normalize_hand(pts)?;
        l_coords = c;
        l_angles = a;
        l_meta = Some((w, s));
        has_left = 1.0;
    }

    if let Some(ref pts) = right_hand {
        let (c, a, w, s) = normalize_hand(pts)?;
        r_coords = c;
        r_angles = a;
        r_meta = Some((w, s));
        has_right = 1.0;
    }

    if let (Some((lw, ls)), Some((rw, rs)), Some(l_pts), Some(r_pts)) =
        (l_meta, r_meta, left_hand.as_ref(), right_hand.as_ref())
    {
        let ref_scale = ls.max(rs).max(1e-6);
        let dx_w = (rw.0 - lw.0) / ref_scale;
        let dy_w = (rw.1 - lw.1) / ref_scale;
        let d_w = dx_w.hypot(dy_w);

        let dx_p = (r_pts[8].0 - l_pts[9].0) / ref_scale;
        let dy_p = (r_pts[8].1 - l_pts[9].1) / ref_scale;
        let d_p = dx_p.hypot(dy_p);

        inter = [dx_w, dy_w, d_w, dx_p, dy_p, d_p];
    }

    let mut feats = Vec::with_capacity(FEATURE_DIM);
    feats.extend_from_slice(&l_coords);
    feats.extend_from_slice(&r_coords);
    feats.extend_from_slice(&l_angles);
    feats.extend_from_slice(&r_angles);
    feats.extend_from_slice(&inter);
    feats.push(has_left);
    feats.push(has_right);
    Ok(feats)
}

#[pyclass(unsendable)]
struct BisindoEngine {
    model: RunnableModel,
    classes: Vec<String>,
    prob_window: VecDeque<Vec<f32>>,
    window_size: usize,
    conf_threshold: f32,
    stable_frames: usize,
    cooldown_sec: f64,
    last_candidate: String,
    stable_count: usize,
    last_spoken_label: String,
    last_spoken_at: Option<Instant>,
    // State trajectory tracker dinamis (J & Z)
    pinky_trail: VecDeque<(f32, f32, Instant)>,
    index_trail: VecDeque<(f32, f32, Instant)>,
    dynamic_hold: Option<(String, Instant)>,
}

impl BisindoEngine {
    fn trigger_dynamic(&mut self, label: &str, now: Instant, infer_ms: f64) -> (String, f32, f64, bool) {
        self.pinky_trail.clear();
        self.index_trail.clear();
        self.prob_window.clear();
        self.stable_count = 0;
        self.last_candidate.clear();

        let label_str = label.to_string();
        self.dynamic_hold = Some((label_str.clone(), now + Duration::from_millis(DYNAMIC_HOLD_MS)));

        let cooldown_ok = match self.last_spoken_at {
            None => true,
            Some(prev) => now.duration_since(prev).as_secs_f64() >= self.cooldown_sec,
        };
        let should_speak = label_str != self.last_spoken_label || cooldown_ok;
        if should_speak {
            self.last_spoken_label = label_str.clone();
            self.last_spoken_at = Some(now);
        }

        (label_str, 0.99, infer_ms, should_speak)
    }
}

#[pymethods]
impl BisindoEngine {
    #[new]
    #[pyo3(signature = (model_path, classes, window_size=6, conf_threshold=0.75, stable_frames=4, cooldown_sec=2.0))]
    fn new(
        model_path: &str,
        classes: Vec<String>,
        window_size: usize,
        conf_threshold: f32,
        stable_frames: usize,
        cooldown_sec: f64,
    ) -> PyResult<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(model_path)
            .map_err(|e| PyRuntimeError::new_err(format!("Gagal memuat ONNX: {e}")))?
            .with_input_fact(0, f32::fact([1, FEATURE_DIM]).into())
            .map_err(|e| PyRuntimeError::new_err(format!("Input fact error: {e}")))?
            .into_optimized()
            .map_err(|e| PyRuntimeError::new_err(format!("Optimize error: {e}")))?
            .into_runnable()
            .map_err(|e| PyRuntimeError::new_err(format!("Runnable error: {e}")))?;

        Ok(Self {
            model,
            classes,
            prob_window: VecDeque::with_capacity(window_size),
            window_size: window_size.max(1),
            conf_threshold,
            stable_frames: stable_frames.max(1),
            cooldown_sec,
            last_candidate: String::new(),
            stable_count: 0,
            last_spoken_label: String::new(),
            last_spoken_at: None,
            pinky_trail: VecDeque::with_capacity(TRAIL_MAX_POINTS),
            index_trail: VecDeque::with_capacity(TRAIL_MAX_POINTS),
            dynamic_hold: None,
        })
    }

    fn predict_raw(&self, features: Vec<f32>) -> PyResult<Vec<f32>> {
        if features.len() != FEATURE_DIM {
            return Err(PyValueError::new_err(format!(
                "Harus {FEATURE_DIM} fitur, diterima {}",
                features.len()
            )));
        }
        let arr = tract_ndarray::Array2::from_shape_vec((1, FEATURE_DIM), features)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let out = self
            .model
            .run(tvec!(arr.into_tensor().into()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let view = out[0]
            .to_array_view::<f32>()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(view.iter().copied().collect())
    }

    #[pyo3(signature = (left_hand=None, right_hand=None))]
    fn predict_step(
        &mut self,
        left_hand: Option<Vec<(f32, f32)>>,
        right_hand: Option<Vec<(f32, f32)>>,
    ) -> PyResult<(String, f32, f64, bool)> {
        let now = Instant::now();

        // Tahan tampilan huruf dinamis (J / Z) sebentar agar terbaca jelas di UI
        if let Some((ref held_label, until)) = self.dynamic_hold {
            if now < until {
                return Ok((held_label.clone(), 0.99, 0.0, false));
            } else {
                self.dynamic_hold = None;
            }
        }

        if left_hand.is_none() && right_hand.is_none() {
            self.prob_window.clear();
            self.pinky_trail.clear();
            self.index_trail.clear();
            self.stable_count = 0;
            self.last_candidate.clear();
            return Ok(("Netral".to_string(), 1.0, 0.0, false));
        }

        // Ambil info kinematika tangan tunggal sebelum ownership dipindah ke extract_features
        let single_hand_info = match (left_hand.as_deref(), right_hand.as_deref()) {
            (Some(pts), None) | (None, Some(pts)) if pts.len() == 21 => Some((
                pts[20],
                pts[8],
                is_pinky_only(pts),
                is_index_only(pts),
            )),
            _ => None,
        };

        let t0 = Instant::now();
        let feats = extract_features(left_hand, right_hand)?;
        let probs = self.predict_raw(feats)?;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Cek label teratas frame saat ini
        let (raw_idx, &raw_conf) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        let raw_label = self.classes[raw_idx].as_str();

        // Update jejak trajektori dinamis untuk J dan Z
        if let Some((pinky_tip, index_tip, pinky_only, index_only)) = single_hand_info {
            if pinky_only || (raw_label == "I" && raw_conf >= 0.45) {
                self.pinky_trail.push_back((pinky_tip.0, pinky_tip.1, now));
                prune_trail(&mut self.pinky_trail, now);
                if detect_j_trajectory(&self.pinky_trail) {
                    return Ok(self.trigger_dynamic("J", now, infer_ms));
                }
            } else {
                self.pinky_trail.clear();
            }

            if index_only {
                self.index_trail.push_back((index_tip.0, index_tip.1, now));
                prune_trail(&mut self.index_trail, now);
                if detect_z_trajectory(&self.index_trail) {
                    return Ok(self.trigger_dynamic("Z", now, infer_ms));
                }
            } else {
                self.index_trail.clear();
            }
        } else {
            self.pinky_trail.clear();
            self.index_trail.clear();
        }

        // Smoothing probabilitas untuk huruf statis
        if self.prob_window.len() == self.window_size {
            self.prob_window.pop_front();
        }
        self.prob_window.push_back(probs);

        let num_classes = self.classes.len();
        let mut avg = vec![0.0f32; num_classes];
        let n = self.prob_window.len() as f32;
        for p in &self.prob_window {
            for i in 0..num_classes {
                avg[i] += p[i] / n;
            }
        }

        let (best_idx, &best_conf) = avg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();

        if best_conf < self.conf_threshold {
            self.stable_count = 0;
            return Ok(("...".to_string(), best_conf, infer_ms, false));
        }

        let label = self.classes[best_idx].clone();

        // Cegah 'I' terpicu prematur saat kelingking sedang bergerak menggambar 'J'
        if label == "I" && recent_displacement(&self.pinky_trail) > 0.032 {
            self.stable_count = 0;
            return Ok(("...".to_string(), best_conf, infer_ms, false));
        }

        if label == self.last_candidate {
            self.stable_count += 1;
        } else {
            self.last_candidate = label.clone();
            self.stable_count = 1;
        }

        let cooldown_ok = match self.last_spoken_at {
            None => true,
            Some(prev) => now.duration_since(prev).as_secs_f64() >= self.cooldown_sec,
        };

        let should_speak = self.stable_count >= self.stable_frames
            && (label != self.last_spoken_label || cooldown_ok);

        if should_speak {
            self.last_spoken_label = label.clone();
            self.last_spoken_at = Some(now);
        }

        Ok((label, best_conf, infer_ms, should_speak))
    }
}

// ================= MODE KATA DINAMIS (20 FRAME x 35 FITUR = 700) =================
const WORD_FRAME_DIM: usize = 35;
const WORD_SEQ_LEN: usize = 20;
const WORD_INPUT_DIM: usize = WORD_FRAME_DIM * WORD_SEQ_LEN;
const FINGERTIPS: [usize; 5] = [4, 8, 12, 16, 20];

fn pack_word_hand(pts: &[(f32, f32)]) -> PyResult<([f32; 16], (f32, f32), f32)> {
    if pts.len() != 21 {
        return Err(PyValueError::new_err("Setiap tangan wajib memiliki 21 landmark"));
    }
    let (wx, wy) = pts[0];
    let (px, py) = pts[9]; // Tengah telapak (Middle MCP)
    let mut scale: f32 = 1e-6;
    for &(x, y) in pts {
        let d = (x - wx).hypot(y - wy);
        if d > scale {
            scale = d;
        }
    }

    let mut out = [0.0f32; 16];
    // Posisi global di layar (membedakan dahi / mulut / dagu / dada)
    out[0] = wx;
    out[1] = wy;
    out[2] = px;
    out[3] = py;
    // Bentuk jari ringkas: 5 ujung jari relatif ke pergelangan
    for (i, &tip) in FINGERTIPS.iter().enumerate() {
        out[4 + i * 2] = (pts[tip].0 - wx) / scale;
        out[5 + i * 2] = (pts[tip].1 - wy) / scale;
    }
    out[14] = scale; // Ukuran relatif (mendeteksi gerakan maju/mundur ke kamera)
    out[15] = 1.0;   // Flag tangan terdeteksi
    Ok((out, (wx, wy), scale))
}

fn extract_word_frame_arr(
    left_hand: Option<&[(f32, f32)]>,
    right_hand: Option<&[(f32, f32)]>,
) -> PyResult<[f32; WORD_FRAME_DIM]> {
    let mut out = [0.0f32; WORD_FRAME_DIM];
    let mut l_meta: Option<((f32, f32), f32)> = None;
    let mut r_meta: Option<((f32, f32), f32)> = None;

    if let Some(pts) = left_hand {
        let (packed, w, s) = pack_word_hand(pts)?;
        out[0..16].copy_from_slice(&packed);
        l_meta = Some((w, s));
    }
    if let Some(pts) = right_hand {
        let (packed, w, s) = pack_word_hand(pts)?;
        out[16..32].copy_from_slice(&packed);
        r_meta = Some((w, s));
    }
    if let (Some((lw, ls)), Some((rw, rs))) = (l_meta, r_meta) {
        let ref_scale = ls.max(rs).max(1e-6);
        let dx = (rw.0 - lw.0) / ref_scale;
        let dy = (rw.1 - lw.1) / ref_scale;
        out[32] = dx;
        out[33] = dy;
        out[34] = dx.hypot(dy);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (left_hand=None, right_hand=None))]
fn extract_word_frame(
    left_hand: Option<Vec<(f32, f32)>>,
    right_hand: Option<Vec<(f32, f32)>>,
) -> PyResult<Vec<f32>> {
    let arr = extract_word_frame_arr(left_hand.as_deref(), right_hand.as_deref())?;
    Ok(arr.to_vec())
}

#[pyclass(unsendable)]
struct BisindoWordEngine {
    model: RunnableModel,
    classes: Vec<String>,
    buffer: VecDeque<(Instant, [f32; WORD_FRAME_DIM])>,
    window_ms: u128,
    min_span_ms: u128,
    prob_window: VecDeque<Vec<f32>>,
    smooth_size: usize,
    conf_threshold: f32,
    stable_frames: usize,
    cooldown_sec: f64,
    empty_frames: usize,
    last_candidate: String,
    stable_count: usize,
    last_spoken_label: String,
    last_spoken_at: Option<Instant>,
}

#[pymethods]
impl BisindoWordEngine {
    #[new]
    #[pyo3(signature = (model_path, classes, window_ms=1200, conf_threshold=0.75, stable_frames=3, cooldown_sec=1.8))]
    fn new(
        model_path: &str,
        classes: Vec<String>,
        window_ms: u64,
        conf_threshold: f32,
        stable_frames: usize,
        cooldown_sec: f64,
    ) -> PyResult<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(model_path)
            .map_err(|e| PyRuntimeError::new_err(format!("Gagal memuat ONNX Kata: {e}")))?
            .with_input_fact(0, f32::fact([1, WORD_INPUT_DIM]).into())
            .map_err(|e| PyRuntimeError::new_err(format!("Input fact error: {e}")))?
            .into_optimized()
            .map_err(|e| PyRuntimeError::new_err(format!("Optimize error: {e}")))?
            .into_runnable()
            .map_err(|e| PyRuntimeError::new_err(format!("Runnable error: {e}")))?;

        Ok(Self {
            model,
            classes,
            buffer: VecDeque::with_capacity(48),
            window_ms: window_ms as u128,
            min_span_ms: ((window_ms as f64) * 0.60) as u128,
            prob_window: VecDeque::with_capacity(4),
            smooth_size: 4,
            conf_threshold,
            stable_frames: stable_frames.max(1),
            cooldown_sec,
            empty_frames: 0,
            last_candidate: String::new(),
            stable_count: 0,
            last_spoken_label: String::new(),
            last_spoken_at: None,
        })
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.prob_window.clear();
        self.empty_frames = 0;
        self.stable_count = 0;
        self.last_candidate.clear();
    }

    fn predict_raw(&self, features: Vec<f32>) -> PyResult<Vec<f32>> {
        if features.len() != WORD_INPUT_DIM {
            return Err(PyValueError::new_err(format!(
                "Harus {WORD_INPUT_DIM} fitur, diterima {}",
                features.len()
            )));
        }
        let arr = tract_ndarray::Array2::from_shape_vec((1, WORD_INPUT_DIM), features)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let out = self
            .model
            .run(tvec!(arr.into_tensor().into()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let view = out[0]
            .to_array_view::<f32>()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(view.iter().copied().collect())
    }

    #[pyo3(signature = (left_hand=None, right_hand=None))]
    fn predict_step(
        &mut self,
        left_hand: Option<Vec<(f32, f32)>>,
        right_hand: Option<Vec<(f32, f32)>>,
    ) -> PyResult<(String, f32, f64, bool)> {
        let now = Instant::now();

        if left_hand.is_none() && right_hand.is_none() {
            self.empty_frames += 1;
            // Toleransi 5 frame putus sesaat agar gerakan cepat tidak ter-reset
            if self.empty_frames >= 6 {
                self.reset();
                return Ok(("Netral".to_string(), 1.0, 0.0, false));
            }
            return Ok(("...".to_string(), 0.0, 0.0, false));
        }
        self.empty_frames = 0;

        let frame_feat = extract_word_frame_arr(left_hand.as_deref(), right_hand.as_deref())?;
        self.buffer.push_back((now, frame_feat));
        while let Some(&(ts, _)) = self.buffer.front() {
            if now.duration_since(ts).as_millis() > self.window_ms {
                self.buffer.pop_front();
            } else {
                break;
            }
        }

        if self.buffer.len() < 8 {
            return Ok(("...".to_string(), 0.0, 0.0, false));
        }
        let t_first = self.buffer.front().unwrap().0;
        let span_ms = now.duration_since(t_first).as_millis();
        if span_ms < self.min_span_ms {
            return Ok(("...".to_string(), 0.0, 0.0, false));
        }

        // Resampling berbasis waktu ke tepat 20 frame (kebal beda FPS antar laptop)
        let t0 = Instant::now();
        let total_s = self
            .buffer
            .back()
            .unwrap()
            .0
            .duration_since(t_first)
            .as_secs_f64()
            .max(1e-6);

        let mut flat = Vec::with_capacity(WORD_INPUT_DIM);
        for k in 0..WORD_SEQ_LEN {
            let target_s = (k as f64 / (WORD_SEQ_LEN - 1) as f64) * total_s;
            let mut best_idx = 0usize;
            let mut best_diff = f64::MAX;
            for (i, (ts, _)) in self.buffer.iter().enumerate() {
                let diff = (ts.duration_since(t_first).as_secs_f64() - target_s).abs();
                if diff < best_diff {
                    best_diff = diff;
                    best_idx = i;
                }
            }
            flat.extend_from_slice(&self.buffer[best_idx].1);
        }

        let probs = self.predict_raw(flat)?;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if self.prob_window.len() == self.smooth_size {
            self.prob_window.pop_front();
        }
        self.prob_window.push_back(probs);

        let num_classes = self.classes.len();
        let mut avg = vec![0.0f32; num_classes];
        let n = self.prob_window.len() as f32;
        for p in &self.prob_window {
            for i in 0..num_classes {
                avg[i] += p[i] / n;
            }
        }

        let (best_idx, &best_conf) = avg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();

        if best_conf < self.conf_threshold {
            self.stable_count = 0;
            return Ok(("...".to_string(), best_conf, infer_ms, false));
        }

        let label = self.classes[best_idx].clone();
        if label == "DIAM" {
            self.stable_count = 0;
            return Ok(("DIAM".to_string(), best_conf, infer_ms, false));
        }

        if label == self.last_candidate {
            self.stable_count += 1;
        } else {
            self.last_candidate = label.clone();
            self.stable_count = 1;
        }

        let cooldown_ok = match self.last_spoken_at {
            None => true,
            Some(prev) => now.duration_since(prev).as_secs_f64() >= self.cooldown_sec,
        };

        let should_commit = self.stable_count >= self.stable_frames
            && (label != self.last_spoken_label || cooldown_ok);

        if should_commit {
            self.last_spoken_label = label.clone();
            self.last_spoken_at = Some(now);
            // Kosongkan buffer setelah kata terkunci agar siap menerima kata berikutnya
            self.reset();
        }

        Ok((label, best_conf, infer_ms, should_commit))
    }
}


#[pymodule]
fn bisindo_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract_features, m)?)?;
    m.add_function(wrap_pyfunction!(extract_word_frame, m)?)?;
    m.add_class::<BisindoEngine>()?;
    m.add_class::<BisindoWordEngine>()?;
    Ok(())
}

