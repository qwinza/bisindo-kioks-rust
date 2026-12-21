use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;
use tract_onnx::prelude::*;

const FEATURE_DIM: usize = 122;

const ANGLE_TRIPLETS: [(usize, usize, usize); 15] = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),         // Ibu jari
    (0, 5, 6), (5, 6, 7), (6, 7, 8),         // Telunjuk
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   // Tengah
    (0, 13, 14), (13, 14, 15), (14, 15, 16), // Manis
    (0, 17, 18), (17, 18, 19), (18, 19, 20), // Kelingking
];

type RunnableModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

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

        // Relasi ujung telunjuk kanan (8) ke pangkal jari tengah kiri (9)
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

    fn predict_step(
        &mut self,
        left_hand: Option<Vec<(f32, f32)>>,
        right_hand: Option<Vec<(f32, f32)>>,
    ) -> PyResult<(String, f32, f64, bool)> {
        if left_hand.is_none() && right_hand.is_none() {
            self.prob_window.clear();
            self.stable_count = 0;
            self.last_candidate.clear();
            return Ok(("Netral".to_string(), 1.0, 0.0, false));
        }

        let t0 = Instant::now();
        let feats = extract_features(left_hand, right_hand)?;
        let probs = self.predict_raw(feats)?;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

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
        if label == self.last_candidate {
            self.stable_count += 1;
        } else {
            self.last_candidate = label.clone();
            self.stable_count = 1;
        }

        let now = Instant::now();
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

#[pymodule]
fn bisindo_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract_features, m)?)?;
    m.add_class::<BisindoEngine>()?;
    Ok(())
}
