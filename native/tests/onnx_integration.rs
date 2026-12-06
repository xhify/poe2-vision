use poe2_follower::config::{AppConfig, ExecutionProviderChoice, ModelKind};
use poe2_follower::state::{Point2f, RawFrame};
use poe2_follower::vision::{VisionPipeline, load_detector};
use std::path::Path;
use std::time::Instant;

fn load_gt_points(label_path: &Path, img_w: f32, img_h: f32) -> (Vec<Point2f>, Vec<Point2f>) {
    let mut p1s = Vec::new();
    let mut p2s = Vec::new();
    let Ok(content) = std::fs::read_to_string(label_path) else {
        return (p1s, p2s);
    };
    for line in content.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 5 {
            continue;
        }
        let Ok(cls) = parts[0].parse::<usize>() else {
            continue;
        };
        let Ok(cx) = parts[1].parse::<f32>() else {
            continue;
        };
        let Ok(cy) = parts[2].parse::<f32>() else {
            continue;
        };
        let pt = Point2f::new(cx * img_w, cy * img_h);
        if cls == 0 {
            p1s.push(pt);
        } else if cls == 1 {
            p2s.push(pt);
        }
    }
    (p1s, p2s)
}

fn eval_on_valid_set(ep: ExecutionProviderChoice) -> (f32, f32, f32, String) {
    let model_path = Path::new("../runs/poe2_yolo11s_p2/weights/best.onnx");
    let valid_img_dir = Path::new("../yolo_dataset/POE2.v5i.yolov11/valid/images");
    let valid_lbl_dir = Path::new("../yolo_dataset/POE2.v5i.yolov11/valid/labels");

    let mut detector = load_detector(model_path, ModelKind::Auto, ep, 0.45).expect("load onnx");
    let backend = detector.backend().to_string();

    let mut image_paths: Vec<_> = std::fs::read_dir(valid_img_dir)
        .expect("read valid dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_lowercase().as_str(), "jpg" | "jpeg" | "png"))
        })
        .collect();
    image_paths.sort();

    let mut p1_tp = 0usize;
    let mut p1_fp = 0usize;
    let mut p1_fn = 0usize;
    let mut p2_tp = 0usize;
    let mut p2_fp = 0usize;
    let mut p2_fn = 0usize;
    let mut latencies_ms = Vec::new();

    for (idx, img_path) in image_paths.iter().enumerate() {
        let dyn_img = image::open(img_path).expect("open image").to_rgba8();
        let (w, h) = dyn_img.dimensions();
        let rgba = dyn_img.into_raw();

        let stem = img_path.file_stem().unwrap().to_string_lossy();
        let lbl_path = valid_lbl_dir.join(format!("{stem}.txt"));
        let (gt_p1, gt_p2) = load_gt_points(&lbl_path, w as f32, h as f32);

        let t0 = Instant::now();
        let det = detector
            .detect(&rgba, w, h, 0.40, 0.15)
            .expect("onnx detect");
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        if idx >= 3 {
            latencies_ms.push(ms);
        }

        if idx < 5 {
            println!(
                "  [{backend}] #{idx} P1={:?} (gt={:?}) | P2={:?} (gt={:?})",
                det.p1, gt_p1, det.p2, gt_p2
            );
        }

        match det.p1 {
            Some((pred, _)) => {
                if gt_p1.iter().any(|g| g.distance_to(pred) <= 50.0) {
                    p1_tp += 1;
                } else {
                    p1_fp += 1;
                }
            }
            None => {
                if !gt_p1.is_empty() {
                    p1_fn += 1;
                }
            }
        }
        match det.p2 {
            Some((pred, _)) => {
                if gt_p2.iter().any(|g| g.distance_to(pred) <= 50.0) {
                    p2_tp += 1;
                } else {
                    p2_fp += 1;
                }
            }
            None => {
                if !gt_p2.is_empty() {
                    p2_fn += 1;
                }
            }
        }
    }

    let p1_f1 = 2.0 * p1_tp as f32 / (2 * p1_tp + p1_fp + p1_fn).max(1) as f32;
    let p2_f1 = 2.0 * p2_tp as f32 / (2 * p2_tp + p2_fp + p2_fn).max(1) as f32;
    let mean_ms = latencies_ms.iter().sum::<f32>() / latencies_ms.len().max(1) as f32;

    println!(
        "[Benchmark {backend}] {} valid samples | P1: TP={p1_tp} FP={p1_fp} FN={p1_fn} F1={p1_f1:.3} | P2: TP={p2_tp} FP={p2_fp} FN={p2_fn} F1={p2_f1:.3} | Mean: {mean_ms:.2}ms ({:.1} FPS)",
        image_paths.len(),
        1000.0 / mean_ms.max(0.01)
    );

    (p1_f1, p2_f1, mean_ms, backend)
}

#[test]
fn real_yolo_onnx_detects_p1_p2_on_dataset_samples() {
    let model_path = Path::new("../runs/poe2_yolo11s_p2/weights/best.onnx");
    let valid_img_dir = Path::new("../yolo_dataset/POE2.v5i.yolov11/valid/images");
    if !model_path.exists() || !valid_img_dir.exists() {
        eprintln!("Skipping integration test: dataset or model not found");
        return;
    }

    let (dml_p1, dml_p2, _dml_ms, dml_be) = eval_on_valid_set(ExecutionProviderChoice::Auto);
    let (cpu_p1, cpu_p2, _cpu_ms, _cpu_be) = eval_on_valid_set(ExecutionProviderChoice::Cpu);

    assert!(
        dml_p1 > 0.80 && dml_p2 > 0.85,
        "{dml_be} F1 too low: P1={dml_p1:.3}, P2={dml_p2:.3} (CPU: P1={cpu_p1:.3}, P2={cpu_p2:.3})"
    );

    // Also exercise full VisionPipeline (ONNX + NCC inter-frame tracking + Optical Flow + Kalman)
    let detector = load_detector(model_path, ModelKind::Auto, ExecutionProviderChoice::Auto, 0.45)
        .expect("reload");
    let mut pipeline = VisionPipeline::new(Some(detector));
    let cfg = AppConfig {
        detect_interval: 5,
        use_interframe_tracker: true,
        ..Default::default()
    };

    let sample_path = std::fs::read_dir(valid_img_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .next()
        .unwrap();
    let sample_img = image::open(&sample_path).expect("open").to_rgba8();
    let (w, h) = sample_img.dimensions();
    let rgba = sample_img.into_raw();

    let mut ncc_frames = 0usize;
    let mut total_ncc_ms = 0.0f32;
    let mut total_flow_ms = 0.0f32;
    for seq in 1..=6u64 {
        let frame = RawFrame {
            width: w,
            height: h,
            rgba: rgba.clone(),
            timestamp: Instant::now(),
            capture_ms: 1.0,
            sequence: seq,
        };
        let step = pipeline.process_frame(&frame, &cfg).expect("pipeline step");
        total_flow_ms += step.flow_ms;
        if !step.ran_onnx {
            ncc_frames += 1;
            total_ncc_ms += step.track_ms;
        }
    }
    println!(
        "[Benchmark] Pipeline 6-frame run: {ncc_frames} frames served by NCC (avg {:.2} ms), OpticalFlow avg {:.2} ms",
        total_ncc_ms / ncc_frames.max(1) as f32,
        total_flow_ms / 6.0
    );
}
