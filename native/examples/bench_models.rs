use anyhow::Result;
use poe2_follower::config::{ExecutionProviderChoice, ModelKind};
use poe2_follower::state::Point2f;
use poe2_follower::vision::load_detector;
use std::path::{Path, PathBuf};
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
        let (Ok(cls), Ok(cx), Ok(cy)) = (
            parts[0].parse::<usize>(),
            parts[1].parse::<f32>(),
            parts[2].parse::<f32>(),
        ) else {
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

fn collect_images(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_lowercase().as_str(), "png" | "jpg" | "jpeg"))
        })
        .collect();
    paths.sort();
    paths
}

struct LoadedImage {
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    gt_p1: Vec<Point2f>,
    gt_p2: Vec<Point2f>,
}

fn preload_split(split_dir: &Path) -> Vec<LoadedImage> {
    let img_dir = split_dir.join("images");
    let lbl_dir = split_dir.join("labels");
    collect_images(&img_dir)
        .into_iter()
        .filter_map(|img_path| {
            let dyn_img = image::open(&img_path).ok()?.to_rgba8();
            let (w, h) = dyn_img.dimensions();
            let stem = img_path.file_stem()?.to_string_lossy();
            let lbl_path = lbl_dir.join(format!("{stem}.txt"));
            let (gt_p1, gt_p2) = load_gt_points(&lbl_path, w as f32, h as f32);
            Some(LoadedImage {
                rgba: dyn_img.into_raw(),
                w,
                h,
                gt_p1,
                gt_p2,
            })
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: bench_models <model1.onnx> [model2.onnx ...]");
        std::process::exit(1);
    }

    let dataset_root = if Path::new("yolo_dataset/poe2_cleaned_v2").exists() {
        PathBuf::from("yolo_dataset/poe2_cleaned_v2")
    } else {
        PathBuf::from("../yolo_dataset/poe2_cleaned_v2")
    };

    let valid_imgs = preload_split(&dataset_root.join("valid"));
    let test_imgs = preload_split(&dataset_root.join("test"));
    println!(
        "Preloaded full-res images: valid={}, test={}",
        valid_imgs.len(),
        test_imgs.len()
    );

    let conf = 0.25f32;
    let dist_thr = 25.0f32;

    for arg in &args {
        let model_path = PathBuf::from(arg);
        let t_load = Instant::now();
        let mut det = load_detector(
            &model_path,
            ModelKind::Auto,
            ExecutionProviderChoice::Auto,
            0.45,
        )?;
        let load_ms = t_load.elapsed().as_secs_f32() * 1000.0;
        println!(
            "\n=== {} | backend={} | load={:.0} ms ===",
            det.name(),
            det.backend(),
            load_ms
        );

        // Warmup TensorRT engine (first 10 inferences)
        if let Some(first) = valid_imgs.first() {
            for _ in 0..10 {
                let _ = det.detect(&first.rgba, first.w, first.h, conf, 0.15)?;
            }
        }

        for (split_name, imgs) in [("valid", &valid_imgs), ("test", &test_imgs)] {
            let (mut p1_tp, mut p1_fp, mut p1_fn) = (0usize, 0usize, 0usize);
            let (mut p2_tp, mut p2_fp, mut p2_fn) = (0usize, 0usize, 0usize);
            let (mut both_gt, mut both_hit) = (0usize, 0usize);
            let mut lats = Vec::with_capacity(imgs.len());

            for img in imgs {
                let t0 = Instant::now();
                let res = det.detect(&img.rgba, img.w, img.h, conf, 0.15)?;
                lats.push(t0.elapsed().as_secs_f32() * 1000.0);

                let p1_ok = match res.p1 {
                    Some((pred, _)) => {
                        if img.gt_p1.iter().any(|g| g.distance_to(pred) <= dist_thr) {
                            p1_tp += 1;
                            true
                        } else {
                            p1_fp += 1;
                            false
                        }
                    }
                    None => {
                        if !img.gt_p1.is_empty() {
                            p1_fn += 1;
                        }
                        false
                    }
                };
                let p2_ok = match res.p2 {
                    Some((pred, _)) => {
                        if img.gt_p2.iter().any(|g| g.distance_to(pred) <= dist_thr) {
                            p2_tp += 1;
                            true
                        } else {
                            p2_fp += 1;
                            false
                        }
                    }
                    None => {
                        if !img.gt_p2.is_empty() {
                            p2_fn += 1;
                        }
                        false
                    }
                };
                if !img.gt_p1.is_empty() && !img.gt_p2.is_empty() {
                    both_gt += 1;
                    if p1_ok && p2_ok {
                        both_hit += 1;
                    }
                }
            }

            lats.sort_by(|a, b| a.total_cmp(b));
            let mean_ms = lats.iter().sum::<f32>() / lats.len().max(1) as f32;
            let p50_ms = lats.get(lats.len() / 2).copied().unwrap_or(0.0);
            let p95_ms = lats.get((lats.len() * 95) / 100).copied().unwrap_or(0.0);
            let p1_f1 = 2.0 * p1_tp as f32 / (2 * p1_tp + p1_fp + p1_fn).max(1) as f32;
            let p2_f1 = 2.0 * p2_tp as f32 / (2 * p2_tp + p2_fp + p2_fn).max(1) as f32;

            println!(
                "  [{split_name:5} n={:2}] @25px P1_F1={p1_f1:.3} P2_F1={p2_f1:.3} Both={both_hit}/{both_gt} ({:.1}%) | mean={mean_ms:.2}ms p50={p50_ms:.2}ms p95={p95_ms:.2}ms ({:.1} FPS)",
                imgs.len(),
                100.0 * both_hit as f32 / both_gt.max(1) as f32,
                1000.0 / mean_ms.max(0.01)
            );
        }
    }

    Ok(())
}
