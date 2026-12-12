use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=runtime");
    let runtime_dir = PathBuf::from("runtime");
    if !runtime_dir.exists() {
        return;
    }

    let out_dir = match std::env::var("OUT_DIR") {
        Ok(v) => PathBuf::from(v),
        Err(_) => return,
    };

    // OUT_DIR is target/<profile>/build/<pkg-hash>/out -> climb 3 levels to target/<profile>
    let profile_dir = out_dir
        .ancestors()
        .nth(3)
        .map(|p| p.to_path_buf());

    if let Some(target_dir) = profile_dir {
        if let Ok(entries) = std::fs::read_dir(&runtime_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("dll"))
                {
                    if let Some(name) = path.file_name() {
                        let dst = target_dir.join(name);
                        let _ = std::fs::remove_file(&dst);
                        if std::fs::hard_link(&path, &dst).is_err() {
                            let _ = std::fs::copy(&path, &dst);
                        }
                    }
                }
            }
        }
    }
}
