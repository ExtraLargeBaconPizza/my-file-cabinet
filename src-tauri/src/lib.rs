use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::ShellExt;

#[derive(Default)]
struct BackendState {
    child: Arc<Mutex<Option<CommandChild>>>,
}

#[cfg(target_os = "windows")]
fn stop_stale_backend_listener() {
    use std::process::Command as StdCommand;

    let Ok(out) = StdCommand::new("netstat").args(["-ano", "-p", "tcp"]).output() else {
        return;
    };
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if line.contains("127.0.0.1:8000") && line.contains("LISTENING") {
            if let Some(pid) = line.split_whitespace().last() {
                let _ = StdCommand::new("taskkill")
                    .args(["/PID", pid, "/T", "/F"])
                    .output();
            }
        }
    }
}

fn start_backend(app: &tauri::AppHandle) {
    // Packaged mode: run bundled sidecar named "myfilecabinet-backend".
    // Dev mode fallback: spawn python backend from project folder if sidecar isn't present.
    let state = app.state::<BackendState>();
    let mut guard = state.child.lock().unwrap();
    if guard.is_some() {
        return;
    }

    #[cfg(target_os = "windows")]
    stop_stale_backend_listener();

    let profile = if cfg!(debug_assertions) { "dev" } else { "build" };
    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let config_path = project_root.join("app_config.json");

    let sidecar = app.shell().sidecar("myfilecabinet-backend");
    if let Ok(mut cmd) = sidecar {
        cmd = cmd.env("BRIEFCASE_PROFILE", profile).set_process_group(true);
        if config_path.is_file() {
            cmd = cmd.env("BRIEFCASE_CONFIG", &config_path);
        }
        if let Ok((_rx, child)) = cmd.spawn() {
            *guard = Some(child);
            return;
        }
    }

    // Dev fallback: prefer the project virtualenv and set the repo root as cwd.
    let venv_dir = project_root.join("backend").join(".venv");
    let venv_python = if cfg!(target_os = "windows") {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    };
    let python: PathBuf = if venv_python.is_file() { venv_python } else { PathBuf::from("python") };
    let mut cmd = app
        .shell()
        .command(python)
        .args(["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"])
        .current_dir(&project_root)
        .env("BRIEFCASE_PROFILE", profile)
        .set_process_group(true);
    if config_path.is_file() {
        cmd = cmd.env("BRIEFCASE_CONFIG", &config_path);
    }
    if let Ok((_rx, child)) = cmd.spawn() {
        *guard = Some(child);
    }
}

fn stop_backend(app: &tauri::AppHandle) {
    let state = app.state::<BackendState>();
    let mut guard = state.child.lock().unwrap();
    if let Some(child) = guard.take() {
        let _ = child.kill();
    }
}

#[tauri::command]
fn open_source_file(path: String) -> Result<(), String> {
    let candidate = PathBuf::from(path.trim());
    let metadata = std::fs::metadata(&candidate).map_err(|_| "The source file could not be found.".to_string())?;
    if !metadata.is_file() {
        return Err("The source path is not a file.".to_string());
    }
    open::that_detached(candidate.as_os_str()).map_err(|error| format!("Could not open the source file: {error}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .invoke_handler(tauri::generate_handler![open_source_file])
        .manage(BackendState::default())
        .setup(|app| {
            start_backend(&app.handle());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app_handle, event| {
            if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
                stop_backend(app_handle);
            }
        });
}
