//! Lifecycle management for the optional native Apple Silicon notch HUD (`oxil notch`).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::discover::{expand_tilde, find_in_path, pid_alive, send_signal, state_dir};
use crate::server::ServerConfig;

fn notch_pid_file() -> PathBuf {
    state_dir().join("notch.pid")
}

fn find_notch_bin() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("OXIL_NOTCH_BIN")
        && !p.is_empty()
    {
        let cand = expand_tilde(&p);
        if cand.is_file() {
            return Ok(cand);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("oxil-notch");
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    if let Some(found) = find_in_path("oxil-notch") {
        return Ok(found);
    }
    Err(
        "oxil-notch binary not found. Build it with:\n  \
         swiftc -O -framework AppKit -framework QuartzCore tools/oxil-notch/*.swift -o target/release/oxil-notch"
            .to_owned(),
    )
}

fn running_notch_pid() -> Option<i32> {
    let raw = fs::read_to_string(notch_pid_file()).ok()?;
    let pid = raw.trim().parse::<i32>().ok()?;
    pid_alive(pid).then_some(pid)
}

/// Starts the detached `oxil-notch` HUD attached to `cfg.host:cfg.port`.
pub fn cmd_start(
    cfg: &ServerConfig,
    active_only: bool,
    demo: bool,
    screen: Option<&str>,
) -> Result<(), String> {
    if let Some(pid) = running_notch_pid() {
        println!("oxil-notch is already running (pid {pid}). Run `oxil notch stop` to close it.");
        return Ok(());
    }
    let bin = find_notch_bin()?;
    let mut cmd = Command::new(&bin);
    cmd.args(["--host", &cfg.host, "--port", &cfg.port.to_string()]);
    if active_only {
        cmd.arg("--active-only");
    }
    if demo {
        cmd.arg("--demo");
    }
    if let Some(sc) = screen
        && !sc.is_empty()
    {
        cmd.args(["--screen", sc]);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
    let mode = if demo {
        "demo"
    } else if active_only {
        "active-only"
    } else {
        "always-on"
    };
    println!(
        "Started oxil-notch (pid {}, mode={mode}) watching http://{}:{}/health",
        child.id(),
        cfg.host,
        cfg.port
    );
    Ok(())
}

/// Stops a running `oxil-notch` HUD gracefully via `SIGTERM`.
pub fn cmd_stop() {
    let pid_path = notch_pid_file();
    if let Some(pid) = running_notch_pid() {
        send_signal(pid, libc::SIGTERM);
        let _ = fs::remove_file(&pid_path);
        println!("Stopped oxil-notch (pid {pid}).");
    } else {
        let _ = fs::remove_file(&pid_path);
        println!("oxil-notch is not running.");
    }
}

/// Prints whether `oxil-notch` is running and which endpoint it tracks.
pub fn cmd_status(cfg: &ServerConfig) {
    if let Some(pid) = running_notch_pid() {
        println!(
            "oxil-notch: running (pid {pid}) -> http://{}:{}/health",
            cfg.host, cfg.port
        );
    } else {
        println!("oxil-notch: stopped (launch with `oxil notch`)");
    }
}
